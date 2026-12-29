#include <spark_dsg/node_attributes.h>
#include <spark_dsg/dynamic_scene_graph.h>
#include <spark_dsg/serialization/graph_binary_serialization.h>
#include <tf2/exceptions.h>
#include <tf2_eigen/tf2_eigen.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <yaml-cpp/yaml.h>

#include <Eigen/Geometry>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <std_msgs/msg/string.hpp>
#include <string>
#include <thread>
#include <unordered_map>

#include <hydra_msgs/msg/dsg_update.hpp>
#include <relnav_msgs/msg/execution_status.hpp>
#include <relnav_msgs/msg/localization_status.hpp>
#include <relnav_msgs/msg/semantic_goal_constraint.hpp>

#include "semantic_handover.hpp"
#include "dsg_reasoner_bridge/free_space_goal_projector.hpp"
#include "dsg_reasoner_bridge/llm_http_client.hpp"
#include "dsg_reasoner_bridge/subgraph_serializer.hpp"

namespace dsg_reasoner_bridge {

class ReasonerBridgeNode final : public rclcpp::Node {
 public:
  explicit ReasonerBridgeNode(const rclcpp::NodeOptions& options)
      : rclcpp::Node("reasoner_bridge_node", options),
        tf_buffer_(this->get_clock()),
        tf_listener_(tf_buffer_) {
    map_frame_id_ = this->declare_parameter<std::string>("map_frame_id", "map");
    base_frame_id_ = this->declare_parameter<std::string>("base_frame_id", "base_link");

    const double query_walk_radius_m =
        this->declare_parameter<double>("query_walk_radius_m", 25.0);
    const double near_object_dist_m =
        this->declare_parameter<double>("near_object_dist_m", 1.5);
    const double robot_radius_m =
        this->declare_parameter<double>("robot_radius_m", 0.25);
    const std::string label_space_yaml =
        this->declare_parameter<std::string>("label_space_yaml", "");
    const std::string schema_prompt_yaml =
        this->declare_parameter<std::string>("schema_and_prompt_yaml", "");

    const auto label_names = load_semantic_names(label_space_yaml);
    LlmClientConfig llm_cfg = load_llm_config(schema_prompt_yaml);

    if (this->has_parameter("endpoint_url")) {
      llm_cfg.endpoint_url = this->get_parameter("endpoint_url").as_string();
    } else {
      llm_cfg.endpoint_url =
          this->declare_parameter<std::string>("endpoint_url", llm_cfg.endpoint_url);
    }

    serializer_ = std::make_unique<SubgraphSerializer>(
        query_walk_radius_m, near_object_dist_m, robot_radius_m, label_names);
    projector_ = std::make_unique<FreeSpaceGoalProjector>(robot_radius_m);
    llm_client_ = std::make_unique<LlmHttpClient>(llm_cfg);

    dsg_cb_group_ = this->create_callback_group(
        rclcpp::CallbackGroupType::MutuallyExclusive);
    event_cb_group_ = this->create_callback_group(
        rclcpp::CallbackGroupType::MutuallyExclusive);

    pub_goal_ = this->create_publisher<relnav_msgs::msg::SemanticGoalConstraint>(
        "/relnav/goal_constraint", rclcpp::QoS(1).reliable().durability_volatile());
    pub_status_ = this->create_publisher<relnav_msgs::msg::ExecutionStatus>(
        "/relnav/execution_status", rclcpp::QoS(5).reliable());

    rclcpp::SubscriptionOptions dsg_opts;
    dsg_opts.callback_group = dsg_cb_group_;
    sub_dsg_ = this->create_subscription<hydra_msgs::msg::DsgUpdate>(
        this->declare_parameter<std::string>("dsg_topic", "/hydra/backend/dsg"),
        rclcpp::QoS(1).reliable().transient_local(),
        [this](hydra_msgs::msg::DsgUpdate::ConstSharedPtr msg) {
          this->on_dsg_update(msg);
        },
        dsg_opts);

    rclcpp::SubscriptionOptions ev_opts;
    ev_opts.callback_group = event_cb_group_;
    sub_localization_ = create_subscription<Localization>(
        "/relnav/localization_status", rclcpp::QoS(1).reliable().durability_volatile(),
        [this](Localization::ConstSharedPtr msg) {
          const auto change = detail::instruction_update(localization_, *msg);
          if (change == detail::InstructionUpdate::Ignore) return;
          std::string deferred;
          uint64_t request_id = 0;
          {
            std::lock_guard<std::mutex> lock(instruction_mutex_);
            if (change == detail::InstructionUpdate::Revoke) {
              active_instruction_.clear();
              active_request_id_ = 0;
              last_projected_position_.reset();
              wait_for_snapshot_ = false;
            } else if (change == detail::InstructionUpdate::Handover) {
              // Keep the request ID so status from an already dispatched goal
              // still triggers its next hop. Only unpublished work is refreshed.
              ++region_epoch_;
            }
            localization_ = *msg;
            if (wait_for_snapshot_ && !active_instruction_.empty()) {
              wait_for_snapshot_ = false;
              deferred = active_instruction_;
              request_id = active_request_id_;
            }
          }
          if (request_id) enqueue_snapshot_task(request_id, deferred);
        }, ev_opts);
    sub_instruction_ = this->create_subscription<std_msgs::msg::String>(
        "/relnav/instruction",
        rclcpp::QoS(5).reliable(),
        [this](std_msgs::msg::String::ConstSharedPtr msg) {
          this->on_new_instruction(msg);
        },
        ev_opts);

    sub_exec_status_ = this->create_subscription<relnav_msgs::msg::ExecutionStatus>(
        "/relnav/execution_status",
        rclcpp::QoS(5).reliable(),
        [this](relnav_msgs::msg::ExecutionStatus::ConstSharedPtr msg) {
          this->on_execution_status(msg);
        },
        ev_opts);

    // Dedicated async worker thread so ~1.3s LLM HTTP I/O never blocks ROS 2 callbacks
    worker_thread_ = std::thread([this]() { this->reasoning_worker_loop(); });
  }

  ~ReasonerBridgeNode() override {
    {
      std::lock_guard<std::mutex> lock(queue_mutex_);
      shutdown_requested_ = true;
    }
    queue_cv_.notify_all();
    if (worker_thread_.joinable()) {
      worker_thread_.join();
    }
  }

 private:
  using Localization = relnav_msgs::msg::LocalizationStatus;
  struct ReasoningTaskSnapshot {
    Localization localization;
    uint64_t request_id{0};
    uint64_t region_epoch{0};
    std::string instruction_text;
    std::shared_ptr<const spark_dsg::DynamicSceneGraph> dsg_snapshot;
    Eigen::Isometry3d T_map_base_snap{Eigen::Isometry3d::Identity()};
  };

  static std::unordered_map<uint32_t, std::string> load_semantic_names(
      const std::string& yaml_path) {
    std::unordered_map<uint32_t, std::string> names;
    if (yaml_path.empty()) {
      return names;
    }
    const YAML::Node root = YAML::LoadFile(yaml_path);
    if (root["labels"] && root["labels"].IsSequence()) {
      for (const auto& item : root["labels"]) {
        names[item["semantic_label_id"].as<uint32_t>()] =
            item["name"].as<std::string>();
      }
    }
    return names;
  }

  static LlmClientConfig load_llm_config(const std::string& yaml_path) {
    LlmClientConfig cfg;
    cfg.system_prompt =
        "Output ONLY valid JSON matching the relative navigation schema.";
    if (yaml_path.empty()) {
      return cfg;
    }
    const YAML::Node root = YAML::LoadFile(yaml_path);
    if (root["endpoint_url"]) {
      cfg.endpoint_url = root["endpoint_url"].as<std::string>();
    }
    if (root["max_tokens"]) {
      cfg.max_tokens = root["max_tokens"].as<int>();
    }
    if (root["temperature"]) {
      cfg.temperature = root["temperature"].as<double>();
    }
    if (root["timeout_ms"]) {
      cfg.timeout_ms = root["timeout_ms"].as<long>();
    }
    if (root["system_prompt"]) {
      cfg.system_prompt = root["system_prompt"].as<std::string>();
    }
    return cfg;
  }

  void on_dsg_update(const hydra_msgs::msg::DsgUpdate::ConstSharedPtr& msg) {
    // Hydra backend always streams full graphs (upstream DsgReceiver rejects incremental updates)
    if (!msg->full_update) {
      RCLCPP_ERROR(this->get_logger(), "Incremental DsgUpdate is not supported by Hydra contract.");
      return;
    }
    // Freshly deserialized graph is never mutated afterwards -> publish directly as immutable snapshot
    std::shared_ptr<const spark_dsg::DynamicSceneGraph> immutable_snap;
    try {
      immutable_snap = spark_dsg::io::binary::readGraph(msg->layer_contents);
    } catch (const std::exception& e) {
      RCLCPP_ERROR(this->get_logger(), "DsgUpdate deserialization error: %s", e.what());
      return;
    }
    // Serialize the pointer swap with dispatch. Deserialization and all
    // expensive snapshot processing stay outside this critical section.
    std::lock_guard<std::mutex> lock(instruction_mutex_);
    dsg_snapshot_ = std::move(immutable_snap);
  }

  // Event 1: New user natural language instruction
  void on_new_instruction(const std_msgs::msg::String::ConstSharedPtr& msg) {
    if (!msg || msg->data.empty()) {
      return;
    }
    const uint64_t req_id = ++request_counter_;
    {
      std::lock_guard<std::mutex> lock(instruction_mutex_);
      wait_for_snapshot_ = false;
      active_instruction_ = msg->data;
      active_request_id_ = req_id;
      last_projected_position_.reset();
    }
    RCLCPP_INFO(this->get_logger(), "[Request %lu] 收到指令：%s",
                static_cast<unsigned long>(req_id), msg->data.c_str());
    enqueue_snapshot_task(req_id, msg->data);
  }

  // Events 2 & 3: Exploration subgoal reached OR topological edge blocked requiring disambiguation
  void on_execution_status(
      const relnav_msgs::msg::ExecutionStatus::ConstSharedPtr& msg) {
    if (msg->session_id != localization_.session_id || msg->map_version != localization_.map_version) return;

    using Status = relnav_msgs::msg::ExecutionStatus;
    if (msg->status == Status::STATUS_TIMEOUT || msg->status == Status::STATUS_REJECTED ||
        msg->status == Status::STATUS_LOCALIZATION_LOST || msg->status == Status::STATUS_TERRAIN_HAZARD ||
        msg->status == relnav_msgs::msg::ExecutionStatus::STATUS_GOAL_REACHED ||
        msg->status == relnav_msgs::msg::ExecutionStatus::STATUS_IDLE ||
        msg->status == relnav_msgs::msg::ExecutionStatus::STATUS_SYSTEM_FAULT) {
      std::lock_guard<std::mutex> lock(instruction_mutex_);
      if (msg->request_id == active_request_id_) {
        active_instruction_.clear();
        active_request_id_ = 0;
        wait_for_snapshot_ = false;
      }
      return;
    }

    if (msg->status != relnav_msgs::msg::ExecutionStatus::STATUS_SUBGOAL_REACHED &&
        msg->status != relnav_msgs::msg::ExecutionStatus::STATUS_TOPO_BLOCKED) {
      return;
    }

    std::string instr_copy;
    uint64_t next_req_id = 0;
    {
      std::lock_guard<std::mutex> lock(instruction_mutex_);
      if (active_instruction_.empty() || msg->request_id != active_request_id_) {
        return;
      }
      instr_copy = active_instruction_;
      next_req_id = ++request_counter_;
      active_request_id_ = next_req_id;
    }

    enqueue_snapshot_task(next_req_id, instr_copy);
  }

  // Called under instruction_mutex_. Atlas updates may arrive on either
  // side of the PGO heartbeat. Legacy single maps have no atlas metadata.
  bool snapshot_matches_location() const {
    if (!dsg_snapshot_) return false;
    const auto& meta = dsg_snapshot_->metadata.get();
    return !meta.contains("active_submap") ||
           (meta.at("active_submap") == localization_.submap_id &&
            meta.contains("map_version") && meta.at("map_version") == localization_.map_version);
  }

  void enqueue_snapshot_task(uint64_t req_id, const std::string& instruction_text) {
    ReasoningTaskSnapshot task;
    {
      std::lock_guard<std::mutex> lock(instruction_mutex_);
      if (req_id != active_request_id_ || active_instruction_.empty()) return;
      if (dsg_snapshot_ && !snapshot_matches_location()) {
        wait_for_snapshot_ = true;
        return;
      }
      task.localization = localization_;
      task.region_epoch = region_epoch_;
      task.dsg_snapshot = dsg_snapshot_;
    }
    if (!task.dsg_snapshot) {
      publish_fault_status(req_id, localization_, "Cannot trigger L3 reasoning: DSG snapshot empty.");
      return;
    }

    // Lock snapshot-time pose T_map_base(t_snap) together with immutable DSG snapshot
    Eigen::Isometry3d T_map_base_snap = Eigen::Isometry3d::Identity();
    try {
      const auto tf_msg = tf_buffer_.lookupTransform(
          map_frame_id_, base_frame_id_, tf2::TimePointZero);
      T_map_base_snap = tf2::transformToEigen(tf_msg);
    } catch (const tf2::TransformException& ex) {
      publish_fault_status(req_id, localization_,
                           std::string("Cannot trigger L3 reasoning: TF T_map_base failed: ") +
                               ex.what());
      return;
    }

    task.request_id = req_id;
    task.instruction_text = instruction_text;
    task.T_map_base_snap = T_map_base_snap;

    {
      // Bounded single-slot latest-event mailbox (no unbounded request backlog)
      std::lock_guard<std::mutex> lock(queue_mutex_);
      pending_task_ = std::move(task);
    }
    queue_cv_.notify_one();
  }

  void publish_fault_status(uint64_t req_id, const Localization& source, const std::string& detail) {
    RCLCPP_ERROR(this->get_logger(), "[Request %lu] %s",
                 static_cast<unsigned long>(req_id), detail.c_str());
    relnav_msgs::msg::ExecutionStatus st;
    st.header.stamp = this->now();
    st.header.frame_id = map_frame_id_;
    st.request_id = req_id;
    st.session_id = source.session_id;
    st.map_version = source.map_version;
    st.status = relnav_msgs::msg::ExecutionStatus::STATUS_SYSTEM_FAULT;
    st.current_nearest_place_id = 0ULL;
    st.detail = detail;
    pub_status_->publish(st);
  }

  // Called under instruction_mutex_. An HTTP result must never project old
  // region-local node IDs into the new DSG. Retry once the next heartbeat
  // supplies a matching snapshot, keeping the same logical request ID.
  bool current_task(const ReasoningTaskSnapshot& task) {
    if (task.request_id != active_request_id_ || active_instruction_.empty()) return false;
    if (task.region_epoch == region_epoch_ && snapshot_matches_location()) return true;
    wait_for_snapshot_ = true;
    return false;
  }

  void reasoning_worker_loop() {
    while (true) {
      std::optional<ReasoningTaskSnapshot> task_opt;
      {
        std::unique_lock<std::mutex> lock(queue_mutex_);
        queue_cv_.wait(lock, [this]() {
          return shutdown_requested_ || pending_task_.has_value();
        });
        if (shutdown_requested_) {
          return;
        }
        task_opt = std::move(pending_task_);
        pending_task_.reset();
      }

      if (!task_opt.has_value()) {
        continue;
      }
      const auto& task = *task_opt;

      try {
        const std::string subgraph_json =
            serializer_->serialize_egocentric_subgraph(
                *task.dsg_snapshot, task.T_map_base_snap);

        const LlmParsedDecision decision =
            llm_client_->query_decision(task.instruction_text, subgraph_json);

        const ProjectedGoalResult projected =
            projector_->project_to_safe_place(
                *task.dsg_snapshot, task.T_map_base_snap, decision);

        if (!projected.success) {
          std::lock_guard<std::mutex> lock(instruction_mutex_);
          if (current_task(task))
            publish_fault_status(task.request_id, task.localization,
                                 "FreeSpaceGoalProjector failed: " + projected.error_message);
          continue;
        }

        relnav_msgs::msg::SemanticGoalConstraint goal_msg;
        goal_msg.header.stamp = this->now();
        goal_msg.header.frame_id = map_frame_id_;
        goal_msg.action_type = static_cast<uint8_t>(projected.action_type);
        goal_msg.request_id = task.request_id;
        goal_msg.session_id = task.localization.session_id;
        goal_msg.map_version = task.localization.map_version;
        goal_msg.floor_id = task.localization.floor_id;
        goal_msg.submap_id = task.localization.submap_id;
        if (task.dsg_snapshot->hasNode(projected.target_place_id)) {
          const auto& region = task.dsg_snapshot->getNode(projected.target_place_id).attributes().metadata.get();
          if (region.contains("floor_id")) goal_msg.floor_id = region.at("floor_id").get<std::string>();
          if (region.contains("submap_id")) goal_msg.submap_id = region.at("submap_id").get<std::string>();
        }
        // Only the verified PCT route may authorize its own stair segments.
        goal_msg.allow_stair_traversal = false;
        goal_msg.target_place_id = projected.target_place_id;
        goal_msg.anchor_object_ids = projected.anchor_object_ids;
        goal_msg.goal_pose_map = tf2::toMsg(projected.T_map_goal);
        goal_msg.required_clearance_m = static_cast<float>(projected.clearance_radius_m);
        goal_msg.reason_summary = projected.reason_summary;

        // Serialize the final validity check with publication. The slow HTTP
        // request and projection above never hold the instruction lock.
        std::lock_guard<std::mutex> lock(instruction_mutex_);
        if (!current_task(task)) continue;
        if (projected.action_type == SemanticActionType::kGotoPlace ||
            projected.action_type == SemanticActionType::kExploreFrontier) {
          if (last_projected_position_ &&
              last_projected_position_->isApprox(projected.T_map_goal.translation())) {
            active_instruction_.clear();
            publish_fault_status(task.request_id, task.localization,
                                 "Target Place remains physically blocked with no alternative candidate.");
            continue;
          }
          last_projected_position_ = projected.T_map_goal.translation();
        }
        RCLCPP_INFO(this->get_logger(), "[Request %lu] action_type=%u，%s",
                    static_cast<unsigned long>(task.request_id),
                    static_cast<unsigned int>(goal_msg.action_type),
                    goal_msg.reason_summary.c_str());
        pub_goal_->publish(goal_msg);
      } catch (const std::exception& ex) {
        std::lock_guard<std::mutex> lock(instruction_mutex_);
        if (current_task(task))
          publish_fault_status(task.request_id, task.localization,
                               std::string("L3 async reasoning failed: ") + ex.what());
      }
    }
  }

  std::string map_frame_id_;
  std::string base_frame_id_;

  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;

  std::unique_ptr<SubgraphSerializer> serializer_;
  std::unique_ptr<FreeSpaceGoalProjector> projector_;
  std::unique_ptr<LlmHttpClient> llm_client_;

  std::shared_ptr<const spark_dsg::DynamicSceneGraph> dsg_snapshot_;

  Localization localization_;
  rclcpp::Subscription<Localization>::SharedPtr sub_localization_;
  std::atomic<uint64_t> request_counter_{static_cast<uint64_t>(rclcpp::Clock(RCL_SYSTEM_TIME).now().nanoseconds())};
  std::mutex instruction_mutex_;
  std::string active_instruction_;
  uint64_t active_request_id_{0};
  uint64_t region_epoch_{0};
  bool wait_for_snapshot_{false};
  std::optional<Eigen::Vector3d> last_projected_position_;

  std::mutex queue_mutex_;
  std::condition_variable queue_cv_;
  std::optional<ReasoningTaskSnapshot> pending_task_;
  bool shutdown_requested_{false};
  std::thread worker_thread_;

  rclcpp::CallbackGroup::SharedPtr dsg_cb_group_;
  rclcpp::CallbackGroup::SharedPtr event_cb_group_;

  rclcpp::Subscription<hydra_msgs::msg::DsgUpdate>::SharedPtr sub_dsg_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr sub_instruction_;
  rclcpp::Subscription<relnav_msgs::msg::ExecutionStatus>::SharedPtr sub_exec_status_;
  rclcpp::Publisher<relnav_msgs::msg::SemanticGoalConstraint>::SharedPtr pub_goal_;
  rclcpp::Publisher<relnav_msgs::msg::ExecutionStatus>::SharedPtr pub_status_;
};

}  // namespace dsg_reasoner_bridge

RCLCPP_COMPONENTS_REGISTER_NODE(dsg_reasoner_bridge::ReasonerBridgeNode)
