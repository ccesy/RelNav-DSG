#include <spark_dsg/dynamic_scene_graph.h>
#include <spark_dsg/serialization/graph_binary_serialization.h>
#include <tf2/exceptions.h>
#include <tf2_eigen/tf2_eigen.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include <Eigen/Geometry>
#include <cmath>
#include <memory>
#include <mutex>
#include <optional>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <shared_mutex>
#include <string>

#include <hydra_msgs/msg/dsg_update.hpp>
#include <relnav_msgs/msg/execution_status.hpp>
#include <relnav_msgs/msg/semantic_goal_constraint.hpp>
#include <relnav_msgs/msg/topo_route.hpp>

#include "topo_planner_exec/places_astar.hpp"

namespace topo_planner_exec {

class TopoPlannerNode final : public rclcpp::Node {
 public:
  explicit TopoPlannerNode(const rclcpp::NodeOptions& options)
      : rclcpp::Node("topo_planner_node", options),
        tf_buffer_(this->get_clock()),
        tf_listener_(tf_buffer_) {
    map_frame_id_ = this->declare_parameter<std::string>("map_frame_id", "map");
    odom_frame_id_ = this->declare_parameter<std::string>("odom_frame_id", "odom");
    base_frame_id_ = this->declare_parameter<std::string>("base_frame_id", "base_link");

    const double robot_radius_m =
        this->declare_parameter<double>("robot_radius_m", 0.25);
    const double preferred_clearance_m =
        this->declare_parameter<double>("preferred_clearance_m", 0.60);
    const double clearance_penalty_weight_m =
        this->declare_parameter<double>("clearance_penalty_weight_m", 0.25);
    loop_replan_translation_m_ =
        this->declare_parameter<double>("loop_replan_translation_m", 0.15);
    loop_replan_yaw_rad_ =
        this->declare_parameter<double>("loop_replan_yaw_rad", 0.08);

    astar_ = std::make_unique<PlacesAstar>(
        robot_radius_m, preferred_clearance_m, clearance_penalty_weight_m);

    dsg_cb_group_ = this->create_callback_group(
        rclcpp::CallbackGroupType::MutuallyExclusive);
    plan_cb_group_ = this->create_callback_group(
        rclcpp::CallbackGroupType::MutuallyExclusive);

    pub_route_ = this->create_publisher<relnav_msgs::msg::TopoRoute>(
        "/relnav/topo_route", rclcpp::QoS(1).reliable().transient_local());
    pub_status_ = this->create_publisher<relnav_msgs::msg::ExecutionStatus>(
        "/relnav/execution_status", rclcpp::QoS(5).reliable());

    rclcpp::SubscriptionOptions dsg_opts;
    dsg_opts.callback_group = dsg_cb_group_;
    sub_dsg_ = this->create_subscription<hydra_msgs::msg::DsgUpdate>(
        this->declare_parameter<std::string>("dsg_topic", "/hydra/backend/dsg"),
        rclcpp::QoS(5).reliable(),
        [this](hydra_msgs::msg::DsgUpdate::ConstSharedPtr msg) {
          this->on_dsg_update(msg);
        },
        dsg_opts);

    rclcpp::SubscriptionOptions plan_opts;
    plan_opts.callback_group = plan_cb_group_;
    sub_goal_ = this->create_subscription<relnav_msgs::msg::SemanticGoalConstraint>(
        "/relnav/goal_constraint",
        rclcpp::QoS(5).reliable(),
        [this](relnav_msgs::msg::SemanticGoalConstraint::ConstSharedPtr msg) {
          this->on_goal_constraint(msg);
        },
        plan_opts);
  }

 private:
  static double extract_yaw_rad(const Eigen::Matrix3d& rot) {
    return std::atan2(rot(1, 0), rot(0, 0));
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
      RCLCPP_ERROR(this->get_logger(), "Failed to deserialize DsgUpdate: %s", e.what());
      return;
    }
    {
      std::unique_lock<std::shared_mutex> write_lock(snapshot_mutex_);
      dsg_snapshot_ = std::move(immutable_snap);
    }

    // Check if loop-closure deformed T_map_odom while an active goal is executing
    std::optional<relnav_msgs::msg::SemanticGoalConstraint> goal_copy;
    Eigen::Isometry3d last_T_map_odom = Eigen::Isometry3d::Identity();
    bool has_last_tf = false;
    {
      std::lock_guard<std::mutex> goal_lock(goal_mutex_);
      goal_copy = active_goal_;
      last_T_map_odom = last_plan_T_map_odom_;
      has_last_tf = has_last_plan_tf_;
    }

    if (goal_copy.has_value() && has_last_tf) {
      Eigen::Isometry3d current_T_map_odom;
      if (lookup_transform_isometry(map_frame_id_, odom_frame_id_, current_T_map_odom)) {
        const double trans_jump_m =
            (current_T_map_odom.translation() - last_T_map_odom.translation()).norm();
        const Eigen::Matrix3d dR =
            last_T_map_odom.linear().transpose() * current_T_map_odom.linear();
        const double yaw_jump_rad = std::abs(extract_yaw_rad(dR));
        if (trans_jump_m >= loop_replan_translation_m_ ||
            yaw_jump_rad >= loop_replan_yaw_rad_) {
          execute_planning(*goal_copy);
        }
      }
    }
  }

  void on_goal_constraint(
      const relnav_msgs::msg::SemanticGoalConstraint::ConstSharedPtr& msg) {
    if (!msg) {
      return;
    }

    if (msg->action_type == relnav_msgs::msg::SemanticGoalConstraint::ACTION_STOP ||
        msg->action_type == relnav_msgs::msg::SemanticGoalConstraint::ACTION_CLARIFY) {
      {
        std::lock_guard<std::mutex> goal_lock(goal_mutex_);
        active_goal_.reset();
        has_last_plan_tf_ = false;
      }
      relnav_msgs::msg::TopoRoute empty_route;
      empty_route.header.stamp = this->now();
      empty_route.header.frame_id = map_frame_id_;
      empty_route.request_id = msg->request_id;
      empty_route.action_type = msg->action_type;
      pub_route_->publish(empty_route);
      return;
    }

    {
      std::lock_guard<std::mutex> goal_lock(goal_mutex_);
      active_goal_ = *msg;
    }
    execute_planning(*msg);
  }

  bool lookup_transform_isometry(const std::string& target_frame,
                                 const std::string& source_frame,
                                 Eigen::Isometry3d& T_target_source) {
    try {
      const auto tf_msg = tf_buffer_.lookupTransform(
          target_frame, source_frame, tf2::TimePointZero);
      T_target_source = tf2::transformToEigen(tf_msg);
      return true;
    } catch (const tf2::TransformException& ex) {
      RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
                           "TF lookup %s <- %s failed: %s",
                           target_frame.c_str(), source_frame.c_str(), ex.what());
      return false;
    }
  }

  void publish_blocked_status(uint64_t request_id,
                              uint64_t nearest_place_id,
                              const std::string& reason) {
    relnav_msgs::msg::ExecutionStatus st;
    st.header.stamp = this->now();
    st.header.frame_id = map_frame_id_;
    st.request_id = request_id;
    st.status = relnav_msgs::msg::ExecutionStatus::STATUS_TOPO_BLOCKED;
    st.current_nearest_place_id = nearest_place_id;
    st.detail = reason;
    pub_status_->publish(st);
  }

  void execute_planning(const relnav_msgs::msg::SemanticGoalConstraint& goal) {
    std::shared_ptr<const spark_dsg::DynamicSceneGraph> snap;
    {
      std::shared_lock<std::shared_mutex> read_lock(snapshot_mutex_);
      snap = dsg_snapshot_;
    }

    if (!snap || !snap->hasLayer(spark_dsg::DsgLayers::PLACES)) {
      publish_blocked_status(goal.request_id, 0, "DSG PLACES layer unavailable (Fail-Fast).");
      return;
    }

    Eigen::Isometry3d T_map_base = Eigen::Isometry3d::Identity();
    if (!lookup_transform_isometry(map_frame_id_, base_frame_id_, T_map_base)) {
      publish_blocked_status(goal.request_id, 0, "TF T_map_base unavailable (Fail-Fast).");
      return;
    }

    const auto& places_layer = snap->getLayer(spark_dsg::DsgLayers::PLACES);
    const auto nearest_opt =
        astar_->find_nearest_valid_place(places_layer, T_map_base.translation());
    const uint64_t nearest_id = nearest_opt.value_or(0ULL);

    const PlannedTopoPath planned = astar_->plan_route(
        places_layer, T_map_base.translation(), goal.target_place_id);
    if (!planned.success || planned.waypoints.empty()) {
      publish_blocked_status(goal.request_id, nearest_id, planned.failure_reason);
      return;
    }

    Eigen::Isometry3d T_map_odom = Eigen::Isometry3d::Identity();
    if (lookup_transform_isometry(map_frame_id_, odom_frame_id_, T_map_odom)) {
      std::lock_guard<std::mutex> goal_lock(goal_mutex_);
      last_plan_T_map_odom_ = T_map_odom;
      has_last_plan_tf_ = true;
    }

    relnav_msgs::msg::TopoRoute route_msg;
    route_msg.header.stamp = this->now();
    route_msg.header.frame_id = map_frame_id_;
    route_msg.request_id = goal.request_id;
    route_msg.action_type = goal.action_type;
    route_msg.final_goal_pose_map = goal.goal_pose_map;
    route_msg.total_length_m = static_cast<float>(planned.total_length_m);

    route_msg.place_node_ids.reserve(planned.waypoints.size());
    route_msg.waypoints_map.reserve(planned.waypoints.size());
    route_msg.clearance_radii_m.reserve(planned.waypoints.size());

    for (const auto& wp : planned.waypoints) {
      route_msg.place_node_ids.push_back(wp.place_id);
      geometry_msgs::msg::Point pt;
      pt.x = wp.position_map_m.x();
      pt.y = wp.position_map_m.y();
      pt.z = wp.position_map_m.z();
      route_msg.waypoints_map.push_back(pt);
      route_msg.clearance_radii_m.push_back(static_cast<float>(wp.clearance_radius_m));
    }

    pub_route_->publish(route_msg);
  }

  std::string map_frame_id_;
  std::string odom_frame_id_;
  std::string base_frame_id_;
  double loop_replan_translation_m_{0.15};
  double loop_replan_yaw_rad_{0.08};

  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;

  std::unique_ptr<PlacesAstar> astar_;


  // Copy-on-Write immutable snapshot shared across threads
  mutable std::shared_mutex snapshot_mutex_;
  std::shared_ptr<const spark_dsg::DynamicSceneGraph> dsg_snapshot_;

  std::mutex goal_mutex_;
  std::optional<relnav_msgs::msg::SemanticGoalConstraint> active_goal_;
  Eigen::Isometry3d last_plan_T_map_odom_{Eigen::Isometry3d::Identity()};
  bool has_last_plan_tf_{false};

  rclcpp::CallbackGroup::SharedPtr dsg_cb_group_;
  rclcpp::CallbackGroup::SharedPtr plan_cb_group_;

  rclcpp::Subscription<hydra_msgs::msg::DsgUpdate>::SharedPtr sub_dsg_;
  rclcpp::Subscription<relnav_msgs::msg::SemanticGoalConstraint>::SharedPtr sub_goal_;
  rclcpp::Publisher<relnav_msgs::msg::TopoRoute>::SharedPtr pub_route_;
  rclcpp::Publisher<relnav_msgs::msg::ExecutionStatus>::SharedPtr pub_status_;
};

}  // namespace topo_planner_exec

RCLCPP_COMPONENTS_REGISTER_NODE(topo_planner_exec::TopoPlannerNode)
