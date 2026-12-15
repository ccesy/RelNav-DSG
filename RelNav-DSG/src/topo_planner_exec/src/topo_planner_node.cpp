#include <spark_dsg/dynamic_scene_graph.h>
#include <spark_dsg/node_attributes.h>
#include <spark_dsg/serialization/graph_binary_serialization.h>
#include <tf2/exceptions.h>
#include <tf2_eigen/tf2_eigen.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <vector>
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

    plan_cb_group_ = this->create_callback_group(
        rclcpp::CallbackGroupType::MutuallyExclusive);

    pub_route_ = this->create_publisher<relnav_msgs::msg::TopoRoute>(
        "/relnav/topo_route", rclcpp::QoS(1).reliable().transient_local());
    pub_status_ = this->create_publisher<relnav_msgs::msg::ExecutionStatus>(
        "/relnav/execution_status", rclcpp::QoS(5).reliable());

    rclcpp::SubscriptionOptions dsg_opts;
    dsg_opts.callback_group = plan_cb_group_;
    sub_dsg_ = this->create_subscription<hydra_msgs::msg::DsgUpdate>(
        this->declare_parameter<std::string>("dsg_topic", "/hydra/backend/dsg"),
        rclcpp::QoS(5).reliable(),
        [this](hydra_msgs::msg::DsgUpdate::ConstSharedPtr msg) {
          this->on_dsg_update(msg);
        },
        dsg_opts);

    rclcpp::SubscriptionOptions plan_opts;
    plan_opts.callback_group = plan_cb_group_;
    sub_status_ = create_subscription<relnav_msgs::msg::ExecutionStatus>(
        "/relnav/execution_status", 5,
        [this](relnav_msgs::msg::ExecutionStatus::ConstSharedPtr msg) {
          using Status = relnav_msgs::msg::ExecutionStatus;
          if (active_goal_ && active_goal_->request_id == msg->request_id &&
              (msg->status == Status::STATUS_GOAL_REACHED || msg->status == Status::STATUS_SUBGOAL_REACHED ||
               msg->status == Status::STATUS_SYSTEM_FAULT || msg->status == Status::STATUS_TOPO_BLOCKED)) {
            active_goal_.reset();
          }
        }, plan_opts);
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
    auto previous = std::move(dsg_snapshot_);
    dsg_snapshot_ = std::move(immutable_snap);
    if (active_goal_) execute_planning(*active_goal_, previous.get());
  }

  void on_goal_constraint(
      const relnav_msgs::msg::SemanticGoalConstraint::ConstSharedPtr& msg) {
    if (!msg) {
      return;
    }

    if (msg->action_type == relnav_msgs::msg::SemanticGoalConstraint::ACTION_STOP ||
        msg->action_type == relnav_msgs::msg::SemanticGoalConstraint::ACTION_CLARIFY) {
      active_goal_.reset();
      has_last_plan_tf_ = false;
      relnav_msgs::msg::TopoRoute empty_route;
      empty_route.header.stamp = this->now();
      empty_route.header.frame_id = map_frame_id_;
      empty_route.request_id = msg->request_id;
      empty_route.action_type = msg->action_type;
      pub_route_->publish(empty_route);
      return;
    }

    active_goal_ = *msg;
    // IDs are local to one DSG snapshot, including object anchors.
    active_goal_->target_place_id = 0;
    active_goal_->anchor_object_ids.clear();
    execute_planning(*active_goal_);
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
    // Invalidate the latched route as well as stopping the current controller goal.
    relnav_msgs::msg::TopoRoute empty_route;
    empty_route.header = st.header;
    empty_route.request_id = request_id;
    pub_route_->publish(empty_route);
    pub_status_->publish(st);
  }

  void execute_planning(const relnav_msgs::msg::SemanticGoalConstraint& goal,
                        const spark_dsg::DynamicSceneGraph* previous = nullptr) {
    const auto& snap = dsg_snapshot_;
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

    if (!nearest_opt) {
      publish_blocked_status(goal.request_id, 0, "No traversable Place near the robot.");
      return;
    }
    const auto& p = goal.goal_pose_map.position;
    const Eigen::Vector3d anchor(p.x, p.y, p.z);
    const auto target = astar_->nearest_reachable_place(places_layer, nearest_id, anchor);
    if (!target) {
      publish_blocked_status(goal.request_id, nearest_id, "No reachable Place covers the goal in the current DSG.");
      return;
    }
    const PlannedTopoPath planned = astar_->plan_route(places_layer, T_map_base.translation(), *target);
    if (!planned.success || planned.waypoints.empty()) {
      publish_blocked_status(goal.request_id, nearest_id, planned.failure_reason);
      return;
    }

    Eigen::Isometry3d T_map_odom = Eigen::Isometry3d::Identity();
    if (lookup_transform_isometry(map_frame_id_, odom_frame_id_, T_map_odom)) {
      const auto delta = last_plan_T_map_odom_.inverse() * T_map_odom;
      if (previous && has_last_plan_tf_ && delta.translation().norm() < loop_replan_translation_m_ &&
          std::abs(extract_yaw_rad(delta.linear())) < loop_replan_yaw_rad_ &&
          planned.waypoints.size() == last_route_.size() &&
          std::equal(planned.waypoints.begin(), planned.waypoints.end(), last_route_.begin(),
                     [previous](const PlannedWaypoint& wp, const Eigen::Vector3d& point) {
                       // A rebuild can assign a different ID to the same physical position.
                       const auto* prior = previous->findNode(wp.place_id);
                       return prior && prior->attributes().position.isApprox(point) &&
                              wp.position_map_m.isApprox(point);
                     })) return;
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

    last_route_.clear();
    for (const auto& wp : planned.waypoints) {
      last_route_.push_back(wp.position_map_m);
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


  // DSG, goals and status are serialized by plan_cb_group_.
  std::vector<Eigen::Vector3d> last_route_;
  std::shared_ptr<const spark_dsg::DynamicSceneGraph> dsg_snapshot_;

  std::optional<relnav_msgs::msg::SemanticGoalConstraint> active_goal_;
  Eigen::Isometry3d last_plan_T_map_odom_{Eigen::Isometry3d::Identity()};
  bool has_last_plan_tf_{false};

  rclcpp::Subscription<relnav_msgs::msg::ExecutionStatus>::SharedPtr sub_status_;
  rclcpp::CallbackGroup::SharedPtr plan_cb_group_;

  rclcpp::Subscription<hydra_msgs::msg::DsgUpdate>::SharedPtr sub_dsg_;
  rclcpp::Subscription<relnav_msgs::msg::SemanticGoalConstraint>::SharedPtr sub_goal_;
  rclcpp::Publisher<relnav_msgs::msg::TopoRoute>::SharedPtr pub_route_;
  rclcpp::Publisher<relnav_msgs::msg::ExecutionStatus>::SharedPtr pub_status_;
};

}  // namespace topo_planner_exec

RCLCPP_COMPONENTS_REGISTER_NODE(topo_planner_exec::TopoPlannerNode)
