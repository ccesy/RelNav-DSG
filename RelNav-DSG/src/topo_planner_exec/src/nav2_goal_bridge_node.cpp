#include <tf2/exceptions.h>
#include <tf2_eigen/tf2_eigen.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include <Eigen/Geometry>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
#include <nav2_msgs/action/follow_path.hpp>
#include <nav_msgs/msg/path.hpp>
#include <optional>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <string>
#include <std_msgs/msg/bool.hpp>
#include <vector>

#include <relnav_msgs/msg/execution_status.hpp>
#include <relnav_msgs/msg/semantic_goal_constraint.hpp>
#include <relnav_msgs/msg/topo_route.hpp>

namespace topo_planner_exec {

class Nav2GoalBridgeNode final : public rclcpp::Node {
 public:
  using FollowPath = nav2_msgs::action::FollowPath;
  using GoalHandleFollowPath = rclcpp_action::ClientGoalHandle<FollowPath>;

  static constexpr double kPathDiscretizationStepM = 0.10;
  static constexpr double kLoopUpdateTransThresholdM = 0.02;
  static constexpr double kLoopUpdateYawThresholdRad = 0.01;

  explicit Nav2GoalBridgeNode(const rclcpp::NodeOptions& options)
      : rclcpp::Node("nav2_goal_bridge_node", options),
        tf_buffer_(this->get_clock()),
        tf_listener_(tf_buffer_) {
    map_frame_id_ = this->declare_parameter<std::string>("map_frame_id", "map");
    odom_frame_id_ = this->declare_parameter<std::string>("odom_frame_id", "odom");
    base_frame_id_ = this->declare_parameter<std::string>("base_frame_id", "base_link");
    controller_id_ = this->declare_parameter<std::string>("controller_id", "FollowPath");
    goal_checker_id_ =
        this->declare_parameter<std::string>("goal_checker_id", "general_goal_checker");

    const double projection_rate_hz =
        this->declare_parameter<double>("projection_rate_hz", 10.0);
    waypoint_reach_radius_m_ =
        this->declare_parameter<double>("waypoint_reach_radius_m", 0.45);
    goal_xy_tolerance_m_ =
        this->declare_parameter<double>("goal_xy_tolerance_m", 0.25);
    goal_yaw_tolerance_rad_ =
        this->declare_parameter<double>("goal_yaw_tolerance_rad", 0.20);
    lookahead_window_m_ =
        this->declare_parameter<double>("lookahead_window_m", 4.5);

    cb_group_ = this->create_callback_group(
        rclcpp::CallbackGroupType::MutuallyExclusive);

    pub_odom_path_ = this->create_publisher<nav_msgs::msg::Path>(
        "/relnav/local_odom_plan", rclcpp::QoS(5).reliable());
    pub_status_ = this->create_publisher<relnav_msgs::msg::ExecutionStatus>(
        "/relnav/execution_status", rclcpp::QoS(5).reliable());

    follow_path_client_ = rclcpp_action::create_client<FollowPath>(
        this, "/follow_path", cb_group_);

    rclcpp::SubscriptionOptions sub_opts;
    sub_opts.callback_group = cb_group_;

    sub_degraded_ = create_subscription<std_msgs::msg::Bool>(
        "/relnav/localization_degraded", rclcpp::QoS(1).transient_local(),
        [this](std_msgs::msg::Bool::ConstSharedPtr msg) {
          std::lock_guard<std::mutex> lock(state_mutex_);
          degraded_ = msg->data;
          if (degraded_ && active_route_) {
            cancel_active_controller_goal_locked();
            publish_status(active_route_->request_id, relnav_msgs::msg::ExecutionStatus::STATUS_SYSTEM_FAULT,
                           0, "VIO velocity jump; navigation halted.");
            active_route_.reset();
          }
        }, sub_opts);
    sub_route_ = this->create_subscription<relnav_msgs::msg::TopoRoute>(
        "/relnav/topo_route",
        rclcpp::QoS(1).reliable().transient_local(),
        [this](relnav_msgs::msg::TopoRoute::ConstSharedPtr msg) {
          this->on_topo_route(msg);
        },
        sub_opts);

    const auto period_ns = std::chrono::nanoseconds(
        static_cast<int64_t>(std::llround(1.0e9 / std::max(1.0, projection_rate_hz))));
    timer_ = this->create_wall_timer(
        period_ns, [this]() { this->on_projection_tick(); }, cb_group_);
  }

 private:
  static double wrap_angle_rad(double angle_rad) {
    return std::atan2(std::sin(angle_rad), std::cos(angle_rad));
  }

  static double pose_yaw_rad(const Eigen::Isometry3d& pose) {
    return std::atan2(pose.linear()(1, 0), pose.linear()(0, 0));
  }

  static void append_densified_segment(const std_msgs::msg::Header& header,
                                       const Eigen::Vector3d& p0,
                                       const Eigen::Vector3d& p1,
                                       double terminal_yaw_rad,
                                       bool include_terminal_orientation,
                                       std::vector<geometry_msgs::msg::PoseStamped>& poses) {
    const Eigen::Vector3d diff = p1 - p0;
    const double dist_xy = diff.head<2>().norm();
    if (dist_xy < 1.0e-3) {
      if (include_terminal_orientation && !poses.empty()) {
        const Eigen::Quaterniond q_term(
            Eigen::AngleAxisd(terminal_yaw_rad, Eigen::Vector3d::UnitZ()));
        poses.back().pose.orientation.x = q_term.x();
        poses.back().pose.orientation.y = q_term.y();
        poses.back().pose.orientation.z = q_term.z();
        poses.back().pose.orientation.w = q_term.w();
      }
      return;
    }

    const double seg_yaw_rad = std::atan2(diff.y(), diff.x());
    const int num_steps =
        std::max(1, static_cast<int>(std::ceil(dist_xy / kPathDiscretizationStepM)));

    for (int s = 1; s <= num_steps; ++s) {
      const double alpha = static_cast<double>(s) / static_cast<double>(num_steps);
      const Eigen::Vector3d pt = p0 + alpha * diff;
      const double yaw =
          (s == num_steps && include_terminal_orientation) ? terminal_yaw_rad : seg_yaw_rad;
      const Eigen::Quaterniond q(Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()));

      geometry_msgs::msg::PoseStamped ps;
      ps.header = header;
      ps.pose.position.x = pt.x();
      ps.pose.position.y = pt.y();
      ps.pose.position.z = pt.z();
      ps.pose.orientation.x = q.x();
      ps.pose.orientation.y = q.y();
      ps.pose.orientation.z = q.z();
      ps.pose.orientation.w = q.w();
      poses.push_back(ps);
    }
  }

  void cancel_active_controller_goal_locked() {
    ++goal_dispatch_generation_;
    if (follow_path_client_ && has_dispatched_follow_goal_) {
      follow_path_client_->async_cancel_all_goals();
      has_dispatched_follow_goal_ = false;
    }
  }

  void on_topo_route(const relnav_msgs::msg::TopoRoute::ConstSharedPtr& msg) {
    if (!msg) {
      return;
    }
    std::lock_guard<std::mutex> lock(state_mutex_);
    const bool stop = msg->action_type == relnav_msgs::msg::SemanticGoalConstraint::ACTION_STOP ||
                      msg->action_type == relnav_msgs::msg::SemanticGoalConstraint::ACTION_CLARIFY;
    if (msg->waypoints_map.empty() || stop) {
      cancel_active_controller_goal_locked();
      active_route_.reset();
      if (!stop) return;  // The planner reports the blocked route to the reasoner.
      publish_status(msg->request_id,
                     relnav_msgs::msg::ExecutionStatus::STATUS_IDLE,
                     0ULL,
                     "Navigation halted.");
      return;
    }
    if (degraded_) {
      publish_status(msg->request_id, relnav_msgs::msg::ExecutionStatus::STATUS_SYSTEM_FAULT,
                     0, "Localization degraded; cannot follow route.");
      return;
    }
    active_route_ = *msg;
    current_wp_idx_ = 0;
    needs_controller_refresh_ = true;
  }

  void publish_status(uint64_t request_id,
                      uint8_t status_code,
                      uint64_t nearest_place_id,
                      const std::string& detail) {
    relnav_msgs::msg::ExecutionStatus st;
    st.header.stamp = this->now();
    st.header.frame_id = odom_frame_id_;
    st.request_id = request_id;
    st.status = status_code;
    st.current_nearest_place_id = nearest_place_id;
    st.detail = detail;
    pub_status_->publish(st);
  }

  void on_projection_tick() {
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (!active_route_.has_value() || active_route_->waypoints_map.empty()) {
      return;
    }

    Eigen::Isometry3d T_odom_map = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d T_odom_base = Eigen::Isometry3d::Identity();
    try {
      T_odom_map = tf2::transformToEigen(
          tf_buffer_.lookupTransform(odom_frame_id_, map_frame_id_, tf2::TimePointZero));
      T_odom_base = tf2::transformToEigen(
          tf_buffer_.lookupTransform(odom_frame_id_, base_frame_id_, tf2::TimePointZero));
    } catch (const tf2::TransformException& ex) {
      cancel_active_controller_goal_locked();
      publish_status(active_route_->request_id,
                     relnav_msgs::msg::ExecutionStatus::STATUS_SYSTEM_FAULT,
                     0ULL,
                     std::string("TF failure in Nav2GoalBridge: ") + ex.what());
      active_route_.reset();
      return;
    }

    const Eigen::Vector3d p_base_odom = T_odom_base.translation();
    const double yaw_base_odom = pose_yaw_rad(T_odom_base);

    Eigen::Isometry3d T_map_goal = Eigen::Isometry3d::Identity();
    tf2::fromMsg(active_route_->final_goal_pose_map, T_map_goal);
    const Eigen::Isometry3d T_odom_goal = T_odom_map * T_map_goal;
    const double terminal_yaw_odom = pose_yaw_rad(T_odom_goal);

    const double goal_xy_err_m =
        (T_odom_goal.translation().head<2>() - p_base_odom.head<2>()).norm();
    const double goal_yaw_err_rad =
        std::abs(wrap_angle_rad(terminal_yaw_odom - yaw_base_odom));

    const uint64_t terminal_place_id = active_route_->place_node_ids.empty()
                                           ? 0ULL
                                           : active_route_->place_node_ids.back();

    if (goal_xy_err_m <= goal_xy_tolerance_m_ &&
        goal_yaw_err_rad <= goal_yaw_tolerance_rad_) {
      cancel_active_controller_goal_locked();
      const uint8_t done_status =
          (active_route_->action_type ==
           relnav_msgs::msg::SemanticGoalConstraint::ACTION_EXPLORE_FRONTIER)
              ? relnav_msgs::msg::ExecutionStatus::STATUS_SUBGOAL_REACHED
              : relnav_msgs::msg::ExecutionStatus::STATUS_GOAL_REACHED;
      publish_status(active_route_->request_id,
                     done_status,
                     terminal_place_id,
                     "Target pose reached in odom control domain.");
      active_route_.reset();
      return;
    }

    // Advance intermediate waypoints reached in odom frame
    const auto& wps_map = active_route_->waypoints_map;
    while (current_wp_idx_ + 1 < wps_map.size()) {
      const Eigen::Vector3d wp_map(wps_map[current_wp_idx_].x,
                                   wps_map[current_wp_idx_].y,
                                   wps_map[current_wp_idx_].z);
      const Eigen::Vector3d wp_odom = T_odom_map * wp_map;
      if ((wp_odom.head<2>() - p_base_odom.head<2>()).norm() <= waypoint_reach_radius_m_) {
        ++current_wp_idx_;
        needs_controller_refresh_ = true;
      } else {
        break;
      }
    }

    // Check if loop-closure shifted T_odom_map since last controller goal dispatch
    if (has_dispatched_follow_goal_) {
      const double tf_shift_m =
          (T_odom_map.translation() - last_dispatched_T_odom_map_.translation()).norm();
      const Eigen::Matrix3d dR =
          last_dispatched_T_odom_map_.linear().transpose() * T_odom_map.linear();
      const double tf_yaw_shift_rad = std::abs(std::atan2(dR(1, 0), dR(0, 0)));
      if (tf_shift_m >= kLoopUpdateTransThresholdM ||
          tf_yaw_shift_rad >= kLoopUpdateYawThresholdRad) {
        needs_controller_refresh_ = true;
      }
    }

    // Build densified odom-frame reference path (0.10m spacing, zero duplicate vertices)
    nav_msgs::msg::Path odom_path;
    odom_path.header.stamp = this->now();
    odom_path.header.frame_id = odom_frame_id_;

    geometry_msgs::msg::PoseStamped start_pose;
    start_pose.header = odom_path.header;
    start_pose.pose = tf2::toMsg(T_odom_base);
    odom_path.poses.push_back(start_pose);

    double accum_dist_m = 0.0;
    Eigen::Vector3d prev_pt_odom = p_base_odom;
    bool reached_window_cap = false;

    for (size_t i = current_wp_idx_; i < wps_map.size(); ++i) {
      const Eigen::Vector3d wp_map(wps_map[i].x, wps_map[i].y, wps_map[i].z);
      const Eigen::Vector3d wp_odom = T_odom_map * wp_map;
      const double seg_len_m = (wp_odom - prev_pt_odom).norm();
      accum_dist_m += seg_len_m;

      const bool is_last_wp = (i + 1 == wps_map.size());
      append_densified_segment(
          odom_path.header, prev_pt_odom, wp_odom, terminal_yaw_odom, is_last_wp, odom_path.poses);
      prev_pt_odom = wp_odom;

      if (accum_dist_m >= lookahead_window_m_) {
        reached_window_cap = true;
        break;
      }
    }

    if (!reached_window_cap) {
      append_densified_segment(odom_path.header,
                               prev_pt_odom,
                               T_odom_goal.translation(),
                               terminal_yaw_odom,
                               true,
                               odom_path.poses);
    }

    pub_odom_path_->publish(odom_path);

    if (needs_controller_refresh_ && follow_path_client_->action_server_is_ready() &&
        odom_path.poses.size() >= 2) {
      FollowPath::Goal follow_goal;
      follow_goal.path = odom_path;
      follow_goal.controller_id = controller_id_;
      follow_goal.goal_checker_id = goal_checker_id_;

      const uint64_t dispatch_gen = ++goal_dispatch_generation_;
      const uint64_t req_id = active_route_->request_id;
      rclcpp_action::Client<FollowPath>::SendGoalOptions send_opts;
      send_opts.result_callback =
          [this, req_id, dispatch_gen, terminal_place_id](
              const GoalHandleFollowPath::WrappedResult& result) {
            std::lock_guard<std::mutex> cb_lock(state_mutex_);
            if (dispatch_gen != goal_dispatch_generation_ || !active_route_.has_value() ||
                active_route_->request_id != req_id) {
              return;
            }
            if (result.code == rclcpp_action::ResultCode::ABORTED) {
              has_dispatched_follow_goal_ = false;
              active_route_.reset();
              publish_status(req_id,
                             relnav_msgs::msg::ExecutionStatus::STATUS_TOPO_BLOCKED,
                             terminal_place_id,
                             "Nav2 controller_server FollowPath aborted; inspect the controller log for the cause.");
            } else if (result.code == rclcpp_action::ResultCode::SUCCEEDED) {
              // FollowPath may cover only the current lookahead window. Let the
              // next tick check the final pose and dispatch the remaining route.
              has_dispatched_follow_goal_ = false;
              needs_controller_refresh_ = true;
            }
          };
      follow_path_client_->async_send_goal(follow_goal, send_opts);
      last_dispatched_T_odom_map_ = T_odom_map;
      has_dispatched_follow_goal_ = true;
      needs_controller_refresh_ = false;
    }

    const uint64_t cur_place_id =
        (current_wp_idx_ < active_route_->place_node_ids.size())
            ? active_route_->place_node_ids[current_wp_idx_]
            : terminal_place_id;
    publish_status(active_route_->request_id,
                   relnav_msgs::msg::ExecutionStatus::STATUS_EXECUTING,
                   cur_place_id,
                   "Tracking odom-projected topological path.");
  }

  std::string map_frame_id_;
  std::string odom_frame_id_;
  std::string base_frame_id_;
  std::string controller_id_;
  std::string goal_checker_id_;
  double waypoint_reach_radius_m_{0.45};
  double goal_xy_tolerance_m_{0.25};
  double goal_yaw_tolerance_rad_{0.20};
  double lookahead_window_m_{4.5};

  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;

  rclcpp::CallbackGroup::SharedPtr cb_group_;
  rclcpp::TimerBase::SharedPtr timer_;

  std::mutex state_mutex_;
  bool degraded_ = false;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr sub_degraded_;
  std::optional<relnav_msgs::msg::TopoRoute> active_route_;
  size_t current_wp_idx_{0};
  bool needs_controller_refresh_{false};
  bool has_dispatched_follow_goal_{false};
  uint64_t goal_dispatch_generation_{0};
  Eigen::Isometry3d last_dispatched_T_odom_map_{Eigen::Isometry3d::Identity()};

  rclcpp::Subscription<relnav_msgs::msg::TopoRoute>::SharedPtr sub_route_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr pub_odom_path_;
  rclcpp::Publisher<relnav_msgs::msg::ExecutionStatus>::SharedPtr pub_status_;
  rclcpp_action::Client<FollowPath>::SharedPtr follow_path_client_;
};

}  // namespace topo_planner_exec

RCLCPP_COMPONENTS_REGISTER_NODE(topo_planner_exec::Nav2GoalBridgeNode)
