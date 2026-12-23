#include <tf2/exceptions.h>
#include <tf2_eigen/tf2_eigen.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <memory>
#include <action_msgs/msg/goal_status_array.hpp>
#include <action_msgs/srv/cancel_goal.hpp>
#include <nav2_msgs/action/follow_path.hpp>
#include <nav_msgs/msg/odometry.hpp>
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
#include <relnav_msgs/msg/localization_status.hpp>
#include <relnav_msgs/msg/terrain_status.hpp>

#include "topo_planner_exec/places_astar.hpp"

namespace topo_planner_exec {

class Nav2GoalBridgeNode final : public rclcpp::Node {
 public:
  using Route = relnav_msgs::msg::TopoRoute;
  using Goal = relnav_msgs::msg::SemanticGoalConstraint;
  using Status = relnav_msgs::msg::ExecutionStatus;
  using Localization = relnav_msgs::msg::LocalizationStatus;
  using Terrain = relnav_msgs::msg::TerrainStatus;
  using ActionStatus = action_msgs::msg::GoalStatusArray;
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
    disambig_controller_id_ =
        this->declare_parameter<std::string>("disambig_controller_id", "DisambigFollowPath");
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

    max_loc_status_age_s_ = declare_parameter("max_loc_status_age_s", 0.5);
    max_tf_age_s_ = declare_parameter("max_tf_age_s", 0.25);
    stop_linear_tol_mps_ = declare_parameter("stop_linear_tol_mps", 0.02);
    stop_angular_tol_rad_s_ = declare_parameter("stop_angular_tol_rad_s", 0.08);
    stop_settle_s_ = declare_parameter("stop_settle_s", 0.25);
    blocked_probe_ahead_m_ = declare_parameter("blocked_probe_ahead_m", 0.80);
    const auto odom_topic = declare_parameter<std::string>("odom_topic", "/ov_msckf/odom_base");
    const auto qos = rclcpp::QoS(1).reliable().durability_volatile();
    sub_odom_ = create_subscription<nav_msgs::msg::Odometry>(
        odom_topic, rclcpp::SensorDataQoS(), [this](nav_msgs::msg::Odometry::ConstSharedPtr msg) {
          const auto& lin = msg->twist.twist.linear;
          const auto& ang = msg->twist.twist.angular;
          odom_linear_mps_ = std::hypot(lin.x, lin.y);
          odom_angular_rad_s_ = std::abs(ang.z);
          const rclcpp::Time stamp(msg->header.stamp);
          if (has_odom_ && (stamp <= odom_stamp_ || (stamp - odom_stamp_).seconds() > max_tf_age_s_)) {
            stopped_since_.reset();
          }
          odom_stamp_ = stamp;
          has_odom_ = true;
          if (odom_linear_mps_ < stop_linear_tol_mps_ &&
              odom_angular_rad_s_ <= stop_angular_tol_rad_s_) {
            if (!stopped_since_) stopped_since_ = Clock::now();
          } else {
            stopped_since_.reset();
          }
        }, sub_opts);
    sub_localization_ = create_subscription<Localization>(
        "/relnav/localization_status", qos, [this](Localization::ConstSharedPtr msg) {
          if (msg->session_id < localization_.session_id) return;
          localization_ = *msg;
          if (active_route_ && !localized(*active_route_)) {
            halt(Status::STATUS_LOCALIZATION_LOST, "Localization invalid or session changed");
          }
        }, sub_opts);
    sub_degraded_ = create_subscription<std_msgs::msg::Bool>(
        "/relnav/localization_degraded", rclcpp::QoS(1).transient_local(),
        [this](std_msgs::msg::Bool::ConstSharedPtr msg) {
          degraded_ = msg->data;
          if (degraded_) halt(Status::STATUS_LOCALIZATION_LOST, "Localization degraded");
        }, sub_opts);
    sub_terrain_ = create_subscription<Terrain>(
        "/relnav/terrain_status", qos, [this](Terrain::ConstSharedPtr msg) {
          hazard_ = msg->emergency_stop_cliff || msg->terrain_mode == Terrain::TERRAIN_STAIR_UP ||
                    msg->terrain_mode == Terrain::TERRAIN_STAIR_DOWN;
          if (hazard_) halt(Status::STATUS_TERRAIN_HAZARD, "Cliff or unauthorized stairs");
        }, sub_opts);
    sub_action_status_ = create_subscription<ActionStatus>(
        "/follow_path/_action/status", rclcpp::QoS(1).transient_local(),
        [this](ActionStatus::ConstSharedPtr msg) {
          using State = action_msgs::msg::GoalStatus;
          controller_status_ = msg;
          controller_busy_ = std::any_of(msg->status_list.begin(), msg->status_list.end(),
              [](const State& status) {
                return status.status == State::STATUS_ACCEPTED || status.status == State::STATUS_EXECUTING ||
                       status.status == State::STATUS_CANCELING;
              });
        }, sub_opts);
    sub_route_ = create_subscription<Route>("/relnav/topo_route", qos,
        [this](Route::ConstSharedPtr msg) { on_topo_route(*msg); }, sub_opts);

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

  // All window state, including action callbacks, belongs to cb_group_.
  enum class Window { IDLE, WAITING_ACCEPT, EXECUTING, CANCELING };
  using Clock = std::chrono::steady_clock;

  bool bound(const Route& route) const {
    return route.session_id != 0 && route.session_id == localization_.session_id &&
           route.map_version == localization_.map_version && route.floor_id == localization_.floor_id;
  }

  bool is_disambiguation(const Route& route) const {
    return route.action_type == Goal::ACTION_DISAMBIGUATE_ODOM;
  }

  bool localized(const Route& route) const {
    if (!bound(route) || degraded_ ||
        (now() - localization_.header.stamp).seconds() > max_loc_status_age_s_) {
      return false;
    }
    if (is_disambiguation(route)) {
      return localization_.state == Localization::STATE_AMBIGUOUS || localization_.valid;
    }
    return localization_.valid;
  }

  static Status context(const Route& route) {
    Status st;
    st.request_id = route.request_id;
    st.session_id = route.session_id;
    st.map_version = route.map_version;
    return st;
  }

  void report(Status st, uint8_t code, const std::string& detail) {
    st.header.stamp = now();
    st.header.frame_id = odom_frame_id_;
    st.status = code;
    st.detail = detail;
    pub_status_->publish(st);
  }

  bool is_chassis_settled() const {
    if (!has_odom_ || odom_stamp_.nanoseconds() <= 0) return false;
    const double age = (now() - odom_stamp_).seconds();
    if (age < 0.0 || age > max_tf_age_s_) return false;
    if (!stopped_since_) return false;
    return std::chrono::duration<double>(Clock::now() - *stopped_since_).count() >= stop_settle_s_;
  }

  void cancel_window(const std::string& reason = "Canceling FollowPath window") {
    if (window_ == Window::IDLE || window_ == Window::CANCELING) return;
    window_ = Window::CANCELING;
    cancel_start_ = Clock::now();
    cancel_timeout_ = false;
    report(dispatched_, Status::STATUS_CANCELING, reason);
    if (active_goal_handle_) follow_path_client_->async_cancel_goal(active_goal_handle_);
  }

  void populate_blockage_evidence(Status& st) {
    if (!active_route_ || is_disambiguation(*active_route_) || active_route_->waypoints_map.empty() ||
        !localized(*active_route_)) {
      return;
    }
    try {
      const rclcpp::Time base_stamp(tf_buffer_.lookupTransform(
          odom_frame_id_, base_frame_id_, tf2::TimePointZero).header.stamp);
      const rclcpp::Time map_stamp(tf_buffer_.lookupTransform(
          odom_frame_id_, map_frame_id_, tf2::TimePointZero).header.stamp);
      const auto common = std::min(map_stamp, base_stamp);
      if ((now() - common).seconds() > max_tf_age_s_) {
        return;
      }
      const Eigen::Isometry3d T_odom_map =
          tf2::transformToEigen(tf_buffer_.lookupTransform(odom_frame_id_, map_frame_id_, common));
      const Eigen::Isometry3d T_odom_base =
          tf2::transformToEigen(tf_buffer_.lookupTransform(odom_frame_id_, base_frame_id_, common));
      const Eigen::Isometry3d T_map_base = T_odom_map.inverse() * T_odom_base;

      std::vector<Eigen::Vector3d> pruned_pts;
      pruned_pts.reserve(active_route_->waypoints_map.size());
      for (const auto& pt : active_route_->waypoints_map) {
        pruned_pts.emplace_back(pt.x, pt.y, pt.z);
      }
      const auto match = locate_blocked_raw_edge(
          pruned_pts, active_route_->raw_place_node_ids, active_route_->waypoint_raw_indices,
          current_wp_idx_, T_map_base.translation(), blocked_probe_ahead_m_, nullptr);
      st.blocked_edge_from = match.edge_from;
      st.blocked_edge_to = match.edge_to;
      st.blocked_point_map.x = match.blocked_point_map.x();
      st.blocked_point_map.y = match.blocked_point_map.y();
      st.blocked_point_map.z = match.blocked_point_map.z();
    } catch (const tf2::TransformException&) {
      return;
    }
  }

  void halt(uint8_t code, const std::string& reason) {
    if (!active_route_) return;
    cancel_window();
    auto st = context(*active_route_);
    if (code == Status::STATUS_TERRAIN_HAZARD) {
      populate_blockage_evidence(st);
    }
    report(st, code, reason);
    active_route_.reset();
  }

  void on_topo_route(const Route& route) {
    const bool stop = route.action_type == Goal::ACTION_STOP || route.action_type == Goal::ACTION_CLARIFY;
    if (stop) {
      if (route.session_id != 0 && localization_.session_id != 0 &&
          route.session_id < localization_.session_id) {
        report(context(route), Status::STATUS_REJECTED, "Stale session stop rejected");
        return;
      }
      cancel_window("Emergency or operator stop");
      active_route_.reset();
      if (window_ != Window::IDLE) {
        stop_request_ = context(route);
      } else if (!controller_clean_ || controller_busy_ || !follow_path_client_->action_server_is_ready()) {
        report(context(route), Status::STATUS_SYSTEM_FAULT, "Controller idle state unconfirmed");
      } else {
        report(context(route), Status::STATUS_IDLE, "No active window");
      }
      return;
    }
    if (!bound(route)) {
      report(context(route), Status::STATUS_REJECTED, "Route session, map or floor mismatch");
      return;
    }
    cancel_window();
    active_route_.reset();
    if (route.waypoints_map.empty()) {
      return;
    }
    if (!localized(route)) {
      report(context(route), Status::STATUS_LOCALIZATION_LOST, "No current localization");
    } else if (hazard_) {
      report(context(route), Status::STATUS_TERRAIN_HAZARD, "Cliff or unauthorized stairs");
    } else if (!controller_clean_ || cancel_timeout_ || !follow_path_client_->action_server_is_ready()) {
      report(context(route), Status::STATUS_WAITING_SERVER, "Controller unavailable or cleanup pending");
      report(context(route), Status::STATUS_REJECTED, "Redispatch after controller is ready");
    } else {
      has_projection_ = false;
      disambig_goal_odom_.reset();
      active_route_ = route;
      current_wp_idx_ = 0;
    }
  }

  void finish_window() {
    window_ = Window::IDLE;
    active_goal_handle_.reset();
    cancel_timeout_ = false;
    if (stop_request_) {
      report(*stop_request_, Status::STATUS_IDLE, "Controller window ended");
      stop_request_.reset();
    }
  }

  void dispatch(const nav_msgs::msg::Path& path, const Eigen::Isometry3d& T_odom_map) {
    FollowPath::Goal goal;
    goal.path = path;
    goal.controller_id =
        (active_route_ && is_disambiguation(*active_route_)) ? disambig_controller_id_ : controller_id_;
    goal.goal_checker_id = goal_checker_id_;
    const uint64_t generation = ++goal_dispatch_generation_;
    dispatched_ = context(*active_route_);
    if (current_wp_idx_ < active_route_->place_node_ids.size()) {
      dispatched_.current_nearest_place_id = active_route_->place_node_ids[current_wp_idx_];
    }
    last_controller_progress_ = Clock::now();
    window_ = Window::WAITING_ACCEPT;
    last_dispatched_T_odom_map_ = T_odom_map;
    has_projection_ = true;
    report(dispatched_, Status::STATUS_WAITING_SERVER, "Waiting for FollowPath acceptance");

    rclcpp_action::Client<FollowPath>::SendGoalOptions opts;
    opts.goal_response_callback = [this, generation](GoalHandleFollowPath::SharedPtr handle) {
      if (generation != goal_dispatch_generation_ || window_ == Window::CANCELING) {
        if (handle) {
          if (generation == goal_dispatch_generation_) active_goal_handle_ = handle;
          follow_path_client_->async_cancel_goal(handle);
        } else if (generation == goal_dispatch_generation_) {
          // A projection refresh can withdraw an unaccepted window. Rejection
          // terminates that request, but must not erase a newer queued route.
          if (active_route_ && active_route_->request_id == dispatched_.request_id &&
              active_route_->session_id == dispatched_.session_id &&
              active_route_->map_version == dispatched_.map_version) active_route_.reset();
          report(dispatched_, Status::STATUS_REJECTED, "Withdrawn window rejected");
          finish_window();
        }
        return;
      }
      if (!handle) {
        report(dispatched_, Status::STATUS_REJECTED, "FollowPath rejected");
        active_route_.reset();
        finish_window();
        return;
      }
      active_goal_handle_ = handle;
      report(dispatched_, Status::STATUS_ACCEPTED, "FollowPath accepted");
    };
    opts.feedback_callback = [this, generation](GoalHandleFollowPath::SharedPtr handle,
                                                const std::shared_ptr<const FollowPath::Feedback>) {
      if (generation != goal_dispatch_generation_ || handle != active_goal_handle_ ||
          window_ == Window::CANCELING || window_ == Window::IDLE) return;
      last_controller_progress_ = Clock::now();
      if (window_ == Window::EXECUTING) return;
      window_ = Window::EXECUTING;
      report(dispatched_, Status::STATUS_EXECUTING, "First FollowPath feedback");
    };
    opts.result_callback = [this, generation](const GoalHandleFollowPath::WrappedResult& result) {
      if (generation != goal_dispatch_generation_) return;
      using Code = rclcpp_action::ResultCode;
      const bool withdrawing = window_ == Window::CANCELING;
      if (result.code == Code::CANCELED) {
        const bool same_active_request =
            withdrawing && active_route_ &&
            active_route_->request_id == dispatched_.request_id &&
            active_route_->session_id == dispatched_.session_id &&
            active_route_->map_version == dispatched_.map_version;
        if (!same_active_request) {
          report(dispatched_, Status::STATUS_CANCELED, "FollowPath canceled");
        }
        if (!withdrawing) active_route_.reset();
      } else if (result.code != Code::SUCCEEDED) {
        if (!withdrawing && active_route_ && !localized(*active_route_)) {
          report(dispatched_, Status::STATUS_LOCALIZATION_LOST, "Localization lost during FollowPath");
        } else {
          const bool blocked = !withdrawing && result.code == Code::ABORTED &&
                               follow_path_client_->action_server_is_ready();
          auto st = dispatched_;
          if (blocked) {
            populate_blockage_evidence(st);
          }
          report(st, blocked ? Status::STATUS_TOPO_BLOCKED : Status::STATUS_SYSTEM_FAULT,
                 "FollowPath aborted or result unavailable");
        }
        if (!withdrawing) active_route_.reset();
      }
      // A successful window still needs a fresh terminal-pose check in the next tick.
      finish_window();
    };
    follow_path_client_->async_send_goal(goal, opts);
  }

  void on_projection_tick() {
    // Discovery can retain a dead controller for seconds after an unclean exit.
    // Also require progress from this particular FollowPath window.
    if ((window_ == Window::WAITING_ACCEPT || window_ == Window::EXECUTING) &&
        Clock::now() - last_controller_progress_ > std::chrono::milliseconds(500)) {
      halt(Status::STATUS_SYSTEM_FAULT, "FollowPath acceptance or feedback expired");
    }
    // A replacement may come up before DDS notices the old server exited.
    // Never transfer an old controller's busy state or cancellation ack to it.
    const auto endpoints = get_publishers_info_by_topic("/follow_path/_action/status");
    if (endpoints.size() != 1 || !follow_path_client_->action_server_is_ready() ||
        endpoints.front().endpoint_gid() != controller_gid_) {
      if (endpoints.size() == 1) controller_gid_ = endpoints.front().endpoint_gid();
      controller_clean_ = false;
      if (cleanup_pending_) ++cleanup_generation_;
      cleanup_pending_ = cleanup_ack_ = controller_busy_ = false;
      controller_status_.reset();
      halt(Status::STATUS_SYSTEM_FAULT, "FollowPath server unavailable");
    } else if (!controller_clean_ && !cleanup_pending_) {
      cleanup_pending_ = true;
      const auto generation = ++cleanup_generation_;
      follow_path_client_->async_cancel_all_goals([this, generation](auto response) {
        if (generation != cleanup_generation_) return;
        if (response->return_code != action_msgs::srv::CancelGoal::Response::ERROR_NONE) {
          RCLCPP_ERROR(get_logger(), "Controller cleanup rejected: %d", response->return_code);
          return;
        }
        // The final status may arrive before the cancel acknowledgement.
        if (!controller_status_ && !response->goals_canceling.empty()) controller_busy_ = true;
        cleanup_ack_ = true;
      });
    }
    if (cleanup_pending_ && cleanup_ack_ && !controller_busy_) {
      // A restarted server cannot return the old result. Only release the old
      // context after the replacement server has acknowledged an empty controller.
      if (window_ == Window::CANCELING) {
        ++goal_dispatch_generation_;
        finish_window();
      }
      controller_clean_ = true;
      cleanup_pending_ = cleanup_ack_ = false;
    }
    if (window_ == Window::CANCELING && !cancel_timeout_ &&
        Clock::now() - cancel_start_ > std::chrono::milliseconds(500)) {
      cancel_timeout_ = true;
      // Trigger the controller cleanup state machine so the bridge can recover
      // once the server confirms no active goals remain.
      controller_clean_ = false;
      cleanup_pending_ = cleanup_ack_ = false;
      report(dispatched_, Status::STATUS_TIMEOUT, "FollowPath cancellation timed out");
      if (stop_request_) report(*stop_request_, Status::STATUS_TIMEOUT, "Stop not confirmed");
      stop_request_.reset();
      if (active_route_ && active_route_->request_id != dispatched_.request_id) {
        report(context(*active_route_), Status::STATUS_REJECTED, "Previous window still active");
      }
      active_route_.reset();
    }
    if (!active_route_) return;
    if (!localized(*active_route_)) {
      halt(Status::STATUS_LOCALIZATION_LOST, "Localization expired");
      return;
    }

    const bool odom_only = is_disambiguation(*active_route_);
    Eigen::Isometry3d T_odom_map = Eigen::Isometry3d::Identity(), T_odom_base;
    try {
      const rclcpp::Time base_stamp(tf_buffer_.lookupTransform(
          odom_frame_id_, base_frame_id_, tf2::TimePointZero).header.stamp);
      if (odom_only) {
        if ((now() - base_stamp).seconds() > max_tf_age_s_) {
          halt(Status::STATUS_LOCALIZATION_LOST, "Stale odometry TF during disambiguation");
          return;
        }
        T_odom_base = tf2::transformToEigen(
            tf_buffer_.lookupTransform(odom_frame_id_, base_frame_id_, base_stamp));
      } else {
        const rclcpp::Time map_stamp(tf_buffer_.lookupTransform(
            odom_frame_id_, map_frame_id_, tf2::TimePointZero).header.stamp);
        const auto common = std::min(map_stamp, base_stamp);
        if ((now() - common).seconds() > max_tf_age_s_) {
          halt(Status::STATUS_LOCALIZATION_LOST, "Stale map or odometry TF");
          return;
        }
        T_odom_map = tf2::transformToEigen(tf_buffer_.lookupTransform(odom_frame_id_, map_frame_id_, common));
        T_odom_base = tf2::transformToEigen(tf_buffer_.lookupTransform(odom_frame_id_, base_frame_id_, common));
      }
    } catch (const tf2::TransformException& ex) {
      halt(Status::STATUS_LOCALIZATION_LOST, ex.what());
      return;
    }
    if (window_ == Window::CANCELING) return;

    if (odom_only) {
      if (!disambig_goal_odom_) {
        Eigen::Isometry3d rel_req = Eigen::Isometry3d::Identity();
        tf2::fromMsg(active_route_->final_goal_pose_map, rel_req);
        const auto step = clamp_disambiguation_step(
            rel_req.translation().x(), rel_req.translation().y(), pose_yaw_rad(rel_req));
        Eigen::Isometry3d delta = Eigen::Isometry3d::Identity();
        delta.translation() = Eigen::Vector3d(step.dx_m, step.dy_m, 0.0);
        delta.linear() = Eigen::AngleAxisd(step.dyaw_rad, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        disambig_goal_odom_ = T_odom_base * delta;
      }
      const Eigen::Vector3d p_base_odom = T_odom_base.translation();
      const double yaw_base_odom = pose_yaw_rad(T_odom_base);
      const double terminal_yaw_odom = pose_yaw_rad(*disambig_goal_odom_);
      const double xy_err = (disambig_goal_odom_->translation().head<2>() - p_base_odom.head<2>()).norm();
      const double yaw_err = std::abs(wrap_angle_rad(terminal_yaw_odom - yaw_base_odom));
      if (xy_err <= goal_xy_tolerance_m_ && yaw_err <= goal_yaw_tolerance_rad_) {
        if (window_ != Window::IDLE) {
          cancel_window();
          return;
        }
        if (!is_chassis_settled()) return;
        report(context(*active_route_), Status::STATUS_SUBGOAL_REACHED,
               "Bounded odom disambiguation motion completed.");
        active_route_.reset();
        disambig_goal_odom_.reset();
        return;
      }
      if (window_ != Window::IDLE) return;
      nav_msgs::msg::Path odom_path;
      odom_path.header.stamp = this->now();
      odom_path.header.frame_id = odom_frame_id_;
      geometry_msgs::msg::PoseStamped start_pose;
      start_pose.header = odom_path.header;
      start_pose.pose = tf2::toMsg(T_odom_base);
      odom_path.poses.push_back(start_pose);
      append_densified_segment(odom_path.header, p_base_odom, disambig_goal_odom_->translation(),
                               terminal_yaw_odom, true, odom_path.poses);
      pub_odom_path_->publish(odom_path);
      dispatch(odom_path, Eigen::Isometry3d::Identity());
      return;
    }

    const Eigen::Vector3d p_base_odom = T_odom_base.translation();
    const double yaw_base_odom = pose_yaw_rad(T_odom_base);

    bool refresh = false;
    // Check if loop-closure shifted T_odom_map at the robot's current position since last dispatch
    if (has_projection_) {
      Eigen::Vector2d seg_dir = Eigen::Vector2d::Zero();
      if (current_wp_idx_ < active_route_->waypoints_map.size()) {
        const auto& wp = active_route_->waypoints_map[current_wp_idx_];
        const Eigen::Vector3d wp_odom = T_odom_map * Eigen::Vector3d(wp.x, wp.y, wp.z);
        seg_dir = (wp_odom - p_base_odom).head<2>();
      }
      const auto delta = last_dispatched_T_odom_map_ * T_odom_map.inverse();
      const double tf_shift_m = (delta * p_base_odom - p_base_odom).norm();
      const double tf_yaw_shift_rad = std::abs(pose_yaw_rad(delta));
      if (requires_route_revalidation(last_dispatched_T_odom_map_, T_odom_map, seg_dir, p_base_odom)) {
        if (window_ == Window::IDLE) {
          report(context(*active_route_), Status::STATUS_CANCELING, "Revalidate global route");
        } else {
          cancel_window("Revalidate global route");
        }
        active_route_.reset();
        return;
      }
      if (tf_shift_m >= kLoopUpdateTransThresholdM ||
          tf_yaw_shift_rad >= kLoopUpdateYawThresholdRad) {
        refresh = true;
      }
    }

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
      if (window_ != Window::IDLE) {
        cancel_window();
        return;
      }
      if (!is_chassis_settled()) {
        return;
      }
      const uint8_t done_status =
          (active_route_->action_type ==
           relnav_msgs::msg::SemanticGoalConstraint::ACTION_EXPLORE_FRONTIER)
              ? relnav_msgs::msg::ExecutionStatus::STATUS_SUBGOAL_REACHED
              : relnav_msgs::msg::ExecutionStatus::STATUS_GOAL_REACHED;
      auto reached = context(*active_route_);
      reached.current_nearest_place_id = terminal_place_id;
      report(reached, done_status, "Target pose reached in odom control domain.");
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
        refresh = true;
      } else {
        break;
      }
    }

    if (window_ != Window::IDLE) {
      if (refresh) cancel_window();
      return;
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

    dispatch(odom_path, T_odom_map);
  }

  std::string map_frame_id_;
  std::string odom_frame_id_;
  std::string base_frame_id_;
  std::string controller_id_;
  std::string disambig_controller_id_;
  std::string goal_checker_id_;
  double waypoint_reach_radius_m_{0.45};
  double goal_xy_tolerance_m_{0.25};
  double goal_yaw_tolerance_rad_{0.20};
  double lookahead_window_m_{4.5};

  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;

  rclcpp::CallbackGroup::SharedPtr cb_group_;
  rclcpp::TimerBase::SharedPtr timer_;

  double max_loc_status_age_s_, max_tf_age_s_;
  double stop_linear_tol_mps_{0.02};
  double stop_angular_tol_rad_s_{0.08};
  double stop_settle_s_{0.25};
  double blocked_probe_ahead_m_{0.80};
  bool has_odom_ = false;
  double odom_linear_mps_{0.0};
  double odom_angular_rad_s_{0.0};
  rclcpp::Time odom_stamp_{0, 0, RCL_ROS_TIME};
  std::optional<Clock::time_point> stopped_since_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr sub_odom_;
  Localization localization_;
  rclcpp::Subscription<Localization>::SharedPtr sub_localization_;
  rclcpp::Subscription<Terrain>::SharedPtr sub_terrain_;
  rclcpp::Subscription<ActionStatus>::SharedPtr sub_action_status_;
  bool hazard_ = false;
  bool has_projection_ = false;
  std::array<uint8_t, RMW_GID_STORAGE_SIZE> controller_gid_{};
  bool controller_clean_ = false;
  uint64_t cleanup_generation_ = 0;
  ActionStatus::ConstSharedPtr controller_status_;
  bool controller_busy_ = false;
  bool cleanup_pending_ = false;
  bool cleanup_ack_ = false;
  bool degraded_ = false;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr sub_degraded_;
  std::optional<relnav_msgs::msg::TopoRoute> active_route_;
  size_t current_wp_idx_{0};
  Window window_ = Window::IDLE;
  Status dispatched_;
  std::optional<Status> stop_request_;
  GoalHandleFollowPath::SharedPtr active_goal_handle_;
  Clock::time_point last_controller_progress_;
  Clock::time_point cancel_start_;
  bool cancel_timeout_ = false;
  uint64_t goal_dispatch_generation_{0};
  Eigen::Isometry3d last_dispatched_T_odom_map_{Eigen::Isometry3d::Identity()};
  std::optional<Eigen::Isometry3d> disambig_goal_odom_;

  rclcpp::Subscription<relnav_msgs::msg::TopoRoute>::SharedPtr sub_route_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr pub_odom_path_;
  rclcpp::Publisher<relnav_msgs::msg::ExecutionStatus>::SharedPtr pub_status_;
  rclcpp_action::Client<FollowPath>::SharedPtr follow_path_client_;
};

}  // namespace topo_planner_exec

RCLCPP_COMPONENTS_REGISTER_NODE(topo_planner_exec::Nav2GoalBridgeNode)
