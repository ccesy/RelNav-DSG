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
#include <nav2_msgs/action/spin.hpp>
#include <nav2_msgs/msg/speed_limit.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <relnav_msgs/msg/traversability_grid.hpp>
#include <relnav_msgs/msg/follow_trajectory.hpp>
#include "motion_guard.hpp"
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <optional>
#include <unordered_set>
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
  using Grid = relnav_msgs::msg::TraversabilityGrid;
  using Follow = relnav_msgs::msg::FollowTrajectory;
  using SpeedLimit = nav2_msgs::msg::SpeedLimit;
  using Twist = geometry_msgs::msg::Twist;
  using ActionStatus = action_msgs::msg::GoalStatusArray;
  using Spin = nav2_msgs::action::Spin;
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

    spin_client_ = rclcpp_action::create_client<Spin>(this, "/spin", cb_group_);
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
    const auto odom_topic = declare_parameter<std::string>("odom_topic", "/relnav/odom_base");
    const auto qos = rclcpp::QoS(1).reliable().durability_volatile();
    sub_odom_ = create_subscription<nav_msgs::msg::Odometry>(
        odom_topic, rclcpp::SensorDataQoS(), [this](nav_msgs::msg::Odometry::ConstSharedPtr msg) {
          const auto& lin = msg->twist.twist.linear;
          const auto& ang = msg->twist.twist.angular;
          odom_x_ = msg->pose.pose.position.x;
          odom_y_ = msg->pose.pose.position.y;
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
          if (msg->session_id!=localization_.session_id || msg->map_version!=localization_.map_version)
            locked_floor_.clear();
          if (msg->valid && msg->state==Localization::STATE_TRACKING)
            locked_floor_=msg->floor_id;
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
    goal_z_tolerance_m_ = declare_parameter("goal_z_tolerance_m", .35);
    standoff_m_ = declare_parameter("standoff_m", 1.5);
    if (!std::isfinite(goal_z_tolerance_m_) || goal_z_tolerance_m_ <= 0 ||
        !std::isfinite(standoff_m_) || standoff_m_ < .75)
      throw std::invalid_argument("Invalid Z tolerance or follow standoff");
    multi_floor_ = declare_parameter("multi_floor",false);
    follow_mode_ = declare_parameter("follow_mode", false);
    require_follow_localization_ = declare_parameter("require_follow_localization", false);
    guard_.configure(declare_parameter("nominal_speed_mps", follow_mode_ ? .80 : .35),
                     declare_parameter("braking_deceleration_mps2", 0.30));
    speed_pub_ = create_publisher<SpeedLimit>("/speed_limit", 1);
    // Nav2 interprets a SpeedLimit of zero as "remove limit". Route the
    // controller output through a final fail-closed gate as well as canceling.
    if (declare_parameter("gate_controller_output", false)) {
      cmd_pub_ = create_publisher<Twist>("/cmd_vel", 1);
      cmd_sub_ = create_subscription<Twist>("/relnav/controller_cmd_vel", 1,
          [this](Twist::ConstSharedPtr msg) { forward_command(*msg); }, sub_opts);
    }
    grid_sub_ = create_subscription<Grid>("/relnav/traversability_grid", qos,
        [this](Grid::ConstSharedPtr grid) {
          const auto stamp = rclcpp::Time(grid->header.stamp).nanoseconds();
          const size_t n = size_t(grid->width_cells) * grid->height_cells;
          if (grid->header.frame_id != odom_frame_id_ || !n || grid->cost.size()!=n ||
              grid->elevation_m.size()!=n || grid->anisotropy.size()!=n ||
              grid->gradient_yaw_rad.size()!=n || !(grid->resolution_m>0)) {
            guard_.observe(0,0,true);
            stop_motion("Invalid traversability grid");
            return;
          }
          // A separate stationary heading adjustment is permitted only with
          // observed nonlethal support under the complete circular footprint.
          turn_clear_ = false;
          if (follow_mode_ && has_odom_ && std::isfinite(grid->origin_x_odom) &&
              std::isfinite(grid->origin_y_odom) && grid->resolution_m >= .01f) {
            const double x = (odom_x_-grid->origin_x_odom)/grid->resolution_m;
            const double y = (odom_y_-grid->origin_y_odom)/grid->resolution_m;
            const int r = int(std::ceil(.36/grid->resolution_m));
            turn_clear_ = x>=r && y>=r && x+r<grid->width_cells && y+r<grid->height_cells;
            for (int j=-r; turn_clear_ && j<=r; ++j)
              for (int i=-r; i<=r; ++i) {
                if (i*i+j*j>r*r) continue;
                size_t k = size_t(int(y)+j)*grid->width_cells+int(x)+i;
                if (!(grid->cost[k]>=0 && grid->cost[k]<1 && grid->anisotropy[k]<.5))
                  turn_clear_=false;
              }
          }
          guard_.observe(stamp, grid->valid_forward_range_m, grid->emergency_stop_cliff);
          if (grid->emergency_stop_cliff) {
            stop_motion("Emergency cliff");
            halt(Status::STATUS_TERRAIN_HAZARD, "Emergency cliff");
          } else if (speed_limit() <= 0) {
            stop_motion("Insufficient forward depth support");
          }
        }, sub_opts);
    if (follow_mode_) {
      follow_goal_sub_ = create_subscription<Goal>("/relnav/goal_constraint", qos,
          [this](Goal::ConstSharedPtr msg) {
            if (msg->action_type == Goal::ACTION_STOP) {
              stop_motion("Follow stopped");
              // Repeated STOP must be idempotent. A heartbeat from any retired
              // scan, including an older session, cannot authorize motion.
              if (follow_session_) retired_sessions_.insert(follow_session_);
              if (msg->session_id) retired_sessions_.insert(msg->session_id);
              follow_session_ = 0;
              active_route_.reset();
            } else if (msg->action_type == Goal::ACTION_FOLLOW_TARGET && msg->session_id &&
                       !retired_sessions_.count(msg->session_id) && msg->session_id != follow_session_) {
              stop_motion("New follow session");
              active_route_.reset();
              if (follow_session_) retired_sessions_.insert(follow_session_);
              follow_session_ = msg->session_id;
              last_sent_ns_ = 0;
              allow_follow_stairs_ = msg->allow_stair_traversal;
              last_follow_ns_ = 0;
            }
          }, sub_opts);
      follow_sub_ = create_subscription<Follow>("/relnav/follow_trajectory", qos,
          [this](Follow::ConstSharedPtr msg) { receive_follow(msg); }, sub_opts);
    }
    sub_terrain_ = create_subscription<Terrain>(
        "/relnav/terrain_status", qos, [this](Terrain::ConstSharedPtr msg) {
          // A distant drop is already lethal in the local costmap. Only a drop
          // inside braking distance sets the emergency flag and cancels MPPI.
          hazard_ = msg->emergency_stop_cliff;
          stairs_ = msg->terrain_mode == Terrain::TERRAIN_STAIR_UP ||
                    msg->terrain_mode == Terrain::TERRAIN_STAIR_DOWN;
          if (hazard_ || (stairs_ && active_route_ && !stairs_allowed(*active_route_))) {
            stop_motion("Cliff or unauthorized stairs");
            halt(Status::STATUS_TERRAIN_HAZARD, "Cliff or unauthorized stairs");
          }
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
    if (!follow_mode_) sub_route_ = create_subscription<Route>("/relnav/topo_route", qos,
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

  bool stairs_allowed(const Route& route) const {
    if (!route.allow_stair_traversal) return false;
    if (route.stair_segments.empty()) return true;
    if (route.stair_segments.size()!=route.waypoints_map.size()) return false;
    // Include the adjacent tread at transitions between a landing and a flight.
    const size_t begin = current_wp_idx_ ? current_wp_idx_-1 : 0;
    const size_t end = std::min(route.stair_segments.size(),current_wp_idx_+2);
    for (size_t i=begin;i<end;++i) if (route.stair_segments[i]) return true;
    return false;
  }

  double speed_limit() const {
    // Wall time only supervises the action protocol. Age sensor inputs at exposure.
    const auto ns = now().nanoseconds();
    if (hazard_) return 0.;
    if (active_route_ && stairs_ && !stairs_allowed(*active_route_)) return 0.;
    if (follow_mode_ && !follow_localized()) return 0.;
    if (follow_mode_ && (!follow_ || ns < last_follow_ns_ || ns-last_follow_ns_ > 300000000)) return 0.;
    return guard_.speed(ns,
                        follow_ && follow_->tracking_state==Follow::STATE_OCCLUDED_PREDICTING);
  }

  void forward_command(const Twist& in) {
    const double limit = speed_limit();
    const double v = std::hypot(in.linear.x,in.linear.y);
    Twist out;
    if (limit>0 && active_route_ && (!holding_ || spinning_) && !degraded_ && window_!=Window::CANCELING &&
        window_!=Window::IDLE && std::isfinite(v) && std::isfinite(in.angular.z)) {
      const double ratio = v>limit ? limit/v : 1.;
      // The forward-facing follow camera cannot certify a reverse maneuver.
      out.linear.x = (follow_mode_ ? std::max(0., in.linear.x) : in.linear.x)*ratio;
      out.linear.y = std::clamp(in.linear.y*ratio,-.20,.20);
      out.angular.z = in.angular.z;
      // A newly received near target must stop translation even before the next tick.
      if (follow_mode_ && follow_ && follow_->est_target_range_m <= standoff_m_)
        out.linear.x = out.linear.y = 0.;
      if (spinning_) {
        // Only the Nav2 collision-checked Spin behavior may rotate at a
        // checkpoint. It cannot translate or turn on the stair flight.
        out.linear.x = out.linear.y = 0.;
        if (stairs_ || (follow_mode_ && !turn_clear_)) out.angular.z=0.;
      }
    }
    cmd_pub_->publish(out);
  }

  void stop_motion(const std::string& reason) {
    if (cmd_pub_ && (window_!=Window::IDLE || holding_)) cmd_pub_->publish(Twist{});
    holding_=false;
    if (follow_mode_) {
      follow_.reset();
      last_follow_dispatch_ns_ = 0;
      // During preemption an older accepted path may still be executing.
      if (window_!=Window::IDLE && window_!=Window::CANCELING && follow_path_client_->action_server_is_ready())
        follow_path_client_->async_cancel_all_goals();
    }
    cancel_window(reason);
  }

  void receive_follow(Follow::ConstSharedPtr msg) {
    if (!follow_session_ || msg->session_id!=follow_session_) return;
    const int64_t ns = rclcpp::Time(msg->header.stamp).nanoseconds();
    const int64_t age = now().nanoseconds()-ns;
    // A halt always takes priority over timestamp ordering. Do not replay an
    // older stable prediction that was queued before the halt.
    if (msg->tracking_state==Follow::STATE_LOST_HALT) {
      last_follow_ns_ = std::max(last_follow_ns_,ns);
      stop_motion("Identity lost");
      return;
    }
    if (ns<=last_follow_ns_) return;
    last_follow_ns_ = ns;
    bool valid = age>=0 && age<=300000000 && msg->header.frame_id==odom_frame_id_ &&
                 msg->poses_odom.size()==7 && msg->tracking_state<=Follow::STATE_OCCLUDED_PREDICTING &&
                 std::isfinite(msg->identity_confidence) && msg->identity_confidence>=0 &&
                 msg->identity_confidence<=1 &&
                 (msg->tracking_state!=Follow::STATE_STABLE || msg->identity_confidence>=.65f);
    for (const auto& p : msg->poses_odom) {
      const auto& q = p.orientation;
      valid = valid && std::isfinite(p.position.x) && std::isfinite(p.position.y) &&
              std::isfinite(p.position.z) && std::abs(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w-1)<.001;
    }
    if (!valid) { stop_motion("Invalid follow trajectory"); return; }
    if (!std::isfinite(msg->est_target_range_m) || msg->est_target_range_m <= 0 ||
        !std::isfinite(msg->est_target_bearing_rad)) {
      stop_motion("Invalid target geometry");
      return;
    }
    follow_ = msg;
  }

  void update_follow() {
    if (!follow_ || !controller_clean_ || window_==Window::CANCELING || cancel_timeout_) return;
    const auto odom_age = (now()-odom_stamp_).seconds();
    if (speed_limit()<=0 || degraded_ || !has_odom_ || odom_age<0 || odom_age>max_tf_age_s_ ||
        (stairs_ && !allow_follow_stairs_)) {
      stop_motion("Follow reference, odometry or terrain expired");
      return;
    }
    if (last_sent_ns_==last_follow_ns_) return;
    geometry_msgs::msg::PoseStamped start;
    nav_msgs::msg::Path path;
    path.header.stamp = now();
    path.header.frame_id = odom_frame_id_;
    start.header = path.header;
    try {
      const auto tf = tf_buffer_.lookupTransform(odom_frame_id_,base_frame_id_,tf2::TimePointZero);
      const auto age = (now()-tf.header.stamp).seconds();
      if (age<0 || age>max_tf_age_s_) { stop_motion("Stale follow TF"); return; }
      start.pose = tf2::toMsg(tf2::transformToEigen(tf));
    } catch (const tf2::TransformException&) { stop_motion("Missing follow TF"); return; }
    const auto& end = follow_->poses_odom.back().position;
    const auto& base = start.pose.position;
    // Do not feed MPPI a zero-length tangent. Keep the session active so the
    // next moving reference can resume without a new binding.
    const double length = std::hypot(end.x-base.x,end.y-base.y);
    const double gap = follow_->est_target_range_m - standoff_m_;
    // A departing target can already have a useful predicted path inside the
    // 8 cm deadband. Always respect the current measured minimum separation.
    if (gap <= 0 || (gap <= .08 && length <= .08) || length < .01) {
      holding_=true;
      last_sent_ns_=last_follow_ns_;
      const bool turn=!stairs_ && turn_clear_ && follow_->tracking_state==Follow::STATE_STABLE &&
                      std::abs(follow_->est_target_bearing_rad)>.12;
      if (window_!=Window::IDLE) {
        if (!spinning_ || !turn) cancel_window("Holding follow distance");
      } else if (turn) {
        Route hold;
        hold.session_id=hold.request_id=follow_session_;
        hold.action_type=Goal::ACTION_FOLLOW_TARGET;
        active_route_=hold;
        align_yaw(std::clamp(double(follow_->est_target_bearing_rad),-.35,.35));
      } else if (cmd_pub_) {
        cmd_pub_->publish(Twist{});
      }
      return;
    }
    if (spinning_) { cancel_window("Target moved away"); return; }
    if (window_==Window::WAITING_ACCEPT) return;
    // Coalesce live predictions at most once per 150 ms (~6.7 Hz). All stop,
    // hold and freshness checks above still run for every new observation.
    const auto dispatch_ns = rclcpp::Time(path.header.stamp).nanoseconds();
    if (last_follow_dispatch_ns_ > 0 && dispatch_ns >= last_follow_dispatch_ns_ &&
        dispatch_ns - last_follow_dispatch_ns_ < 150000000) return;
    last_follow_dispatch_ns_ = dispatch_ns;
    holding_=false;
    path.poses.push_back(start);
    for (const auto& pose : follow_->poses_odom) {
      auto next = start;
      next.pose = pose;
      path.poses.push_back(next);
    }
    Route route;
    route.session_id = route.request_id = follow_session_;
    route.action_type = Goal::ACTION_FOLLOW_TARGET;
    route.allow_stair_traversal = allow_follow_stairs_;
    active_route_ = route;
    last_sent_ns_ = last_follow_ns_;
    pub_odom_path_->publish(path);
    // Same-controller preemption updates MPPI without a stop between predictions.
    dispatch(path,Eigen::Isometry3d::Identity());
  }

  bool bound(const Route& route) const {
    return route.session_id != 0 && route.session_id == localization_.session_id &&
           route.map_version == localization_.map_version && (route.floor_id == localization_.floor_id ||
           (route.allow_stair_traversal && !route.submap_id.empty() &&
            route.submap_id == localization_.submap_id));
  }

  bool is_disambiguation(const Route& route) const {
    return route.action_type == Goal::ACTION_DISAMBIGUATE_ODOM;
  }

  bool follow_localized() const {
    // A scan ID is independent of the PGO session. Known-map following must
    // still wait for an unambiguous floor before any motion is permitted.
    if (!require_follow_localization_) return true;
    const double age = (now() - localization_.header.stamp).seconds();
    return localization_.session_id && localization_.valid &&
           localization_.state == Localization::STATE_TRACKING &&
           age >= 0. && age <= max_loc_status_age_s_;
  }

  bool localized(const Route& route) const {
    if (follow_mode_) return follow_localized() && !degraded_ && route.session_id==follow_session_;
    if (!bound(route) || degraded_ ||
        (now() - localization_.header.stamp).seconds() > max_loc_status_age_s_) {
      return false;
    }
    if (is_disambiguation(route)) {
      return (!multi_floor_ || (!locked_floor_.empty() && locked_floor_==localization_.floor_id)) &&
             (localization_.state==Localization::STATE_AMBIGUOUS || localization_.valid);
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
    if (cmd_pub_) cmd_pub_->publish(Twist{});
    window_ = Window::CANCELING;
    cancel_start_ = Clock::now();
    cancel_timeout_ = false;
    report(dispatched_, Status::STATUS_CANCELING, reason);
    if (active_goal_handle_) follow_path_client_->async_cancel_goal(active_goal_handle_);
    if (spin_handle_) spin_client_->async_cancel_goal(spin_handle_);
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
    stop_motion(reason);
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
    } else if (hazard_ || (stairs_ && !route.allow_stair_traversal)) {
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
    spin_handle_.reset();
    spinning_=false;
    cancel_timeout_ = false;
    if (stop_request_) {
      report(*stop_request_, Status::STATUS_IDLE, "Controller window ended");
      stop_request_.reset();
    }
  }

  // Same-place view changes and yaw-only disambiguation have no path
  // tangent. Nav2 Spin checks the swept footprint against the local costmap.
  void align_yaw(double angle) {
    if (window_!=Window::IDLE || !active_route_) return;
    if (stairs_) { halt(Status::STATUS_TERRAIN_HAZARD,"Cannot turn on a stair flight"); return; }
    if (!spin_client_->action_server_is_ready()) {
      halt(Status::STATUS_SYSTEM_FAULT,"Spin behavior unavailable");
      return;
    }
    dispatched_=context(*active_route_);
    const auto generation=++goal_dispatch_generation_;
    window_=Window::WAITING_ACCEPT;
    last_controller_progress_=Clock::now();
    spinning_=true;
    Spin::Goal goal;
    goal.target_yaw=wrap_angle_rad(angle);
    goal.time_allowance.sec=15;
    rclcpp_action::Client<Spin>::SendGoalOptions opts;
    opts.goal_response_callback=[this,generation](auto handle) {
      if (generation!=goal_dispatch_generation_) {
        if (handle) spin_client_->async_cancel_goal(handle);
        return;
      }
      if (!handle) {
        report(dispatched_,Status::STATUS_REJECTED,"Spin rejected");
        if (window_!=Window::CANCELING) active_route_.reset();
        finish_window();
        return;
      }
      spin_handle_=handle;
      if (window_==Window::CANCELING) spin_client_->async_cancel_goal(handle);
      else {
        window_=Window::EXECUTING;
        report(dispatched_,Status::STATUS_ACCEPTED,"Rotating for observation");
      }
    };
    opts.feedback_callback=[this,generation](auto,auto) {
      if (generation==goal_dispatch_generation_) last_controller_progress_=Clock::now();
    };
    opts.result_callback=[this,generation](const auto& result) {
      if (generation!=goal_dispatch_generation_) return;
      if (window_!=Window::CANCELING && result.code!=rclcpp_action::ResultCode::SUCCEEDED) {
        report(dispatched_,Status::STATUS_SYSTEM_FAULT,"Spin failed");
        active_route_.reset();
      }
      finish_window();
    };
    spin_client_->async_send_goal(goal,opts);
  }

  void dispatch(const nav_msgs::msg::Path& path, const Eigen::Isometry3d& T_odom_map) {
    FollowPath::Goal goal;
    goal.path = path;
    goal.controller_id =
        (active_route_ && is_disambiguation(*active_route_)) ? disambig_controller_id_ : controller_id_;
    goal.goal_checker_id = follow_mode_ ? "follow_goal_checker" : goal_checker_id_;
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
        if (follow_mode_) stop_motion("MPPI rejected follow update");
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
        Clock::now() - last_controller_progress_ > std::chrono::milliseconds(1500)) {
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
      if (window_ == Window::CANCELING && !spinning_) {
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
    const double limit = speed_limit();
    if (limit > 0.) {
      SpeedLimit msg;
      msg.header.stamp = now();
      msg.header.frame_id = odom_frame_id_;
      msg.percentage = false;
      msg.speed_limit = limit;
      speed_pub_->publish(msg);
    } else if (window_!=Window::IDLE || follow_) {
      stop_motion("Awaiting fresh traversability and reference");
    }
    if (follow_mode_) { update_follow(); return; }
    if (!active_route_) return;
    if (!localized(*active_route_)) {
      halt(Status::STATUS_LOCALIZATION_LOST, "Localization expired");
      return;
    }

    if (limit <= 0.) return;  // Keep the route queued while depth recovers.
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
      if (xy_err<=goal_xy_tolerance_m_) {
        align_yaw(terminal_yaw_odom-yaw_base_odom);
        return;
      }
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

    // Same XY on another floor never completes a visit, including flat routes.
    if (std::abs(T_odom_goal.translation().z()-p_base_odom.z())<=goal_z_tolerance_m_ &&
        goal_xy_err_m <= goal_xy_tolerance_m_ &&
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

    if (goal_xy_err_m<=goal_xy_tolerance_m_ &&
        std::abs(T_odom_goal.translation().z()-p_base_odom.z())<=goal_z_tolerance_m_ &&
        goal_yaw_err_rad>goal_yaw_tolerance_rad_) {
      if (window_==Window::IDLE) align_yaw(terminal_yaw_odom-yaw_base_odom);
      else if (!spinning_) cancel_window("Align terminal heading");
      return;
    }
    // Advance intermediate waypoints reached in odom frame
    const auto& wps_map = active_route_->waypoints_map;
    while (current_wp_idx_ + 1 < wps_map.size()) {
      const Eigen::Vector3d wp_map(wps_map[current_wp_idx_].x,
                                   wps_map[current_wp_idx_].y,
                                   wps_map[current_wp_idx_].z);
      const Eigen::Vector3d wp_odom = T_odom_map * wp_map;
      if (std::abs(wp_odom.z()-p_base_odom.z())<=goal_z_tolerance_m_ &&
          (wp_odom.head<2>() - p_base_odom.head<2>()).norm() <= waypoint_reach_radius_m_) {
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

    if (odom_path.poses.size() < 2 && std::abs(T_odom_goal.translation().z()-p_base_odom.z()) > goal_z_tolerance_m_) {
      halt(Status::STATUS_TOPO_BLOCKED, "Same XY on a different floor");
      return;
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
  double standoff_m_{1.5}, goal_z_tolerance_m_{.35}, odom_x_{}, odom_y_{};
  bool turn_clear_{false}, holding_{false};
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
  bool hazard_ = false, stairs_ = false;
  MotionGuard guard_;
  int64_t last_follow_dispatch_ns_{};
  bool follow_mode_{false}, allow_follow_stairs_{false}, require_follow_localization_{false};
  uint64_t follow_session_{};
  std::unordered_set<uint64_t> retired_sessions_;
  int64_t last_follow_ns_{}, last_sent_ns_{};
  Follow::ConstSharedPtr follow_;
  rclcpp::Subscription<Goal>::SharedPtr follow_goal_sub_;
  rclcpp::Subscription<Follow>::SharedPtr follow_sub_;
  rclcpp::Subscription<Grid>::SharedPtr grid_sub_;
  rclcpp::Publisher<SpeedLimit>::SharedPtr speed_pub_;
  rclcpp::Publisher<Twist>::SharedPtr cmd_pub_;
  rclcpp::Subscription<Twist>::SharedPtr cmd_sub_;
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
  bool multi_floor_{false};
  std::string locked_floor_;
  bool spinning_{false};
  rclcpp_action::Client<Spin>::SharedPtr spin_client_;
  rclcpp_action::ClientGoalHandle<Spin>::SharedPtr spin_handle_;
  rclcpp_action::Client<FollowPath>::SharedPtr follow_path_client_;
};

}  // namespace topo_planner_exec

RCLCPP_COMPONENTS_REGISTER_NODE(topo_planner_exec::Nav2GoalBridgeNode)
