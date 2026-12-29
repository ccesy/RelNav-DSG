#include "trajectory_pgo.hpp"

#include <geometry_msgs/msg/pose_array.hpp>
#include <relnav_msgs/msg/terrain_status.hpp>
#include <relnav_msgs/odometry_health.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/exact_time.h>
#include <message_filters/synchronizer.h>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <std_msgs/msg/bool.hpp>
#include <tf2_eigen/tf2_eigen.hpp>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_ros/buffer.h>

#include <optional>
#include <thread>

namespace relnav_pgo {
double alignment_path_m(const std::map<int64_t, Eigen::Vector3d>& positions,
                        int64_t alignment_ns, int64_t odom_ns) {
  // Include travel during solver latency. An RGB-D exposure can fall
  // between two VIO samples, so only count the remaining segment fraction.
  if (positions.empty() || odom_ns <= alignment_ns) return 0.0;
  auto next = positions.upper_bound(alignment_ns);
  if (next == positions.end()) return 0.0;
  Eigen::Vector2d anchor = next->second.head<2>();
  if (next != positions.begin()) {
    const auto prev = std::prev(next);
    const double fraction = double(next->first - alignment_ns) / double(next->first - prev->first);
    anchor += fraction * (prev->second - next->second).head<2>();
  }
  // Same XY step as MapLocalizer. Include a partial step in the expiry
  // check, even if the robot returns inside the 5 cm radius before a tick.
  double committed = 0.0, travelled = 0.0;
  for (; next != positions.end() && next->first <= odom_ns; ++next) {
    const auto xy = next->second.head<2>();
    const double step = (xy - anchor).norm();
    travelled = std::max(travelled, committed + step);
    if (step >= 0.05) {
      committed += step;
      anchor = xy;
    }
  }
  return travelled;
}

bool accepts_alignment(const Localization& current, const Localization& incoming) {
  if (incoming.session_id != current.session_id || incoming.map_version != current.map_version)
    return false;
  // Only the atlas localizer can provide a verified new floor. Legacy alignments
  // without a submap remain locked to the configured floor.
  const bool change_floor = incoming.floor_id != current.floor_id;
  if (change_floor && (incoming.floor_id.empty() || incoming.submap_id.empty() ||
      incoming.submap_id == current.submap_id || !incoming.valid ||
      incoming.state != Localization::STATE_TRACKING)) return false;
  const rclcpp::Time cur_align =
      (current.last_alignment_stamp.sec || current.last_alignment_stamp.nanosec)
          ? rclcpp::Time(current.last_alignment_stamp)
          : rclcpp::Time(current.header.stamp);
  const rclcpp::Time in_align =
      (incoming.last_alignment_stamp.sec || incoming.last_alignment_stamp.nanosec)
          ? rclcpp::Time(incoming.last_alignment_stamp)
          : rclcpp::Time(incoming.header.stamp);
  if ((change_floor && in_align == cur_align && (!current.valid || current.submap_id.empty())) || in_align < cur_align || rclcpp::Time(incoming.header.stamp) < rclcpp::Time(current.header.stamp)) {
    return false;
  }
  if (current.valid && incoming.valid && in_align == cur_align) {
    // A weak tracking update advances observation time, never the strong alignment.
    return rclcpp::Time(incoming.header.stamp) > rclcpp::Time(current.header.stamp);
  }
  // A delayed success must not supersede loss at that same observation.
  return in_align != cur_align || !incoming.valid ||
         (current.state != Localization::STATE_LOST && current.state != Localization::STATE_VIO_DEGRADED);
}

Localization make_heartbeat_status(Localization status, bool localization_mode, bool has_odom,
                                   const builtin_interfaces::msg::Time& latest_odom_stamp,
                                   bool tf_published, double distance_since_alignment_m,
                                   const rclcpp::Time& current_time, double budget_m) {
  if (localization_mode && status.valid) {
    // Alignment age is not motion. Stationary dwell is allowed indefinitely
    // while the actual odometry heartbeat remains fresh.
    const double age = (current_time - latest_odom_stamp).seconds();
    if (distance_since_alignment_m > budget_m || (has_odom && (age < -.05 || age > .5))) {
      status.valid = false;
      status.state = Localization::STATE_LOST;
      status.reason = "Alignment expired";
    }
  }
  if (status.valid && (!has_odom || !tf_published)) {
    status.valid = false;
    status.state = Localization::STATE_UNINITIALIZED;
    status.reason = "Waiting for odometry at alignment stamp";
  } else if (localization_mode && status.valid && has_odom && tf_published) {
    if (!status.last_alignment_stamp.sec && !status.last_alignment_stamp.nanosec) {
      status.last_alignment_stamp = status.header.stamp;
    }
    status.header.stamp = latest_odom_stamp;
  } else if (localization_mode && has_odom && status.state == Localization::STATE_AMBIGUOUS) {
    // Odom-only disambiguation needs a live heartbeat, not a verified map alignment.
    status.header.stamp = latest_odom_stamp;
  }
  return status;
}


class TrajectoryPgoComponent final : public rclcpp::Node {
  using Cameras = geometry_msgs::msg::PoseArray;
  using Status = std_msgs::msg::Bool;
  using Exact = message_filters::sync_policies::ExactTime<Graph, Info>;

 public:
  explicit TrajectoryPgoComponent(const rclcpp::NodeOptions& options)
      : Node("relnav_pgo_node", options),
        map_frame_id_(declare_parameter<std::string>("map_frame_id", "map")),
        odom_frame_id_(declare_parameter<std::string>("odom_frame_id", "odom")),
        base_frame_id_(declare_parameter<std::string>("base_frame_id", "base_link")),
        tf_lookup_timeout_s_(declare_parameter<double>("tf_lookup_timeout_s", 0.5)),
        pgo_(map_frame_id_),
        buffer_(get_clock()),
        listener_(buffer_),
        broadcaster_(*this) {
    const auto mode = declare_parameter<std::string>("mode", "mapping");
    if (mode != "mapping" && mode != "localization") throw std::invalid_argument("Unknown mode: " + mode);
    localization_ = mode == "localization";
    const auto session = declare_parameter<int64_t>("session_id", rclcpp::Clock(RCL_SYSTEM_TIME).now().nanoseconds());
    status_.session_id = session;
    status_.map_version = declare_parameter<std::string>("map_version", "");
    status_.floor_id = declare_parameter<std::string>("floor_id", "");
    if (session <= 0 || (localization_ && (status_.map_version.empty() || status_.floor_id.empty()))) {
      throw std::invalid_argument("Expected positive session_id and bound localization map and floor");
    }
    status_.header.frame_id = map_frame_id_;
    status_.reason = localization_ ? "Waiting for verified alignment" : "Waiting for first keyframe";
    const auto qos = rclcpp::QoS(1).reliable().durability_volatile();
    heartbeat_ = create_publisher<Localization>("/relnav/localization_status", qos);
    status_pub_ = create_publisher<Status>("/relnav/localization_degraded", rclcpp::QoS(1).transient_local());
    indoor_m_ = declare_parameter("alignment_indoor_m", 8.);
    stair_m_ = declare_parameter("alignment_stair_m", 12.);
    outdoor_m_ = declare_parameter("alignment_outdoor_m", 25.);
    outdoor_ = declare_parameter("outdoor_tiles", false);
    max_speed_ = declare_parameter("max_valid_speed_mps", 1.8);
    for (double v : {indoor_m_,stair_m_,outdoor_m_,max_speed_})
      if (!(std::isfinite(v) && v>0)) throw std::invalid_argument("Invalid propagation limits");
    pgo_.set_max_speed(max_speed_);
    terrain_ = create_subscription<Terrain>("/relnav/terrain_status", qos,
        [this](Terrain::ConstSharedPtr msg) {
          std::lock_guard<std::mutex> lock(tf_mutex_);
          if (msg->terrain_mode == Terrain::TERRAIN_STAIR_UP ||
              msg->terrain_mode == Terrain::TERRAIN_STAIR_DOWN) last_stair_ns_=rclcpp::Time(msg->header.stamp).nanoseconds();
        });
    {
      // Record the synchronized odom_base stream, including samples between
      // broadcast ticks and those received before an alignment is applied.
      odometry_ = create_subscription<nav_msgs::msg::Odometry>(
          "/relnav/odom_base", rclcpp::SensorDataQoS().keep_last(256),
          [this](nav_msgs::msg::Odometry::ConstSharedPtr msg) {
            if (msg->header.frame_id != odom_frame_id_ || msg->child_frame_id != base_frame_id_) return;
            const auto& p = msg->pose.pose.position;
            std::lock_guard<std::mutex> lock(tf_mutex_);
            const Eigen::Vector3d position(p.x,p.y,p.z);
            const auto stamp = rclcpp::Time(msg->header.stamp).nanoseconds();
            if (stamp <= motion_.last_stamp_ns()) return;
            const bool ok = motion_.update(stamp, p.x, p.y, p.z, msg->pose.pose.orientation,
                                           msg->pose.covariance, max_speed_);
            if (localization_) {
              // Do not wait for a 2 Hz image or TF lookup to withdraw authorization.
              if (motion_.degraded()) {
                revoke_motion("Invalid odometry, covariance or velocity discontinuity");
                return;
              }
              if (motion_.recovered()) {
                // Neither stale alignment messages nor healthy odometry alone
                // may restore the transform. Require a new visual observation.
                revalidate_since_ns_ = stamp;
                status_.state = Localization::STATE_UNINITIALIZED;
                status_.reason = "Odometry recovered, awaiting map revalidation";
                odom_positions_.clear();
                carried_m_ = 0.;
              }
              record_position(stamp, position);
              return;
            }
            if (pgo_.observe_motion(ok)) {
              // Wait for the next consistent graph before authorizing navigation.
              status_.state=Localization::STATE_UNINITIALIZED;
              status_.reason="Recovered odometry, awaiting a fresh keyframe";
              status_pub_->publish(Status{});
            }
          });
    }
    if (localization_) {
      alignment_ = create_subscription<Localization>("/relnav/map_alignment", qos,
          [this](Localization::ConstSharedPtr msg) {
            std::lock_guard<std::mutex> lock(tf_mutex_);
            if (motion_.degraded() || stream_expired()) return;
            const auto exposure = rclcpp::Time(msg->header.stamp).nanoseconds();
            const auto strong = rclcpp::Time(msg->last_alignment_stamp).nanoseconds();
            if (exposure < revalidate_since_ns_ ||
                (msg->valid && strong && strong < revalidate_since_ns_)) return;
            const auto& previous = pending_ ? *pending_ : status_;
            if (!accepts_alignment(previous, *msg)) {
              // A newer failed handover revokes motion, but cannot select a floor.
              if (!msg->valid && msg->session_id==previous.session_id &&
                  msg->map_version==previous.map_version &&
                  rclcpp::Time(msg->header.stamp)>rclcpp::Time(previous.header.stamp)) {
                pending_.reset();
                status_.valid=false;
                status_.state=Localization::STATE_LOST;
                status_.header.stamp=msg->header.stamp;
                status_.reason=msg->reason;
              }
              return;
            }
            if (!msg->valid || msg->state != Localization::STATE_TRACKING) {
              pending_.reset();
              status_ = *msg;
              status_.valid = false;
              return;
            }
            const auto& t = msg->t_map_odom.translation;
            const auto& q = msg->t_map_odom.rotation;
            Eigen::Quaterniond rotation(q.w, q.x, q.y, q.z);
            if (!Eigen::Vector3d(t.x, t.y, t.z).allFinite() ||
                !std::isfinite(rotation.norm()) || rotation.norm() == 0) {
              pending_.reset();
              status_ = *msg;
              status_.valid = false;
              status_.state = Localization::STATE_LOST;
              status_.reason = "Invalid map alignment";
              return;
            }
            pending_ = *msg;
            if (!pending_->last_alignment_stamp.sec && !pending_->last_alignment_stamp.nanosec) {
              pending_->last_alignment_stamp = pending_->header.stamp;
            }
            pending_->t_map_odom.rotation = tf2::toMsg(rotation.normalized());
          });
    } else {
      graph_pub_ = create_publisher<Graph>("/hydra/backend/pose_graph", 10);
      camera_pub_ = create_publisher<Cameras>("/relnav/pgo/camera_poses", 10);
      raw_.subscribe(this, "/relnav/pgo/pose_graph_raw");
      info_.subscribe(this, "/relnav/pgo/keyframe_info");
      sync_ = std::make_unique<message_filters::Synchronizer<Exact>>(Exact(100), raw_, info_);
      sync_->registerCallback(std::bind(&TrajectoryPgoComponent::update, this,
                                       std::placeholders::_1, std::placeholders::_2));
    }
    tf_thread_ = std::thread([this] { broadcast(); });
  }

  ~TrajectoryPgoComponent() override {
    running_ = false;
    tf_thread_.join();
  }

 private:
  // Called with tf_mutex_ held. Use ROS time for sensor liveness, including
  // bag replay. The 30 Hz broadcaster checks gaps even with no RGB-D callbacks.
  bool stream_expired() const {
    const auto stamp = motion_.last_stamp_ns();
    return stamp > 0 && now().nanoseconds() - stamp > 500000000LL;
  }

  void revoke_motion(const char* reason) {
    pending_.reset();
    status_.valid = false;
    status_.state = Localization::STATE_VIO_DEGRADED;
    status_.reason = reason;
    status_.header.stamp = rclcpp::Time(motion_.last_stamp_ns());
  }

  void record_position(int64_t stamp_ns, const Eigen::Vector3d& position) {
    odom_positions_[stamp_ns] = position;
    // Keep the entire propagation path since the last strong observation.
    // Compact stationary samples to avoid unbounded history while dwelling.
    auto last = std::prev(odom_positions_.end());
    if (odom_positions_.size()>2) {
      auto mid=std::prev(last), before=std::prev(mid);
      if ((mid->second-before->second).head<2>().norm()<.01 &&
          (last->second-before->second).head<2>().norm()<.01) odom_positions_.erase(mid);
    }
    const auto strong = rclcpp::Time(status_.last_alignment_stamp).nanoseconds();
    const auto first = odom_positions_.lower_bound(status_.valid && strong ? strong :
                                                  odom_positions_.rbegin()->first - 5000000000LL);
    if (first != odom_positions_.begin()) odom_positions_.erase(odom_positions_.begin(), std::prev(first));
    // Preserve accumulated motion even when a long dwell fills the buffer.
    while (odom_positions_.size()>4096) {
      auto a=odom_positions_.begin(), b=std::next(a);
      if ((a->second-b->second).head<2>().norm()<.05) odom_positions_.erase(b);
      else {
        carried_m_ += (a->second-b->second).head<2>().norm();
        odom_positions_.erase(a);
      }
    }
  }

  void broadcast() {
    // The transform listener spins separately. A busy solver must never stall TF.
    rclcpp::WallRate rate(30);
    int64_t last_stamp_ns = -1;
    int64_t last_odom_ns = -1;
    while (running_ && rclcpp::ok()) {
      geometry_msgs::msg::TransformStamped latest;
      bool has_odom = false;
      try {
        latest = buffer_.lookupTransform(odom_frame_id_, base_frame_id_, tf2::TimePointZero);
        has_odom = true;
      } catch (const tf2::TransformException& e) {
        RCLCPP_DEBUG(get_logger(), "%s", e.what());
      }
      {
        std::lock_guard<std::mutex> lock(tf_mutex_);
        const rclcpp::Time stamp(latest.header.stamp);
        if (localization_ && stream_expired()) revoke_motion("Odometry stream expired");
        if (has_odom && stamp.nanoseconds() > last_odom_ns) {
          const auto& p = latest.transform.translation;
          last_odom_ns = stamp.nanoseconds();
          // Prefer the checked stream. Do not mix a rejected TF position into
          // the distance budget. TF-only fixtures have no odometry publisher.
          if (!localization_) status_.header.stamp = latest.header.stamp;
          else if (!motion_.last_stamp_ns()) record_position(last_odom_ns, {p.x, p.y, p.z});
        }
        // Only an alignment applied at an actual odometry stamp can authorize motion.
        if (pending_ && has_odom && stamp.nanoseconds() > last_stamp_ns &&
            stamp >= rclcpp::Time(pending_->header.stamp)) {
          if (rclcpp::Time(pending_->last_alignment_stamp) != rclcpp::Time(status_.last_alignment_stamp))
            carried_m_=0;
          status_ = std::move(*pending_);
          pending_.reset();
          correction_ = status_.t_map_odom;
        }
        const rclcpp::Time align_stamp =
            (status_.last_alignment_stamp.sec || status_.last_alignment_stamp.nanosec)
                ? rclcpp::Time(status_.last_alignment_stamp)
                : rclcpp::Time(status_.header.stamp);
        const double budget = last_stair_ns_ >= align_stamp.nanoseconds() && last_stair_ns_ > 0 ?
            stair_m_ : (outdoor_ ? outdoor_m_ : indoor_m_);
        const double distance = localization_ && status_.valid
            ? carried_m_ + alignment_path_m(odom_positions_, align_stamp.nanoseconds(), last_odom_ns) : 0.0;
        if (localization_ && status_.valid &&
            (distance > budget || !std::isfinite(status_.xy_uncertainty_m) || status_.xy_uncertainty_m > .35f)) {
          status_.valid = false;
          status_.state = Localization::STATE_LOST;
          status_.reason = "Alignment expired";
        }
        if (has_odom && stamp.nanoseconds() > last_stamp_ns) {
          if (!localization_ || (status_.valid && stamp >= align_stamp)) {
            geometry_msgs::msg::TransformStamped msg;
            msg.header.frame_id = map_frame_id_;
            msg.child_frame_id = odom_frame_id_;
            msg.header.stamp = latest.header.stamp;
            msg.transform = correction_;
            broadcaster_.sendTransform(msg);
            last_stamp_ns = stamp.nanoseconds();
          }
        }
        const auto applied = make_heartbeat_status(
            status_, localization_, has_odom, latest.header.stamp, last_stamp_ns >= 0,
            distance, now(), budget);
        heartbeat_->publish(applied);
        if (localization_) {
          Status degraded;
          degraded.data = applied.state == Localization::STATE_VIO_DEGRADED;
          status_pub_->publish(degraded);
        }
      }
      rate.sleep();
    }
  }

  void update(const Graph::ConstSharedPtr& graph, const Info::ConstSharedPtr& info) {
    if (graph->nodes.empty()) throw std::invalid_argument("Missing keyframe node");
    if (!has_extrinsics_ && !info->header.frame_id.empty()) {
      try {
        const auto tf = buffer_.lookupTransform(
            base_frame_id_, info->header.frame_id, tf2::TimePointZero,
            tf2::durationFromSec(tf_lookup_timeout_s_));
        base_T_camera_ = tf2::transformToEigen(tf);
        has_extrinsics_ = true;
      } catch (const tf2::TransformException& ex) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                             "Waiting for static camera extrinsics (%s <- %s): %s",
                             base_frame_id_.c_str(), info->header.frame_id.c_str(), ex.what());
      }
    }
    pgo_.append(*graph, *info);
    Status status;
    status.data = pgo_.degraded();
    {
      std::lock_guard<std::mutex> lock(tf_mutex_);
      status_.valid = !status.data;
      status_.state = status.data ? Localization::STATE_VIO_DEGRADED : Localization::STATE_TRACKING;
      status_.reason = status.data ? "VIO velocity jump" : "";
      if (status_.valid) {
        const Eigen::Isometry3d T(pgo_.correction().matrix());
        correction_ = tf2::eigenToTransform(T).transform;
        status_.t_map_odom = correction_;
      }
    }
    status_pub_->publish(status);
    if (status.data) {
      RCLCPP_ERROR_ONCE(get_logger(), "VIO sustained/catastrophic velocity jump: frozen map correction");
      return;
    }
    graph_pub_->publish(pgo_.graph());
    if (has_extrinsics_) {
      Cameras cameras;
      cameras.header = pgo_.graph().header;
      cameras.poses.reserve(pgo_.graph().nodes.size());
      for (const auto& node : pgo_.graph().nodes) {
        Eigen::Isometry3d pose;
        tf2::fromMsg(node.pose, pose);
        cameras.poses.push_back(tf2::toMsg(pose * base_T_camera_));
      }
      camera_pub_->publish(cameras);
    }
    if (pgo_.solve_ms() > 0) {
      RCLCPP_INFO(get_logger(), "PGO nodes=%zu solve_ms=%.3f jump_m=%.4f yaw_rad=%.4f",
                  pgo_.graph().nodes.size(), pgo_.solve_ms(), pgo_.jump_m(), pgo_.jump_yaw_rad());
    }
  }

  std::string map_frame_id_;
  std::string odom_frame_id_;
  std::string base_frame_id_;
  double tf_lookup_timeout_s_{0.5};
  TrajectoryPgo pgo_;
  tf2_ros::Buffer buffer_;
  tf2_ros::TransformListener listener_;
  tf2_ros::TransformBroadcaster broadcaster_;
  Eigen::Isometry3d base_T_camera_{Eigen::Isometry3d::Identity()};
  bool has_extrinsics_{false};
  using Terrain = relnav_msgs::msg::TerrainStatus;
  rclcpp::Subscription<Terrain>::SharedPtr terrain_;
  double indoor_m_, stair_m_, outdoor_m_, max_speed_, carried_m_{0};
  int64_t last_stair_ns_{}, revalidate_since_ns_{};
  relnav_msgs::OdometryHealth motion_;
  bool outdoor_{};
  bool localization_ = false;
  Localization status_;
  std::optional<Localization> pending_;
  std::map<int64_t, Eigen::Vector3d> odom_positions_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odometry_;
  rclcpp::Publisher<Localization>::SharedPtr heartbeat_;
  rclcpp::Subscription<Localization>::SharedPtr alignment_;
  std::mutex tf_mutex_;
  geometry_msgs::msg::Transform correction_ = tf2::eigenToTransform(Eigen::Isometry3d::Identity()).transform;
  rclcpp::Publisher<Graph>::SharedPtr graph_pub_;
  rclcpp::Publisher<Cameras>::SharedPtr camera_pub_;
  rclcpp::Publisher<Status>::SharedPtr status_pub_;
  message_filters::Subscriber<Graph> raw_;
  message_filters::Subscriber<Info> info_;
  std::unique_ptr<message_filters::Synchronizer<Exact>> sync_;
  std::atomic<bool> running_{true};
  std::thread tf_thread_;
};
}  // namespace relnav_pgo

RCLCPP_COMPONENTS_REGISTER_NODE(relnav_pgo::TrajectoryPgoComponent)
