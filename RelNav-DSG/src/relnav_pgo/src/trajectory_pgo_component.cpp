#include "trajectory_pgo.hpp"

#include <geometry_msgs/msg/pose_array.hpp>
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
  if (incoming.session_id != current.session_id || incoming.map_version != current.map_version ||
      incoming.floor_id != current.floor_id) return false;
  const rclcpp::Time cur_align =
      (current.last_alignment_stamp.sec || current.last_alignment_stamp.nanosec)
          ? rclcpp::Time(current.last_alignment_stamp)
          : rclcpp::Time(current.header.stamp);
  const rclcpp::Time in_align =
      (incoming.last_alignment_stamp.sec || incoming.last_alignment_stamp.nanosec)
          ? rclcpp::Time(incoming.last_alignment_stamp)
          : rclcpp::Time(incoming.header.stamp);
  if (in_align < cur_align || rclcpp::Time(incoming.header.stamp) < rclcpp::Time(current.header.stamp)) {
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
                                   const rclcpp::Time& current_time) {
  if (localization_mode && status.valid) {
    const rclcpp::Time align_time =
        (status.last_alignment_stamp.sec || status.last_alignment_stamp.nanosec)
            ? rclcpp::Time(status.last_alignment_stamp)
            : rclcpp::Time(status.header.stamp);
    if (distance_since_alignment_m > 3.0 || (current_time - align_time).seconds() > 5.0) {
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
    if (localization_) {
      // Record the synchronized odom_base stream, including samples between
      // broadcast ticks and those received before an alignment is applied.
      odometry_ = create_subscription<nav_msgs::msg::Odometry>(
          "/ov_msckf/odom_base", rclcpp::SensorDataQoS().keep_last(256),
          [this](nav_msgs::msg::Odometry::ConstSharedPtr msg) {
            if (msg->header.frame_id != odom_frame_id_ || msg->child_frame_id != base_frame_id_) return;
            const auto& p = msg->pose.pose.position;
            std::lock_guard<std::mutex> lock(tf_mutex_);
            record_position(rclcpp::Time(msg->header.stamp).nanoseconds(), {p.x, p.y, p.z});
          });
      alignment_ = create_subscription<Localization>("/relnav/map_alignment", qos,
          [this](Localization::ConstSharedPtr msg) {
            std::lock_guard<std::mutex> lock(tf_mutex_);
            if (!accepts_alignment(pending_ ? *pending_ : status_, *msg)) return;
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
  void record_position(int64_t stamp_ns, const Eigen::Vector3d& position) {
    odom_positions_[stamp_ns] = position;
    // Keep the predecessor needed to interpolate the 5 s boundary.
    const auto first = odom_positions_.lower_bound(odom_positions_.rbegin()->first - 5000000000LL);
    if (first != odom_positions_.begin()) odom_positions_.erase(odom_positions_.begin(), std::prev(first));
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
        if (has_odom && stamp.nanoseconds() > last_odom_ns) {
          const auto& p = latest.transform.translation;
          last_odom_ns = stamp.nanoseconds();
          if (localization_) record_position(last_odom_ns, {p.x, p.y, p.z});
          else status_.header.stamp = latest.header.stamp;
        }
        // Only an alignment applied at an actual odometry stamp can authorize motion.
        if (pending_ && has_odom && stamp.nanoseconds() > last_stamp_ns &&
            stamp >= rclcpp::Time(pending_->header.stamp)) {
          status_ = std::move(*pending_);
          pending_.reset();
          correction_ = status_.t_map_odom;
        }
        const rclcpp::Time align_stamp =
            (status_.last_alignment_stamp.sec || status_.last_alignment_stamp.nanosec)
                ? rclcpp::Time(status_.last_alignment_stamp)
                : rclcpp::Time(status_.header.stamp);
        const double distance = localization_ && status_.valid
            ? alignment_path_m(odom_positions_, align_stamp.nanoseconds(), last_odom_ns) : 0.0;
        if (localization_ && status_.valid &&
            (distance > 3.0 || (now() - align_stamp).seconds() > 5.0)) {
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
            distance, now());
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
