#include "trajectory_pgo.hpp"

#include <geometry_msgs/msg/pose_array.hpp>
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

#include <thread>

namespace relnav_pgo {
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
    graph_pub_ = create_publisher<Graph>("/hydra/backend/pose_graph", 10);
    camera_pub_ = create_publisher<Cameras>("/relnav/pgo/camera_poses", 10);
    status_pub_ = create_publisher<Status>("/relnav/localization_degraded", rclcpp::QoS(1).transient_local());
    raw_.subscribe(this, "/relnav/pgo/pose_graph_raw");
    info_.subscribe(this, "/relnav/pgo/keyframe_info");
    sync_ = std::make_unique<message_filters::Synchronizer<Exact>>(Exact(100), raw_, info_);
    sync_->registerCallback(std::bind(&TrajectoryPgoComponent::update, this,
                                     std::placeholders::_1, std::placeholders::_2));
    tf_thread_ = std::thread([this] { broadcast(); });
  }

  ~TrajectoryPgoComponent() override {
    running_ = false;
    tf_thread_.join();
  }

 private:
  void broadcast() {
    // The transform listener spins separately. A busy solver must never stall TF.
    rclcpp::WallRate rate(30);
    std::string error;
    int64_t last_stamp_ns = -1;
    while (running_ && rclcpp::ok()) {
      try {
        if (buffer_.canTransform(odom_frame_id_, base_frame_id_, tf2::TimePointZero,
                                 tf2::durationFromSec(0), &error)) {
          const auto latest = buffer_.lookupTransform(odom_frame_id_, base_frame_id_, tf2::TimePointZero);
          const int64_t stamp_ns = rclcpp::Time(latest.header.stamp).nanoseconds();
          if (stamp_ns > last_stamp_ns) {
            geometry_msgs::msg::TransformStamped msg;
            msg.header.frame_id = map_frame_id_;
            msg.child_frame_id = odom_frame_id_;
            msg.header.stamp = latest.header.stamp;
            {
              std::lock_guard<std::mutex> lock(tf_mutex_);
              msg.transform = correction_;
            }
            broadcaster_.sendTransform(msg);
            last_stamp_ns = stamp_ns;
          }
        }
      } catch (const tf2::TransformException&) {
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
    status_pub_->publish(status);
    if (status.data) {
      RCLCPP_ERROR_ONCE(get_logger(), "VIO sustained/catastrophic velocity jump: frozen map correction");
      return;
    }
    {
      const Eigen::Isometry3d T(pgo_.correction().matrix());
      std::lock_guard<std::mutex> lock(tf_mutex_);
      correction_ = tf2::eigenToTransform(T).transform;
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
