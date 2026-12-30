#pragma once
#include "dsg_reasoner_bridge/global_tsdf_dsg_rebuilder.hpp"

#include <geometry_msgs/msg/pose_array.hpp>
#include <hydra_msgs/msg/dsg_update.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <atomic>
#include <condition_variable>
#include <thread>

namespace dsg_reasoner_bridge {
namespace detail {
void record_integrated_poses(Trajectory& baked, const Trajectory& poses, bool reset);
bool matches_integrated_poses(const Trajectory& baked, const Trajectory& poses);
bool needs_reintegration(const Trajectory& baked, const Trajectory& poses);
}  // namespace detail

class MapCorrector {
 public:
  MapCorrector(rclcpp::Node& node, KeyframeStore& store,
               const sensor_msgs::msg::CameraInfo& camera_info,
               const Eigen::Isometry3d& base_T_camera, const bool& degraded);
  ~MapCorrector();
  Eigen::Vector3d keyframePositionMap(size_t key, const Eigen::Isometry3d& odom_T_base) const;
  bool latestSnapshot(Trajectory& poses_out, spark_dsg::DynamicSceneGraph::Ptr& dsg_out,
                      RegionGraphs& graphs_out) const;
  bool enabled() const noexcept { return !config_path_.empty(); }
  bool isGlobalActive() const noexcept { return global_active_.load(std::memory_order_relaxed); }

 private:
  using Cameras = geometry_msgs::msg::PoseArray;
  using Update = hydra_msgs::msg::DsgUpdate;
  using Trigger = std_srvs::srv::Trigger;
  using Request = std::shared_ptr<rmw_request_id_t>;
  void on_trajectory(const Cameras& msg);
  void on_online_graph(Update::ConstSharedPtr graph);
  void run();

  rclcpp::Logger logger_;
  KeyframeStore& store_;
  const sensor_msgs::msg::CameraInfo& info_;
  const Eigen::Isometry3d& base_T_camera_;
  const bool& degraded_;
  std::filesystem::path output_;
  std::string config_path_, labels_path_;
  std::string floor_;
  bool outdoor_{false};
  double height_{3.0};
  RegionGraphs latest_regions_;
  rclcpp::Publisher<Update>::SharedPtr publisher_;
  rclcpp::Subscription<Update>::SharedPtr online_;
  rclcpp::Subscription<Cameras>::SharedPtr trajectory_;
  rclcpp::Service<Trigger>::SharedPtr service_;

  mutable std::mutex mutex_;
  std::condition_variable ready_;
  std::thread worker_;
  bool stop_ = false, rebuild_ = false, global_ = false, deform_ = false, dirty_ = false;
  std::atomic<bool> global_active_{false};
  uint64_t revision_ = 0, saved_revision_ = 0;
  size_t saved_size_ = 0;
  std::chrono::steady_clock::time_point last_global_extract_{};
  Update::ConstSharedPtr online_graph_;
  std::vector<Request> requests_;
  KeyframeStore::Snapshot frames_;
  Trajectory poses_;
  Trajectory baked_poses_;
  Trajectory snapshot_poses_;  // Committed with latest_dsg_ and latest_regions_ under mutex_.
  spark_dsg::DynamicSceneGraph::Ptr latest_dsg_;
  sensor_msgs::msg::CameraInfo calibration_;
  Eigen::Isometry3d extrinsics_;
};
}  // namespace dsg_reasoner_bridge
