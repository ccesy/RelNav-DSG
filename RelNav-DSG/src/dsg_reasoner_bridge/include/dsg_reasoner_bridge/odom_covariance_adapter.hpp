#pragma once
#include <Eigen/Geometry>
#include <nav_msgs/msg/odometry.hpp>
#include <map>
#include <optional>

namespace dsg_reasoner_bridge {
class OdomCovarianceAdapter {
 public:
  using Matrix = Eigen::Matrix<double, 6, 6>;
  void discardBefore(int64_t stamp_ns);
  void push(const nav_msgs::msg::Odometry& msg);
  // Called once per keyframe, including the anchor. ROS order [t, r], local axes.
  Matrix advance(int64_t stamp_ns, const Eigen::Isometry3d& odom_T_base,
                 int features, double max_speed_mps, bool& velocity_jump);

 private:
  std::map<int64_t, Matrix> samples_;
  std::optional<Matrix> previous_cov_;
  Eigen::Isometry3d previous_pose_;
  std::optional<int64_t> previous_time_;
};
}  // namespace dsg_reasoner_bridge
