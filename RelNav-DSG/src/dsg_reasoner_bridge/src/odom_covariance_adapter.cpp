#include "dsg_reasoner_bridge/odom_covariance_adapter.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <rclcpp/time.hpp>

namespace dsg_reasoner_bridge {
void OdomCovarianceAdapter::discardBefore(int64_t stamp_ns) {
  // A stationary camera may not generate a keyframe for hours. Keep its latest posterior.
  const auto next = samples_.upper_bound(stamp_ns);
  if (next != samples_.begin()) samples_.erase(samples_.begin(), std::prev(next));
}

void OdomCovarianceAdapter::push(const nav_msgs::msg::Odometry& msg) {
  samples_[rclcpp::Time(msg.header.stamp).nanoseconds()] =
      Eigen::Map<const Matrix>(msg.pose.covariance.data());
}

OdomCovarianceAdapter::Matrix OdomCovarianceAdapter::advance(
    int64_t stamp_ns, const Eigen::Isometry3d& pose, int features,
    double max_speed_mps, bool& velocity_jump) {
  // Last posterior at or before exposure. Never use a future covariance.
  std::optional<Matrix> current;
  auto next = samples_.upper_bound(stamp_ns);
  if (next != samples_.begin()) {
    current = std::prev(next)->second;
    samples_.erase(samples_.begin(), next);
  }
  Matrix cov = Matrix::Zero();
  velocity_jump = false;
  if (previous_time_) {
    const auto delta = previous_pose_.inverse() * pose;
    const double distance = delta.translation().norm();
    const double yaw = std::atan2(delta.linear()(1, 0), delta.linear()(0, 0));
    const double scale = std::clamp(250.0 / std::max(features, 15), 1.0, 16.0);
    const double var_t = (0.008 * 0.008 + std::pow(0.025 * distance, 2)) * scale;
    const double var_yaw = (0.003 * 0.003 + std::pow(0.035 * yaw, 2)) * scale;
    cov.diagonal() << var_t, var_t, var_t, 0.005 * 0.005, 0.005 * 0.005, var_yaw;
    if (current && previous_cov_) {
      // Propagate previous marginal [p_odom, theta_odom] covariance across rigid step dp = p_j - p_i
      // so accumulated heading uncertainty is not double-counted as local step translation noise.
      const Eigen::Vector3d dp = pose.translation() - previous_pose_.translation();
      Matrix F = Matrix::Identity();
      F(0, 4) = dp.z();
      F(0, 5) = -dp.y();
      F(1, 3) = -dp.z();
      F(1, 5) = dp.x();
      F(2, 3) = dp.y();
      F(2, 4) = -dp.x();
      const Matrix propagated = F * (*previous_cov_) * F.transpose();
      Eigen::SelfAdjointEigenSolver<Matrix> eig(*current - propagated);
      Matrix axes = Matrix::Zero();
      axes.topLeftCorner<3, 3>() = axes.bottomRightCorner<3, 3>() = pose.linear().transpose();
      const Matrix local = axes * eig.eigenvectors();
      cov += local * eig.eigenvalues().cwiseMax(0.0).asDiagonal() * local.transpose();
    }
    velocity_jump = distance > max_speed_mps * (stamp_ns - *previous_time_) * 1e-9;
    if (velocity_jump) cov *= 1e4;
  }
  previous_time_ = stamp_ns;
  previous_cov_ = current;
  previous_pose_ = pose;
  return cov;
}
}  // namespace dsg_reasoner_bridge
