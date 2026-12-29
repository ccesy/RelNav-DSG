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
  // nav_msgs stores [x,y,z,roll,pitch,yaw] row-major. Reject malformed posteriors
  // before eigendecomposition. An explicit zero sample retains the stereo floor.
  using RosCov = Eigen::Matrix<double, 6, 6, Eigen::RowMajor>;
  const Eigen::Map<const RosCov> cov(msg.pose.covariance.data());
  if (!cov.allFinite() || cov.diagonal().minCoeff() < 0.0) return;
  samples_[rclcpp::Time(msg.header.stamp).nanoseconds()] = 0.5 * (cov + cov.transpose());
  // Bound memory even if depth, segmentation or TF is unavailable for hours.
  while (samples_.size() > 256) samples_.erase(samples_.begin());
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
    // An unavailable cuVSLAM posterior is encoded as zero. A missing sample is not a frontend switch.
    const bool stereo = current && current->isZero(0.0);
    // Low ORB counts also occur on accurately tracked turns in Habitat.
    // Bound their variance multiplier separately from the VIO posterior model.
    const double scale = std::clamp(250.0 / std::max(features, 15), 1.0, stereo ? 3.0 : 16.0);
    const double trans_floor = stereo ? 0.004 : 0.008;
    const double yaw_floor = stereo ? 0.0015 : 0.003;
    const double trans_ratio = stereo ? 0.12 : 0.025;
    const double yaw_ratio = stereo ? 0.045 : 0.035;
    const double yaw_per_m = stereo ? 0.01 : 0.0;
    const double var_t = (trans_floor * trans_floor + std::pow(trans_ratio * distance, 2)) * scale;
    const double var_yaw = (yaw_floor * yaw_floor + std::pow(yaw_ratio * yaw, 2) +
                            std::pow(yaw_per_m * distance, 2)) * scale;
    cov.diagonal() << var_t, var_t, var_t, 0.005 * 0.005, 0.005 * 0.005, var_yaw;
    if (current && !stereo && previous_cov_ && !previous_cov_->isZero(0.0)) {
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
