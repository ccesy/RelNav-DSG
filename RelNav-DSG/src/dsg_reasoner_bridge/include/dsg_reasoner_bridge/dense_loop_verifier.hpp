#pragma once
#include <Eigen/Geometry>
#include <opencv2/core.hpp>

namespace dsg_reasoner_bridge {
struct DenseLoop {
  bool accepted = false;
  double overlap = 0.0;
  double occlusion = 0.0;
  double rmse_m = 0.0;
  Eigen::Isometry3d previous_T_current;
  Eigen::Matrix<double, 6, 6> covariance_ros;
};

DenseLoop verify_dense_loop(const cv::Mat& previous, const cv::Mat& current,
                            const cv::Matx33d& intrinsics,
                            const Eigen::Isometry3d& previous_T_current_cam,
                            const Eigen::Isometry3d& base_T_camera);
}  // namespace dsg_reasoner_bridge
