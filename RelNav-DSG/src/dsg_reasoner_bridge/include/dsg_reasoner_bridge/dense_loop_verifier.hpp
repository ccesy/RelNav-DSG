#pragma once
#include <Eigen/Geometry>
#include <opencv2/core.hpp>
#include <vector>

namespace dsg_reasoner_bridge {
struct LoopCorrespondence {
  Eigen::Vector3d previous;
  Eigen::Vector3d current;
};

struct DenseLoop {
  bool accepted = false;
  double overlap = 0.0;
  double occlusion = 0.0;
  double rmse_m = 0.0;
  double min_normal_eigenvalue = 0.0;
  int bilateral_inliers = 0;
  bool used_visual_information = false;
  Eigen::Isometry3d previous_T_current;
  Eigen::Matrix<double, 6, 6> covariance_ros;
};

DenseLoop verify_dense_loop(const cv::Mat& previous, const cv::Mat& current,
                            const cv::Matx33d& intrinsics,
                            const Eigen::Isometry3d& previous_T_current_cam,
                            const Eigen::Isometry3d& base_T_camera);

DenseLoop verify_dense_loop(const cv::Mat& previous, const cv::Mat& current,
                            const cv::Matx33d& intrinsics,
                            const Eigen::Isometry3d& previous_T_current_cam,
                            const Eigen::Isometry3d& base_T_camera,
                            const std::vector<LoopCorrespondence>& inliers,
                            int min_inliers);
// Sparse-only candidates carry overlap=0 so PGO must verify a second exposure.
DenseLoop verify_stereo_loop(const cv::Matx33d& intrinsics,
                             const Eigen::Isometry3d& previous_T_current_cam,
                             const Eigen::Isometry3d& base_T_camera,
                             const std::vector<LoopCorrespondence>& inliers,
                             int min_inliers);
}  // namespace dsg_reasoner_bridge
