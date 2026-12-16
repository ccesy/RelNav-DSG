#pragma once
#include <Eigen/Geometry>
#include <opencv2/core.hpp>
#include <memory>
#include <vector>

namespace dsg_reasoner_bridge {
struct CompressedKeyframe {
  int64_t stamp_ns;
  bool skip_tsdf = false;
  Eigen::Isometry3d odom_T_base;
  std::vector<uchar> rgb_jpeg, depth_png, label_png;
  std::vector<float> far_depth_m;
  std::vector<std::shared_ptr<const CompressedKeyframe>> mapping_before;
  cv::Mat depth_m() const;
  void decode(cv::Mat& rgb, cv::Mat& depth, cv::Mat& labels) const;
};

class KeyframeStore {
 public:
  using Snapshot = std::vector<std::shared_ptr<const CompressedKeyframe>>;
  void insert(int64_t stamp_ns, const Eigen::Isometry3d& odom_T_base,
              const cv::Mat& rgb, const cv::Mat& depth_m, const cv::Mat& labels,
              bool skip_tsdf = false);
  void insertMappingFrame(int64_t stamp_ns, const Eigen::Isometry3d& odom_T_base,
                          const cv::Mat& rgb, const cv::Mat& depth_m, const cv::Mat& labels);
  const Snapshot& frames() const { return frames_; }

 private:
  Snapshot frames_;
  Snapshot pending_;
};
}  // namespace dsg_reasoner_bridge
