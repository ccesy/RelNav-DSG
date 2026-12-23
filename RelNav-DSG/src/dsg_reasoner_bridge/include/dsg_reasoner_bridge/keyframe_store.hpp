#pragma once
#include <Eigen/Geometry>
#include <opencv2/core.hpp>
#include <memory>
#include <filesystem>
#include <future>
#include <vector>

namespace dsg_reasoner_bridge {
struct CompressedKeyframe {
  int64_t stamp_ns;
  bool skip_tsdf = false;
  Eigen::Isometry3d odom_T_base;
  std::vector<uchar> rgb_jpeg, depth_png, label_png;
  std::vector<uchar> far_finite;
  std::vector<float> far_depth_m;  // finite rays, in sentinel scan order
  std::filesystem::path archive;
  void write(const std::filesystem::path& path) const;
  static std::shared_ptr<CompressedKeyframe> read(const std::filesystem::path& path);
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
  // Update the current, unsealed group without changing PGO snapshots.
  void attachLabels(int64_t stamp_ns, const cv::Mat& labels);
  void set_archive(const std::filesystem::path& path);
  void flush();
  size_t pending_size() const { return pending_.size(); }
  const Snapshot& frames() const { return frames_; }

 private:
  std::filesystem::path archive_;
  void finish_writer();
  void seal_latest();
  std::future<void> writer_;
  size_t writing_index_{0};
  Snapshot frames_;
  Snapshot pending_;
};
}  // namespace dsg_reasoner_bridge
