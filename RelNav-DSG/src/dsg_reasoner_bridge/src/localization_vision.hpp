#pragma once

#include <opencv2/core.hpp>
#include <memory>
#include <string>
#include <vector>

namespace dsg_reasoner_bridge {
class StaticTrtPlan;
class SaladTrtExtractor {
 public:
  SaladTrtExtractor(const std::string& dino_path, const std::string& salad_path);
  ~SaladTrtExtractor();
  std::vector<float> extract(const cv::Mat& rgb, int64_t stamp_ns);
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class AirslamPlnetTrt {
 public:
  explicit AirslamPlnetTrt(const std::string& path);
  ~AirslamPlnetTrt();
  void detect(const cv::Mat& gray, std::vector<cv::KeyPoint>& points, cv::Mat& descriptors);
 private:
  std::unique_ptr<StaticTrtPlan> plan_;
};

// PLNet encodes point descriptors and the two endpoint descriptors of each line.
// Reserve one channel to exclude impossible point-to-line matches and verify unoriented pairs.
std::vector<cv::DMatch> local_matches(const cv::Mat& reference, const cv::Mat& query);
// Keep a line only when its two matched endpoints survive RANSAC and the
// projected reference segment is collinear with the measured image segment.
cv::Mat verify_line_inliers(const cv::Mat& descriptors, const std::vector<int>& rows,
    const std::vector<cv::Point3f>& world, const std::vector<cv::Point2f>& measured,
    const cv::Matx33d& K, const cv::Mat& rvec, const cv::Mat& tvec,
    const cv::Mat& inliers, double tolerance);
}  // namespace dsg_reasoner_bridge
