#include "dsg_reasoner_bridge/keyframe_store.hpp"
#include <cmath>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace dsg_reasoner_bridge {
namespace {
constexpr uint16_t kFarFreeSpaceSentinel = 12000;  // 6.0 m: open ray >= 5.5 m max range
}  // namespace

void KeyframeStore::insert(int64_t stamp_ns, const Eigen::Isometry3d& odom_T_base,
                           const cv::Mat& rgb, const cv::Mat& depth_m, const cv::Mat& labels,
                           bool skip_tsdf) {
  auto frame = std::make_shared<CompressedKeyframe>();
  frame->stamp_ns = stamp_ns;
  frame->skip_tsdf = skip_tsdf;
  frame->odom_T_base = odom_T_base;
  cv::Mat bgr;
  cv::cvtColor(rgb, bgr, cv::COLOR_RGB2BGR);
  cv::Mat quantized(depth_m.rows, depth_m.cols, CV_16UC1);
  for (int r = 0; r < depth_m.rows; ++r) {
    const float* src = depth_m.ptr<float>(r);
    uint16_t* dst = quantized.ptr<uint16_t>(r);
    for (int c = 0; c < depth_m.cols; ++c) {
      const float z = src[c];
      if (std::isnan(z) || z <= 0.25f) {
        dst[c] = 0;
      } else if (std::isinf(z) || z >= 5.5f) {
        dst[c] = kFarFreeSpaceSentinel;
      } else {
        dst[c] = static_cast<uint16_t>(std::lround(z * 2000.0f));
      }
    }
  }
  if (!cv::imencode(".jpg", bgr, frame->rgb_jpeg, {cv::IMWRITE_JPEG_QUALITY, 90}) ||
      !cv::imencode(".png", quantized, frame->depth_png) ||
      !cv::imencode(".png", labels, frame->label_png)) {
    throw std::runtime_error("Keyframe compression failed");
  }
  frames_.push_back(std::move(frame));
}

cv::Mat CompressedKeyframe::depth_m() const {
  cv::Mat depth;
  cv::imdecode(depth_png, cv::IMREAD_UNCHANGED).convertTo(depth, CV_32F, 0.0005);
  return depth;
}

void CompressedKeyframe::decode(cv::Mat& rgb, cv::Mat& depth, cv::Mat& labels) const {
  cv::cvtColor(cv::imdecode(rgb_jpeg, cv::IMREAD_COLOR), rgb, cv::COLOR_BGR2RGB);
  depth = depth_m();
  labels = cv::imdecode(label_png, cv::IMREAD_UNCHANGED);
}
}  // namespace dsg_reasoner_bridge
