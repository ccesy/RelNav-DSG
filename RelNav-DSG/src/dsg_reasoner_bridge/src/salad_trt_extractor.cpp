#include "localization_vision.hpp"
#include "static_trt_plan.hpp"
#include <trt_semseg_ros/shared_dinov2_trt_engine.hpp>

namespace dsg_reasoner_bridge {
struct SaladTrtExtractor::Impl {
  std::shared_ptr<relnav_vision::SharedDinoV2TrtEngine> backbone;
  StaticTrtPlan head;
  Impl(const std::string& dino, const std::string& salad)
      : backbone(relnav_vision::shared_dino_engine(dino)),
        head(salad, {{"cls_token", 384}, {"patch_tokens", 256 * 384}}, {"descriptor"}) {}
};
SaladTrtExtractor::SaladTrtExtractor(const std::string& dino, const std::string& salad)
    : impl_(std::make_unique<Impl>(dino, salad)) {}
SaladTrtExtractor::~SaladTrtExtractor() = default;

std::vector<float> SaladTrtExtractor::extract(const cv::Mat& rgb, int64_t stamp_ns) {
  if (rgb.type() != CV_8UC3) throw std::invalid_argument("Expected RGB8");
  const auto f = impl_->backbone->encode_frame(stamp_ns, rgb.data, rgb.cols, rgb.rows, rgb.step, false);
  auto& head = impl_->head;
  if (f.patch_tokens.size() != head.tensor("patch_tokens").size()) throw std::runtime_error("Invalid DINOv2 tokens");
  std::copy(f.cls_token.begin(), f.cls_token.end(), head.tensor("cls_token").begin());
  head.tensor("patch_tokens") = f.patch_tokens;
  // The SALAD plan includes the trained projections and optimal-transport aggregation.
  head.run();
  auto result = head.tensor("descriptor");
  const double norm = cv::norm(result);
  if (!std::isfinite(norm) || norm < 1e-8) throw std::runtime_error("Invalid SALAD descriptor");
  for (auto& x : result) x /= norm;
  return result;
}
}  // namespace dsg_reasoner_bridge
