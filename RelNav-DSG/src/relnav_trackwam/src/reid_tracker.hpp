#pragma once
#include "trackwam_trt_engine.hpp"
#include <opencv2/video/tracking.hpp>
#include <optional>

namespace relnav_trackwam {
// The first descriptor is immutable. A high score against the moving average
// cannot validate an observation that lost contact with the initial identity.
struct Prototype {
  Descriptor initial{}, ema{};
  void bind(const Descriptor& d) { initial = ema = d; }
  float score(const Descriptor& d) const;
  void adapt(const Descriptor& d, float runner_up);
};

cv::Mat masked_crop(const cv::Mat& rgb, const cv::Mat& mask, const cv::Rect& box);
// Median pixel/depth for the observed body. Foot support is optional because
// the bottom of a box can be clipped or its depth can be invalid.
struct PersonDepth {
  cv::Point3d body;  // (u, v, optical depth in metres)
  std::optional<cv::Point3d> foot;
};
std::optional<PersonDepth> person_depth(const cv::Mat& depth, const cv::Mat& mask, const cv::Rect& box);
std::optional<double> median_depth(const cv::Mat& depth, const cv::Mat& mask, const cv::Rect& box);

// Velocities must be estimated in odom so robot motion does not become
// apparent pedestrian motion. A single observation cannot justify a lead.
class TargetMotion {
 public:
  bool observe(int64_t timestamp_ns, cv::Point2d point);
  cv::Point2d velocity() const;
  void reset() { samples_.clear(); }
 private:
  struct Sample { int64_t stamp; cv::Point2d p; };
  std::deque<Sample> samples_;
};

// Lightweight, single-bound-ID ByteTrack-style baseline. The first pass
// associates high-confidence boxes. A second pass may maintain an existing
// track with a low-confidence detection only under motion and IoU agreement.
struct TrackObservation {
  cv::Rect box;
  float detector, identity;
  cv::Point2d odom;
};
class ModularTracker {
 public:
  static constexpr int64_t kDepthTimeoutNs = 1'500'000'000LL;
  bool update(int64_t stamp_ns, const std::vector<TrackObservation>& observations);
  Prediction predict(int64_t stamp_ns, Pose2 base, double standoff,
                     double horizon_s=1.2, double speed_mps=.8) const;
  bool initialized() const { return last_ != 0; }
  int64_t last_measurement_ns() const { return last_; }
  // Repeated predictions may never extend the RGB-only depth grace period.
  bool can_predict_depth_gap(int64_t ns) const {
    return initialized() && ns >= last_ && ns - last_ <= kDepthTimeoutNs;
  }
  cv::Point2d velocity() const;
  void reset() { last_ = predicted_ = 0; box_ = {}; }
 private:
  cv::KalmanFilter filter_;
  int64_t last_{}, predicted_{};
  cv::Rect box_;
};
}  // namespace relnav_trackwam
