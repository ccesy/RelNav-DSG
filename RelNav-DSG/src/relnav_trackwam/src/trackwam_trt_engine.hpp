#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <vector>

#include <trt_semseg_ros/shared_dinov2_trt_engine.hpp>

namespace relnav_trackwam {

inline constexpr int kTokens = 16 * 16 * 384;
using Descriptor = std::array<float, 384>;
using PolarInput = std::array<float, 4>;  // range, bearing, age and valid bit.
struct Prediction {
  std::array<float, 28> poses;   // Body-frame x, y, sin(yaw), cos(yaw).
  std::array<float, 3> target;   // log(range), cos(bearing), sin(bearing).
};

struct Window {
  std::array<const float*, 4> data;
  std::array<float, 4> times;
};

// Store only patch tokens. Slots stay valid until the next mutation of the ring.
class History {
 public:
  Window append(int64_t stamp_ns, std::vector<float> patches);
  void clear() { entries_.clear(); }
  size_t size() const { return entries_.size(); }

 private:
  struct Entry {
    int64_t stamp;
    std::vector<float> patches;
  };
  std::deque<Entry> entries_;
};

class TrackWamTrtEngine {
 public:
  explicit TrackWamTrtEngine(const std::string& path);
  ~TrackWamTrtEngine();
  Prediction infer(const Window& window, const float* tmpl, const PolarInput& uwb);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// The immutable prototype and observations use identical person-masked pooling.
Descriptor appearance(const float* patches, const cv::Mat& mask, const cv::Rect& box);
float similarity(const Descriptor& a, const Descriptor& b);
PolarInput polar(int64_t timestamp, int64_t measurement, double range, double bearing);

enum class State { Stable, Predicting, Halt };
struct Candidate {
  float score;
  bool on_ray;
};

class IdentityGate {
 public:
  State update(int64_t now, int64_t detection, const std::vector<Candidate>& people);
  void halt();
  float confidence() const { return confidence_; }

 private:
  State state_ = State::Halt;
  int64_t last_seen_ = 0;
  int64_t last_detection_ = 0;
  int confirmations_ = 0;
  float confidence_ = 0;
};

struct Pose2 {
  double x, y, yaw;
};
struct Guidance {
  bool metric{};       // Reliable ranging on a confirmed target
  double vx{}, vy{};   // Estimated target velocity in odom
  double horizon_s{1.2}, speed_mps{.8};
};

std::array<Pose2, 7> reference(const Prediction& prediction, Pose2 base, State state,
                              double range, double standoff, Guidance guide={});
}  // namespace relnav_trackwam
