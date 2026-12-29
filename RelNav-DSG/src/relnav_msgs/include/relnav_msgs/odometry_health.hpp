#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <geometry_msgs/msg/quaternion.hpp>

namespace relnav_msgs {

// Both the relocalizer and PGO check the high-rate odometry stream. These
// counters must never be advanced by a repeated TF or an RGB-D observation.
class OdometryHealth {
 public:
  bool update(int64_t ns, double x, double y, double z,
              const geometry_msgs::msg::Quaternion& q,
              const std::array<double, 36>& cov, double max_speed) {
    recovered_ = false;
    if (ns <= 0 || ns <= last_ns_) return false;

    const double norm2 = q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w;
    bool valid = std::isfinite(x) && std::isfinite(y) && std::isfinite(z) &&
                 std::abs(norm2 - 1.) <= .01 && std::isfinite(max_speed) && max_speed > 0. &&
                 std::all_of(cov.begin(), cov.end(), [](double v) { return std::isfinite(v); });
    for (int i = 0; i < 6; ++i)
      valid = valid && cov[i*7] >= 0. && cov[i*7] < 1e3;

    const double dt = (ns - last_ns_) * 1e-9;
    const bool interrupted = last_ns_ && dt > .5;
    const bool adjacent = have_pose_ && !interrupted;
    const double step = std::hypot(x - x_, y - y_, z - z_);
    const bool jump = have_pose_ && step > 2. * max_speed * dt;
    const bool moderate = have_pose_ && step > max_speed * dt;
    // A malformed sample must revoke motion, but must not poison the next
    // comparison with NaN. A finite jump starts a new recovery baseline.
    last_ns_ = ns;
    have_pose_ = valid;
    if (valid) { x_ = x; y_ = y; z_ = z; }
    suspect_ = moderate ? std::min(3, suspect_ + 1) : 0;
    if (!valid || interrupted || jump || suspect_ >= 3) degraded_ = true;

    const bool healthy = valid && !moderate && adjacent;
    if (degraded_) {
      good_ = healthy ? good_ + 1 : 0;
      if (good_ >= 30) {
        good_ = 0;
        degraded_ = false;
        recovered_ = true;
      }
    }
    return healthy;
  }

  bool degraded() const { return degraded_; }
  bool recovered() const { return recovered_; }
  int64_t last_stamp_ns() const { return last_ns_; }

 private:
  int64_t last_ns_{};
  double x_{}, y_{}, z_{};
  int suspect_{}, good_{};
  bool have_pose_{}, degraded_{}, recovered_{};
};
}  // namespace relnav_msgs
