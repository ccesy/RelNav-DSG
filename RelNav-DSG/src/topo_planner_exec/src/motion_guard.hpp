#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace topo_planner_exec {
// MPPI and the final velocity gate must agree on the age of the same grid.
// Sensor stamps and now are ROS time, including under slow simulation.
inline bool fresh_grid(int64_t now, int64_t stamp) {
  return stamp > 0 && now >= stamp && now - stamp <= 500000000;
}
class MotionGuard {
 public:
  void configure(double nominal, double brake) {
    if (!std::isfinite(nominal) || !std::isfinite(brake) || nominal <= 0 || brake <= 0)
      throw std::invalid_argument("Expected positive finite speed and braking deceleration");
    nominal_ = nominal;
    brake_ = brake;
  }
  void observe(int64_t ns, double distance, bool cliff) {
    if (ns < last_) low_since_.reset();
    last_ = ns;
    cliff_ = cliff;
    distance_ = std::isfinite(distance) ? std::max(0.,distance) : 0.;
    if (distance_ >= .85) low_since_.reset();
    else if (!low_since_) low_since_ = ns;
  }
  double speed(int64_t now, bool predicting) const {
    if (!fresh_grid(now, last_) || cliff_ ||
        (low_since_ && now - *low_since_ >= 300000000)) return 0.;
    const double braking = std::sqrt(2 * brake_ * std::max(0., distance_ - .45));
    // The sensor estimates visibility independently of local obstacle clearance.
    return std::min({nominal_, std::max(.15,braking),
                     predicting ? .35 : nominal_});
  }
 private:
  double nominal_{.35}, brake_{.30}, distance_{};
  int64_t last_{};
  bool cliff_{};
  std::optional<int64_t> low_since_;
};
}  // namespace topo_planner_exec
