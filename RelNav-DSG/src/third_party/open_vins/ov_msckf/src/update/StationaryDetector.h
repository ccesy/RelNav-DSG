// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "utils/sensor_data.h"
#include <Eigen/Core>
#include <deque>
#include <map>
#include <memory>
#include <vector>

namespace ov_core {
class FeatureDatabase;
}
namespace ov_msckf {

class State;
class Propagator;

// Go2 rectified stereo. Observations are copied before the feature update consumes the database.
class StationaryDetector {
public:
  enum class Motion { Unknown, Moving, Stationary };
  struct Decision {
    Motion motion = Motion::Unknown;
    const char *reason = "collecting";
    double start = 0, end = 0; // camera clock
    size_t pairs = 0, tracks = 0, samples = 0;
    double flow_px = 0, sensitivity_px_m = 0, gyro_peak_rad_s = 0, accel_peak_m_s2 = 0;
    double imu_start = 0, imu_end = 0;
    double rotation_bound_px = 0, accel_change_m_s2 = 0;
  };

  StationaryDetector(const State &state, double gravity, double flow_limit_px, double accel_noise_density);
  Decision observe(double stamp, ov_core::FeatureDatabase &db, Propagator &propagator);
  double oldest_imu_time(double camera_time, double oldest_clone) const;
  static const char *name(Motion motion);

private:
  struct Frame {
    double stamp;
    std::map<size_t, Eigen::Vector4d> stereo;
  };
  std::deque<Frame> history_;
  double gravity_, flow_limit_px_, baseline_m_, offset_s_, accel_noise_density_, lever_m_;
  Eigen::Vector2d focal_px_;
};

} // namespace ov_msckf
