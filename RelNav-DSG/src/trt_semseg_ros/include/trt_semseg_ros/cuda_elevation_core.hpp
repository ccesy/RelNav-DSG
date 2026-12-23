#pragma once

#include <cstddef>
#include <cstdlib>
#include <memory>

namespace trt_semseg_ros {

struct DepthProjection {
  int width, height;
  float fx, fy, cx, cy;
  // Optical coordinates to odom, row-major [R | t].
  float odom_from_camera[12];
  float base_x, base_y, ground_z, yaw;
  float half_width_m, braking_distance_m;
};

struct ElevationScan {
  struct Point { float x, y, z; };
  static constexpr int capacity = 2500;
  int count, clearing_count;
  float nearest_hazard_m, max_slope_deg;
  int emergency_stop_cliff, cliff_detected;
  int rising, level, falling;

  // Sign of the median longitudinal rise, at the grid's millimeter resolution.
  bool ramp() const { return std::abs(rising - falling) > level; }
  float stair_rise_m, stair_yaw_rad;
  Point points[capacity];  // Gravity-aligned base_footprint.
  Point clearing[capacity];  // Free ray endpoints on the observed support surface.
};

class CudaElevationCore {
 public:
  CudaElevationCore();
  ~CudaElevationCore();
  const ElevationScan& update(const DepthProjection& projection, const void* depth,
                              size_t stride_bytes, bool millimeters);
 private:
  struct Storage;
  std::unique_ptr<Storage> storage_;
};

}  // namespace trt_semseg_ros
