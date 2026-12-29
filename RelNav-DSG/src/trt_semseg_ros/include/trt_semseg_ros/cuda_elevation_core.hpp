#pragma once

#include <cstddef>
#include <cstdlib>
#include <cstdint>
#include <memory>

namespace trt_semseg_ros {

struct DepthProjection {
  int width, height;
  float fx, fy, cx, cy;
  // Optical coordinates to odom, row-major [R | t].
  float odom_from_camera[12];
  // ground_z is used only for bootstrap when the footprint has no history.
  float base_x, base_y, ground_z, yaw;
  float half_width_m, braking_distance_m;
};

struct ElevationScan {
  struct Point { float x, y, z; };
  static constexpr int side = 150, cells = side * side, capacity = cells / 4;
  static constexpr float resolution_m = 0.04f;
  // Public arrays are contiguous in odom order, independent of the rolling ring offset.
  float elevation_m[cells], cost[cells], gradient_yaw_rad[cells], anisotropy[cells];
  float origin_x_odom, origin_y_odom, valid_forward_range_m, support_z;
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
                              size_t stride_bytes, bool millimeters,
                              const uint8_t* mask = nullptr, size_t mask_stride = 0);
 private:
  struct Storage;
  std::unique_ptr<Storage> storage_;
};

}  // namespace trt_semseg_ros
