#include "trt_semseg_ros/cuda_elevation_core.hpp"

#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace trt_semseg_ros;

int main() {
  DepthProjection p{640, 480, 337.20964f, 337.20964f, 320, 240,
                    {0, 0, 1, 0, -1, 0, 0, 0, 0, -1, 0, 0.374f}, 0, 0, 0, 0, 0.36f, 0.95f};
  std::vector<float> depth(p.width * p.height);
  CudaElevationCore core;
  auto render = [&](float slope, float rise, float edge = 0.8f) -> const ElevationScan& {
    // Intersect optical rays with the support plane, riser and surface beyond the edge.
    for (int v = 0; v < p.height; ++v) {
      const float down = (v - p.cy) / p.fy;
      float d = down + slope > 0 ? p.odom_from_camera[11] / (down + slope) : 0;
      if (d >= edge && rise != 0) d = std::max(edge, (p.odom_from_camera[11] - rise) / down);
      for (int u = 0; u < p.width; ++u) depth[v * p.width + u] = d;
    }
    const auto& s = core.update(p, depth.data(), p.width * sizeof(float), false);
    std::cout << "input slope=" << slope << " rise=" << rise << " points=" << s.count
              << " clearing=" << s.clearing_count << " slope_deg=" << s.max_slope_deg
              << " nearest=" << s.nearest_hazard_m << " stop=" << s.emergency_stop_cliff << std::endl;
    if (s.count + s.clearing_count > ElevationScan::capacity) throw std::runtime_error("Cloud limit exceeded");
    for (int i = 0; i < s.count; ++i) {
      if (s.points[i].z != 0.35f) throw std::runtime_error("Wrong virtual obstacle height");
    }
    return s;
  };
  if (render(0, 0).count) throw std::runtime_error("Flat ground marked");
  const auto& ramp = render(std::tan(10.0 * M_PI / 180), 0);
  if (!ramp.ramp() || ramp.count || std::abs(ramp.max_slope_deg - 10.f) > 0.1f) throw std::runtime_error("Ramp blocked");
  if (render(-std::tan(10.0 * M_PI / 180), 0).count) throw std::runtime_error("Downhill ramp blocked");
  std::vector<uint16_t> mm(depth.size());
  auto millimeter_scan = [&]() -> const ElevationScan& {
    for (size_t i = 0; i < mm.size(); ++i) mm[i] = depth[i] < 65 ? std::round(depth[i] * 1000) : 0;
    const auto& scan = core.update(p, mm.data(), p.width * sizeof(uint16_t), true);
    std::cout << "16UC1 points=" << scan.count << " max_slope=" << scan.max_slope_deg
              << " stop=" << scan.emergency_stop_cliff << std::endl;
    return scan;
  };
  const auto& down_mm = millimeter_scan();
  if (down_mm.count || down_mm.emergency_stop_cliff || !down_mm.ramp()) {
    throw std::runtime_error("16UC1 downhill ramp blocked");
  }
  // At x = h / tan(theta) the ramp meets a horizontal landing without a step.
  const float grade = std::tan(10.0 * M_PI / 180);
  const float landing = 0.25f / grade;
  auto check_landing = [](const ElevationScan& scan) {
    if (scan.count || scan.emergency_stop_cliff || std::isfinite(scan.nearest_hazard_m)) {
      throw std::runtime_error("Continuous downhill landing marked as cliff");
    }
  };
  check_landing(render(-grade, -0.25f, landing));
  check_landing(millimeter_scan());
  auto check_drop_at_landing = [&] {
    if (!render(-grade, -0.55f, landing).count || !millimeter_scan().count) {
      throw std::runtime_error("Missed 30 cm drop at the end of a ramp");
    }
  };
  check_drop_at_landing();
  check_landing(render(-grade, -0.25f, landing));
  check_landing(millimeter_scan());
  check_drop_at_landing();
  // Moving the Go2 camera across a grid cell leaves single-neighbor fits at the FOV edge.
  for (bool millimeters : {false, true}) {
    CudaElevationCore moving;
    auto pose = p;
    const float grade = -std::tan(10.0 * M_PI / 180);
    for (int v = 0; v < p.height; ++v) {
      const float down = (v - p.cy) / p.fy;
      const float d = down + grade > 0 ? (0.374f - grade * 0.343f) / (down + grade) : 0;
      for (int u = 0; u < p.width; ++u) {
        depth[v * p.width + u] = d;
        mm[v * p.width + u] = d < 65 ? std::round(d * 1000) : 0;
      }
    }
    for (int i = 0; i <= 40; ++i) {
      pose.base_x = i * 0.001f;
      pose.odom_from_camera[3] = pose.base_x + 0.343f;
      pose.odom_from_camera[11] = pose.base_x * grade + 0.055f;
      pose.ground_z = pose.base_x * grade - 0.319f;
      const auto& scan = millimeters
          ? moving.update(pose, mm.data(), p.width * sizeof(uint16_t), true)
          : moving.update(pose, depth.data(), p.width * sizeof(float), false);
      if (scan.count || scan.emergency_stop_cliff || !scan.ramp()) {
        throw std::runtime_error("Moving downhill ramp blocked at field of view edge");
      }
    }
  }
  if (render(grade, 0).count) throw std::runtime_error("Projected cliff not cleared on uphill ramp");
  if (millimeter_scan().count) throw std::runtime_error("16UC1 uphill ramp blocked");
  const auto& step = render(0, 0.15f);
  if (!step.count || step.cliff_detected) throw std::runtime_error("Missed step or false cliff");
  const std::vector<ElevationScan::Point> marked(step.points, step.points + step.count);
  for (int frame = 0; frame < 2; ++frame) {
    const auto& flat = render(0, 0);
    if (flat.ramp() || flat.count || !flat.clearing_count) throw std::runtime_error("Obstacle not cleared");
    for (const auto& point : marked) {
      bool cleared = false;
      for (int i = 0; i < flat.clearing_count; ++i) {
        const auto& ray = flat.clearing[i];
        if (ray.x == point.x && ray.y == point.y && ray.z == 0) cleared = true;
      }
      if (!cleared) throw std::runtime_error("Missing endpoint for a cleared obstacle");
    }
  }
  // A small floor seam affects the maximum slope but not the grade of the entire surface.
  for (float& d : depth) {
    if (d > 1.5f) d *= (0.374f - 0.003f) / 0.374f;
  }
  const auto& seam = core.update(p, depth.data(), p.width * sizeof(float), false);
  if (seam.max_slope_deg <= 0 || seam.ramp() || seam.count) throw std::runtime_error("Floor seam marked as ramp");
  if (!render(0, 0.20f).count) throw std::runtime_error("Missed high curb");
  // Finite-width positive obstacle (pillar/chair leg/box at x in [0.65, 0.78], |y| <= 0.12 m, z = 0.45 m)
  // on flat ground (z = 0.0 m visible behind/beside it) MUST mark obstacle points without false cliff stop!
  {
    for (int v = 0; v < p.height; ++v) {
      const float down = (v - p.cy) / p.fy;
      const float floor_d = down > 0 ? p.odom_from_camera[11] / down : 0.f;
      for (int u = 0; u < p.width; ++u) {
        const float right = (u - p.cx) / p.fx;
        float d = floor_d;
        // Intersect ray with vertical front face x = 0.65 m (|y| <= 0.12, 0 <= z <= 0.45)
        // and top face z = 0.45 m (0.65 <= x <= 0.78, |y| <= 0.12).
        const float d_front = 0.65f;
        const float y_front = -right * d_front;
        const float z_front = p.odom_from_camera[11] - down * d_front;
        if (std::abs(y_front) <= 0.12f && z_front >= 0.0f && z_front <= 0.45f) {
          d = (d > 0.f) ? std::min(d, d_front) : d_front;
        }
        if (down < 0.f) {
          // Top face at z = 0.45 > cam_z = 0.374 -> not visible from below; test box top z = 0.28 m!
        }
        if (down > 0.f) {
          const float d_top = (p.odom_from_camera[11] - 0.28f) / down;
          const float y_top = -right * d_top;
          if (d_top >= 0.65f && d_top <= 0.78f && std::abs(y_top) <= 0.12f) {
            d = (d > 0.f) ? std::min(d, d_top) : d_top;
          }
        }
        depth[v * p.width + u] = d;
      }
    }
    const auto& box_scan = core.update(p, depth.data(), p.width * sizeof(float), false);
    if (!box_scan.count || box_scan.cliff_detected || box_scan.emergency_stop_cliff) {
      throw std::runtime_error("Finite-width positive box on flat floor triggered false cliff emergency stop");
    }
  }
  const auto& drop = render(0, -0.3f);
  if (!drop.count || !drop.cliff_detected || !drop.emergency_stop_cliff || std::abs(drop.nearest_hazard_m - 0.8f) > 0.04f) {
    throw std::runtime_error("Missed negative obstacle");
  }
  if (!millimeter_scan().emergency_stop_cliff) throw std::runtime_error("16UC1 drop missed");
  // The lip shares a cell with floor samples on both sides of the braking boundary.
  for (float edge : {0.93f, 0.97f}) {
    const bool inside = edge <= p.braking_distance_m;
    const auto& metric = render(0, -0.30f, edge);
    if (!metric.count || metric.emergency_stop_cliff != inside ||
        (metric.nearest_hazard_m <= p.braking_distance_m) != inside) {
      throw std::runtime_error("32FC1 mixed-cell cliff distance");
    }
    const auto& quantized = millimeter_scan();
    if (!quantized.count || quantized.emergency_stop_cliff != inside ||
        (quantized.nearest_hazard_m <= p.braking_distance_m) != inside) {
      throw std::runtime_error("16UC1 mixed-cell cliff distance");
    }
  }
  if (!render(std::tan(20.0 * M_PI / 180), 0).count) throw std::runtime_error("Missed steep slope");
  p.base_x = p.odom_from_camera[3] = -4.2f;
  if (render(0, 0).count) throw std::runtime_error("Stale ring cells after displacement");
  if (millimeter_scan().count) throw std::runtime_error("16UC1 floor marked");
  // Top-down camera views both treads across the body envelope in both directions.
  DepthProjection overhead{640, 480, p.fx, p.fy, 320, 240,
                           {0, -1, 0, 0.8f, -1, 0, 0, 0, 0, 0, -1, 1.4f},
                           0, 0, 0, 0, 0.36f, 0.95f};
  for (float rise : {0.14f, -0.14f}) {
    for (int v = 0; v < p.height; ++v) {
      float z = 0;
      for (int step = 0; step <= 2; ++step) {
        const float d = 1.4f - step * rise;
        const float x = 0.8f - (v - p.cy) * d / p.fy;
        if ((step == 0 || x >= 0.20f + step * 0.40f) &&
            (step == 2 || x < 0.60f + step * 0.40f) && (!z || d < z)) z = d;
      }
      for (int u = 0; u < p.width; ++u) depth[v * p.width + u] = z;
    }
    const auto& scan = core.update(overhead, depth.data(), p.width * sizeof(float), false);
    std::cout << "stair rise " << scan.stair_rise_m << " yaw " << scan.stair_yaw_rad << std::endl;
    if (std::abs(scan.stair_rise_m - rise) > 0.001f || std::abs(scan.stair_yaw_rad) > 0.001f) {
      throw std::runtime_error("Incorrect stairs");
    }
  }
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < 100; ++i) core.update(p, mm.data(), p.width * 2, true);
  std::cout << "640x480 16UC1 mean ms including transfer = "
            << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count()/100 << '\n';
}
