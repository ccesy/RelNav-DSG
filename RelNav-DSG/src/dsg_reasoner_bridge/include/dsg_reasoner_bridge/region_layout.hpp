#pragma once

#include <Eigen/Core>
#include <cmath>
#include <filesystem>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>

namespace dsg_reasoner_bridge {
// A tile owns its inner 34 m. The extra 3 m on each side is shared by adjacent tiles.
// Use this same partition for TSDF replay, immutable packaging and localization.
struct RegionLayout {
  using Point = Eigen::Vector3d;
  static constexpr double stride = 34.;
  Point start;
  std::string floor;
  bool outdoor;
  double height;
  int level(const Point& p) const { return int(std::round((p.z() - start.z()) / height)); }
  static int tile(double x) { return int(std::floor(x / stride)); }
  static std::string tile_name(const Point& p) {
    return "outdoor_tile_" + std::to_string(tile(p.x())) + "_" + std::to_string(tile(p.y()));
  }
  std::string owner(const Point& p) const {
    if (!p.allFinite() || !std::isfinite(height) || height <= .8)
      throw std::invalid_argument("Invalid submap keyframe coordinates or floor height");
    if (outdoor) return tile_name(p);
    if (!level(p)) return floor;
    if (floor.size() > 1 && floor.front() == 'F' && floor.find_first_not_of("0123456789", 1) == std::string::npos)
      return "F" + std::to_string(std::stoi(floor.substr(1)) + level(p));
    return floor + "_" + std::to_string(level(p));
  }
  Point center(const Point& p) const {
    if (!outdoor) return {start.x(), start.y(), start.z() + level(p) * height};
    return {(tile(p.x()) + .5) * stride, (tile(p.y()) + .5) * stride, p.z()};
  }
  bool inside(const Point& c, const Point& p) const {
    return outdoor ? (p - c).head<2>().cwiseAbs().maxCoeff() <= 20
                   : std::abs(p.z() - c.z()) <= height * .5 + .55;
  }
};

// Scratch graphs are reference counted. The asynchronous builder may replace a
// region while an exporter still reads the last committed immutable snapshot.
using RegionGraphs = std::map<std::string, std::shared_ptr<const std::filesystem::path>>;
}  // namespace dsg_reasoner_bridge
