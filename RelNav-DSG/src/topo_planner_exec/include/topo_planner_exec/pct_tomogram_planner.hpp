#pragma once

#include <spark_dsg/mesh.h>

#include <Eigen/Core>
#include <functional>
#include <unordered_map>
#include <vector>

namespace topo_planner_exec {

// Multiple supports may coexist at one XY coordinate, e.g. a bridge above a
// corridor. Only mesh hits can create slices. PLACES are never floor samples.
class PctTomogramPlanner {
 public:
  static constexpr double resolution = 0.08;
  struct Slice {
    int x, y, slice_idx;
    double ground_z, ceiling_z, trav_cost, grad_yaw;
    Eigen::Vector3d point() const {
      return {(x + 0.5)*resolution, (y + 0.5)*resolution, ground_z};
    }
  };
  struct Waypoint {
    Eigen::Vector3d base;
    bool stair;
  };
  using Blocked = std::function<bool(const Eigen::Vector3d&, const Eigen::Vector3d&)>;

  // Raw slices are merged before footprint erosion so a tile boundary is
  // never mistaken for a wall. Seven floats per row in map coordinates.
  void load_packed(const std::vector<float>& rows, double radius = .36);
  void rebuild(const spark_dsg::Mesh& mesh, double radius);
  std::vector<Waypoint> plan(const Eigen::Vector3d& start, const Eigen::Vector3d& goal,
                             double base_height, const Blocked& blocked = {}) const;
  const std::vector<Slice>& slices() const { return slices_; }

 private:
  void erode(double radius);
  int nearest(int x, int y, double z, double tolerance) const;
  bool stair_edge(const Slice& a, const Slice& b) const;
  std::vector<Slice> slices_;
  std::unordered_map<uint64_t, std::vector<int>> columns_;
};

}  // namespace topo_planner_exec
