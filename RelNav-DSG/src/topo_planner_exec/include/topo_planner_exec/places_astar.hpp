#pragma once

#include <spark_dsg/scene_graph_layer.h>

#include <Eigen/Core>
#include <optional>
#include <string>
#include <vector>

namespace topo_planner_exec {

struct PlannedWaypoint {
  spark_dsg::NodeId place_id{0};
  Eigen::Vector3d position_map_m{Eigen::Vector3d::Zero()};
  double clearance_radius_m{0.0};
};

struct PlannedTopoPath {
  bool success{false};
  std::string failure_reason;
  std::vector<PlannedWaypoint> waypoints;
  double total_length_m{0.0};
};

// Pure Algorithm Core Layer: GVD clearance-penalized A* topological search and
// collision-envelope-guaranteed string-pulling over Hydra's PLACES layer.
// Strictly decoupled from rclcpp::Node.
class PlacesAstar {
 public:
  static constexpr double kMaxShortcutLengthM = 1.6;
  static constexpr double kEpsilon = 1.0e-6;

  PlacesAstar(double robot_radius_m,
              double preferred_clearance_m,
              double clearance_penalty_weight_m);

  // Locate the nearest PLACES node satisfying physical clearance r_clear > r_robot.
  std::optional<spark_dsg::NodeId> find_nearest_valid_place(
      const spark_dsg::SceneGraphLayer& places_layer,
      const Eigen::Vector3d& query_pos_map_m) const;

  std::optional<spark_dsg::NodeId> nearest_reachable_place(
      const spark_dsg::SceneGraphLayer& places_layer, spark_dsg::NodeId start,
      const Eigen::Vector3d& anchor_map_m) const;

  // Plan collision-free topological route from start_pos_map_m to target_place_id.
  PlannedTopoPath plan_route(const spark_dsg::SceneGraphLayer& places_layer,
                             const Eigen::Vector3d& start_pos_map_m,
                             spark_dsg::NodeId target_place_id) const;

 private:
  static double get_node_clearance_m(const spark_dsg::SceneGraphNode& node);
  std::vector<PlannedWaypoint> prune_collinear_waypoints(
      const spark_dsg::SceneGraphLayer& places_layer,
      const std::vector<PlannedWaypoint>& raw_chain) const;

  double robot_radius_m_{0.25};
  double preferred_clearance_m_{0.60};
  double clearance_penalty_weight_m_{0.25};
};

}  // namespace topo_planner_exec
