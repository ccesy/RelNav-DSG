#pragma once

#include <spark_dsg/scene_graph_layer.h>
#include <spark_dsg/mesh.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace topo_planner_exec {

// Offline export uses the same rasterizer as live DSG replans.
std::vector<float> pack_tomogram(const spark_dsg::Mesh& mesh, double radius);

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
  std::vector<uint64_t> raw_place_ids;
  std::vector<uint32_t> waypoint_raw_indices;
};

struct DisambiguationStep {
  double dx_m{0.0};
  double dy_m{0.0};
  double dyaw_rad{0.0};
};

DisambiguationStep clamp_disambiguation_step(double dx_m, double dy_m, double dyaw_rad,
                                             double max_dist_m = 0.80,
                                             double max_yaw_rad = 25.0 * M_PI / 180.0);

bool requires_route_revalidation(const Eigen::Isometry3d& T_odom_map_old,
                                 const Eigen::Isometry3d& T_odom_map_new,
                                 const Eigen::Vector2d& segment_dir_odom,
                                 const Eigen::Vector3d& p_base_odom = Eigen::Vector3d::Zero());

struct BlockedSphere {
  Eigen::Vector3d center_map_m{Eigen::Vector3d::Zero()};
  double radius_m{0.45};
  double expire_time_s{0.0};  // <= 0 means permanent forbidden zone
};

struct BlockedEdgeMatch {
  uint64_t edge_from{0};
  uint64_t edge_to{0};
  Eigen::Vector3d blocked_point_map{Eigen::Vector3d::Zero()};
};

// Map a pruned-segment blockage back onto the exact raw PLACES subchain edge [idx_start .. idx_end].
BlockedEdgeMatch locate_blocked_raw_edge(const std::vector<Eigen::Vector3d>& pruned_waypoints_map,
                                         const std::vector<uint64_t>& raw_place_ids,
                                         const std::vector<uint32_t>& waypoint_raw_indices,
                                         size_t current_wp_idx,
                                         const Eigen::Vector3d& robot_pos_map,
                                         double probe_ahead_m = 0.80,
                                         const spark_dsg::SceneGraphLayer* places_layer = nullptr);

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
  PlannedTopoPath plan_route(
      const spark_dsg::SceneGraphLayer& places_layer,
      const Eigen::Vector3d& start_pos_map_m,
      spark_dsg::NodeId target_place_id,
      const std::optional<Eigen::Vector3d>& final_goal_map_m = std::nullopt) const;

  void bind_session(uint64_t session_id, const std::string& map_version);
  void set_forbidden_zones(std::vector<BlockedSphere> zones);
  void record_blocked(uint64_t edge_from, uint64_t edge_to,
                      const Eigen::Vector3d& blocked_point_map,
                      double sphere_radius_m, double now_s, double ttl_s = 300.0);
  void record_blocked_from_point(const spark_dsg::SceneGraphLayer& places_layer,
                                 uint64_t hint_from, uint64_t hint_to,
                                 const Eigen::Vector3d& blocked_point_map,
                                 double sphere_radius_m, double now_s, double ttl_s = 300.0);
  void prune_expired(double now_s);
  void clear_obstacle_near(const Eigen::Vector3d& cleared_point_map, double clear_radius_m = 0.60);
  // Share permanent zones and live TTL blockages with the mesh planner.
  bool segment_blocked(const Eigen::Vector3d& a, const Eigen::Vector3d& b) const {
    return is_segment_blocked_by_spheres(a, b);
  }
  size_t blocked_edge_count() const { return blocked_edges_.size(); }

 private:
  struct TimedEdgeBlock {
    uint64_t u{0};
    uint64_t v{0};
    double expire_time_s{0.0};
  };

  static double get_node_clearance_m(const spark_dsg::SceneGraphNode& node);
  bool is_edge_blocked(const spark_dsg::SceneGraphLayer& layer,
                       spark_dsg::NodeId a, spark_dsg::NodeId b) const;
  bool is_segment_blocked_by_spheres(const Eigen::Vector3d& seg_a,
                                     const Eigen::Vector3d& seg_b) const;
  bool is_point_in_spheres(const Eigen::Vector3d& pt) const;
  std::vector<PlannedWaypoint> prune_collinear_waypoints(
      const spark_dsg::SceneGraphLayer& places_layer,
      const std::vector<PlannedWaypoint>& raw_chain,
      const Eigen::Vector3d& start_pos_map_m,
      const std::optional<Eigen::Vector3d>& final_goal_map_m) const;

  double robot_radius_m_{0.25};
  double preferred_clearance_m_{0.60};
  double clearance_penalty_weight_m_{0.25};
  uint64_t bound_session_id_{0};
  std::string bound_map_version_;
  std::vector<TimedEdgeBlock> blocked_edges_;
  std::vector<BlockedSphere> blocked_spheres_;
  std::vector<BlockedSphere> forbidden_zones_;
};

}  // namespace topo_planner_exec
