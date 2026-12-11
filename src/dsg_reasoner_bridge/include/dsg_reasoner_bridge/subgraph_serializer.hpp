#pragma once

#include <spark_dsg/dynamic_scene_graph.h>

#include <Eigen/Geometry>
#include <cstdint>
#include <string>
#include <unordered_map>

namespace dsg_reasoner_bridge {

// Pure Algorithm Core Layer: Prunes a 5-layer DynamicSceneGraph into an egocentric,
// geodesic-distance-annotated compact JSON subgraph anchored at snapshot pose T_map_base.
// Strictly decoupled from rclcpp::Node.
class SubgraphSerializer {
 public:
  SubgraphSerializer(double query_walk_radius_m,
                     double near_object_dist_m,
                     double robot_radius_m,
                     std::unordered_map<uint32_t, std::string> semantic_label_names = {});

  std::string serialize_egocentric_subgraph(
      const spark_dsg::DynamicSceneGraph& dsg,
      const Eigen::Isometry3d& T_map_base) const;

  static std::unordered_map<spark_dsg::NodeId, double> compute_geodesic_walk_distances_m(
      const spark_dsg::SceneGraphLayer& places_layer,
      spark_dsg::NodeId source_place_id,
      double min_clearance_m = 0.0);

  static std::string bearing_to_octant_label(double bearing_deg);

 private:
  std::string resolve_object_class_name(const spark_dsg::SceneGraphNode& obj_node) const;

  double query_walk_radius_m_{25.0};
  double robot_radius_m_{0.25};
  double near_object_dist_m_{1.5};
  std::unordered_map<uint32_t, std::string> semantic_label_names_;
};

}  // namespace dsg_reasoner_bridge
