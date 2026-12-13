#pragma once

#include <spark_dsg/dynamic_scene_graph.h>

#include <Eigen/Geometry>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace dsg_reasoner_bridge {

enum class SemanticActionType : uint8_t {
  kGotoPlace = 0,
  kExploreFrontier = 1,
  kStop = 2,
  kClarify = 3
};

struct LlmParsedDecision {
  SemanticActionType action_type{SemanticActionType::kClarify};
  std::string rel_frame{"ROBOT_EGO"};
  std::vector<std::string> anchor_symbols;
  double depth_offset_m{0.0};
  double lat_offset_m{0.0};
  std::string target_gateway_symbol;
  std::string reason;
};

struct ProjectedGoalResult {
  bool success{false};
  std::string error_message;
  SemanticActionType action_type{SemanticActionType::kClarify};
  spark_dsg::NodeId target_place_id{0};
  std::vector<spark_dsg::NodeId> anchor_object_ids;
  Eigen::Isometry3d T_map_goal{Eigen::Isometry3d::Identity()};
  double clearance_radius_m{0.0};
  std::string reason_summary;
};

// Pure Algorithm Core Layer: Deterministically projects an LLM relative spatial decision
// onto a physically reachable GVD Place node satisfying r_clear > r_robot and clamps
// the goal pose inside the obstacle-free inscribed sphere.
// Strictly decoupled from rclcpp::Node.
class FreeSpaceGoalProjector {
 public:
  static constexpr double kEpsilon = 1.0e-6;
  static constexpr double kGeodesicTieBreakWeight = 0.15;

  explicit FreeSpaceGoalProjector(double robot_radius_m);

  static std::optional<spark_dsg::NodeId> parse_node_symbol_string(
      const std::string& symbol_str);

  ProjectedGoalResult project_to_safe_place(
      const spark_dsg::DynamicSceneGraph& dsg,
      const Eigen::Isometry3d& T_map_base_snap,
      const LlmParsedDecision& decision) const;

 private:
  static double get_object_half_extent_xy_m(const spark_dsg::SceneGraphNode& obj_node);

  double robot_radius_m_{0.25};
};

}  // namespace dsg_reasoner_bridge
