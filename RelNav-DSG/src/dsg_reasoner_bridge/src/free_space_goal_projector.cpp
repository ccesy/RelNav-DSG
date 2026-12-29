#include "dsg_reasoner_bridge/free_space_goal_projector.hpp"

#include <spark_dsg/node_attributes.h>
#include <spark_dsg/node_symbol.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "dsg_reasoner_bridge/subgraph_serializer.hpp"

namespace dsg_reasoner_bridge {

FreeSpaceGoalProjector::FreeSpaceGoalProjector(double robot_radius_m)
    : robot_radius_m_(robot_radius_m) {
  if (robot_radius_m_ <= 0.0) {
    throw std::invalid_argument("robot_radius_m must be strictly positive.");
  }
}

std::optional<spark_dsg::NodeId> FreeSpaceGoalProjector::parse_node_symbol_string(
    const std::string& symbol_str) {
  if (symbol_str.empty()) {
    return std::nullopt;
  }

  // Format 1: NodeSymbol like "O7", "P12", "R1" (or "O(7)")
  if (std::isalpha(static_cast<unsigned char>(symbol_str[0]))) {
    const char prefix = symbol_str[0];
    size_t pos = 1;
    if (pos < symbol_str.size() && symbol_str[pos] == '(') {
      ++pos;
    }
    size_t end_pos = pos;
    while (end_pos < symbol_str.size() &&
           std::isdigit(static_cast<unsigned char>(symbol_str[end_pos]))) {
      ++end_pos;
    }
    if (end_pos == pos) {
      return std::nullopt;
    }
    const uint64_t index = std::stoull(symbol_str.substr(pos, end_pos - pos));
    return static_cast<spark_dsg::NodeId>(spark_dsg::NodeSymbol(prefix, index));
  }

  // Format 2: Raw decimal NodeId
  if (std::isdigit(static_cast<unsigned char>(symbol_str[0]))) {
    return static_cast<spark_dsg::NodeId>(std::stoull(symbol_str));
  }
  return std::nullopt;
}

double FreeSpaceGoalProjector::get_object_half_extent_xy_m(
    const spark_dsg::SceneGraphNode& obj_node) {
  if (const auto* sem_attrs = obj_node.tryAttributes<spark_dsg::SemanticNodeAttributes>()) {
    if (sem_attrs->bounding_box.isValid()) {
      const Eigen::Vector3f& dims = sem_attrs->bounding_box.dimensions;
      return 0.5 * static_cast<double>(std::max(dims.x(), dims.y()));
    }
  }
  return 0.0;
}

ProjectedGoalResult FreeSpaceGoalProjector::project_to_safe_place(
    const spark_dsg::DynamicSceneGraph& dsg,
    const Eigen::Isometry3d& T_map_base_snap,
    const LlmParsedDecision& decision) const {
  ProjectedGoalResult res;
  res.action_type = decision.action_type;
  res.reason_summary = decision.reason;

  // Terminal non-motion actions succeed without fabricating fake coordinates
  if (decision.action_type == SemanticActionType::kStop ||
      decision.action_type == SemanticActionType::kClarify) {
    res.T_map_goal = T_map_base_snap;
    res.success = true;
    return res;
  }

  if (!dsg.hasLayer(spark_dsg::DsgLayers::PLACES)) {
    res.error_message = "DSG has no PLACES layer for free-space projection.";
    return res;
  }
  const auto& places_layer = dsg.getLayer(spark_dsg::DsgLayers::PLACES);

  // Locate robot's starting valid Place node in the snapshot
  std::optional<spark_dsg::NodeId> start_place_id;
  double best_start_dist_sq = std::numeric_limits<double>::infinity();
  for (const auto& [pid, p_ptr] : places_layer.nodes()) {
    if (!p_ptr) {
      continue;
    }
    const auto* p_attrs = p_ptr->tryAttributes<spark_dsg::PlaceNodeAttributes>();
    if (p_attrs == nullptr || p_attrs->distance <= robot_radius_m_) {
      continue;
    }
    const double d2 = (p_ptr->attributes().position - T_map_base_snap.translation()).squaredNorm();
    if (d2 < best_start_dist_sq) {
      best_start_dist_sq = d2;
      start_place_id = pid;
    }
  }

  if (!start_place_id.has_value()) {
    res.error_message = "No collision-free Place node (r_clear > r_robot) near robot.";
    return res;
  }

  // Compute connected free-space component where every traversed Place satisfies r_clear > r_robot
  const auto reachable_walk_m = SubgraphSerializer::compute_geodesic_walk_distances_m(
      places_layer, *start_place_id, robot_radius_m_);

  // Case 1: Frontier / Doorway Exploration
  if (decision.action_type == SemanticActionType::kExploreFrontier ||
      decision.rel_frame == "DIRECT_GATEWAY") {
    const auto gw_id_opt = parse_node_symbol_string(decision.target_gateway_symbol);
    if (!gw_id_opt.has_value()) {
      res.error_message = "Invalid target_gateway_id symbol: " + decision.target_gateway_symbol;
      return res;
    }
    const spark_dsg::NodeId gw_id = *gw_id_opt;
    if (reachable_walk_m.find(gw_id) == reachable_walk_m.end()) {
      res.error_message =
          "Gateway Place node is unreachable under physical clearance constraint.";
      return res;
    }
    const auto& gw_node = places_layer.getNode(gw_id);
    const double clear_m = gw_node.attributes<spark_dsg::PlaceNodeAttributes>().distance;

    const Eigen::Vector3d gw_pos = gw_node.attributes().position;
    const Eigen::Vector2d approach_vec =
        (gw_pos - T_map_base_snap.translation()).head<2>();
    double yaw_rad = std::atan2(T_map_base_snap.linear()(1, 0),
                                T_map_base_snap.linear()(0, 0));
    if (approach_vec.norm() > kEpsilon) {
      yaw_rad = std::atan2(approach_vec.y(), approach_vec.x());
    }

    res.target_place_id = gw_id;
    res.clearance_radius_m = clear_m;
    res.T_map_goal.setIdentity();
    res.T_map_goal.translation() = Eigen::Vector3d(gw_pos.x(), gw_pos.y(), gw_pos.z());
    res.T_map_goal.linear() =
        Eigen::AngleAxisd(yaw_rad, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    res.action_type = SemanticActionType::kExploreFrontier;
    res.success = true;
    return res;
  }

  // Case 2: Relative Object Goal (ROBOT_EGO or BETWEEN_OBJECTS)
  const auto* objects_layer = dsg.findLayer(spark_dsg::DsgLayers::OBJECTS);
  // A named room can be selected directly, without inventing an
  // object inside it. Use a reachable Place in that room as the anchor.
  if (decision.anchor_symbols.size()==1) {
    const auto target=parse_node_symbol_string(decision.anchor_symbols.front());
    const auto* rooms=dsg.findLayer(spark_dsg::DsgLayers::ROOMS);
    if (target && rooms && rooms->hasNode(*target)) {
      double best=std::numeric_limits<double>::infinity();
      for (const auto& [id,walk]:reachable_walk_m) {
        const auto& place=places_layer.getNode(id);
        const auto* attrs=place.tryAttributes<spark_dsg::PlaceNodeAttributes>();
        if (place.getParent()!=target || !attrs || attrs->distance<=robot_radius_m_ || walk>=best) continue;
        best=walk;
        res.T_map_goal=T_map_base_snap;
        res.T_map_goal.translation()=attrs->position;
        res.target_place_id=id;
        res.clearance_radius_m=attrs->distance;
      }
      res.success=std::isfinite(best);
      if (!res.success) res.error_message="Room has no reachable supported place";
      return res;
    }
  }

  if (objects_layer == nullptr || decision.anchor_symbols.empty()) {
    res.error_message = "Missing OBJECTS layer or empty anchor_ids for GOTO_PLACE.";
    return res;
  }

  std::vector<const spark_dsg::SceneGraphNode*> anchors;
  for (const auto& sym : decision.anchor_symbols) {
    const auto oid_opt = parse_node_symbol_string(sym);
    if (!oid_opt.has_value() || !objects_layer->hasNode(*oid_opt)) {
      res.error_message = "Anchor object not found in DSG OBJECTS layer: " + sym;
      return res;
    }
    res.anchor_object_ids.push_back(*oid_opt);
    anchors.push_back(&objects_layer->getNode(*oid_opt));
  }

  if (anchors.size()>1) {
    const auto& first=anchors.front()->attributes().metadata.get();
    for (const auto* anchor:anchors) {
      const auto& next=anchor->attributes().metadata.get();
      if (first.contains("floor_id") && next.contains("floor_id") && first.at("floor_id")!=next.at("floor_id")) {
        res.error_message="Cannot project a midpoint between different floors";
        return res;
      }
    }
  }
  const Eigen::Vector2d p_robot_xy = T_map_base_snap.translation().head<2>();
  const Eigen::Vector2d p_obj1_xy = anchors[0]->attributes().position.head<2>();
  Eigen::Vector2d g_ideal_xy = p_obj1_xy;

  if (decision.rel_frame == "BETWEEN_OBJECTS" && anchors.size() >= 2) {
    const Eigen::Vector2d p_obj2_xy = anchors[1]->attributes().position.head<2>();
    g_ideal_xy = 0.5 * (p_obj1_xy + p_obj2_xy);
  } else {
    // ROBOT_EGO orthonormal basis: u_hat along viewing ray (robot -> object), v_hat to observer's left
    Eigen::Vector2d ray_xy = p_obj1_xy - p_robot_xy;
    Eigen::Vector2d u_hat;
    if (ray_xy.norm() > kEpsilon) {
      u_hat = ray_xy.normalized();
    } else {
      const Eigen::Vector2d fwd_xy = T_map_base_snap.linear().col(0).head<2>();
      u_hat = (fwd_xy.norm() > kEpsilon) ? fwd_xy.normalized() : Eigen::Vector2d(1.0, 0.0);
    }
    const Eigen::Vector2d v_hat(-u_hat.y(), u_hat.x());
    const double r_obj_m = get_object_half_extent_xy_m(*anchors[0]);

    Eigen::Vector2d offset_xy = Eigen::Vector2d::Zero();
    if (std::abs(decision.depth_offset_m) <= kEpsilon &&
        std::abs(decision.lat_offset_m) <= kEpsilon) {
      // Zero relative offset means stop on the near approach side outside object + robot radius
      offset_xy = -(r_obj_m + robot_radius_m_) * u_hat;
    } else {
      if (std::abs(decision.depth_offset_m) > kEpsilon) {
        const double sign_d = (decision.depth_offset_m >= 0.0) ? 1.0 : -1.0;
        offset_xy += sign_d * (r_obj_m + std::abs(decision.depth_offset_m)) * u_hat;
      }
      if (std::abs(decision.lat_offset_m) > kEpsilon) {
        const double sign_l = (decision.lat_offset_m >= 0.0) ? 1.0 : -1.0;
        offset_xy += sign_l * (r_obj_m + std::abs(decision.lat_offset_m)) * v_hat;
      }
    }
    g_ideal_xy = p_obj1_xy + offset_xy;
  }

  // Select optimal reachable safe Place node p*
  std::optional<spark_dsg::NodeId> best_place_id;
  double best_objective = std::numeric_limits<double>::infinity();

  for (const auto& [pid, walk_m] : reachable_walk_m) {
    const auto* p_node = places_layer.findNode(pid);
    if (p_node == nullptr) {
      continue;
    }
    const auto* p_attrs = p_node->tryAttributes<spark_dsg::PlaceNodeAttributes>();
    if (p_attrs == nullptr || p_attrs->distance <= robot_radius_m_) {
      continue;
    }
    const auto& object_meta=anchors.front()->attributes().metadata.get();
    const auto& place_meta=p_node->attributes().metadata.get();
    if (object_meta.contains("submap_id") &&
        (!place_meta.contains("submap_id") || place_meta.at("submap_id")!=object_meta.at("submap_id"))) continue;
    const Eigen::Vector2d p_xy = p_node->attributes().position.head<2>();
    const double objective = (p_xy - g_ideal_xy).norm() + kGeodesicTieBreakWeight * walk_m;
    if (objective < best_objective) {
      best_objective = objective;
      best_place_id = pid;
    }
  }

  if (!best_place_id.has_value()) {
    res.error_message = "No reachable safe Place satisfies r_clear > r_robot.";
    return res;
  }

  const auto& p_star = places_layer.getNode(*best_place_id);
  const double r_clear_star = p_star.attributes<spark_dsg::PlaceNodeAttributes>().distance;
  const double safe_disc_radius_m = std::max(0.0, r_clear_star - robot_radius_m_);

  const Eigen::Vector2d p_star_xy = p_star.attributes().position.head<2>();
  Eigen::Vector2d g_safe_xy = g_ideal_xy;
  const Eigen::Vector2d delta_xy = g_ideal_xy - p_star_xy;
  const double delta_norm = delta_xy.norm();
  if (delta_norm > safe_disc_radius_m) {
    if (delta_norm > kEpsilon) {
      g_safe_xy = p_star_xy + (safe_disc_radius_m / delta_norm) * delta_xy;
    } else {
      g_safe_xy = p_star_xy;
    }
  }

  // Orient terminal pose toward primary anchor landmark
  const Eigen::Vector2d look_at_xy = p_obj1_xy - g_safe_xy;
  double goal_yaw_rad = std::atan2(T_map_base_snap.linear()(1, 0),
                                   T_map_base_snap.linear()(0, 0));
  if (look_at_xy.norm() > kEpsilon) {
    goal_yaw_rad = std::atan2(look_at_xy.y(), look_at_xy.x());
  }

  res.target_place_id = *best_place_id;
  res.clearance_radius_m = r_clear_star;
  res.T_map_goal.setIdentity();
  res.T_map_goal.translation() =
      Eigen::Vector3d(g_safe_xy.x(), g_safe_xy.y(), p_star.attributes().position.z());
  res.T_map_goal.linear() =
      Eigen::AngleAxisd(goal_yaw_rad, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  res.action_type = SemanticActionType::kGotoPlace;
  res.success = true;
  return res;
}

}  // namespace dsg_reasoner_bridge
