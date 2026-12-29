#pragma once

#include "dsg_reasoner_bridge/map_package.hpp"
#include "topo_planner_exec/places_astar.hpp"

#include <nlohmann/json.hpp>
#include <spark_dsg/graph_utilities.h>
#include <spark_dsg/edge_attributes.h>
#include <spark_dsg/node_attributes.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace dsg_reasoner_bridge::detail {

// Elevated GVD nodes can project onto furniture. Check the body-height slice
// of the stored depth index independently of graph connectivity. Require three
// returns per image in two keyframes to reject isolated depth outliers.
inline bool anchor_obstructed(const MapPackageData& pkg, const Eigen::Vector3d& anchor,
                              double radius_m) {
  constexpr double half_height_m = 0.08;
  const auto& cal = pkg.calibration;
  const double bound = std::hypot(radius_m, half_height_m);
  int views = 0;
  for (const auto& kf : pkg.keyframes) {
    const auto& depth = kf.depth_lowres_m;
    if (depth.empty()) continue;
    if (depth.type() != CV_32FC1) throw std::invalid_argument("Expected metric keyframe depth");
    const auto pose = kf.T_map_base * cal.T_base_camera;
    const Eigen::Vector3d target = pose.inverse() * anchor;
    if (target.z() + bound <= 0.25 || target.z() - bound >= 5.5) continue;
    int hits = 0;
    // Use the same rays before and after serialization to the 1/4 index.
    const int width = cal.width == 848 ? 212 : 160;
    for (int v = 0; v < 120 && hits < 3; ++v) {
      const auto* row = depth.ptr<float>(v * depth.rows / 120);
      const double y = (v * cal.height / 120.0 - cal.K[5]) / cal.K[4];
      if (std::abs(target.y() - y * target.z()) > bound * std::hypot(1.0, y)) continue;
      for (int u = 0; u < width; ++u) {
        const double z = row[u * depth.cols / width];
        if (!(z > 0.25 && z < 5.5) || std::abs(z - target.z()) > bound) continue;
        const double x = (u * cal.width / double(width) - cal.K[2]) / cal.K[0];
        const Eigen::Vector3d delta = pose.linear() * (Eigen::Vector3d(x * z, y * z, z) - target);
        if (std::abs(delta.z()) <= half_height_m &&
            delta.head<2>().squaredNorm() <= radius_m * radius_m && ++hits >= 3) break;
      }
    }
    if (hits >= 3 && ++views >= 2) return true;
  }
  return false;
}

// Static map connectivity, before route-specific forbidden zones and temporary blocks.
// Coverage of the main component and attachment to the robot's start are distinct.
inline nlohmann::json places_coverage(const MapPackageData& pkg, double radius_m) {
  using namespace spark_dsg;
  const auto& layer = pkg.dsg->getLayer(DsgLayers::PLACES);
  const auto components = graph_utilities::getConnectedComponents(layer,
      [radius_m](const SceneGraphNode& node) {
        const auto* place = node.tryAttributes<PlaceNodeAttributes>();
        return place && place->distance > radius_m;
      },
      [radius_m](const SceneGraphEdge& edge) {
        return !edge.info->weighted || edge.info->weight > radius_m;
      });
  topo_planner_exec::PlacesAstar planner(radius_m, 0.60, 0.25);
  std::optional<NodeId> start;
  if (!pkg.keyframes.empty()) {
    start = planner.find_nearest_valid_place(layer, pkg.keyframes.front().T_map_base.translation());
  }
  size_t eligible = 0;
  const std::vector<NodeId>* main = nullptr;
  for (const auto& component : components) {
    eligible += component.size();
    if (!main || component.size() > main->size() ||
        (component.size() == main->size() && start &&
         std::find(component.begin(), component.end(), *start) != component.end())) {
      main = &component;
    }
  }
  const auto raw = graph_utilities::getConnectedComponents<SceneGraphLayer, std::unordered_set<NodeId>>(layer,
      [](const SceneGraphNode&) { return true; }, [](const SceneGraphEdge&) { return true; });
  // Label components once. A separate BFS per keyframe is expensive on native GVDs.
  auto labels = [](const auto& groups) {
    std::unordered_map<NodeId, NodeId> index;
    for (const auto& group : groups) {
      for (NodeId id : group) index.emplace(id, group.front());
    }
    return index;
  };
  const auto original = labels(raw);
  const auto safe = labels(components);
  const bool start_on_main = start && main && safe.at(*start) == main->front();

  // Cache the horizontal discs and measured edge capsules used by PlacesAstar.
  // A point-sized probe distinguishes absent coverage from failed robot attachment.
  struct Region {
    NodeId id;
    Eigen::Vector2d a, ab;
    double clearance;
    bool edge;
  };
  std::vector<Region> regions;
  for (const auto& [id, node] : layer.nodes()) {
    const auto* place = node->tryAttributes<PlaceNodeAttributes>();
    if (!place) continue;
    regions.push_back({id, place->position.head<2>(), Eigen::Vector2d::Zero(), place->distance, false});
    for (NodeId next : node->siblings()) {
      if (next <= id) continue;
      const auto& info = layer.getEdge(id, next).info;
      const auto* other = layer.getNode(next).tryAttributes<PlaceNodeAttributes>();
      if (!info->weighted || !other) continue;
      const Eigen::Vector2d ab = (other->position - place->position).head<2>();
      if (ab.squaredNorm() == 0) continue;
      const double clearance = std::min<double>({place->distance, other->distance, info->weight});
      regions.push_back({id, place->position.head<2>(), ab, clearance, true});
    }
  }

  size_t reachable = 0;
  std::vector<uint64_t> obstructed;
  std::vector<uint64_t> island_keys, missing, disconnected, filtered, attachment;
  for (const auto& kf : pkg.keyframes) {
    const Eigen::Vector2d p = kf.T_map_base.translation().head<2>();
    bool covered = false, same_raw = false, same_safe = false, attached_raw = false;
    bool attached = false, on_main = false, from_start = false;
    for (const auto& r : regions) {
      const Eigen::Vector2d delta = p - r.a;
      const double t = r.edge ? std::clamp(delta.dot(r.ab) / r.ab.squaredNorm(), 0.0, 1.0) : 0;
      const double distance = (delta - t * r.ab).norm();
      const double tolerance = r.edge ? 0 : topo_planner_exec::PlacesAstar::kEpsilon;
      if (distance > r.clearance + tolerance) continue;
      covered = true;
      const bool raw_connected = start && original.at(*start) == original.at(r.id);
      same_raw |= raw_connected;
      if (!(r.clearance > radius_m)) continue;
      const auto component = safe.at(r.id);
      const bool connected = start && component == safe.at(*start);
      same_safe |= connected;
      if (distance + radius_m > r.clearance + tolerance) continue;
      attached = true;
      attached_raw |= raw_connected;
      on_main |= component == main->front();
      from_start |= connected;
      if (on_main && from_start) break;
    }
    const auto id = kf.keyframe_id;
    if (attached && !on_main) island_keys.push_back(id);
    if (from_start) {
      ++reachable;
      if (anchor_obstructed(pkg, kf.T_map_base.translation(), radius_m)) obstructed.push_back(id);
    } else if (!covered) missing.push_back(id);
    else if (!start) attachment.push_back(id);
    else if (!same_raw) disconnected.push_back(id);
    else if (attached_raw || !same_safe) filtered.push_back(id);
    else attachment.push_back(id);
  }
  std::vector<std::string> off_main, blocked;
  for (const auto& cp : pkg.checkpoints) {
    if (!main || !planner.nearest_reachable_place(layer, main->front(), cp.T_map_goal.translation())) {
      off_main.push_back(cp.checkpoint_id);
    } else if (anchor_obstructed(pkg, cp.T_map_goal.translation(), radius_m)) {
      blocked.push_back(cp.checkpoint_id);
    }
  }
  const size_t count = pkg.keyframes.size();
  const size_t largest = main ? main->size() : 0;
  return {{"map_version", pkg.map_version}, {"radius_m", radius_m}, {"places", layer.numNodes()},
          {"raw_components", raw.size()}, {"keyframes", count}, {"from_start", reachable},
          {"from_start_pct", count ? 100.0 * reachable / count : 0.0},
          {"obstructed_anchors", obstructed}, {"obstructed_checkpoints", blocked},
          {"checked_anchor_pct", count ? 100.0 * (reachable - obstructed.size()) / count : 0.0},
          {"unreachable_keyframes", {{"no_coverage", missing}, {"raw_island", disconnected},
                                     {"clearance", filtered}, {"attachment", attachment}}},
          {"eligible_places", eligible}, {"components", components.size()}, {"main_places", largest},
          {"main_coverage_pct", eligible ? 100.0 * largest / eligible : 0.0},
          {"start_on_main", start_on_main}, {"island_only_keyframes", island_keys},
          {"checkpoints_off_main", off_main}};
}

inline void require_connected_places(const nlohmann::json& report) {
  if (!report.at("start_on_main").get<bool>() || !report.at("island_only_keyframes").empty() ||
      !report.at("obstructed_checkpoints").empty() || !report.at("checkpoints_off_main").empty()) {
    throw std::runtime_error("Places validation failed: " + report.dump());
  }
}

}  // namespace dsg_reasoner_bridge::detail
