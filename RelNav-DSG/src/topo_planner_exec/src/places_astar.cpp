#include "topo_planner_exec/places_astar.hpp"

#include <spark_dsg/edge_attributes.h>
#include <spark_dsg/node_attributes.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace topo_planner_exec {
namespace {

// A weighted Hydra edge records the minimum free radius along the entire segment.
double edge_clearance(const spark_dsg::SceneGraphLayer& layer, spark_dsg::NodeId a,
                      spark_dsg::NodeId b, double endpoint_clearance) {
  const auto& info = *layer.getEdge(a, b).info;
  return info.weighted ? std::min(endpoint_clearance, info.weight) : endpoint_clearance;
}

double point_to_segment_distance_m(const Eigen::Vector3d& pt,
                                   const Eigen::Vector3d& seg_a,
                                   const Eigen::Vector3d& seg_b) {
  const Eigen::Vector3d ab = seg_b - seg_a;
  const double ab_norm_sq = ab.squaredNorm();
  if (ab_norm_sq < 1.0e-12) {
    return (pt - seg_a).norm();
  }
  const double t = std::clamp((pt - seg_a).dot(ab) / ab_norm_sq, 0.0, 1.0);
  const Eigen::Vector3d proj = seg_a + t * ab;
  return (pt - proj).norm();
}

}  // namespace

PlacesAstar::PlacesAstar(double robot_radius_m,
                         double preferred_clearance_m,
                         double clearance_penalty_weight_m)
    : robot_radius_m_(robot_radius_m),
      preferred_clearance_m_(std::max(preferred_clearance_m, robot_radius_m + 1.0e-3)),
      clearance_penalty_weight_m_(std::max(0.0, clearance_penalty_weight_m)) {
  if (robot_radius_m_ <= 0.0) {
    throw std::invalid_argument("robot_radius_m must be strictly positive.");
  }
}

double PlacesAstar::get_node_clearance_m(const spark_dsg::SceneGraphNode& node) {
  if (const auto* place_attrs = node.tryAttributes<spark_dsg::PlaceNodeAttributes>()) {
    return place_attrs->distance;
  }
  return 0.0;
}

std::optional<spark_dsg::NodeId> PlacesAstar::find_nearest_valid_place(
    const spark_dsg::SceneGraphLayer& places_layer,
    const Eigen::Vector3d& query_pos_map_m) const {
  std::optional<spark_dsg::NodeId> best_id;
  double best_dist_sq = std::numeric_limits<double>::infinity();

  for (const auto& [node_id, node_ptr] : places_layer.nodes()) {
    if (!node_ptr) {
      continue;
    }
    const double clearance_m = get_node_clearance_m(*node_ptr);
    if (clearance_m <= robot_radius_m_) {
      continue;
    }
    const double dist_sq = (node_ptr->attributes().position - query_pos_map_m).squaredNorm();
    if (dist_sq < best_dist_sq) {
      best_dist_sq = dist_sq;
      best_id = node_id;
    }
  }
  return best_id;
}

std::optional<spark_dsg::NodeId> PlacesAstar::nearest_reachable_place(
    const spark_dsg::SceneGraphLayer& layer, spark_dsg::NodeId start,
    const Eigen::Vector3d& anchor_map_m) const {
  // Search the same clearance-filtered connected component as A*.
  std::unordered_set<spark_dsg::NodeId> visited{start};
  std::queue<spark_dsg::NodeId> queue;
  queue.push(start);
  std::optional<spark_dsg::NodeId> best;
  double best_distance = std::numeric_limits<double>::infinity();
  std::optional<spark_dsg::NodeId> edge_target;
  double closest_endpoint_sq = std::numeric_limits<double>::infinity();
  while (!queue.empty()) {
    const auto& node = layer.getNode(queue.front());
    queue.pop();
    // The goal projector uses a horizontal safety disc, even for elevated GVD vertices.
    const Eigen::Vector3d delta = node.attributes().position - anchor_map_m;
    if (delta.squaredNorm() < best_distance &&
        delta.head<2>().norm() + robot_radius_m_ <= get_node_clearance_m(node) + kEpsilon) {
      best = node.id;
      best_distance = delta.squaredNorm();
    }
    for (auto next : node.siblings()) {
      const auto& other = layer.getNode(next);
      const double clearance = edge_clearance(
          layer, node.id, next, std::min(get_node_clearance_m(node), get_node_clearance_m(other)));
      if (clearance <= robot_radius_m_) continue;
      if (visited.insert(next).second) queue.push(next);

      // Visit every undirected edge once, including non-tree edges. Only measured
      // edge weights support coverage beyond the two endpoint discs.
      if (node.id >= next || !layer.getEdge(node.id, next).info->weighted) continue;
      const Eigen::Vector2d a = delta.head<2>();
      const Eigen::Vector2d b = (other.attributes().position - anchor_map_m).head<2>();
      const Eigen::Vector2d ab = b - a;
      if (ab.squaredNorm() == 0.0) continue;
      const double t = std::clamp(-a.dot(ab) / ab.squaredNorm(), 0.0, 1.0);
      if ((a + t * ab).norm() + robot_radius_m_ > clearance) continue;
      const double endpoint_sq = std::min(a.squaredNorm(), b.squaredNorm());
      if (endpoint_sq < closest_endpoint_sq) {
        closest_endpoint_sq = endpoint_sq;
        edge_target = a.squaredNorm() <= b.squaredNorm() ? node.id : next;
      }
    }
  }
  return best ? best : edge_target;
}

PlannedTopoPath PlacesAstar::plan_route(const spark_dsg::SceneGraphLayer& places_layer,
                                        const Eigen::Vector3d& start_pos_map_m,
                                        spark_dsg::NodeId target_place_id) const {
  PlannedTopoPath output;
  const auto* target_node = places_layer.findNode(target_place_id);
  if (target_node == nullptr) {
    output.failure_reason = "Target Place node does not exist in PLACES layer.";
    return output;
  }
  const double target_clearance_m = get_node_clearance_m(*target_node);
  if (target_clearance_m <= robot_radius_m_) {
    output.failure_reason = "Target Place clearance violates robot physical radius.";
    return output;
  }

  const auto start_id_opt = find_nearest_valid_place(places_layer, start_pos_map_m);
  if (!start_id_opt.has_value()) {
    output.failure_reason = "No valid collision-free start Place node near robot.";
    return output;
  }
  const spark_dsg::NodeId start_id = *start_id_opt;
  const Eigen::Vector3d goal_pos_m = target_node->attributes().position;

  struct OpenEntry {
    double f_cost{0.0};
    spark_dsg::NodeId id{0};
    bool operator>(const OpenEntry& other) const { return f_cost > other.f_cost; }
  };

  std::priority_queue<OpenEntry, std::vector<OpenEntry>, std::greater<OpenEntry>> open_pq;
  std::unordered_map<spark_dsg::NodeId, double> g_score;
  std::unordered_map<spark_dsg::NodeId, spark_dsg::NodeId> came_from;

  const auto& start_node = places_layer.getNode(start_id);
  g_score[start_id] = 0.0;
  open_pq.push({(start_node.attributes().position - goal_pos_m).norm(), start_id});

  const double inv_pref_gap = 1.0 / (preferred_clearance_m_ - robot_radius_m_);
  bool reached = false;

  while (!open_pq.empty()) {
    const OpenEntry current = open_pq.top();
    open_pq.pop();

    if (current.id == target_place_id) {
      reached = true;
      break;
    }

    const auto g_it = g_score.find(current.id);
    if (g_it == g_score.end()) {
      continue;
    }
    const double current_g = g_it->second;
    const auto* u_node = places_layer.findNode(current.id);
    if (u_node == nullptr) {
      continue;
    }
    const Eigen::Vector3d& pos_u = u_node->attributes().position;
    const double clear_u = get_node_clearance_m(*u_node);
    if (current.f_cost > current_g + (pos_u - goal_pos_m).norm() + kEpsilon) {
      continue;
    }

    for (const spark_dsg::NodeId neighbor_id : u_node->siblings()) {
      const auto* v_node = places_layer.findNode(neighbor_id);
      if (v_node == nullptr) {
        continue;
      }
      const double clear_v = get_node_clearance_m(*v_node);
      const double edge_clearance_m = edge_clearance(
          places_layer, current.id, neighbor_id, std::min(clear_u, clear_v));
      if (edge_clearance_m <= robot_radius_m_) {
        continue;  // Hard physical collision constraint: r_uv <= r_robot -> cost = inf
      }

      const Eigen::Vector3d& pos_v = v_node->attributes().position;
      const double euclid_len_m = (pos_u - pos_v).norm();
      const double inv_gap = 1.0 / (edge_clearance_m - robot_radius_m_);
      const double penalty =
          clearance_penalty_weight_m_ * std::max(0.0, inv_gap - inv_pref_gap);
      const double edge_cost = euclid_len_m * (1.0 + penalty);

      const double tentative_g = current_g + edge_cost;
      const auto v_it = g_score.find(neighbor_id);
      if (v_it == g_score.end() || tentative_g + kEpsilon < v_it->second) {
        g_score[neighbor_id] = tentative_g;
        came_from[neighbor_id] = current.id;
        const double h_cost = (pos_v - goal_pos_m).norm();
        open_pq.push({tentative_g + h_cost, neighbor_id});
      }
    }
  }

  if (!reached) {
    output.failure_reason = "No collision-free topological path connects start and target Places.";
    return output;
  }

  std::vector<PlannedWaypoint> raw_chain;
  spark_dsg::NodeId trace_id = target_place_id;
  while (true) {
    const auto& node = places_layer.getNode(trace_id);
    PlannedWaypoint wp;
    wp.place_id = trace_id;
    wp.position_map_m = node.attributes().position;
    wp.clearance_radius_m = get_node_clearance_m(node);
    raw_chain.push_back(wp);
    if (trace_id == start_id) {
      break;
    }
    trace_id = came_from.at(trace_id);
  }
  std::reverse(raw_chain.begin(), raw_chain.end());

  output.waypoints = prune_collinear_waypoints(places_layer, raw_chain);
  double length_m = 0.0;
  for (size_t i = 1; i < output.waypoints.size(); ++i) {
    length_m += (output.waypoints[i].position_map_m - output.waypoints[i - 1].position_map_m).norm();
  }
  output.total_length_m = length_m;
  output.success = true;
  return output;
}

std::vector<PlannedWaypoint> PlacesAstar::prune_collinear_waypoints(
    const spark_dsg::SceneGraphLayer& places_layer,
    const std::vector<PlannedWaypoint>& raw_chain) const {
  if (raw_chain.size() <= 2) {
    return raw_chain;
  }

  std::vector<PlannedWaypoint> pruned;
  pruned.push_back(raw_chain.front());

  size_t anchor_idx = 0;
  while (anchor_idx + 1 < raw_chain.size()) {
    size_t best_next = anchor_idx + 1;
    for (size_t candidate_idx = anchor_idx + 2; candidate_idx < raw_chain.size(); ++candidate_idx) {
      const Eigen::Vector3d& seg_a = raw_chain[anchor_idx].position_map_m;
      const Eigen::Vector3d& seg_b = raw_chain[candidate_idx].position_map_m;
      if ((seg_b - seg_a).norm() > kMaxShortcutLengthM) {
        break;
      }

      // A shortcut must not reintroduce a measured bottleneck rejected by A*.
      const auto* edge = places_layer.findEdge(raw_chain[anchor_idx].place_id,
                                               raw_chain[candidate_idx].place_id);
      if (edge && edge->info->weighted && edge->info->weight <= robot_radius_m_) break;
      bool envelope_safe = true;
      for (size_t mid_idx = anchor_idx + 1; mid_idx < candidate_idx; ++mid_idx) {
        const double perp_dist_m =
            point_to_segment_distance_m(raw_chain[mid_idx].position_map_m, seg_a, seg_b);
        if (perp_dist_m + robot_radius_m_ >= raw_chain[mid_idx].clearance_radius_m) {
          envelope_safe = false;
          break;
        }
      }
      if (!envelope_safe) {
        break;
      }
      best_next = candidate_idx;
    }
    pruned.push_back(raw_chain[best_next]);
    anchor_idx = best_next;
  }

  return pruned;
}

}  // namespace topo_planner_exec
