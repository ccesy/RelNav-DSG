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

DisambiguationStep clamp_disambiguation_step(double dx_m, double dy_m, double dyaw_rad,
                                             double max_dist_m, double max_yaw_rad) {
  Eigen::Vector2d disp(dx_m, dy_m);
  const double norm = disp.norm();
  if (norm > max_dist_m && norm > 1.0e-9) {
    disp *= (max_dist_m / norm);
  }
  const double wrapped = std::atan2(std::sin(dyaw_rad), std::cos(dyaw_rad));
  const double clamped_yaw = std::clamp(wrapped, -max_yaw_rad, max_yaw_rad);
  return {disp.x(), disp.y(), clamped_yaw};
}

bool requires_route_revalidation(const Eigen::Isometry3d& T_odom_map_old,
                                 const Eigen::Isometry3d& T_odom_map_new,
                                 const Eigen::Vector2d& segment_dir_odom,
                                 const Eigen::Vector3d& p_base_odom) {
  const Eigen::Isometry3d delta = T_odom_map_old * T_odom_map_new.inverse();
  const Eigen::Vector3d local_shift = delta * p_base_odom - p_base_odom;
  const Eigen::Vector2d dp = local_shift.head<2>();
  const double total_shift_m = local_shift.norm();
  const double yaw_shift_rad = std::abs(std::atan2(delta.linear()(1, 0), delta.linear()(0, 0)));
  if (total_shift_m >= 0.40 || yaw_shift_rad >= 10.0 * M_PI / 180.0) {
    return true;
  }
  const double dir_norm = segment_dir_odom.norm();
  if (dir_norm <= 1.0e-6) {
    return total_shift_m >= 0.25;
  }
  const Eigen::Vector2d unit = segment_dir_odom / dir_norm;
  const double along = dp.dot(unit);
  const double lateral_m = (dp - along * unit).norm();
  return lateral_m >= 0.25;
}

BlockedEdgeMatch locate_blocked_raw_edge(const std::vector<Eigen::Vector3d>& pruned_waypoints_map,
                                         const std::vector<uint64_t>& raw_place_ids,
                                         const std::vector<uint32_t>& waypoint_raw_indices,
                                         size_t current_wp_idx,
                                         const Eigen::Vector3d& robot_pos_map,
                                         double probe_ahead_m,
                                         const spark_dsg::SceneGraphLayer* places_layer) {
  BlockedEdgeMatch match;
  match.blocked_point_map = robot_pos_map;
  if (pruned_waypoints_map.empty()) {
    return match;
  }

  const size_t k = std::min(current_wp_idx, pruned_waypoints_map.size() - 1);
  const Eigen::Vector3d& wp_k = pruned_waypoints_map[k];
  const Eigen::Vector3d to_wp = wp_k - robot_pos_map;
  const double dist_to_wp = to_wp.norm();
  if (dist_to_wp > 1.0e-6) {
    const double d_probe = std::min(std::max(0.0, probe_ahead_m), dist_to_wp);
    match.blocked_point_map = robot_pos_map + d_probe * (to_wp / dist_to_wp);
  } else {
    match.blocked_point_map = wp_k;
  }

  if (raw_place_ids.empty()) {
    return match;
  }
  if (raw_place_ids.size() == 1) {
    match.edge_from = raw_place_ids[0];
    match.edge_to = raw_place_ids[0];
    return match;
  }

  size_t idx_start = 0;
  size_t idx_end = raw_place_ids.size() - 1;
  if (waypoint_raw_indices.size() == pruned_waypoints_map.size()) {
    idx_start = (k == 0)
                    ? 0
                    : std::min<size_t>(waypoint_raw_indices[k - 1], raw_place_ids.size() - 1);
    idx_end = std::min<size_t>(waypoint_raw_indices[k], raw_place_ids.size() - 1);
  }
  if (idx_start >= idx_end) {
    if (idx_end > 0) {
      idx_start = idx_end - 1;
    } else {
      idx_end = 1;
    }
  }

  const Eigen::Vector3d chain_a = (k == 0) ? robot_pos_map : pruned_waypoints_map[k - 1];
  const Eigen::Vector3d chain_b = wp_k;
  const double denom = static_cast<double>(std::max<size_t>(1, idx_end - idx_start));

  double best_dist = std::numeric_limits<double>::infinity();
  for (size_t m = idx_start; m < idx_end; ++m) {
    Eigen::Vector3d pos_a;
    Eigen::Vector3d pos_b;
    bool have_nodes = false;
    if (places_layer != nullptr) {
      const auto* na = places_layer->findNode(raw_place_ids[m]);
      const auto* nb = places_layer->findNode(raw_place_ids[m + 1]);
      if (na != nullptr && nb != nullptr) {
        pos_a = na->attributes().position;
        pos_b = nb->attributes().position;
        have_nodes = true;
      }
    }
    if (!have_nodes) {
      const double alpha0 = static_cast<double>(m - idx_start) / denom;
      const double alpha1 = static_cast<double>(m + 1 - idx_start) / denom;
      pos_a = chain_a + alpha0 * (chain_b - chain_a);
      pos_b = chain_a + alpha1 * (chain_b - chain_a);
    }
    const double d = point_to_segment_distance_m(match.blocked_point_map, pos_a, pos_b);
    if (d < best_dist) {
      best_dist = d;
      match.edge_from = raw_place_ids[m];
      match.edge_to = raw_place_ids[m + 1];
    }
  }
  return match;
}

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

void PlacesAstar::bind_session(uint64_t session_id, const std::string& map_version) {
  if (session_id != bound_session_id_ || map_version != bound_map_version_) {
    blocked_edges_.clear();
    blocked_spheres_.clear();
    bound_session_id_ = session_id;
    bound_map_version_ = map_version;
  }
}

void PlacesAstar::set_forbidden_zones(std::vector<BlockedSphere> zones) {
  forbidden_zones_ = std::move(zones);
}

void PlacesAstar::record_blocked(uint64_t edge_from, uint64_t edge_to,
                                 const Eigen::Vector3d& blocked_point_map,
                                 double sphere_radius_m, double now_s, double ttl_s) {
  const double expire_s = (ttl_s > 0.0) ? (now_s + ttl_s) : 0.0;
  if (edge_from != 0 && edge_to != 0 && edge_from != edge_to) {
    const uint64_t u = std::min(edge_from, edge_to);
    const uint64_t v = std::max(edge_from, edge_to);
    bool updated = false;
    for (auto& entry : blocked_edges_) {
      if (entry.u == u && entry.v == v) {
        entry.expire_time_s = (expire_s == 0.0 || entry.expire_time_s == 0.0)
                                  ? 0.0
                                  : std::max(entry.expire_time_s, expire_s);
        updated = true;
        break;
      }
    }
    if (!updated) {
      blocked_edges_.push_back({u, v, expire_s});
    }
  }
  if (sphere_radius_m > 0.0 && blocked_point_map.allFinite()) {
    bool merged = false;
    for (auto& s : blocked_spheres_) {
      if ((s.center_map_m - blocked_point_map).norm() <= 0.20) {
        s.radius_m = std::max(s.radius_m, sphere_radius_m);
        s.expire_time_s = (expire_s == 0.0 || s.expire_time_s == 0.0)
                              ? 0.0
                              : std::max(s.expire_time_s, expire_s);
        merged = true;
        break;
      }
    }
    if (!merged) {
      blocked_spheres_.push_back({blocked_point_map, sphere_radius_m, expire_s});
    }
  }
}

void PlacesAstar::record_blocked_from_point(const spark_dsg::SceneGraphLayer& places_layer,
                                            uint64_t hint_from, uint64_t hint_to,
                                            const Eigen::Vector3d& blocked_point_map,
                                            double sphere_radius_m, double now_s, double ttl_s) {
  record_blocked(hint_from, hint_to, blocked_point_map, sphere_radius_m, now_s, ttl_s);
  if (hint_from != 0 && hint_to != 0 && hint_from != hint_to &&
      places_layer.hasEdge(hint_from, hint_to)) {
    return;
  }
  if (!blocked_point_map.allFinite()) {
    return;
  }
  double best_dist = sphere_radius_m + robot_radius_m_ + 0.50;
  uint64_t best_u = 0;
  uint64_t best_v = 0;
  for (const auto& [key, edge] : places_layer.edges()) {
    (void)key;
    const auto* na = places_layer.findNode(edge.source);
    const auto* nb = places_layer.findNode(edge.target);
    if (!na || !nb) continue;
    const double d = point_to_segment_distance_m(
        blocked_point_map, na->attributes().position, nb->attributes().position);
    if (d < best_dist) {
      best_dist = d;
      best_u = edge.source;
      best_v = edge.target;
    }
  }
  if (best_u != 0 && best_v != 0 && best_u != best_v) {
    record_blocked(best_u, best_v, blocked_point_map, 0.0, now_s, ttl_s);
  }
}

void PlacesAstar::prune_expired(double now_s) {
  blocked_edges_.erase(
      std::remove_if(blocked_edges_.begin(), blocked_edges_.end(),
                     [now_s](const TimedEdgeBlock& e) {
                       return e.expire_time_s > 0.0 && e.expire_time_s <= now_s;
                     }),
      blocked_edges_.end());
  blocked_spheres_.erase(
      std::remove_if(blocked_spheres_.begin(), blocked_spheres_.end(),
                     [now_s](const BlockedSphere& s) {
                       return s.expire_time_s > 0.0 && s.expire_time_s <= now_s;
                     }),
      blocked_spheres_.end());
}

void PlacesAstar::clear_obstacle_near(const Eigen::Vector3d& cleared_point_map,
                                      double clear_radius_m) {
  blocked_spheres_.erase(
      std::remove_if(blocked_spheres_.begin(), blocked_spheres_.end(),
                     [&](const BlockedSphere& s) {
                       return (s.center_map_m - cleared_point_map).norm() <= clear_radius_m;
                     }),
      blocked_spheres_.end());
}

bool PlacesAstar::is_point_in_spheres(const Eigen::Vector3d& pt) const {
  auto check = [&](const std::vector<BlockedSphere>& list) {
    for (const auto& s : list) {
      if ((pt - s.center_map_m).norm() <= s.radius_m + robot_radius_m_) {
        return true;
      }
    }
    return false;
  };
  return check(blocked_spheres_) || check(forbidden_zones_);
}

bool PlacesAstar::is_segment_blocked_by_spheres(const Eigen::Vector3d& seg_a,
                                                const Eigen::Vector3d& seg_b) const {
  auto check = [&](const std::vector<BlockedSphere>& list) {
    for (const auto& s : list) {
      if (point_to_segment_distance_m(s.center_map_m, seg_a, seg_b) <=
          s.radius_m + robot_radius_m_) {
        return true;
      }
    }
    return false;
  };
  return check(blocked_spheres_) || check(forbidden_zones_);
}

bool PlacesAstar::is_edge_blocked(const spark_dsg::SceneGraphLayer& layer,
                                  spark_dsg::NodeId a, spark_dsg::NodeId b) const {
  const uint64_t u = std::min<uint64_t>(a, b);
  const uint64_t v = std::max<uint64_t>(a, b);
  for (const auto& e : blocked_edges_) {
    if (e.u == u && e.v == v) {
      return true;
    }
  }
  const auto* na = layer.findNode(a);
  const auto* nb = layer.findNode(b);
  if (!na || !nb) {
    return true;
  }
  return is_segment_blocked_by_spheres(na->attributes().position, nb->attributes().position);
}

std::optional<spark_dsg::NodeId> PlacesAstar::find_nearest_valid_place(
    const spark_dsg::SceneGraphLayer& places_layer,
    const Eigen::Vector3d& query_pos_map_m) const {
  std::unordered_map<spark_dsg::NodeId, size_t> comp_size;
  size_t max_comp = 0;

  for (const auto& [seed_id, seed_ptr] : places_layer.nodes()) {
    if (!seed_ptr || get_node_clearance_m(*seed_ptr) <= robot_radius_m_ ||
        is_point_in_spheres(seed_ptr->attributes().position) ||
        comp_size.count(seed_id)) {
      continue;
    }
    std::vector<spark_dsg::NodeId> component;
    std::queue<spark_dsg::NodeId> q;
    q.push(seed_id);
    comp_size[seed_id] = 0;
    while (!q.empty()) {
      const auto u = q.front();
      q.pop();
      component.push_back(u);
      const auto& node = places_layer.getNode(u);
      const double u_clear = get_node_clearance_m(node);
      for (const auto v : node.siblings()) {
        if (comp_size.count(v)) continue;
        const auto& other = places_layer.getNode(v);
        if (is_point_in_spheres(other.attributes().position)) continue;
        const double v_clear = get_node_clearance_m(other);
        if (v_clear <= robot_radius_m_) continue;
        if (edge_clearance(places_layer, u, v, std::min(u_clear, v_clear)) <= robot_radius_m_) {
          continue;
        }
        if (is_edge_blocked(places_layer, u, v)) continue;
        comp_size[v] = 0;
        q.push(v);
      }
    }
    max_comp = std::max(max_comp, component.size());
    for (const auto id : component) comp_size[id] = component.size();
  }

  auto entry_segment_safe = [&](const Eigen::Vector3d& node_pos) {
    auto safe_against = [&](const std::vector<BlockedSphere>& list) {
      for (const auto& s : list) {
        const double R = s.radius_m + robot_radius_m_;
        if ((node_pos - s.center_map_m).norm() <= R) return false;
        if ((query_pos_map_m - s.center_map_m).norm() > R) {
          if (point_to_segment_distance_m(s.center_map_m, query_pos_map_m, node_pos) <= R) {
            return false;
          }
        } else {
          // Robot stopped slightly inside inflated radius: allow pure retreat away from center.
          if ((s.center_map_m - query_pos_map_m).dot(node_pos - query_pos_map_m) > 0.0) {
            return false;
          }
        }
      }
      return true;
    };
    return safe_against(blocked_spheres_) && safe_against(forbidden_zones_);
  };

  std::optional<spark_dsg::NodeId> best_any;
  double best_any_sq = std::numeric_limits<double>::infinity();
  std::optional<spark_dsg::NodeId> best_main;
  double best_main_sq = std::numeric_limits<double>::infinity();

  for (const auto& [node_id, sz] : comp_size) {
    const auto& node = places_layer.getNode(node_id);
    if (!entry_segment_safe(node.attributes().position)) {
      continue;
    }
    const double dist_sq = (node.attributes().position - query_pos_map_m).squaredNorm();
    if (dist_sq < best_any_sq) {
      best_any_sq = dist_sq;
      best_any = node_id;
    }
    if ((sz == max_comp || sz * 4 >= max_comp) && dist_sq < best_main_sq) {
      best_main_sq = dist_sq;
      best_main = node_id;
    }
  }
  if (best_main && std::sqrt(best_main_sq) <= std::max(2.0, std::sqrt(best_any_sq) + 1.5)) {
    return best_main;
  }
  return best_any;
}

std::optional<spark_dsg::NodeId> PlacesAstar::nearest_reachable_place(
    const spark_dsg::SceneGraphLayer& layer, spark_dsg::NodeId start,
    const Eigen::Vector3d& anchor_map_m) const {
  if (is_point_in_spheres(anchor_map_m)) {
    return std::nullopt;
  }
  const auto* start_ptr = layer.findNode(start);
  if (!start_ptr || is_point_in_spheres(start_ptr->attributes().position)) {
    return std::nullopt;
  }
  // Search the same clearance- and blockage-filtered connected component as A*.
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
        delta.head<2>().norm() + robot_radius_m_ <= get_node_clearance_m(node) + kEpsilon &&
        !is_segment_blocked_by_spheres(node.attributes().position, anchor_map_m)) {
      best = node.id;
      best_distance = delta.squaredNorm();
    }
    for (auto next : node.siblings()) {
      const auto& other = layer.getNode(next);
      if (is_point_in_spheres(other.attributes().position)) continue;
      const double clearance = edge_clearance(
          layer, node.id, next, std::min(get_node_clearance_m(node), get_node_clearance_m(other)));
      if (clearance <= robot_radius_m_) continue;
      if (is_edge_blocked(layer, node.id, next)) continue;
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
      const spark_dsg::NodeId candidate_ep = a.squaredNorm() <= b.squaredNorm() ? node.id : next;
      const auto& ep_pos = layer.getNode(candidate_ep).attributes().position;
      if (is_segment_blocked_by_spheres(ep_pos, anchor_map_m)) continue;
      const double endpoint_sq = std::min(a.squaredNorm(), b.squaredNorm());
      if (endpoint_sq < closest_endpoint_sq) {
        closest_endpoint_sq = endpoint_sq;
        edge_target = candidate_ep;
      }
    }
  }
  return best ? best : edge_target;
}

PlannedTopoPath PlacesAstar::plan_route(
    const spark_dsg::SceneGraphLayer& places_layer,
    const Eigen::Vector3d& start_pos_map_m,
    spark_dsg::NodeId target_place_id,
    const std::optional<Eigen::Vector3d>& final_goal_map_m) const {
  PlannedTopoPath output;
  const auto* target_node = places_layer.findNode(target_place_id);
  if (target_node == nullptr) {
    output.failure_reason = "Target Place node does not exist in PLACES layer.";
    return output;
  }
  const double target_clearance_m = get_node_clearance_m(*target_node);
  if (target_clearance_m <= robot_radius_m_ ||
      is_point_in_spheres(target_node->attributes().position)) {
    output.failure_reason = "Target Place clearance violates robot physical radius or blocked zone.";
    return output;
  }
  if (final_goal_map_m &&
      (is_point_in_spheres(*final_goal_map_m) ||
       is_segment_blocked_by_spheres(target_node->attributes().position, *final_goal_map_m))) {
    output.failure_reason = "Terminal approach segment intersects blocked zone.";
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
      if (v_node == nullptr || is_point_in_spheres(v_node->attributes().position)) {
        continue;
      }
      const double clear_v = get_node_clearance_m(*v_node);
      const double edge_clearance_m = edge_clearance(
          places_layer, current.id, neighbor_id, std::min(clear_u, clear_v));
      if (edge_clearance_m <= robot_radius_m_) {
        continue;  // Hard physical collision constraint: r_uv <= r_robot -> cost = inf
      }
      if (is_edge_blocked(places_layer, current.id, neighbor_id)) {
        continue;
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

  output.waypoints =
      prune_collinear_waypoints(places_layer, raw_chain, start_pos_map_m, final_goal_map_m);
  for (const auto& wp : raw_chain) {
    if (output.waypoint_raw_indices.size() < output.waypoints.size() &&
        output.waypoints[output.waypoint_raw_indices.size()].place_id == wp.place_id) {
      output.waypoint_raw_indices.push_back(output.raw_place_ids.size());
    }
    output.raw_place_ids.push_back(wp.place_id);
  }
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
    const std::vector<PlannedWaypoint>& raw_chain,
    const Eigen::Vector3d& start_pos_map_m,
    const std::optional<Eigen::Vector3d>& final_goal_map_m) const {
  (void)start_pos_map_m;
  (void)final_goal_map_m;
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

      // A shortcut must not reintroduce a measured bottleneck or pass through a blocked sphere.
      const auto* edge = places_layer.findEdge(raw_chain[anchor_idx].place_id,
                                               raw_chain[candidate_idx].place_id);
      if (edge && edge->info->weighted && edge->info->weight <= robot_radius_m_) break;
      if (is_segment_blocked_by_spheres(seg_a, seg_b)) {
        continue;
      }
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
