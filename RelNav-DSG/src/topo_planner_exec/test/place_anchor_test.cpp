#include "topo_planner_exec/places_astar.hpp"
#include <spark_dsg/edge_attributes.h>
#include <spark_dsg/node_attributes.h>
#include <iostream>

int main() {
  using namespace spark_dsg;
  topo_planner_exec::PlacesAstar astar(0.36, 0.6, 0.25);
  const Eigen::Vector3d goal(2.0, 0.0, 0.0);
  for (NodeId target : {2, 3}) {
    SceneGraphLayer places(DsgLayers::PLACES);
    auto insert = [&](NodeId id, double x, double clearance) {
      auto attrs = std::make_unique<PlaceNodeAttributes>(clearance, 1);
      attrs->position = Eigen::Vector3d(x, 0.0, 0.0);
      places.emplaceNode(id, std::move(attrs));
    };
    insert(1, 0, 0.8);
    insert(target, 2.1, 0.8);
    insert(5 - target, 2.0, 0.8);  // Closest, but only reachable through a narrow passage.
    insert(4, 1.0, 0.2);
    places.insertEdge(1, 4);
    places.insertEdge(4, 5 - target);
    if (astar.nearest_reachable_place(places, 1, goal)) throw std::runtime_error("Disconnected anchor");
    places.insertEdge(1, target, std::make_unique<EdgeAttributes>(0.30));
    if (astar.nearest_reachable_place(places, 1, goal) ||
        astar.plan_route(places, Eigen::Vector3d::Zero(), target).success) {
      throw std::runtime_error("Narrow edge between two clear Places");
    }
    places.removeEdge(1, target);
    places.insertEdge(1, target, std::make_unique<EdgeAttributes>(0.60));
    if (astar.nearest_reachable_place(places, 1, goal) != target ||
        !astar.plan_route(places, Eigen::Vector3d::Zero(), target).success) {
      throw std::runtime_error("Failed to resolve renumbered Place");
    }
  }
  // Endpoints are uncovered. The only valid capsule is a non-tree edge.
  SceneGraphLayer gap(DsgLayers::PLACES);
  auto add = [&](NodeId id, double x, double y, double z) {
    auto attrs = std::make_unique<PlaceNodeAttributes>(0.75, 1);
    attrs->position = {x, y, z};
    gap.emplaceNode(id, std::move(attrs));
  };
  add(1, 1.0, 3.0, 0.0);
  add(2, 0.0, 0.0, 0.0);
  add(3, 2.0, 0.0, 1.5);
  gap.insertEdge(1, 2);
  gap.insertEdge(1, 3);
  gap.insertEdge(2, 3);
  auto match = [&](double x, double y) {
    return astar.nearest_reachable_place(gap, 1, Eigen::Vector3d(x, y, 0));
  };
  if (match(1.1, 0)) throw std::runtime_error("Unmeasured corridor");
  gap.removeEdge(2, 3);
  gap.insertEdge(2, 3, std::make_unique<EdgeAttributes>(0.61));
  if (match(1.1, 0.25) != 3 || match(0.9, -0.24) != 2 ||
      match(1.0, 0.251) || match(2.41, 0.0)) {
    throw std::runtime_error("XY capsule projection or clearance");
  }
  gap.removeEdge(2, 3);
  gap.insertEdge(2, 3, std::make_unique<EdgeAttributes>(0.36));
  if (match(1.0, 0)) throw std::runtime_error("Bottleneck accepted");
  // Recorded rectangle-1 triangle, translated to the first Place. The middle
  // sphere covers the chord geometrically, but Hydra measured a narrow passage.
  SceneGraphLayer corridor(DsgLayers::PLACES);
  auto place = [&](NodeId id, Eigen::Vector3d position, double clearance) {
    auto attrs = std::make_unique<PlaceNodeAttributes>(clearance, 1);
    attrs->position = position;
    corridor.emplaceNode(id, std::move(attrs));
  };
  place(6659, {0, 0, 0}, 0.649);
  place(6687, {-0.18, -0.72, -0.36}, 1.298);
  place(6724, {0.54, -0.90, 0.90}, 0.649);
  corridor.insertEdge(6659, 6687, std::make_unique<EdgeAttributes>(0.649));
  corridor.insertEdge(6687, 6724, std::make_unique<EdgeAttributes>(0.596993));
  corridor.insertEdge(6659, 6724, std::make_unique<EdgeAttributes>(0.311770));
  const auto route = astar.plan_route(corridor, Eigen::Vector3d::Zero(), 6724);
  if (!route.success || route.waypoints.size() != 3 || route.waypoints[1].place_id != 6687) {
    throw std::runtime_error("Pruning bypassed measured edge clearance");
  }
  corridor.removeEdge(6659, 6724);
  const auto shortcut = astar.plan_route(corridor, Eigen::Vector3d::Zero(), 6724);
  if (shortcut.raw_place_ids != std::vector<uint64_t>{6659, 6687, 6724} ||
      shortcut.waypoint_raw_indices != std::vector<uint32_t>{0, 2}) {
    throw std::runtime_error("Lost raw Places indices on shortcut");
  }

  // Isolated fragment Place near the robot must not shadow the main connected corridor.
  SceneGraphLayer fragmented(DsgLayers::PLACES);
  auto add_frag = [&](NodeId id, double x, double y, double clearance) {
    auto attrs = std::make_unique<PlaceNodeAttributes>(clearance, 1);
    attrs->position = {x, y, 0.0};
    fragmented.emplaceNode(id, std::move(attrs));
  };
  add_frag(100, 0.1, 0.0, 0.6);  // Closer isolated fragment
  for (NodeId id = 1; id <= 5; ++id) {
    add_frag(id, 0.6 + 0.5 * static_cast<double>(id), 0.0, 0.8);
    if (id > 1) fragmented.insertEdge(id - 1, id, std::make_unique<EdgeAttributes>(0.7));
  }
  const auto chosen = astar.find_nearest_valid_place(fragmented, Eigen::Vector3d::Zero());
  if (!chosen || *chosen != 1 || !astar.plan_route(fragmented, Eigen::Vector3d::Zero(), 5).success) {
    throw std::runtime_error("Isolated fragment shadowed main corridor component");
  }

  // v1.3 disambiguation clamp and tangential vs lateral route revalidation checks.
  const auto clamped = topo_planner_exec::clamp_disambiguation_step(1.5, 0.0, 1.0);
  if (std::abs(clamped.dx_m - 0.80) > 1e-6 || std::abs(clamped.dy_m) > 1e-6 ||
      std::abs(clamped.dyaw_rad - 25.0 * M_PI / 180.0) > 1e-6) {
    throw std::runtime_error("Disambiguation step clamp failed");
  }
  const Eigen::Isometry3d old_tf = Eigen::Isometry3d::Identity();
  Eigen::Isometry3d tangential_tf = Eigen::Isometry3d::Identity();
  tangential_tf.translation() = Eigen::Vector3d(0.32, 0.05, 0.0);
  if (topo_planner_exec::requires_route_revalidation(old_tf, tangential_tf, Eigen::Vector2d(1.0, 0.0))) {
    throw std::runtime_error("Smooth tangential scale correction triggered unnecessary route cancel");
  }
  Eigen::Isometry3d lateral_tf = Eigen::Isometry3d::Identity();
  lateral_tf.translation() = Eigen::Vector3d(0.05, 0.27, 0.0);
  if (!topo_planner_exec::requires_route_revalidation(old_tf, lateral_tf, Eigen::Vector2d(1.0, 0.0))) {
    throw std::runtime_error("Lateral wall-crossing jump did not trigger route revalidation");
  }
  // [P1-4] Far from odom origin (p_base_odom = (30, 0, 0)):
  // 1) 1-deg yaw refinement centered at the robot (0 m shift at robot, 0.524 m lever arm at origin) -> NO cancel!
  {
    const Eigen::Vector3d p_far(30.0, 0.0, 0.0);
    Eigen::Isometry3d rot_at_robot = Eigen::Isometry3d::Identity();
    const Eigen::Matrix3d R1 =
        Eigen::AngleAxisd(1.0 * M_PI / 180.0, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    rot_at_robot.linear() = R1;
    rot_at_robot.translation() = p_far - R1 * p_far;
    if (topo_planner_exec::requires_route_revalidation(
            old_tf, rot_at_robot, Eigen::Vector2d(1.0, 0.0), p_far)) {
      throw std::runtime_error("Far-from-origin 1-deg local yaw refinement triggered false lever-arm cancel");
    }
    // 2) 8-deg yaw jump around odom origin (0 m at origin, 4.18 m lateral shift at robot!) -> MUST cancel!
    Eigen::Isometry3d rot_at_origin = Eigen::Isometry3d::Identity();
    rot_at_origin.linear() =
        Eigen::AngleAxisd(8.0 * M_PI / 180.0, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    if (!topo_planner_exec::requires_route_revalidation(
            old_tf, rot_at_origin, Eigen::Vector2d(1.0, 0.0), p_far)) {
      throw std::runtime_error("8-deg origin rotation causing 4.18 m lateral jump at robot was missed");
    }
  }

  // Stage 6: Raw-edge back-mapping on pruned route + 3-site BlockedOverlay (BFS, A*, pruning).
  {
    SceneGraphLayer net(DsgLayers::PLACES);
    auto put = [&](NodeId id, double x, double y, double clearance = 0.90) {
      auto attrs = std::make_unique<PlaceNodeAttributes>(clearance, 1);
      attrs->position = {x, y, 0.0};
      net.emplaceNode(id, std::move(attrs));
    };
    // Direct corridor 10 -> 11 -> 12 -> 13 along y = 0 (pruned into 10 -> 13!).
    put(10, 0.0, 0.0);
    put(11, 0.5, 0.0);
    put(12, 1.0, 0.0);
    put(13, 1.5, 0.0);
    net.insertEdge(10, 11, std::make_unique<EdgeAttributes>(0.85));
    net.insertEdge(11, 12, std::make_unique<EdgeAttributes>(0.85));
    net.insertEdge(12, 13, std::make_unique<EdgeAttributes>(0.85));
    // Bypass corridor 10 -> 20 -> 21 -> 13 with large GVD clearance (2.0 m) so string-pulling
    // would shortcut 10 -> 13 back across y=0 unless BlockedOverlay blocks the obstacle sphere!
    put(20, -0.05, 0.90, 2.00);
    put(21, 1.25, 0.90, 2.00);
    net.insertEdge(10, 20, std::make_unique<EdgeAttributes>(1.20));
    net.insertEdge(20, 21, std::make_unique<EdgeAttributes>(1.20));
    net.insertEdge(21, 13, std::make_unique<EdgeAttributes>(1.20));

    topo_planner_exec::PlacesAstar det_astar(0.25, 0.60, 0.25);
    det_astar.bind_session(7, "v1");
    const auto initial = det_astar.plan_route(net, Eigen::Vector3d(0.0, 0.0, 0.0), 13);
    if (!initial.success || initial.waypoints.size() != 2 ||
        initial.raw_place_ids != std::vector<uint64_t>{10, 11, 12, 13}) {
      throw std::runtime_error("Expected direct corridor pruned to 2 endpoints");
    }

    // Robot stalls at x = 0.20 m while tracking pruned waypoint idx 1 (node 13); probe +0.60 m -> x = 0.80 m (on edge 11-12!).
    std::vector<Eigen::Vector3d> pruned_pts;
    for (const auto& wp : initial.waypoints) pruned_pts.push_back(wp.position_map_m);
    const auto match = topo_planner_exec::locate_blocked_raw_edge(
        pruned_pts, initial.raw_place_ids, initial.waypoint_raw_indices,
        1, Eigen::Vector3d(0.20, 0.0, 0.0), 0.60, &net);
    if (!((match.edge_from == 11 && match.edge_to == 12) ||
          (match.edge_from == 12 && match.edge_to == 11))) {
      throw std::runtime_error("Failed to map pruned-segment blockage back to raw Places edge (11, 12)");
    }

    // Block edge (11, 12) and sphere at (0.80, 0, 0) with r_obs = 0.40 m (inflated 0.65 m):
    // A* must reroute via 20 -> 21, and pruning must NOT shortcut 10 -> 21 or 10 -> 13 across (0.80, 0, 0)!
    det_astar.record_blocked_from_point(net, match.edge_from, match.edge_to,
                                        match.blocked_point_map, 0.40, 100.0, 300.0);
    const auto rerouted = det_astar.plan_route(
        net, Eigen::Vector3d(0.0, 0.0, 0.0), 13, Eigen::Vector3d(1.5, 0.0, 0.0));
    if (!rerouted.success ||
        std::find(rerouted.raw_place_ids.begin(), rerouted.raw_place_ids.end(), 20ULL) ==
            rerouted.raw_place_ids.end() ||
        rerouted.waypoints.size() < 4) {
      throw std::runtime_error("Blocked corridor did not reroute or shortcut cut through obstacle");
    }
    for (size_t i = 1; i < rerouted.waypoints.size(); ++i) {
      // Verify no pruned segment passes within r_obs + r_robot (0.65 m) of (0.80, 0, 0).
      const Eigen::Vector3d a = rerouted.waypoints[i - 1].position_map_m;
      const Eigen::Vector3d b = rerouted.waypoints[i].position_map_m;
      const Eigen::Vector3d c(0.80, 0.0, 0.0);
      const Eigen::Vector3d ab = b - a;
      const double t = std::clamp((c - a).dot(ab) / std::max(1e-9, ab.squaredNorm()), 0.0, 1.0);
      if ((a + t * ab - c).norm() <= 0.40 + 0.25) {
        throw std::runtime_error("Pruned shortcut cut back across blocked obstacle sphere");
      }
    }

    // Block the bypass too -> nearest_reachable_place BFS must immediately report unreachable!
    det_astar.record_blocked(20, 21, Eigen::Vector3d(0.60, 0.90, 0.0), 0.40, 105.0, 300.0);
    if (det_astar.nearest_reachable_place(net, 10, Eigen::Vector3d(1.5, 0.0, 0.0)).has_value()) {
      throw std::runtime_error("BFS returned unreachable anchor across completely sealed graph");
    }

    // TTL expiration at t = 450.0 s restores reachability.
    det_astar.prune_expired(450.0);
    if (det_astar.nearest_reachable_place(net, 10, Eigen::Vector3d(1.5, 0.0, 0.0)) != 13) {
      throw std::runtime_error("Expired blockage was not cleared after TTL");
    }
  }
  std::cout << "Rebound spatial goal after Place renumbering and rejected disconnected route\n";
}
