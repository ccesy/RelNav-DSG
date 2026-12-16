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
  std::cout << "Rebound spatial goal after Place renumbering and rejected disconnected route\n";
}
