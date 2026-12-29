#include "dsg_reasoner_bridge/subgraph_serializer.hpp"

#include <spark_dsg/node_attributes.h>
#include <spark_dsg/node_symbol.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <queue>
#include <set>
#include <utility>
#include <vector>

namespace dsg_reasoner_bridge {
namespace {

constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;

double round_to_centimeter(double val_m) {
  return std::round(val_m * 100.0) / 100.0;
}

double round_to_degree(double val_deg) {
  return std::round(val_deg * 10.0) / 10.0;
}

std::string format_node_symbol(spark_dsg::NodeId id) {
  return spark_dsg::NodeSymbol(id).str();
}

std::optional<spark_dsg::NodeId> find_nearest_place_id(
    const spark_dsg::SceneGraphLayer& places_layer,
    const Eigen::Vector3d& query_pos_map_m,
    double min_clearance_m = 0.0) {
  std::optional<spark_dsg::NodeId> best_id;
  double best_dist_sq = std::numeric_limits<double>::infinity();
  for (const auto& [id, node_ptr] : places_layer.nodes()) {
    if (!node_ptr) {
      continue;
    }
    if (min_clearance_m > 0.0) {
      const auto* place_attrs = node_ptr->tryAttributes<spark_dsg::PlaceNodeAttributes>();
      if (place_attrs == nullptr || place_attrs->distance <= min_clearance_m) {
        continue;
      }
    }
    const double d2 = (node_ptr->attributes().position - query_pos_map_m).squaredNorm();
    if (d2 < best_dist_sq) {
      best_dist_sq = d2;
      best_id = id;
    }
  }
  return best_id;
}

}  // namespace

SubgraphSerializer::SubgraphSerializer(
    double query_walk_radius_m,
    double near_object_dist_m,
    double robot_radius_m,
    std::unordered_map<uint32_t, std::string> semantic_label_names)
    : query_walk_radius_m_(query_walk_radius_m),
      robot_radius_m_(robot_radius_m),
      near_object_dist_m_(near_object_dist_m),
      semantic_label_names_(std::move(semantic_label_names)) {}

std::unordered_map<spark_dsg::NodeId, double>
SubgraphSerializer::compute_geodesic_walk_distances_m(
    const spark_dsg::SceneGraphLayer& places_layer,
    spark_dsg::NodeId source_place_id,
    double min_clearance_m) {
  std::unordered_map<spark_dsg::NodeId, double> dist_map;
  if (!places_layer.hasNode(source_place_id)) {
    return dist_map;
  }

  using QueueItem = std::pair<double, spark_dsg::NodeId>;
  std::priority_queue<QueueItem, std::vector<QueueItem>, std::greater<QueueItem>> pq;

  dist_map[source_place_id] = 0.0;
  pq.push({0.0, source_place_id});

  while (!pq.empty()) {
    const auto [cur_d, u_id] = pq.top();
    pq.pop();

    const auto it = dist_map.find(u_id);
    if (it != dist_map.end() && cur_d > it->second + 1.0e-6) {
      continue;
    }

    const auto* u_node = places_layer.findNode(u_id);
    if (u_node == nullptr) {
      continue;
    }
    if (min_clearance_m > 0.0) {
      const auto* u_place = u_node->tryAttributes<spark_dsg::PlaceNodeAttributes>();
      if (u_place == nullptr || u_place->distance <= min_clearance_m) {
        continue;
      }
    }

    const Eigen::Vector3d& pos_u = u_node->attributes().position;
    for (const spark_dsg::NodeId v_id : u_node->siblings()) {
      const auto* v_node = places_layer.findNode(v_id);
      if (v_node == nullptr) {
        continue;
      }
      if (min_clearance_m > 0.0) {
        const auto* v_place = v_node->tryAttributes<spark_dsg::PlaceNodeAttributes>();
        if (v_place == nullptr || v_place->distance <= min_clearance_m) {
          continue;
        }
      }

      const double edge_w = (pos_u - v_node->attributes().position).norm();
      const double next_d = cur_d + edge_w;
      const auto v_it = dist_map.find(v_id);
      if (v_it == dist_map.end() || next_d + 1.0e-6 < v_it->second) {
        dist_map[v_id] = next_d;
        pq.push({next_d, v_id});
      }
    }
  }
  return dist_map;
}

std::string SubgraphSerializer::bearing_to_octant_label(double bearing_deg) {
  if (bearing_deg >= -22.5 && bearing_deg <= 22.5) {
    return "front";
  }
  if (bearing_deg > 22.5 && bearing_deg <= 67.5) {
    return "front-left";
  }
  if (bearing_deg > 67.5 && bearing_deg <= 112.5) {
    return "left";
  }
  if (bearing_deg > 112.5 && bearing_deg <= 157.5) {
    return "back-left";
  }
  if (bearing_deg < -22.5 && bearing_deg >= -67.5) {
    return "front-right";
  }
  if (bearing_deg < -67.5 && bearing_deg >= -112.5) {
    return "right";
  }
  if (bearing_deg < -112.5 && bearing_deg >= -157.5) {
    return "back-right";
  }
  return "back";
}

std::string SubgraphSerializer::resolve_object_class_name(
    const spark_dsg::SceneGraphNode& obj_node) const {
  if (const auto* sem_attrs = obj_node.tryAttributes<spark_dsg::SemanticNodeAttributes>()) {
    if (!sem_attrs->name.empty()) {
      return sem_attrs->name;
    }
    const auto it = semantic_label_names_.find(sem_attrs->semantic_label);
    if (it != semantic_label_names_.end()) {
      return it->second;
    }
    return "label_" + std::to_string(sem_attrs->semantic_label);
  }
  return "unknown";
}

std::string SubgraphSerializer::serialize_egocentric_subgraph(
    const spark_dsg::DynamicSceneGraph& dsg,
    const Eigen::Isometry3d& T_map_base) const {
  nlohmann::json root;
  const Eigen::Isometry3d T_base_map = T_map_base.inverse();

  if (!dsg.hasLayer(spark_dsg::DsgLayers::PLACES)) {
    root["robot"] = {{"room", "unknown"},
                     {"heading_note", "0 deg is front (+X), +90 deg is left (+Y)"}};
    root["rooms"] = nlohmann::json::array();
    root["gateways"] = nlohmann::json::array();
    root["objects"] = nlohmann::json::array();
    return root.dump();
  }

  const auto& places_layer = dsg.getLayer(spark_dsg::DsgLayers::PLACES);
  // walk_m must be the geodesic distance the robot can physically drive (r_clear > r_robot),
  // identical to the free space PlacesAstar / FreeSpaceGoalProjector operate on.
  const auto robot_place_opt =
      find_nearest_place_id(places_layer, T_map_base.translation(), robot_radius_m_);
  if (!robot_place_opt.has_value()) {
    root["robot"] = {{"room", "unknown"},
                     {"heading_note", "0 deg is front (+X), +90 deg is left (+Y)"}};
    root["rooms"] = nlohmann::json::array();
    root["gateways"] = nlohmann::json::array();
    root["objects"] = nlohmann::json::array();
    return root.dump();
  }

  const spark_dsg::NodeId robot_place_id = *robot_place_opt;
  const auto walk_dists =
      compute_geodesic_walk_distances_m(places_layer, robot_place_id, robot_radius_m_);

  const auto* rooms_layer = dsg.findLayer(spark_dsg::DsgLayers::ROOMS);
  std::optional<spark_dsg::NodeId> current_room_id;
  if (const auto* robot_place_node = places_layer.findNode(robot_place_id)) {
    if (const auto parent_opt = robot_place_node->getParent();
        parent_opt.has_value() && rooms_layer != nullptr && rooms_layer->hasNode(*parent_opt)) {
      current_room_id = *parent_opt;
    }
  }

  root["robot"] = {
      {"nearest_place", format_node_symbol(robot_place_id)},
      {"room", current_room_id.has_value() ? format_node_symbol(*current_room_id) : "unassigned"},
      {"heading_note", "FLU base_link: 0 deg front, +90 deg left, -90 deg right"}};

  // Extract cross-room doorway gateways and active exploration frontiers within query walk radius
  std::set<spark_dsg::NodeId> relevant_rooms;
  if (current_room_id.has_value()) {
    relevant_rooms.insert(*current_room_id);
  }

  nlohmann::json gateways_json = nlohmann::json::array();
  for (const auto& [place_id, walk_m] : walk_dists) {
    if (walk_m > query_walk_radius_m_) {
      continue;
    }
    const auto* p_node = places_layer.findNode(place_id);
    if (p_node == nullptr) {
      continue;
    }
    const auto* p_attrs = p_node->tryAttributes<spark_dsg::PlaceNodeAttributes>();
    const bool is_frontier = (p_attrs != nullptr && p_attrs->active_frontier);

    std::set<spark_dsg::NodeId> connected_rooms;
    if (const auto p_room = p_node->getParent();
        p_room.has_value() && rooms_layer != nullptr && rooms_layer->hasNode(*p_room)) {
      connected_rooms.insert(*p_room);
    }
    for (const spark_dsg::NodeId sib_id : p_node->siblings()) {
      if (const auto* sib_node = places_layer.findNode(sib_id)) {
        if (const auto sib_room = sib_node->getParent();
            sib_room.has_value() && rooms_layer != nullptr && rooms_layer->hasNode(*sib_room)) {
          connected_rooms.insert(*sib_room);
        }
      }
    }

    const bool is_doorway = (connected_rooms.size() >= 2);
    if (!is_doorway && !is_frontier) {
      continue;
    }

    for (const auto rid : connected_rooms) {
      relevant_rooms.insert(rid);
    }

    const Eigen::Vector3d pos_base = T_base_map * p_node->attributes().position;
    const double rho_m = pos_base.head<2>().norm();
    const double bearing_deg = std::atan2(pos_base.y(), pos_base.x()) * kRadToDeg;

    nlohmann::json room_list = nlohmann::json::array();
    for (const auto rid : connected_rooms) {
      room_list.push_back(format_node_symbol(rid));
    }

    gateways_json.push_back({
        {"id", format_node_symbol(place_id)},
        {"type", is_frontier ? "frontier" : "doorway"},
        {"connects_rooms", room_list},
        {"ego_polar_m_deg", {round_to_centimeter(rho_m), round_to_degree(bearing_deg)}},
        {"dir", bearing_to_octant_label(bearing_deg)},
        {"walk_m", round_to_centimeter(walk_m)}});
  }
  root["gateways"] = std::move(gateways_json);

  nlohmann::json rooms_json = nlohmann::json::array();
  if (rooms_layer != nullptr) {
    for (const auto rid : relevant_rooms) {
      if (const auto* r_node = rooms_layer->findNode(rid)) {
        std::string r_name = "room";
        if (const auto* r_sem = r_node->tryAttributes<spark_dsg::SemanticNodeAttributes>()) {
          if (!r_sem->name.empty()) {
            r_name = r_sem->name;
          }
        }
        const auto& meta=r_node->attributes().metadata.get();
        rooms_json.push_back({{"id", format_node_symbol(rid)}, {"name", r_name},
                              {"floor_id",meta.contains("floor_id") ? meta.at("floor_id").get<std::string>() : ""}});
      }
    }
  }
  root["rooms"] = std::move(rooms_json);

  // Extract reachable Objects within query_walk_radius_m_
  struct ObjectRecord {
    spark_dsg::NodeId id{0};
    std::string symbol;
    std::string class_name;
    std::string room_symbol;
    spark_dsg::NodeId anchor_place_id{0};
    Eigen::Vector3d pos_map{Eigen::Vector3d::Zero()};
    double rho_m{0.0};
    double bearing_deg{0.0};
    double walk_m{0.0};
  };

  std::vector<ObjectRecord> kept_objects;
  if (const auto* objects_layer = dsg.findLayer(spark_dsg::DsgLayers::OBJECTS)) {
    for (const auto& [obj_id, obj_ptr] : objects_layer->nodes()) {
      if (!obj_ptr) {
        continue;
      }

      std::optional<spark_dsg::NodeId> anchor_place;
      if (const auto parent_id = obj_ptr->getParent();
          parent_id.has_value() && places_layer.hasNode(*parent_id)) {
        anchor_place = *parent_id;
      } else {
        anchor_place = find_nearest_place_id(places_layer, obj_ptr->attributes().position);
      }
      if (!anchor_place.has_value()) {
        continue;
      }

      const auto walk_it = walk_dists.find(*anchor_place);
      if (walk_it == walk_dists.end() || walk_it->second > query_walk_radius_m_) {
        continue;
      }

      std::string room_sym = "unassigned";
      if (const auto* p_node = places_layer.findNode(*anchor_place)) {
        if (const auto r_opt = p_node->getParent();
            r_opt.has_value() && rooms_layer != nullptr && rooms_layer->hasNode(*r_opt)) {
          room_sym = format_node_symbol(*r_opt);
        }
      }

      const Eigen::Vector3d pos_map = obj_ptr->attributes().position;
      const Eigen::Vector3d pos_base = T_base_map * pos_map;
      const double rho_m = pos_base.head<2>().norm();
      const double bearing_deg = std::atan2(pos_base.y(), pos_base.x()) * kRadToDeg;

      ObjectRecord rec;
      rec.id = obj_id;
      rec.symbol = format_node_symbol(obj_id);
      rec.class_name = resolve_object_class_name(*obj_ptr);
      rec.room_symbol = room_sym;
      rec.anchor_place_id = *anchor_place;
      rec.pos_map = pos_map;
      rec.rho_m = rho_m;
      rec.bearing_deg = bearing_deg;
      rec.walk_m = walk_it->second;
      kept_objects.push_back(std::move(rec));
    }
  }

  std::sort(kept_objects.begin(), kept_objects.end(),
            [](const ObjectRecord& a, const ObjectRecord& b) {
              return a.walk_m < b.walk_m;
            });

  nlohmann::json objects_json = nlohmann::json::array();
  for (size_t i = 0; i < kept_objects.size(); ++i) {
    const auto& obj = kept_objects[i];
    nlohmann::json near_list = nlohmann::json::array();
    for (size_t j = 0; j < kept_objects.size(); ++j) {
      if (i == j) {
        continue;
      }
      if (obj.room_symbol == kept_objects[j].room_symbol &&
          (obj.pos_map - kept_objects[j].pos_map).norm() <= near_object_dist_m_) {
        near_list.push_back(kept_objects[j].symbol);
      }
    }

    objects_json.push_back({
        {"id", obj.symbol},
        {"class", obj.class_name},
        {"floor_id", dsg.getNode(obj.id).attributes().metadata.get().contains("floor_id") ?
            dsg.getNode(obj.id).attributes().metadata.get().at("floor_id").get<std::string>() : ""},
        {"room", obj.room_symbol},
        {"ego_polar_m_deg", {round_to_centimeter(obj.rho_m), round_to_degree(obj.bearing_deg)}},
        {"dir", bearing_to_octant_label(obj.bearing_deg)},
        {"walk_m", round_to_centimeter(obj.walk_m)},
        {"anchor_place", format_node_symbol(obj.anchor_place_id)},
        {"near", std::move(near_list)}});
  }
  root["objects"] = std::move(objects_json);

  return root.dump();
}

}  // namespace dsg_reasoner_bridge
