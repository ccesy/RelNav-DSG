#include <spark_dsg/bounding_box.h>
#include <spark_dsg/dynamic_scene_graph.h>
#include <spark_dsg/mesh.h>
#include <spark_dsg/node_attributes.h>
#include <spark_dsg/node_symbol.h>
#include <spark_dsg/serialization/graph_binary_serialization.h>
#include <yaml-cpp/yaml.h>

#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef __linux__
#include <sys/resource.h>
#endif

#include <geometry_msgs/msg/point.hpp>
#include <hydra_msgs/msg/dsg_update.hpp>
#include <rclcpp/rclcpp.hpp>
#include <relnav_msgs/msg/topo_route.hpp>
#include <std_msgs/msg/color_rgba.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

namespace dsg_reasoner_bridge {
namespace {

using Marker = visualization_msgs::msg::Marker;
using MarkerArray = visualization_msgs::msg::MarkerArray;
using ColorRGBA = std_msgs::msg::ColorRGBA;
using GeoPoint = geometry_msgs::msg::Point;

ColorRGBA make_color(float r, float g, float b, float a = 1.0f) {
  ColorRGBA c;
  c.r = r;
  c.g = g;
  c.b = b;
  c.a = a;
  return c;
}

GeoPoint to_point(const Eigen::Vector3d& v) {
  GeoPoint p;
  p.x = v.x();
  p.y = v.y();
  p.z = v.z();
  return p;
}

GeoPoint to_point_f(const Eigen::Vector3f& v) {
  GeoPoint p;
  p.x = static_cast<double>(v.x());
  p.y = static_cast<double>(v.y());
  p.z = static_cast<double>(v.z());
  return p;
}

ColorRGBA palette_color(uint64_t seed, float alpha) {
  static constexpr std::array<std::array<float, 3>, 8> kPalette = {{
      {0.98f, 0.45f, 0.15f},
      {0.20f, 0.78f, 0.35f},
      {0.25f, 0.62f, 0.98f},
      {0.95f, 0.76f, 0.15f},
      {0.72f, 0.38f, 0.96f},
      {0.15f, 0.85f, 0.78f},
      {0.96f, 0.33f, 0.52f},
      {0.62f, 0.84f, 0.22f},
  }};
  const auto& rgb = kPalette[seed % kPalette.size()];
  return make_color(rgb[0], rgb[1], rgb[2], alpha);
}

std::unordered_map<uint32_t, std::string> load_label_names(const std::string& yaml_path) {
  std::unordered_map<uint32_t, std::string> result;
  if (yaml_path.empty() || !std::filesystem::is_regular_file(yaml_path)) {
    return result;
  }
  const YAML::Node root = YAML::LoadFile(yaml_path);
  const YAML::Node names = root["label_names"];
  if (!names || !names.IsSequence()) {
    return result;
  }
  for (const auto& entry : names) {
    if (entry["label"] && entry["name"]) {
      result[entry["label"].as<uint32_t>()] = entry["name"].as<std::string>();
    }
  }
  return result;
}

void append_box_wireframe(const spark_dsg::BoundingBox& box,
                          const ColorRGBA& col,
                          Marker& lines) {
  if (!box.isValid()) {
    return;
  }
  const Eigen::Vector3f h = 0.5f * box.dimensions;
  if (!h.allFinite() || (h.array() <= 1e-4f).all()) {
    return;
  }
  const std::array<Eigen::Vector3f, 8> local = {{
      {-h.x(), -h.y(), -h.z()},
      { h.x(), -h.y(), -h.z()},
      { h.x(),  h.y(), -h.z()},
      {-h.x(),  h.y(), -h.z()},
      {-h.x(), -h.y(),  h.z()},
      { h.x(), -h.y(),  h.z()},
      { h.x(),  h.y(),  h.z()},
      {-h.x(),  h.y(),  h.z()},
  }};
  const Eigen::Matrix3f R =
      (box.type == spark_dsg::BoundingBox::Type::OBB ||
       box.type == spark_dsg::BoundingBox::Type::RAABB)
          ? box.world_R_center
          : Eigen::Matrix3f::Identity();
  std::array<GeoPoint, 8> world;
  for (size_t i = 0; i < 8; ++i) {
    const Eigen::Vector3f pw = box.world_P_center + R * local[i];
    if (!pw.allFinite()) {
      return;
    }
    world[i] = to_point_f(pw);
  }
  static constexpr std::array<std::pair<size_t, size_t>, 12> kEdges = {{
      {0, 1}, {1, 2}, {2, 3}, {3, 0},
      {4, 5}, {5, 6}, {6, 7}, {7, 4},
      {0, 4}, {1, 5}, {2, 6}, {3, 7},
  }};
  for (const auto& [a, b] : kEdges) {
    lines.points.push_back(world[a]);
    lines.points.push_back(world[b]);
    lines.colors.push_back(col);
    lines.colors.push_back(col);
  }
}

class FoxgloveDsgVizNode final : public rclcpp::Node {
 public:
  FoxgloveDsgVizNode() : rclcpp::Node("foxglove_dsg_viz_node") {
#ifdef __linux__
    // Yield CPU budget to VIO, PGO, perception, and global TSDF rebuilders.
    (void)::setpriority(PRIO_PROCESS, 0, 10);
#endif
    const std::string config_path = declare_parameter<std::string>("config_path", "");
    YAML::Node cfg;
    if (!config_path.empty() && std::filesystem::is_regular_file(config_path)) {
      cfg = YAML::LoadFile(config_path);
    }
    auto yaml_bool = [&](const YAML::Node& node, const char* key, bool fallback) {
      return (node && node[key]) ? node[key].as<bool>() : fallback;
    };
    auto yaml_double = [&](const YAML::Node& node, const char* key, double fallback) {
      return (node && node[key]) ? node[key].as<double>() : fallback;
    };
    auto yaml_int = [&](const YAML::Node& node, const char* key, int64_t fallback) {
      return (node && node[key]) ? node[key].as<int64_t>() : fallback;
    };
    const YAML::Node layers = cfg ? cfg["layers"] : YAML::Node();

    enabled_ = declare_parameter<bool>("enabled", yaml_bool(cfg, "enabled", true));
    min_period_s_ = std::max(
        0.0, declare_parameter<double>("min_publish_period_s",
                                       yaml_double(cfg, "min_publish_period_s", 1.5)));
    max_mesh_triangles_ = std::max<int64_t>(
        0, declare_parameter<int64_t>("max_mesh_triangles",
                                      yaml_int(cfg, "max_mesh_triangles", 60000)));
    mesh_alpha_ = std::clamp(
        declare_parameter<double>("mesh_alpha", yaml_double(cfg, "mesh_alpha", 0.92)),
        0.05, 1.0);

    publish_mesh_ = declare_parameter<bool>("publish_mesh", yaml_bool(layers, "mesh", true));
    publish_places_ = declare_parameter<bool>("publish_places", yaml_bool(layers, "places", true));
    publish_objects_ = declare_parameter<bool>("publish_objects", yaml_bool(layers, "objects", true));
    publish_rooms_ = declare_parameter<bool>("publish_rooms", yaml_bool(layers, "rooms", true));
    publish_agents_ = declare_parameter<bool>("publish_agents", yaml_bool(layers, "agents", true));
    publish_topo_route_ = declare_parameter<bool>("publish_topo_route",
                                                  yaml_bool(layers, "topo_route", true));

    map_frame_id_ = declare_parameter<std::string>("map_frame_id", "map");
    const std::string dsg_topic = declare_parameter<std::string>("dsg_topic", "/hydra/backend/dsg");
    const std::string route_topic = declare_parameter<std::string>("topo_route_topic", "/relnav/topo_route");
    const std::string label_yaml = declare_parameter<std::string>("label_space_yaml", "");
    label_names_ = load_label_names(label_yaml);

    if (!enabled_) {
      RCLCPP_INFO(get_logger(), "Foxglove DSG visualization disabled by configuration.");
      return;
    }

    const auto latched_qos = rclcpp::QoS(1).reliable().transient_local();
    if (publish_mesh_) {
      pub_mesh_ = create_publisher<Marker>("/relnav/foxglove/mesh", latched_qos);
    }
    if (publish_places_ || publish_objects_ || publish_rooms_ || publish_agents_) {
      pub_graph_ = create_publisher<MarkerArray>("/relnav/foxglove/scene_graph", latched_qos);
    }
    if (publish_topo_route_) {
      pub_route_ = create_publisher<MarkerArray>("/relnav/foxglove/topo_route", latched_qos);
      sub_route_ = create_subscription<relnav_msgs::msg::TopoRoute>(
          route_topic, rclcpp::QoS(5).reliable(),
          [this](relnav_msgs::msg::TopoRoute::ConstSharedPtr msg) { on_topo_route(*msg); });
    }

    if (pub_mesh_ || pub_graph_) {
      sub_dsg_ = create_subscription<hydra_msgs::msg::DsgUpdate>(
          dsg_topic, latched_qos,
          [this](hydra_msgs::msg::DsgUpdate::ConstSharedPtr msg) { on_dsg(std::move(msg)); });
      flush_timer_ = create_wall_timer(std::chrono::milliseconds(100), [this] { flush_pending(); });
    }

    RCLCPP_INFO(get_logger(),
                "Foxglove viz ready (mesh=%d places=%d objects=%d rooms=%d agents=%d route=%d, "
                "period=%.2fs, max_tris=%ld)",
                publish_mesh_, publish_places_, publish_objects_, publish_rooms_,
                publish_agents_, publish_topo_route_, min_period_s_, max_mesh_triangles_);
  }

 private:
  void on_dsg(hydra_msgs::msg::DsgUpdate::ConstSharedPtr msg) {
    if (!msg || msg->layer_contents.empty()) {
      return;
    }
    const auto now_tp = std::chrono::steady_clock::now();
    if (!has_published_dsg_ ||
        std::chrono::duration<double>(now_tp - last_publish_tp_).count() >= min_period_s_) {
      pending_dsg_.reset();
      publish_dsg(*msg, now_tp);
    } else {
      pending_dsg_ = std::move(msg);
    }
  }

  void flush_pending() {
    if (!pending_dsg_) {
      return;
    }
    const auto now_tp = std::chrono::steady_clock::now();
    if (std::chrono::duration<double>(now_tp - last_publish_tp_).count() < min_period_s_) {
      return;
    }
    auto msg = std::move(pending_dsg_);
    pending_dsg_.reset();
    publish_dsg(*msg, now_tp);
  }

  void publish_dsg(const hydra_msgs::msg::DsgUpdate& msg,
                   std::chrono::steady_clock::time_point now_tp) {
    spark_dsg::DynamicSceneGraph::Ptr graph;
    try {
      graph = spark_dsg::io::binary::readGraph(msg.layer_contents);
    } catch (const std::exception& ex) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                           "Failed to deserialize DSG for Foxglove: %s", ex.what());
      return;
    }
    if (!graph) {
      return;
    }
    last_publish_tp_ = now_tp;
    has_published_dsg_ = true;

    std_msgs::msg::Header hdr;
    if (msg.header.stamp.sec || msg.header.stamp.nanosec) {
      hdr.stamp = msg.header.stamp;
    } else {
      hdr.stamp = now();
    }
    hdr.frame_id = map_frame_id_;

    if (pub_mesh_) {
      pub_mesh_->publish(build_mesh_marker(hdr, graph->mesh()));
    }
    if (pub_graph_) {
      pub_graph_->publish(build_scene_graph_markers(hdr, *graph));
    }
  }

  Marker build_mesh_marker(const std_msgs::msg::Header& hdr,
                           const spark_dsg::Mesh::ConstPtr& mesh) const {
    Marker m;
    m.header = hdr;
    m.ns = "tsdf_mesh";
    m.id = 0;
    m.pose.orientation.w = 1.0;
    m.scale.x = 1.0;
    m.scale.y = 1.0;
    m.scale.z = 1.0;

    if (!mesh || mesh->numFaces() == 0 || mesh->numVertices() == 0) {
      m.type = Marker::TRIANGLE_LIST;
      m.action = Marker::DELETE;
      return m;
    }

    const size_t num_faces = mesh->numFaces();
    const size_t num_verts = mesh->numVertices();
    const size_t cap = static_cast<size_t>(max_mesh_triangles_);
    const size_t stride = (cap > 0 && num_faces > cap) ? ((num_faces + cap - 1) / cap) : 1;
    const size_t est_tris = (num_faces + stride - 1) / stride;

    m.type = Marker::TRIANGLE_LIST;
    m.action = Marker::ADD;
    m.color = make_color(0.76f, 0.79f, 0.83f, static_cast<float>(mesh_alpha_));
    m.points.reserve(est_tris * 3);
    m.colors.reserve(est_tris * 3);

    const float alpha = static_cast<float>(mesh_alpha_);
    const ColorRGBA fallback_col = make_color(0.76f, 0.79f, 0.83f, alpha);
    const bool use_vcolor = mesh->has_colors && mesh->colors.size() == num_verts;

    for (size_t f = 0; f < num_faces; f += stride) {
      const auto& tri = mesh->face(f);
      if (tri[0] >= num_verts || tri[1] >= num_verts || tri[2] >= num_verts) {
        continue;
      }
      const auto& p0 = mesh->pos(tri[0]);
      const auto& p1 = mesh->pos(tri[1]);
      const auto& p2 = mesh->pos(tri[2]);
      if (!p0.allFinite() || !p1.allFinite() || !p2.allFinite()) {
        continue;
      }
      m.points.push_back(to_point_f(p0));
      m.points.push_back(to_point_f(p1));
      m.points.push_back(to_point_f(p2));
      for (int k = 0; k < 3; ++k) {
        if (use_vcolor) {
          const auto& vc = mesh->color(tri[k]);
          m.colors.push_back(make_color(vc.r / 255.0f, vc.g / 255.0f, vc.b / 255.0f, alpha));
        } else {
          m.colors.push_back(fallback_col);
        }
      }
    }

    if (m.points.empty()) {
      m.action = Marker::DELETE;
    }
    return m;
  }

  MarkerArray build_scene_graph_markers(const std_msgs::msg::Header& hdr,
                                        const spark_dsg::DynamicSceneGraph& graph) const {
    MarkerArray arr;
    Marker clear;
    clear.header = hdr;
    clear.action = Marker::DELETEALL;
    arr.markers.push_back(clear);

    // 1. Traversable Places layer (GVD freespace topological skeleton)
    if (publish_places_ && graph.hasLayer(spark_dsg::DsgLayers::PLACES)) {
      const auto& layer = graph.getLayer(spark_dsg::DsgLayers::PLACES);
      Marker nodes;
      nodes.header = hdr;
      nodes.ns = "places_nodes";
      nodes.id = 0;
      nodes.type = Marker::SPHERE_LIST;
      nodes.action = Marker::ADD;
      nodes.pose.orientation.w = 1.0;
      nodes.scale.x = 0.13;
      nodes.scale.y = 0.13;
      nodes.scale.z = 0.13;
      nodes.color = make_color(0.05f, 0.82f, 1.0f, 0.85f);

      Marker edges;
      edges.header = hdr;
      edges.ns = "places_edges";
      edges.id = 0;
      edges.type = Marker::LINE_LIST;
      edges.action = Marker::ADD;
      edges.pose.orientation.w = 1.0;
      edges.scale.x = 0.028;
      edges.color = make_color(0.18f, 0.85f, 0.55f, 0.70f);

      for (const auto& [u_id, u_ptr] : layer.nodes()) {
        if (!u_ptr || !u_ptr->attributes().position.allFinite()) {
          continue;
        }
        const GeoPoint pu = to_point(u_ptr->attributes().position);
        nodes.points.push_back(pu);
        for (const spark_dsg::NodeId v_id : u_ptr->siblings()) {
          if (u_id >= v_id) {
            continue;
          }
          const auto* v_ptr = layer.findNode(v_id);
          if (!v_ptr || !v_ptr->attributes().position.allFinite()) {
            continue;
          }
          edges.points.push_back(pu);
          edges.points.push_back(to_point(v_ptr->attributes().position));
        }
      }
      if (!nodes.points.empty()) {
        arr.markers.push_back(std::move(nodes));
      }
      if (!edges.points.empty()) {
        arr.markers.push_back(std::move(edges));
      }
    }

    // 2. Semantic Objects layer (3D wireframe bounding boxes + semantic text labels)
    if (publish_objects_ && graph.hasLayer(spark_dsg::DsgLayers::OBJECTS)) {
      const auto& layer = graph.getLayer(spark_dsg::DsgLayers::OBJECTS);
      Marker boxes;
      boxes.header = hdr;
      boxes.ns = "objects_boxes";
      boxes.id = 0;
      boxes.type = Marker::LINE_LIST;
      boxes.action = Marker::ADD;
      boxes.pose.orientation.w = 1.0;
      boxes.scale.x = 0.035;
      boxes.color = make_color(1.0f, 0.65f, 0.15f, 0.92f);

      Marker centroids;
      centroids.header = hdr;
      centroids.ns = "objects_nodes";
      centroids.id = 0;
      centroids.type = Marker::CUBE_LIST;
      centroids.action = Marker::ADD;
      centroids.pose.orientation.w = 1.0;
      centroids.scale.x = 0.16;
      centroids.scale.y = 0.16;
      centroids.scale.z = 0.16;

      int32_t text_id = 0;
      for (const auto& [id, node_ptr] : layer.nodes()) {
        if (!node_ptr || !node_ptr->attributes().position.allFinite()) {
          continue;
        }
        const auto* sem = node_ptr->tryAttributes<spark_dsg::SemanticNodeAttributes>();
        const uint32_t label_id = sem ? sem->semantic_label : 0U;
        const ColorRGBA col = palette_color(label_id ? label_id : id, 0.92f);

        centroids.points.push_back(to_point(node_ptr->attributes().position));
        centroids.colors.push_back(col);

        double top_z = node_ptr->attributes().position.z() + 0.22;
        if (sem && sem->bounding_box.isValid()) {
          append_box_wireframe(sem->bounding_box, col, boxes);
          top_z = static_cast<double>(sem->bounding_box.world_P_center.z() +
                                      0.5f * sem->bounding_box.dimensions.z()) + 0.18;
        }

        std::string cls_name;
        if (const auto it = label_names_.find(label_id); it != label_names_.end()) {
          cls_name = it->second;
        } else if (sem && !sem->name.empty()) {
          cls_name = sem->name;
        } else {
          cls_name = "obj_" + std::to_string(label_id);
        }

        Marker label;
        label.header = hdr;
        label.ns = "objects_labels";
        label.id = text_id++;
        label.type = Marker::TEXT_VIEW_FACING;
        label.action = Marker::ADD;
        label.pose.position.x = node_ptr->attributes().position.x();
        label.pose.position.y = node_ptr->attributes().position.y();
        label.pose.position.z = top_z;
        label.pose.orientation.w = 1.0;
        label.scale.z = 0.22;
        label.color = make_color(1.0f, 1.0f, 1.0f, 0.95f);
        label.text = cls_name + " [" + spark_dsg::NodeSymbol(id).str() + "]";
        arr.markers.push_back(std::move(label));
      }
      if (!boxes.points.empty()) {
        arr.markers.push_back(std::move(boxes));
      }
      if (!centroids.points.empty()) {
        arr.markers.push_back(std::move(centroids));
      }
    }

    // 3. Rooms layer
    if (publish_rooms_ && graph.hasLayer(spark_dsg::DsgLayers::ROOMS)) {
      const auto& layer = graph.getLayer(spark_dsg::DsgLayers::ROOMS);
      Marker rooms;
      rooms.header = hdr;
      rooms.ns = "rooms_nodes";
      rooms.id = 0;
      rooms.type = Marker::SPHERE_LIST;
      rooms.action = Marker::ADD;
      rooms.pose.orientation.w = 1.0;
      rooms.scale.x = 0.34;
      rooms.scale.y = 0.34;
      rooms.scale.z = 0.34;

      int32_t room_idx = 0;
      for (const auto& [id, node_ptr] : layer.nodes()) {
        if (!node_ptr || !node_ptr->attributes().position.allFinite()) {
          continue;
        }
        const ColorRGBA rcol = palette_color(id + 3, 0.85f);
        rooms.points.push_back(to_point(node_ptr->attributes().position));
        rooms.colors.push_back(rcol);

        Marker rtext;
        rtext.header = hdr;
        rtext.ns = "rooms_labels";
        rtext.id = room_idx++;
        rtext.type = Marker::TEXT_VIEW_FACING;
        rtext.action = Marker::ADD;
        rtext.pose.position = to_point(node_ptr->attributes().position + Eigen::Vector3d(0.0, 0.0, 0.45));
        rtext.pose.orientation.w = 1.0;
        rtext.scale.z = 0.34;
        rtext.color = make_color(1.0f, 0.92f, 0.55f, 0.95f);
        rtext.text = "Room " + spark_dsg::NodeSymbol(id).str();
        arr.markers.push_back(std::move(rtext));
      }
      if (!rooms.points.empty()) {
        arr.markers.push_back(std::move(rooms));
      }
    }

    // 4. Agents trajectory layer
    if (publish_agents_) {
      if (const auto key = graph.getLayerKey(spark_dsg::DsgLayers::AGENTS); key.has_value()) {
        int32_t part_idx = 0;
        for (const auto& [prefix, part_layer] : graph.layer_partition(key->layer)) {
          (void)prefix;
          if (!part_layer || part_layer->nodes().empty()) {
            continue;
          }
          Marker path;
          path.header = hdr;
          path.ns = "agents_trajectory";
          path.id = part_idx++;
          path.type = Marker::LINE_STRIP;
          path.action = Marker::ADD;
          path.pose.orientation.w = 1.0;
          path.scale.x = 0.045;
          path.color = make_color(1.0f, 0.42f, 0.25f, 0.90f);
          for (const auto& [id, node_ptr] : part_layer->nodes()) {
            (void)id;
            if (node_ptr && node_ptr->attributes().position.allFinite()) {
              path.points.push_back(to_point(node_ptr->attributes().position));
            }
          }
          if (path.points.size() >= 2) {
            arr.markers.push_back(std::move(path));
          }
        }
      }
    }

    return arr;
  }

  void on_topo_route(const relnav_msgs::msg::TopoRoute& route) {
    if (!pub_route_) {
      return;
    }
    std_msgs::msg::Header hdr;
    if (route.header.stamp.sec || route.header.stamp.nanosec) {
      hdr.stamp = route.header.stamp;
    } else {
      hdr.stamp = now();
    }
    hdr.frame_id = route.header.frame_id.empty() ? map_frame_id_ : route.header.frame_id;

    MarkerArray arr;
    Marker clear;
    clear.header = hdr;
    clear.action = Marker::DELETEALL;
    arr.markers.push_back(clear);

    if (!route.waypoints_map.empty()) {
      Marker strip;
      strip.header = hdr;
      strip.ns = "topo_route_path";
      strip.id = 0;
      strip.type = Marker::LINE_STRIP;
      strip.action = Marker::ADD;
      strip.pose.orientation.w = 1.0;
      strip.scale.x = 0.075;
      strip.color = make_color(0.95f, 0.22f, 0.85f, 0.95f);
      strip.points = route.waypoints_map;
      if (strip.points.size() >= 2) {
        arr.markers.push_back(std::move(strip));
      }

      Marker wps;
      wps.header = hdr;
      wps.ns = "topo_route_waypoints";
      wps.id = 0;
      wps.type = Marker::SPHERE_LIST;
      wps.action = Marker::ADD;
      wps.pose.orientation.w = 1.0;
      wps.scale.x = 0.16;
      wps.scale.y = 0.16;
      wps.scale.z = 0.16;
      wps.color = make_color(1.0f, 0.85f, 0.15f, 0.95f);
      wps.points = route.waypoints_map;
      arr.markers.push_back(std::move(wps));

      Marker goal;
      goal.header = hdr;
      goal.ns = "topo_route_goal";
      goal.id = 0;
      goal.type = Marker::ARROW;
      goal.action = Marker::ADD;
      goal.pose = route.final_goal_pose_map;
      if (goal.pose.orientation.w == 0.0 && goal.pose.orientation.x == 0.0 &&
          goal.pose.orientation.y == 0.0 && goal.pose.orientation.z == 0.0) {
        goal.pose.orientation.w = 1.0;
      }
      goal.scale.x = 0.48;
      goal.scale.y = 0.10;
      goal.scale.z = 0.10;
      goal.color = make_color(1.0f, 0.20f, 0.35f, 0.98f);
      arr.markers.push_back(std::move(goal));
    }

    pub_route_->publish(std::move(arr));
  }

  bool enabled_{true};
  bool publish_mesh_{true};
  bool publish_places_{true};
  bool publish_objects_{true};
  bool publish_rooms_{true};
  bool publish_agents_{true};
  bool publish_topo_route_{true};
  double min_period_s_{1.5};
  int64_t max_mesh_triangles_{60000};
  double mesh_alpha_{0.92};
  std::string map_frame_id_{"map"};
  std::unordered_map<uint32_t, std::string> label_names_;

  bool has_published_dsg_{false};
  std::chrono::steady_clock::time_point last_publish_tp_{};
  hydra_msgs::msg::DsgUpdate::ConstSharedPtr pending_dsg_;
  rclcpp::TimerBase::SharedPtr flush_timer_;

  rclcpp::Publisher<Marker>::SharedPtr pub_mesh_;
  rclcpp::Publisher<MarkerArray>::SharedPtr pub_graph_;
  rclcpp::Publisher<MarkerArray>::SharedPtr pub_route_;
  rclcpp::Subscription<hydra_msgs::msg::DsgUpdate>::SharedPtr sub_dsg_;
  rclcpp::Subscription<relnav_msgs::msg::TopoRoute>::SharedPtr sub_route_;
};

}  // namespace
}  // namespace dsg_reasoner_bridge

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<dsg_reasoner_bridge::FoxgloveDsgVizNode>());
  rclcpp::shutdown();
  return 0;
}
