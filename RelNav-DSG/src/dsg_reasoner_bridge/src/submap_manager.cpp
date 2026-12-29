#include "submap_manager.hpp"
#include <nlohmann/json.hpp>
#include <spark_dsg/mesh.h>
#include <spark_dsg/node_symbol.h>
#include <spark_dsg/edge_attributes.h>
#include <spark_dsg/node_attributes.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <set>
#include <unordered_set>

namespace dsg_reasoner_bridge {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using Point = Eigen::Vector3d;
using Pose = Eigen::Isometry3d;

Json xyz(const Point& p) { return Json::array({p.x(), p.y(), p.z()}); }
Point read_point(const Json& v) {
  Point p(v.at(0), v.at(1), v.at(2));
  if (!p.allFinite()) throw std::runtime_error("Invalid atlas coordinates");
  return p;
}
Json pose_json(const Pose& pose) {
  Json j = Json::array();
  for (int i = 0; i < 12; ++i) j.push_back(pose.matrix()(i / 4, i % 4));
  return j;
}
Pose read_pose(const Json& j) {
  Pose pose = Pose::Identity();
  for (int i = 0; i < 12; ++i) pose.matrix()(i / 4, i % 4) = j.at(i).get<double>();
  if (!pose.matrix().allFinite() || !pose.linear().isUnitary(1e-5) || pose.linear().determinant() < 0)
    throw std::runtime_error("Invalid atlas pose");
  return pose;
}
double score_gallery(const fs::path& path, const std::string& digest, const std::vector<float>& q) {
  std::ifstream in(path, std::ios::binary);
  const std::string bytes{std::istreambuf_iterator<char>(in), {}};
  if (digest != sha256_hex(bytes.data(), bytes.size())) throw std::runtime_error("Invalid atlas retrieval index");
  double best = -1;
  // Only a single descriptor shard is read at once. No all-campus feature table is retained.
  for (const auto& row : Json::from_cbor(bytes)) {
    if (q.empty() || row.size() != q.size()) continue;
    double dot = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < q.size(); ++i) {
      const double b = row.at(i).get<double>();
      aa += q[i] * q[i];
      bb += b * b;
      dot += b * q[i];
    }
    if (aa * bb > 1e-12) best = std::max(best, dot / std::sqrt(aa * bb));
  }
  return best;
}
}  // namespace

std::string SubmapManager::outdoor_tile(const Point& p) {
  return RegionLayout::tile_name(p);
}

fs::path SubmapManager::publish(const fs::path& root, const MapPackageData& map,
    const TagsByKey& tags, bool outdoor, double floor_height_m, const RegionGraphs& graphs,
    const FeatureLoader& populate) {
  if (map.keyframes.empty() || !map.dsg || !(floor_height_m > 0.8))
    throw std::invalid_argument("Missing atlas geometry or invalid floor height");
  const Point start = map.keyframes.front().T_map_base.translation();
  const RegionLayout layout{start, map.floor_id, outdoor, floor_height_m};
  auto owner = [&](const Point& p) { return layout.owner(p); };
  const auto primary = owner(start);
  Json atlas = {{"format_version", 1}, {"map_version", map.map_version}, {"primary", primary}, {"floor_height_m",floor_height_m},
                {"submaps", Json::array()}, {"tag_anchors", Json::array()}, {"edges", Json::array()}};
  std::map<std::string, Point> centers;
  std::map<int, std::pair<double, Json>> anchors;
  std::map<std::pair<std::string,std::string>,std::vector<Point>> entrances;
  const auto& keys = map.keyframes;
  for (size_t i = 0; i < keys.size(); ++i) {
    const auto& kf = keys[i];
    const Point p = kf.T_map_base.translation();
    const auto id = owner(p);
    if (id.empty() || fs::path(id).has_parent_path() || id == "." || id == "..")
      throw std::invalid_argument("Invalid atlas region name");
    centers[id] = layout.center(p);
    auto t = tags.find(kf.keyframe_id);
    if (t != tags.end()) for (const auto& tag : t->second) {
      auto found = anchors.find(tag.id);
      if (found != anchors.end()) {
        if (found->second.second.at("submap_id") != id)
          throw std::runtime_error("Station AprilTag is visible in multiple submaps");
        if (found->second.first <= tag.reprojection_px) continue;
      }
      // Apply final PGO corrections before freezing the metric tag pose.
      const auto T = kf.T_map_base * map.calibration.T_base_camera * tag.T_cam_tag;
      anchors[tag.id] = {tag.reprojection_px, {{"id", tag.id}, {"size_m", tag.size_m}, {"submap_id", id},
          {"floor_id", outdoor ? map.floor_id : id}, {"T_map_tag", pose_json(T)}}};
    }
    if (!i) continue;
    const auto prev = owner(keys[i - 1].T_map_base.translation());
    if (prev == id || outdoor) continue;
    size_t a = i - 1, b = i;
    const double dz = centers[id].z() - centers.at(prev).z();
    if (!outdoor) {
      // Trace both landing anchors back from the half-height ownership boundary.
      while (a && std::abs(keys[a].T_map_base.translation().z() - centers.at(prev).z()) > .12) --a;
      while (b + 1 < keys.size() && std::abs(keys[b].T_map_base.translation().z() - centers[id].z()) > .12) ++b;
      if (std::abs(keys[b].T_map_base.translation().z() - centers[id].z()) > .4) continue;
    }
    // Normalize traversal direction so revisits down the same staircase
    // collapse, while geographically distinct flights retain both anchors.
    const Point entry = keys[prev<id ? a : b].T_map_base.translation();
    auto& seen = entrances[std::minmax(prev,id)];
    if (std::any_of(seen.begin(),seen.end(),[&](const Point& p) {
          return (p-entry).head<2>().norm()<=3.;
        })) continue;
    seen.push_back(entry);
    atlas["edges"].push_back({{"from", prev}, {"to", id}, {"height_m", outdoor ? 0 : dz},
        {"entry", xyz(keys[a].T_map_base.translation())}, {"exit", xyz(keys[b].T_map_base.translation())},
        {"T_submapA_submapB", pose_json(Pose::Identity())}});
  }
  if (outdoor) {
    // Geometric adjacency does not depend on acquisition order. PCT still
    // checks continuous support across every candidate tile boundary.
    for (const auto& [id,c]:centers) {
      for (int dx=0;dx<=1;++dx) for (int dy=-1;dy<=1;++dy) {
        if (!dx && dy<=0) continue;
        const auto next=outdoor_tile(c+Point(dx*RegionLayout::stride,dy*RegionLayout::stride,0));
        if (!centers.count(next)) continue;
        const auto mid=xyz(.5*(c+centers.at(next)));
        atlas["edges"].push_back({{"from",id},{"to",next},{"height_m",0.},
            {"entry",mid},{"exit",mid},{"T_submapA_submapB",pose_json(Pose::Identity())}});
      }
    }
  }
  for (const auto& a : anchors) atlas["tag_anchors"].push_back(a.second.second);

  // All shards share the PGO map frame. Clip by real mesh faces; never invent support over a void.
  fs::path primary_dir;
  // Stage neighbours first so the primary checksum covers the complete atlas.
  std::vector<std::string> order;
  for (const auto& region : centers) if (region.first != primary) order.push_back(region.first);
  order.push_back(primary);
  for (const auto& id : order) {
    const auto& c = centers.at(id);
    auto inside = [&](const Point& p) { return layout.inside(c, p); };
    MapPackageData part;
    part.calibration = map.calibration;
    part.map_version = map.map_version;
    part.floor_id = outdoor ? map.floor_id : id;
    part.dsg = graphs.empty() ? map.dsg->clone() : spark_dsg::DynamicSceneGraph::load(*graphs.at(id));
    part.forbidden_zones = map.forbidden_zones;
    part.ambiguous_corridors = map.ambiguous_corridors;
    for (const auto& cp : map.checkpoints) if (inside(cp.T_map_goal.translation())) part.checkpoints.push_back(cp);
    Eigen::AlignedBox3d box;
    Json descriptors = Json::array();
    for (const auto& kf : keys) {
      if (!inside(kf.T_map_base.translation())) continue;
      auto& record = part.keyframes.emplace_back(kf);
      if (populate) populate(record);
      box.extend(record.T_map_base.translation());
      descriptors.push_back(record.global_descriptor);
    }
    if (centers.size() > 1) {
      const auto nodes = part.dsg->node_lookup();
      for (const auto& [n, layer] : nodes) {
        const auto& node = part.dsg->getNode(n);
        if (!inside(node.attributes().position)) {
          part.dsg->removeNode(n);
          continue;
        }
        // Clipping compacts mesh vertices. Do not publish invalid cross-index links.
        if (auto* obj = node.tryAttributes<spark_dsg::ObjectNodeAttributes>()) obj->mesh_connections.clear();
        if (auto* place = node.tryAttributes<spark_dsg::PlaceNodeAttributes>()) {
          place->voxblox_mesh_connections.clear();
          place->pcl_mesh_connections.clear();
          place->mesh_vertex_labels.clear();
          place->deformation_connections.clear();
        }
      }
      if (auto mesh = part.dsg->mesh()) {
        std::unordered_set<size_t> drop;
        for (size_t i = 0; i < mesh->numFaces(); ++i) {
          for (size_t v : mesh->face(i)) if (!inside(mesh->pos(v).cast<double>())) drop.insert(i);
        }
        mesh->eraseFaces(drop, true);
      }
    }
    if (auto mesh = part.dsg->mesh()) {
      for (size_t v = 0; v < mesh->numVertices(); ++v) box.extend(mesh->pos(v).cast<double>());
    }
    const auto dest = id == primary ? root : root / "submaps" / id;
    const auto path = dest / "versions" / part.map_version;
    auto bytes = Json::to_cbor(descriptors);
    atlas["submaps"].push_back({{"submap_id", id}, {"floor_id", part.floor_id}, {"outdoor", outdoor},
        {"center", xyz(c)}, {"aabb_min", xyz(box.min())}, {"aabb_max", xyz(box.max())},
        {"path", path.lexically_relative(root).string()}, {"retrieval_sha256", sha256_hex(bytes.data(), bytes.size())}});
    const AtlasFiles files{id == primary ? atlas.dump(2) : std::string{}, std::move(bytes)};
    const auto staged = stage_map_package(dest, part, .36, {}, files);
    if (id == primary) primary_dir = staged;
  }
  // Active pointer changes last. A partial export cannot make a half-written atlas active.
  activate_map_package(root, map.map_version);
  return primary_dir;
}

SubmapManager::SubmapManager(const fs::path& root) {
  const bool direct = fs::exists(root / "manifest.json");
  const auto dir = direct ? root : root / "versions" /
      Json::parse(std::ifstream(root / "active_version.json")).at("active_version").get<std::string>();
  const auto manifest = Json::parse(std::ifstream(dir / "manifest.json"));
  version_ = manifest.at("map_version").get<std::string>();
  active_ = manifest.at("floor_id").get<std::string>();
  const auto index = verified_atlas(dir);
  if (!index) {
    regions_.emplace(active_, Region{active_, dir, {}, {}, Point::Zero(), false});
    return;  // Single-map packages remain read-only and need no migration.
  }
  const auto j = Json::parse(*index);
  if (j.at("map_version") != version_ || j.at("format_version") != 1)
    throw std::runtime_error("Atlas version mismatch");
  height_ = j.value("floor_height_m",3.);
  active_ = j.at("primary").get<std::string>();
  for (const auto& m : j.at("submaps")) {
    const fs::path path = m.at("path").get<std::string>();
    if (path.empty() || path.is_absolute() || path.lexically_normal().begin()->string() == "..")
      throw std::runtime_error("Invalid atlas path");
    const auto id = m.at("submap_id").get<std::string>();
    const auto expected = (id == active_ ? fs::path() : fs::path("submaps") / id) / "versions" / version_;
    if (id.empty() || fs::path(id).has_parent_path() || id == "." || id == ".." || path != expected)
      throw std::runtime_error("Invalid atlas member path");
    const auto folder = dir.parent_path().parent_path() / path;
    if (!regions_.emplace(id, Region{m.at("floor_id"), folder, folder / "retrieval.cbor",
            m.at("retrieval_sha256"), read_point(m.at("center")), m.at("outdoor")}).second)
      throw std::runtime_error("Duplicate submap");
  }
  if (!regions_.count(active_) || regions_.at(active_).floor != manifest.at("floor_id"))
    throw std::runtime_error("Missing primary submap or floor mismatch");
  for (const auto& t : j.at("tag_anchors")) {
    const auto id = t.at("submap_id").get<std::string>();
    if (regions_.at(id).floor != t.at("floor_id") || !anchors_.emplace(t.at("id").get<int>(),
        Anchor{id, t.at("size_m"), read_pose(t.at("T_map_tag"))}).second)
      throw std::runtime_error("Ambiguous station tag");
  }
  for (const auto& e : j.at("edges")) {
    Link edge{e.at("from"), e.at("to"), read_point(e.at("entry")), read_point(e.at("exit")), e.at("height_m")};
    if (!regions_.count(edge.from) || !regions_.count(edge.to) ||
        !read_pose(e.at("T_submapA_submapB")).isApprox(Pose::Identity()))
      throw std::runtime_error("Atlas requires shared map coordinates");
    edges_.push_back(edge);
    edges_.push_back({edge.to, edge.from, edge.exit, edge.entry, -edge.height_m});
  }
}

void SubmapManager::verify_members(const MapCalibrationSpec& calibration) const {
  // Activation is offline. Verify every shard serially without retaining the
  // campus or mutating the active pointer on any failure.
  for (const auto& [id, r] : regions_) {
    if (r.retrieval.empty()) continue;  // Legacy single package was checked by the caller.
    const auto member = load_map_package_dir(r.path, calibration);
    if (member.map_version != version_ || member.floor_id != r.floor)
      throw std::runtime_error("Mismatched atlas member " + id);
    std::ifstream in(r.retrieval, std::ios::binary);
    const std::string bytes{std::istreambuf_iterator<char>(in), {}};
    if (sha256_hex(bytes.data(), bytes.size()) != r.digest)
      throw std::runtime_error("Mismatched atlas retrieval " + id);
  }
}

MapPackageData SubmapManager::load(const std::string& id) {
  const auto& main = regions_.at(id);
  auto pkg = load_map_package_dir(main.path);
  if (pkg.map_version != version_ || pkg.floor_id != main.floor) throw std::runtime_error("Atlas package mismatch");
  Json resident=Json::array();
  auto describe=[&](const std::string& name,MapPackageData& data) {
    const auto& r=regions_.at(name);
    Json row={{"id",name},{"floor",r.floor},{"z",r.center.z()},{"half_height",height_/2},{"outdoor",r.outdoor},
              {"path",fs::canonical(r.path).string()}};
    const auto files=Json::parse(std::ifstream(r.path/"manifest.json")).at("files");
    if (files.contains("tomogram.f32le"))
      row["tomogram_sha256"]=files.at("tomogram.f32le").at("sha256");
    for (const auto& [n,layer]:data.dsg->node_lookup())
      data.dsg->getNode(n).attributes().metadata.add({{"submap_id",name},{"floor_id",r.floor}});
    resident.push_back(row);
  };
  describe(id,pkg);
  std::set<std::string> loaded{id};
  // Share exactly one hop between the online planner and offline route checks.
  // A central tile has eight neighbours. Deduplicate parallel stair links by
  // destination, but keep all their landing anchors for the semantic graph.
  std::set<uint64_t> seen;
  for (const auto& k : pkg.keyframes) seen.insert(k.keyframe_id);
  for (const auto& e : edges_) {
    if (e.from != id || !loaded.insert(e.to).second) continue;
    const auto& region = regions_.at(e.to);
    auto other = load_map_package_dir(region.path, pkg.calibration);
    if (other.map_version != version_ || other.floor_id != region.floor)
      throw std::runtime_error("Neighbour package mismatch");
    if (pkg.dsg->mesh() && other.dsg->mesh() && !pkg.dsg->mesh()->append(*other.dsg->mesh()))
      throw std::runtime_error("Incompatible neighbouring mesh");
    describe(e.to,other);
    // Keep the symbolic category but allocate a fresh numeric ID for every
    // colliding semantic node. Rebuild all sibling and parent relationships.
    using namespace spark_dsg;
    std::map<NodeId,NodeId> ids;
    NodeId next=1000000;
    for (const auto& [old,layer]:other.dsg->node_lookup()) {
      if (layer!=other.dsg->getLayerKey(DsgLayers::ROOMS) &&
          layer!=other.dsg->getLayerKey(DsgLayers::OBJECTS) &&
          layer!=other.dsg->getLayerKey(DsgLayers::PLACES)) continue;
      NodeId name=old;
      while (pkg.dsg->hasNode(name)) name=NodeSymbol(NodeSymbol(old).category(),next++);
      if (!pkg.dsg->emplaceNode(layer,name,other.dsg->getNode(old).attributes().clone()))
        throw std::runtime_error("Cannot merge adjacent semantic layer");
      ids.emplace(old,name);
    }
    for (const auto& [old,name]:ids) {
      for (auto v:other.dsg->getNode(old).connections()) {
        if (v<=old || !ids.count(v)) continue;
        const auto& edge=other.dsg->getEdge(old,v);
        pkg.dsg->insertEdge(ids.at(edge.source),ids.at(edge.target),edge.info->clone());
      }
    }
    // Link the landing places for geodesic semantic retrieval only. Motion
    // authorization is independently decided on the actual PCT slices.
    if (const auto* places=pkg.dsg->findLayer(DsgLayers::PLACES)) {
      auto nearest_place=[&](const std::string& owner,const Point& xyz) {
        std::optional<NodeId> result;
        double best=std::numeric_limits<double>::infinity();
        for (const auto& [n,node]:places->nodes()) {
          const auto& a=node->attributes();
          if (a.metadata.get().value("submap_id","")!=owner) continue;
          const double d=(a.position-xyz).squaredNorm();
          if (d<best) {best=d;result=n;}
        }
        return result;
      };
      for (const auto& link:edges_) if (link.from==id && link.to==e.to) {
        const auto a=nearest_place(id,link.entry), b=nearest_place(e.to,link.exit);
        if (a && b) pkg.dsg->insertEdge(*a,*b);
      }
    }
    for (auto& k : other.keyframes) {
      // Keep neighbouring stairs visible without admitting another floor's corridor into cold retrieval.
      const double z = k.T_map_base.translation().z();
      if (e.height_m != 0 && std::abs(z - region.center.z()) < .4) continue;
      if (seen.insert(k.keyframe_id).second) pkg.keyframes.push_back(std::move(k));
    }
  }
  if (!main.retrieval.empty()) {
    pkg.dsg->metadata.add({{"resident_submaps",resident},{"active_submap",id},{"map_version",version_}});
  }
  // Commit only when every directly connected shard was read successfully.
  // An invalid neighbour leaves the previous resident count and identity intact.
  resident_count_ = loaded.size();
  active_ = id;
  stair_.reset();
  return pkg;
}

SubmapSelection SubmapManager::select(const std::vector<TagObservation>& tags, const std::vector<float>& descriptor,
    const Pose& odom_base, const Pose& base_cam, const std::optional<Pose>& tracking) {
  SubmapSelection result{active_, false, {}, {}};
  if (tracking) confirm_tracking();
  else stair_.reset();  // A new lock cannot inherit a pre-loss landing origin.
  // Losing tracking after a conflicting detection is not a new cold start.
  // Keep the last confirmed floor across failed queries and speculative loads.
  auto conflicts_with_lock = [&](const std::string& id) {
    return !locked_floor_.empty() && regions_.at(id).floor != locked_floor_;
  };
  for (const auto& tag : tags) {
    auto it = anchors_.find(tag.id);
    if (it == anchors_.end()) continue;
    const auto& a = it->second;
    if (std::abs(a.size_m - tag.size_m) > 1e-5) return {active_, true, {}, "Station tag size mismatch"};
    const Pose seed = a.T_map_tag * tag.T_cam_tag.inverse() * (odom_base * base_cam).inverse();
    if (result.seed && (result.id != a.owner || (result.seed->translation() - seed.translation()).norm() > .3))
      return {active_, true, {}, "Conflicting station tags"};
    result = {a.owner, false, seed, "Station AprilTag", true};
  }
  if (result.seed && !tracking) {
    if (conflicts_with_lock(result.id))
      return {active_, true, {}, "Station tag conflicts with locked floor. Return to the verified station"};
    return result;
  }
  if (tracking) {
    // Sight of a different floor's tag through an atrium cannot authorize
    // a floor change. First establish a continuous transition to its landing.
    auto transition = [&](const std::string& to, const std::string& why) -> SubmapSelection {
      if (!result.seed) return {to, false, tracking, why};
      if (result.id == to) return result;
      return {active_, true, {}, "Station tag conflicts with verified transition"};
    };
    const Point p = *tracking * odom_base.translation();
    for (size_t i = 0; i < edges_.size(); ++i) {
      const auto& edge = edges_[i];
      if (edge.from != active_) continue;
      if (edge.height_m == 0) {
        if (outdoor_tile(p) == edge.to) return transition(edge.to, "Outdoor tile transition");
        continue;
      }
      if ((p - edge.entry).norm() < .8 && std::abs(p.z() - edge.entry.z()) < .15)
        stair_ = std::make_pair(i, odom_base.translation().z());
      if (!stair_ || stair_->first != i) continue;
      const double dz = odom_base.translation().z() - stair_->second;
      if (std::abs(dz - edge.height_m) < .40 && (p - edge.exit).norm() < 1.0)
        return transition(edge.to, "Stair landing");
    }
    if (result.id != active_)
      return {active_, true, {}, "Station tag outside tracked submap without verified transition"};
    return result;
  }
  if (regions_.size() == 1) return result;
  std::vector<std::pair<double, std::string>> ranked;
  for (const auto& [id, r] : regions_) ranked.emplace_back(score_gallery(r.retrieval, r.digest, descriptor), id);
  std::sort(ranked.rbegin(), ranked.rend());
  if (ranked.front().first < .25) return {active_, true, {}, "No atlas match. Move to a registered station tag"};
  const auto& best = regions_.at(ranked.front().second);
  for (size_t i = 1; i < ranked.size(); ++i) {
    const auto& r = regions_.at(ranked[i].second);
    if (ranked.front().first - ranked[i].first > .05) break;
    // Two adjacent outdoor strips legitimately share the same reference keys.
    if (best.outdoor && r.outdoor && (best.center - r.center).head<2>().cwiseAbs().maxCoeff() <= RegionLayout::stride) continue;
    return {active_, true, {}, "Ambiguous submaps. Move to a registered station AprilTag"};
  }
  if (conflicts_with_lock(ranked.front().second))
    return {active_, true, {}, "Visual retrieval conflicts with locked floor. Return to the verified station"};
  result.id = ranked.front().second;
  return result;
}
}  // namespace dsg_reasoner_bridge
