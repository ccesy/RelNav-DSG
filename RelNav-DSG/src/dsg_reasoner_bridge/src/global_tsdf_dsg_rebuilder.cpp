#include "dsg_reasoner_bridge/global_tsdf_dsg_rebuilder.hpp"

#include <config_utilities/parsing/yaml.h>
#include <algorithm>
#include <atomic>
#include <unistd.h>
#include <hydra/backend/dsg_updater.h>
#include <hydra/common/pipeline_queues.h>
#include <hydra/frontend/graph_builder.h>
#include <hydra/input/camera.h>
#include <hydra/reconstruction/mesh_integrator.h>
#include <hydra/reconstruction/projective_integrator.h>
#include <hydra/utils/pgmo_mesh_traits.h>
#include <kimera_pgmo/utils/mesh_io.h>
#include <spark_dsg/node_attributes.h>
#include <spark_dsg/node_symbol.h>

namespace dsg_reasoner_bridge {
using namespace spark_dsg;

cv::Mat static_depth_for_fusion(const cv::Mat& depth_m, const cv::Mat& person_mask) {
  if (depth_m.type() != CV_32FC1 || person_mask.type() != CV_8UC1 ||
      depth_m.size() != person_mask.size() || person_mask.empty()) {
    throw std::invalid_argument("Expected registered RGB-D depth and mono8 person mask");
  }
  auto result = depth_m.clone();
  result.setTo(0.0f, person_mask);  // Missing measurement, never an open ray.
  return result;
}

GlobalTsdfDsgRebuilder::GlobalTsdfDsgRebuilder(
    const std::string& path, const std::string& labels, const sensor_msgs::msg::CameraInfo& info,
    const Eigen::Isometry3d& base_T_camera) : config_path_(path), calibration_(info), base_camera_(base_T_camera) {
  auto pipeline = config::fromYamlFile<hydra::PipelineConfig>(labels);
  // A global GVD must not archive blocks outside Hydra’s 8 m online window.
  pipeline.map_window = config::VirtualConfig<hydra::VolumetricWindow>();
  pipeline.map_window.setOptional();
  const long cores = ::sysconf(_SC_NPROCESSORS_ONLN);
  pipeline.default_num_threads = cores > 4 ? static_cast<int>(std::min<long>(cores - 2, 6)) : 2;
  pipeline.timing_disabled = true;
  hydra::GlobalInfo::init(pipeline);
  const auto config = YAML::LoadFile(path);
  const auto sensor = config["input"]["inputs"]["camera"]["sensor"];
  hydra::Camera::Config camera;
  camera.fx = info.k[0];
  camera.fy = info.k[4];
  camera.cx = info.k[2];
  camera.cy = info.k[5];
  camera.width = info.width;
  camera.height = info.height;
  camera.min_range = sensor["min_range"].as<double>();
  camera.max_range = sensor["max_range"].as<double>();
  camera.extrinsics = hydra::ParamSensorExtrinsics::Config{
      Eigen::Quaterniond(base_T_camera.linear()), base_T_camera.translation()};
  camera_ = std::make_shared<hydra::Camera>(camera, "camera");
  const auto window = config["active_window"];
  tsdf_ = std::make_shared<hydra::ProjectiveIntegrator>(
      config::fromYaml<hydra::ProjectiveIntegrator::Config>(window["tsdf"]));
  mesh_ = std::make_shared<hydra::MeshIntegrator>(
      config::fromYaml<hydra::MeshIntegratorConfig>(window["mesh"]));
}

GlobalTsdfDsgRebuilder::~GlobalTsdfDsgRebuilder() = default;

void GlobalTsdfDsgRebuilder::reset() {
  const auto full_cfg = YAML::LoadFile(config_path_);
  auto cfg = config::fromYaml<hydra::VolumetricMap::Config>(full_cfg["active_window"]["volumetric_map"]);
  cfg.with_semantics = true;
  cfg.with_tracking = true;
  map_ = std::make_shared<hydra::VolumetricMap>(cfg);
  auto& global = hydra::GlobalInfo::instance();
  source_ = global.createSharedDsg();
  state_ = std::make_shared<hydra::SharedModuleState>();
  state_->backend_graph = global.createSharedDsg();
  builder_ = std::make_unique<hydra::GraphBuilder>(
      config::fromYaml<hydra::GraphBuilder::Config>(full_cfg["frontend"]), source_, state_);
  integrated_.clear();
  extracted_agents_ = 0;
}

Eigen::Isometry3d interpolate_mapping_pose(const CompressedKeyframe& prev,
                                          const CompressedKeyframe& next,
                                          const Eigen::Isometry3d& prev_pose,
                                          const Eigen::Isometry3d& next_pose,
                                          const CompressedKeyframe& sample) {
  // Surface masking and fusion must use the same interpolated map-to-odom correction.
  const auto left = prev_pose * prev.odom_T_base.inverse();
  const auto right = next_pose * next.odom_T_base.inverse();
  const Eigen::Quaterniond q0(left.linear()), q1(right.linear());
  const double t = double(sample.stamp_ns - prev.stamp_ns) / (next.stamp_ns - prev.stamp_ns);
  const Eigen::Translation3d trans((1.0 - t) * left.translation() + t * right.translation());
  return trans * q0.slerp(t, q1) * sample.odom_T_base;
}

void GlobalTsdfDsgRebuilder::integrate(const KeyframeStore::Snapshot& frames, const Trajectory& poses) {
  auto integrate_frame = [&](const CompressedKeyframe& frame, const Eigen::Isometry3d& pose) {
    hydra::InputData data(camera_);
    data.timestamp_ns = frame.stamp_ns;
    data.world_T_body = pose;
    cv::Mat labels;
    frame.decode(data.color_image, data.depth_image, labels);
    // The online mask has already been applied before archive compression.
    // Retain masked zeros through offline reintegration and remove stale semantic labels.
    labels.setTo(0, data.depth_image == 0);
    labels.convertTo(data.label_image, CV_32S);
    if (!camera_->finalizeRepresentations(data, false)) throw std::runtime_error("Invalid depth frame");
    // Decay only a previously occupied surface contradicted by a valid
    // deeper return. Test a neighbourhood to reject silhouettes and holes.
    // The following integrator writes the new free-space measurement.
    const auto cam_world=(pose*base_camera_).inverse().cast<float>();
    const float voxel=map_->config.voxel_size, max_range=camera_->getConfig().max_range;
    for (auto& block:map_->getTsdfLayer()) {
      const auto centre=cam_world*block.getVoxelPosition(block.numVoxels()/2);
      if (centre.z() < -2*map_->blockSize() || centre.norm()>max_range+2*map_->blockSize()) continue;
      for (size_t i=0;i<block.numVoxels();++i) {
        auto& cell=block.getVoxel(i);
        if (!(cell.weight>0 && std::abs(cell.distance)<voxel)) continue;
        const Eigen::Vector3f p=cam_world*block.getVoxelPosition(i);
        if (p.z()<.25f || p.z()>max_range) continue;
        int x=cvRound(calibration_.k[0]*p.x()/p.z()+calibration_.k[2]);
        int y=cvRound(calibration_.k[4]*p.y()/p.z()+calibration_.k[5]);
        if (x<1 || y<1 || x+1>=data.depth_image.cols || y+1>=data.depth_image.rows) continue;
        bool clear=true;
        for (int dy=-1;dy<=1;++dy) for (int dx=-1;dx<=1;++dx) {
          float z=data.depth_image.at<float>(y+dy,x+dx);
          clear &= z>p.z()+std::max(.15f,2*voxel) && z<=max_range;
        }
        if (!clear) continue;
        cell.weight*=.5f;
        block.setUpdated();
        if (cell.weight<.1f)
          if (auto* sem=map_->getSemanticLayer()->getVoxelPtr(block.getVoxelPosition(i))) *sem={};
      }
    }
    tsdf_->updateMap(data, *map_, true);
  };
  for (size_t k = integrated_.size(); k < poses.size(); ++k) {
    const auto group = frames[k]->archive.empty() ? frames[k] : CompressedKeyframe::read(frames[k]->archive);
    const auto& frame = *group;
    if (k > 0 && !frame.mapping_before.empty() && frame.stamp_ns > frames[k - 1]->stamp_ns) {
      const auto& prev = *frames[k - 1];
      for (const auto& m : frame.mapping_before) {
        integrate_frame(*m, interpolate_mapping_pose(prev, frame, integrated_.back(), poses[k], *m));
      }
    }
    if (!frame.skip_tsdf) {
      integrate_frame(frame, poses[k]);
    }
    integrated_.push_back(poses[k]);
  }
}

Graph::Ptr GlobalTsdfDsgRebuilder::rebuild_regions(const KeyframeStore::Snapshot& frames,
    const Trajectory& poses, const RegionLayout& layout, const std::filesystem::path& scratch,
    RegionGraphs& graphs) {
  if (frames.size() != poses.size() || frames.empty()) throw std::invalid_argument("Invalid regional trajectory");
  std::map<std::string, Eigen::Vector3d> centers;
  for (const auto& pose : poses) centers[layout.owner(pose.translation())] = layout.center(pose.translation());
  const auto active = layout.owner(poses.back().translation());
  std::filesystem::create_directories(scratch);
  static std::atomic<uint64_t> serial{0};
  RegionGraphs result;
  Graph::Ptr live;
  for (const auto& [id, c] : centers) {
    KeyframeStore::Snapshot selected;
    Trajectory path;
    for (size_t k = 0; k < frames.size(); ++k) {
      if (!layout.inside(c, poses[k].translation())) continue;
      auto frame = frames[k];
      if (k && !layout.inside(c, poses[k - 1].translation())) {
        // A discontinuous visit has no previous local interpolation anchor.
        // Never interpolate a missing section of trajectory across a tile boundary.
        auto first = frame->archive.empty() ? std::make_shared<CompressedKeyframe>(*frame)
                                            : CompressedKeyframe::read(frame->archive);
        first->mapping_before.clear();
        frame = first;
      }
      selected.push_back(frame);
      path.push_back(poses[k]);
    }
    auto& old=baked_[id];
    std::vector<int64_t> stamps;
    for (const auto& frame:selected) stamps.push_back(frame->stamp_ns);
    auto cached=old.file.lock();
    bool same=cached && old.stamps==stamps && old.poses.size()==path.size();
    for (size_t i=0;same && i<path.size();++i) {
      const auto delta=old.poses[i].inverse()*path[i];
      same=delta.translation().norm()<.05 && Eigen::AngleAxisd(delta.linear()).angle()<2*M_PI/180;
    }
    // Compare to the actual baked poses, never a sequence of individually
    // small updates. Movement across a tile boundary changes the stamp list.
    if (same && std::filesystem::exists(*cached)) {
      result[id]=cached;
      if (id==active) live=Graph::load(*cached);
      continue;
    }
    reset();
    integrate(selected, path);
    auto graph = extract(selected);
    const auto path_on_disk = scratch / (std::to_string(::getpid()) + "_" + std::to_string(serial++) + ".sparkdsg");
    auto snapshot = std::shared_ptr<const std::filesystem::path>(new std::filesystem::path(path_on_disk),
        [](const auto* p) {
          std::error_code ignored;
          std::filesystem::remove(*p, ignored);
          delete p;
        });
    graph->save(path_on_disk, true);
    old={std::move(stamps),path,snapshot};
    result.emplace(id, std::move(snapshot));
    if (id == active) live = std::move(graph);
  }
  graphs = std::move(result);
  return live;
}

Graph::Ptr GlobalTsdfDsgRebuilder::extract(const KeyframeStore::Snapshot& frames) {
  // Incrementally mesh only blocks updated since the previous extraction.
  mesh_->generateMesh(*map_, true, false);
  auto& global = hydra::GlobalInfo::instance();

  // Append newly integrated agent keyframes to the persistent frontend DSG.
  const auto prefix = global.getRobotPrefix().key;
  const auto layer = source_->graph->getLayerKey(DsgLayers::AGENTS).value().layer;
  for (size_t k = extracted_agents_; k < integrated_.size(); ++k) {
    const auto& pose = integrated_[k];
    NodeSymbol id(prefix, k);
    auto attrs = std::make_unique<AgentNodeAttributes>(std::chrono::nanoseconds(frames[k]->stamp_ns),
        Eigen::Quaterniond(pose.linear()), pose.translation(), id);
    source_->graph->emplaceNode(layer, id, std::move(attrs), prefix);
    if (k) source_->graph->insertEdge(NodeSymbol(prefix, k - 1), id);
  }
  extracted_agents_ = integrated_.size();

  auto input = std::make_shared<hydra::ActiveWindowOutput>();
  input->timestamp_ns = frames.back()->stamp_ns;
  input->world_t_body = integrated_.back().translation();
  input->world_R_body = integrated_.back().linear();
  input->setMap(map_);
  builder_->queue()->push(input);
  if (!builder_->spinOnce()) throw std::runtime_error("Hydra failed to extract shadow graph");
  // No BackendModule consumes the deformation packet in this process.
  hydra::PipelineQueues::instance().backend_queue.pop();
  // Clear block dirty flags so subsequent incremental catchup only processes newly touched blocks.
  for (auto& block : map_->getTsdfLayer()) block.updated = false;
  if (auto* sem = map_->getSemanticLayer()) {
    for (auto& block : *sem) block.updated = false;
  }
  for (auto& block : map_->getMeshLayer()) block.updated = false;

  // Recover voxel observation timestamps for vertices and Places.
  auto mesh = source_->graph->mesh();
  const auto& tracking = *map_->getTrackingLayer();
  for (size_t i = 0; i < mesh->numVertices(); ++i) {
    const auto* voxel = tracking.getVoxelPtr(mesh->pos(i));
    if (!voxel || !voxel->first_observed) continue;
    if (mesh->has_first_seen_stamps) mesh->setFirstSeenTimestamp(i, voxel->first_observed);
    mesh->setTimestamp(i, voxel->last_observed);
  }
  for (const auto& [id, node] : source_->graph->getLayer(DsgLayers::PLACES).nodes()) {
    auto& attrs = node->attributes();
    const Eigen::Vector3f point = attrs.position.cast<float>();
    const auto* voxel = tracking.getVoxelPtr(point);
    if (voxel && voxel->first_observed) attrs.last_update_time_ns = voxel->last_observed;
  }
  return update_layers(source_->graph, input->timestamp_ns);
}

Graph::Ptr GlobalTsdfDsgRebuilder::update_layers(Graph::Ptr source, uint64_t stamp_ns) {
  auto target = hydra::GlobalInfo::instance().createSharedDsg();
  if (source->mesh()) {
    target->graph->setMesh(std::make_shared<spark_dsg::Mesh>(*source->mesh()));
  }
  const auto backend = YAML::LoadFile(config_path_)["backend"];
  hydra::DsgUpdater updater(config::fromYaml<hydra::DsgUpdater::Config>(backend), source, target);
  auto update = std::make_shared<hydra::UpdateInfo>();
  update->timestamp_ns = stamp_ns;
  update->loop_closure_detected = true;
  updater.callUpdateFunctions(stamp_ns, update);
  // Hydra stores clearance in edge weights. PlacesAStar computes lengths from the updated positions.
  return target->graph;
}

Graph::Ptr GlobalTsdfDsgRebuilder::deform(Graph::Ptr graph, const KeyframeStore::Snapshot& frames,
                                         const Trajectory& poses, bool online) {
  Trajectory corrections;
  for (size_t k = 0; k < poses.size(); ++k) {
    const auto& original = online ? frames[k]->odom_T_base : integrated_[k];
    corrections.push_back(poses[k] * original.inverse());
  }
  // Blend rigid transforms as dual quaternions. Flip both parts into one hemisphere.
  auto blend = [&](int64_t stamp) -> Eigen::Isometry3d {
    auto right = std::lower_bound(frames.begin(), frames.end(), stamp,
        [](const auto& f, int64_t t) { return f->stamp_ns < t; });
    auto left = right;
    Eigen::Vector4d real = Eigen::Vector4d::Zero(), dual = Eigen::Vector4d::Zero();
    for (int n = 0; n < 4; ++n) {
      const bool before = right == frames.end() ||
          (left != frames.begin() && stamp - (*std::prev(left))->stamp_ns < (*right)->stamp_ns - stamp);
      if (before && left == frames.begin()) break;
      const auto it = before ? --left : right++;
      const auto dt = std::abs((*it)->stamp_ns - stamp);
      if (dt > 10000000000LL) break;
      const auto& T = corrections[it - frames.begin()];
      if (!dt) return T;
      const auto t = T.translation();
      const Eigen::Quaterniond q(T.linear()), p(0, t.x(), t.y(), t.z());
      const double weight = (q.coeffs().dot(real) < 0 ? -1.0 : 1.0) / dt;
      real += weight * q.coeffs();
      dual += 0.5 * weight * (p * q).coeffs();
    }
    const double length = real.norm();
    if (!length) return Eigen::Isometry3d::Identity();
    const Eigen::Quaterniond q(real / length), d(dual / length);
    return Eigen::Translation3d(2.0 * (d * q.conjugate()).vec()) * q;
  };
  auto mesh = graph->mesh();
  for (size_t i = 0; i < mesh->numVertices(); ++i) {
    const auto stamp = mesh->has_first_seen_stamps && mesh->firstSeenTimestamp(i)
                           ? mesh->firstSeenTimestamp(i) : mesh->timestamp(i);
    mesh->setPos(i, (blend(stamp) * mesh->pos(i).cast<double>()).cast<float>());
  }
  for (const auto& [id, node] : graph->getLayer(DsgLayers::PLACES).nodes()) {
    auto& attrs = node->attributes();
    attrs.position = blend(attrs.last_update_time_ns) * attrs.position;
  }
  const auto agents = graph->getLayerKey(DsgLayers::AGENTS).value().layer;
  for (const auto& [prefix, layer] : graph->layer_partition(agents)) {
    for (const auto& [id, node] : layer->nodes()) {
      auto& attrs = node->attributes<AgentNodeAttributes>();
      const auto T = blend(attrs.timestamp.count());
      attrs.position = T * attrs.position;
      attrs.world_R_body = Eigen::Quaterniond(T.linear()) * attrs.world_R_body;
    }
  }
  return update_layers(graph, frames.back()->stamp_ns);
}

void GlobalTsdfDsgRebuilder::save(const Graph& graph, const std::filesystem::path& directory) {
  std::filesystem::create_directories(directory);
  graph.save(directory / "dsg.json", false);
  graph.save(directory / "dsg_with_mesh.json", true);
  kimera_pgmo::WriteMesh(directory / "mesh.ply", *graph.mesh(), *graph.mesh());
}
}  // namespace dsg_reasoner_bridge
