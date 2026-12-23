#include "dsg_reasoner_bridge/global_tsdf_dsg_rebuilder.hpp"
#include "dsg_reasoner_bridge/map_change_evaluator.hpp"
#include "places_coverage.hpp"

#include <DBoW2/DBoW2.h>
#include <nlohmann/json.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <fstream>
#include <iostream>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <set>

namespace {
using namespace dsg_reasoner_bridge;
using Json = nlohmann::json;
namespace fs = std::filesystem;

Json read_json(const fs::path& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("Cannot open " + path.string());
  return Json::parse(in);
}

void check_route(MapPackageData& pkg, const Json& route) {
  if (!route.contains("route_id") || !route.contains("revision") ||
      route.at("map_version") != pkg.map_version || route.at("floor_id") != pkg.floor_id ||
      !route.at("checkpoints").is_array() || route.at("checkpoints").size() != 5) {
    throw std::runtime_error("Route requires route_id, revision, matching map version, floor and five checkpoints");
  }
  std::vector<topo_planner_exec::BlockedSphere> zones;
  for (const auto& z : pkg.forbidden_zones) zones.push_back({z.center_map_m, z.radius_m});
  for (const auto& z : route.value("forbidden_zones", Json::array())) {
    const auto xyz = z.at("center_map_m").get<std::array<double, 3>>();
    const Eigen::Vector3d center(xyz.data());
    const double radius = z.value("radius_m", 0.5);
    if (!center.allFinite() || radius < 0) throw std::invalid_argument("Invalid forbidden zone");
    if (std::none_of(zones.begin(), zones.end(), [&](const auto& zone) {
          return zone.center_map_m == center && zone.radius_m == radius;
        })) {
      zones.push_back({center, radius});
      pkg.forbidden_zones.push_back({center, radius, z.value("label", "")});
    }
  }
  topo_planner_exec::PlacesAstar planner(0.36, 0.60, 0.25);
  planner.set_forbidden_zones(zones);
  const auto& places = pkg.dsg->getLayer(spark_dsg::DsgLayers::PLACES);
  if (pkg.keyframes.empty()) throw std::runtime_error("Route has no mapped start");
  Eigen::Vector3d start = pkg.keyframes.front().T_map_base.translation();
  std::vector<PatrolCheckpointSpec> visits;
  for (const auto& entry : route.at("checkpoints")) {
    PatrolCheckpointSpec cp;
    cp.checkpoint_id = entry.at("checkpoint_id").get<std::string>();
    const auto xyz = entry.at("position_map").get<std::array<double, 3>>();
    const Eigen::Vector3d goal(xyz.data());
    cp.T_map_goal.translation() = goal;
    cp.T_map_goal.linear() = Eigen::AngleAxisd(entry.value("yaw_rad", 0.0), Eigen::Vector3d::UnitZ()).toRotationMatrix();
    cp.dwell_s = entry.value("dwell_s", 1.0);
    cp.require_photo = entry.value("require_photo", true);
    if (cp.checkpoint_id.empty() || !cp.T_map_goal.matrix().allFinite()) {
      throw std::invalid_argument("Invalid route checkpoint");
    }
    const auto from = planner.find_nearest_valid_place(places, start);
    const auto to = from ? planner.nearest_reachable_place(places, *from, goal) : std::nullopt;
    if (!to || !planner.plan_route(places, start, *to, goal).success) {
      throw std::runtime_error("Unreachable route checkpoint: " + cp.checkpoint_id);
    }
    start = goal;
    visits.push_back(std::move(cp));
  }
  // A route may revisit a physical point. Match each approved visit once, in any order.
  if (!pkg.checkpoints.empty() && !std::is_permutation(
          visits.begin(), visits.end(), pkg.checkpoints.begin(), pkg.checkpoints.end(),
          [](const auto& a, const auto& b) {
            return a.checkpoint_id == b.checkpoint_id && a.T_map_goal.isApprox(b.T_map_goal);
          })) {
    throw std::runtime_error("Route visits do not match map checkpoints");
  }
  pkg.checkpoints = std::move(visits);
}

// 变化检测从原图采样 (2u, 2v) 处的实测射线。640×480 输入得到 320×240 深度，
// 调用方同步将焦距和主点除以 2。直接取样可避免前景与背景在物体轮廓处混合。
// 定位仍单独生成 160×120 索引，两种分辨率的投影不能混用内参。
cv::Mat change_depth(const cv::Mat& depth) {
  cv::Mat sampled(depth.rows / 2, depth.cols / 2, CV_32F);
  for (int v = 0; v < sampled.rows; ++v) {
    const auto* src = depth.ptr<float>(2 * v);
    auto* dst = sampled.ptr<float>(v);
    for (int u = 0; u < sampled.cols; ++u) dst[u] = src[2 * u];
  }
  return sampled;
}

struct Observation {
  std::shared_ptr<CompressedKeyframe> frame;
  MapKeyframeRecord record;
  MapKeyframeRecord reference;
  std::string day;
  uint64_t session;
};

std::vector<Observation> load_reviewed(const MapPackageData& parent, const fs::path& archive,
                                       const fs::path& approved, MapChangeAggregator& aggregator) {
  std::vector<fs::path> metadata;
  for (const auto& file : fs::recursive_directory_iterator(approved)) {
    if (file.path().extension() == ".json") metadata.push_back(file.path());
  }
  // 聚合器会拒绝同会话中与已接收视角过近的观测。先固定遍历顺序，
  // 避免文件系统枚举顺序改变保留的曝光和后续替换结果。
  std::sort(metadata.begin(), metadata.end());
  const auto& cal = parent.calibration;
  const cv::Matx33d K(cal.K[0] / 2, 0, cal.K[2] / 2, 0, cal.K[4] / 2, cal.K[5] / 2, 0, 0, 1);
  std::vector<MapKeyframeRecord> references;
  for (const auto& kf : parent.keyframes) {
    auto& ref = references.emplace_back();
    ref.keyframe_id = kf.keyframe_id;
    ref.T_map_base = kf.T_map_base;
    ref.stamp_ns = kf.stamp_ns;
  }
  std::vector<Observation> accepted;
  for (auto path : metadata) {
    const auto meta = read_json(path);
    auto frame = CompressedKeyframe::read(path.replace_extension(".cbor"));
    if (meta.at("map_version") != parent.map_version || meta.at("floor_id") != parent.floor_id ||
        meta.at("stamp_ns") != frame->stamp_ns || frame->skip_tsdf || !frame->mapping_before.empty()) {
      throw std::runtime_error("Mismatched reviewed observation " + path.string());
    }
    MapKeyframeRecord record;
    record.stamp_ns = frame->stamp_ns;
    const auto pose = meta.at("T_map_base").get<std::array<double, 12>>();
    for (int i = 0; i < 12; ++i) record.T_map_base.matrix()(i / 4, i % 4) = pose[i];
    record.global_descriptor = meta.at("global_descriptor").get<std::vector<float>>();
    const auto depth = frame->depth_m();
    if (depth.size() != cv::Size(cal.width, cal.height) || !record.T_map_base.matrix().allFinite()) {
      throw std::runtime_error("Invalid registered observation " + path.string());
    }
    const auto cam = record.T_map_base * cal.T_base_camera;
    // 用两台相机光轴在近端 0.25 m 和远端 5.5 m 处的对应点距离平方和选历史参考。
    // 近端更能反映光心偏移，远端对朝向偏差更敏感。按“不变像素最多”选帧可能选中看不到变化物体的远景。
    double best_distance = std::numeric_limits<double>::infinity();
    MapKeyframeRecord* reference = nullptr;
    for (auto& ref : references) {
      const auto other = ref.T_map_base * cal.T_base_camera;
      const Eigen::Vector3d delta = other.translation() - cam.translation();
      const Eigen::Vector3d axis = other.linear().col(2) - cam.linear().col(2);
      const double distance = (delta + 0.25 * axis).squaredNorm() + (delta + 5.5 * axis).squaredNorm();
      if (distance < best_distance) {
        best_distance = distance;
        reference = &ref;
      }
    }
    if (!reference) continue;
    // 同一个历史参考可能服务多个复核帧。首次选中时才解码归档并缓存变化检测用的深度，
    // 其余归档会在全量重融时逐一检查。此处的 depth_lowres_m 暂存半分辨率图。
    if (reference->depth_lowres_m.empty()) {
      const auto id = std::to_string(reference->keyframe_id);
      const auto source = CompressedKeyframe::read(archive / (id + ".cbor"));
      const auto original = source->depth_m();
      if (source->stamp_ns != reference->stamp_ns || original.size() != depth.size()) {
        throw std::runtime_error("Archive mismatch at keyframe " + id);
      }
      reference->depth_lowres_m = change_depth(original);
    }
    const auto report = evaluate_depth_projection_change(reference->depth_lowres_m,
        reference->T_map_base * cal.T_base_camera, change_depth(depth), cam, K);
    if (aggregator.ingest_observation(meta.at("day"), meta.at("session_id"),
        parent.map_version, reference->keyframe_id, cam, report)) {
      accepted.push_back({std::move(frame), std::move(record), *reference,
                          meta.at("day"), meta.at("session_id")});
    }
  }
  if (accepted.empty()) throw std::runtime_error("No usable reviewed observations");
  return accepted;
}

// 对遮罩后的同一份观测重建 ORB、三维点、词袋及定位深度。三维点的下标必须与描述子行号一致，
// 因此无法反投影的关键点保留 NaN 占位。清空旧词袋可防止整帧无特征时残留旧检索结果。
void index_frame(const CompressedKeyframe& frame, const MapCalibrationSpec& cal,
                 const OrbVocabulary& vocabulary, MapKeyframeRecord& record) {
  cv::Mat rgb, depth, labels, gray;
  frame.decode(rgb, depth, labels);
  cv::cvtColor(rgb, gray, cv::COLOR_RGB2GRAY);
  std::vector<cv::KeyPoint> points;
  cv::ORB::create(cal.num_orb_features)->detectAndCompute(gray, depth > 0, points, record.orb_descriptors);
  std::vector<cv::Mat> features;
  record.camera_points.clear();
  for (const auto& kp : points) {
    const auto& p = kp.pt;
    float z = depth.at<float>(cvRound(p.y), cvRound(p.x));
    if (!std::isfinite(z) || z <= 0) z = std::numeric_limits<float>::quiet_NaN();
    record.camera_points.emplace_back((p.x - cal.K[2]) * z / cal.K[0], (p.y - cal.K[5]) * z / cal.K[4], z);
    features.push_back(record.orb_descriptors.row(features.size()));
  }
  record.bow_words.clear();
  if (!features.empty()) vocabulary.transform(features, record.bow_words);
  cv::resize(frame.depth_m(), record.depth_lowres_m, {160, 120}, 0, 0, cv::INTER_NEAREST);
}

// 历史相机在某些方向只记录了远射线，没有可向新图投影的表面。这会让新增物体的轮廓缺失。
// 交换两张深度图的角色后，新表面投到历史自由空间会产生反向 REMOVED_SURFACE 证据。
// 只有与正向已确认新增区域相连、并独立通过多日多视角投票的反向证据，才能转成新增体素。
void extend_additions(const MapPackageData& parent, const std::vector<Observation>& observations,
                      std::vector<ConfirmedVoxelChange>& changes) {
  const auto added = ConfirmedChangeKind::ADDED_STRUCTURE;
  if (std::none_of(changes.begin(), changes.end(),
                   [added](const auto& c) { return c.kind == added; })) return;
  const auto& cal = parent.calibration;
  const cv::Matx33d K(cal.K[0] / 2, 0, cal.K[2] / 2, 0, cal.K[4] / 2, cal.K[5] / 2, 0, 0, 1);
  MapChangeAggregator reverse;
  for (const auto& obs : observations) {
    const auto cam = obs.record.T_map_base * cal.T_base_camera;
    auto report = evaluate_depth_projection_change(change_depth(obs.frame->depth_m()), cam,
        obs.reference.depth_lowres_m, obs.reference.T_map_base * cal.T_base_camera, K);
    reverse.ingest_observation(obs.day, obs.session, parent.map_version,
                               obs.reference.keyframe_id, cam, report);
  }
  auto extra = reverse.confirmed_changes();
  // 最多沿 26 邻域扩展两圈。每圈开始时固定 previous，本圈新加入的体素只能在下一圈作为邻居，
  // 避免一次遍历沿连通区域无限扩展。与已有确认体素重合时保留原判定。
  for (int ring = 0; ring < 2; ++ring) {
    const size_t previous = changes.size();
    for (auto& candidate : extra) {
      if (candidate.kind != ConfirmedChangeKind::REMOVED_SURFACE) continue;
      const auto& v = candidate.voxel;
      bool adjacent = false;
      for (size_t i = 0; i < previous; ++i) {
        const auto& c = changes[i];
        const auto& k = c.voxel;
        if (v == k) {
          adjacent = false;
          break;
        }
        if (c.kind == added && std::abs(v.ix - k.ix) <= 1 && std::abs(v.iy - k.iy) <= 1 &&
            std::abs(v.iz - k.iz) <= 1) adjacent = true;
      }
      if (!adjacent) continue;
      candidate.kind = added;
      changes.push_back(candidate);
    }
    if (previous == changes.size()) break;
  }
}

// 判断复核帧是否实际看到变化。将体素中心投到定位深度图，检查中心附近最多 5×5 个像素。
// 新增要求观测深度接近新表面，移除要求射线能穿过旧表面。仅凭相机位置相近无法确认视野覆盖。
bool sees_change(const MapKeyframeRecord& record, const MapCalibrationSpec& cal,
                 const std::vector<ConfirmedVoxelChange>& changes) {
  const auto inverse = (record.T_map_base * cal.T_base_camera).inverse();
  const auto& depth = record.depth_lowres_m;
  for (const auto& change : changes) {
    const Eigen::Vector3d p = inverse * change.center_map_m;
    if (p.z() < .25 || p.z() >= 5.5) continue;
    const int u = cvRound((cal.K[0] * p.x() / p.z() + cal.K[2]) * depth.cols / cal.width);
    const int v = cvRound((cal.K[4] * p.y() / p.z() + cal.K[5]) * depth.rows / cal.height);
    for (int y = std::max(0, v - 2); y <= std::min(depth.rows - 1, v + 2); ++y) {
      for (int x = std::max(0, u - 2); x <= std::min(depth.cols - 1, u + 2); ++x) {
        const double z = depth.at<float>(y, x);
        if (change.kind == ConfirmedChangeKind::ADDED_STRUCTURE ?
            z > .25 && z < 5.5 && std::abs(z - p.z()) <= .25 : z > p.z() + .15) return true;
      }
    }
  }
  return false;
}

// a、b 均为相机到地图的位姿，旋转矩阵第三列是相机光轴。平移须小于 0.5 m，
// 光轴夹角须小于 20°。任一越界就返回无穷大，调用方通过 isfinite 判断是否重叠。
// 通过门槛后，按光心距离平方和光轴偏差的加权和比较替换优先级，代价越小越接近原视角。
double overlap_cost(const Eigen::Isometry3d& a, const Eigen::Isometry3d& b) {
  const double d2 = (a.translation() - b.translation()).squaredNorm();
  const double cosine = a.linear().col(2).dot(b.linear().col(2));
  if (d2 >= .5 * .5 || cosine <= std::cos(20.0 * M_PI / 180)) {
    return std::numeric_limits<double>::infinity();
  }
  return d2 + 4 * (1.0 - cosine);
}

// 生成候选版本，保持父版本和活动指针不变。先用原始深度确认变化，再分别遮罩新旧观测。
// 全量归档供 TSDF 重融，紧凑索引供定位。两条路径共享相同的观测 ID、位姿及遮罩结果。
void rebuild(const fs::path& root, const std::string& version, const fs::path& archive,
             const fs::path& reviewed, const Json& route, const char* config, const char* labels,
             const char* vocab_path) {
  auto parent = load_active_map_package(root);
  const auto& cal = parent.calibration;
  MapChangeAggregator aggregator;
  auto observations = load_reviewed(parent, archive, reviewed, aggregator);
  auto changes = aggregator.confirmed_changes();
  extend_additions(parent, observations, changes);
  for (auto& obs : observations) {
    if (mask_revision_depth(*obs.frame, obs.record.T_map_base, cal, changes, &obs.reference)) {
      obs.record.global_descriptor.clear();
    }
  }
  OrbVocabulary vocabulary;
  vocabulary.load(vocab_path);
  if (vocabulary.empty() || (cal.vocabulary_size && vocabulary.size() != cal.vocabulary_size)) {
    throw std::runtime_error("Vocabulary does not match parent");
  }

  KeyframeStore::Snapshot frames;
  Trajectory poses;
  uint64_t next_id = 0;
  // indexed 只指向父图已有的视觉记录，affected 记录本次实际被遮罩的旧索引 ID。
  // 新增记录暂存在独立容器中，避免扩容使这里保存的指针失效。
  std::unordered_map<uint64_t, MapKeyframeRecord*> indexed;
  std::unordered_set<uint64_t> affected;
  std::set<std::pair<uint64_t, int64_t>> archived;
  const bool legacy = parent.fusion_order.empty();
  for (auto& record : parent.keyframes) {
    indexed.emplace(record.keyframe_id, &record);
    if (legacy) parent.fusion_order.push_back({record.keyframe_id, record.stamp_ns, record.T_map_base});
  }
  for (const auto& record : parent.fusion_order) {
    if (record.session_id) archived.emplace(record.session_id, record.stamp_ns);
    auto frame = CompressedKeyframe::read(archive / (std::to_string(record.keyframe_id) + ".cbor"));
    if (frame->stamp_ns != record.stamp_ns || frame->depth_m().size() != cv::Size(cal.width, cal.height)) {
      throw std::runtime_error("Archive mismatch at keyframe " + std::to_string(record.keyframe_id));
    }
    // 中间曝光也会融合进 TSDF。使用与重融器相同的前后关键帧和位姿插值，
    // 否则旧障碍会从未遮罩的中间帧重新进入地图。复制后再修改，保留原归档组的只读语义。
    for (auto& sample : frame->mapping_before) {
      if (frames.empty() || frame->stamp_ns <= frames.back()->stamp_ns) {
        throw std::runtime_error("Unbracketed intermediate observation");
      }
      const auto pose = interpolate_mapping_pose(*frames.back(), *frame, poses.back(), record.T_map_base, *sample);
      auto masked = std::make_shared<CompressedKeyframe>(*sample);
      mask_revision_depth(*masked, pose, cal, changes);
      sample = std::move(masked);
    }
    // 先修正旧索引，即使没有复核帧能替换它，也不会继续使用旧背景的深度和特征。
    // 全局描述子来自整幅旧图，无法按像素更新，所以在发生遮罩时失效。
    if (mask_revision_depth(*frame, record.T_map_base, cal, changes)) {
      if (auto it = indexed.find(record.keyframe_id); it != indexed.end()) {
        index_frame(*frame, cal, vocabulary, *it->second);
        it->second->global_descriptor.clear();
        affected.insert(record.keyframe_id);
      }
    }
    frames.push_back(std::move(frame));
    poses.push_back(record.T_map_base);
    next_id = std::max(next_id, record.keyframe_id + 1);
  }
  // 分开处理两类重复。相同会话和时间戳代表同一次曝光，重复导入时连重融也跳过。
  // 不同曝光即使空间重叠也保留给 TSDF，只有能观察到已确认变化的视图才进入视觉索引筛选。
  std::vector<MapKeyframeRecord> added;
  std::unordered_map<size_t, std::pair<double, size_t>> replacements;
  for (size_t i = 0; i < observations.size(); ++i) {
    auto& obs = observations[i];
    auto& record = obs.record;
    if (!archived.emplace(obs.session, record.stamp_ns).second) continue;
    record.keyframe_id = next_id++;
    frames.push_back(obs.frame);
    poses.push_back(record.T_map_base);
    parent.fusion_order.push_back({record.keyframe_id, record.stamp_ns, record.T_map_base, obs.session});
    cv::resize(obs.frame->depth_m(), record.depth_lowres_m, {160, 120}, 0, 0, cv::INTER_NEAREST);
    if (!sees_change(record, cal, changes)) continue;
    const auto cam = record.T_map_base * cal.T_base_camera;
    size_t slot = parent.keyframes.size();
    bool covered = false;
    double best = std::numeric_limits<double>::infinity();
    for (size_t j = 0; j < parent.keyframes.size(); ++j) {
      const auto& old = parent.keyframes[j];
      const double cost = overlap_cost(cam, old.T_map_base * cal.T_base_camera);
      if (!std::isfinite(cost)) continue;
      covered = true;
      if (cost < best && affected.count(old.keyframe_id)) {
        slot = j;
        best = cost;
      }
    }
    // 与任一旧帧重叠就不追加。只有受影响的旧帧才允许替换，同一位置有多个复核候选时保留代价最小者。
    // 先记下选择，等全部复核帧比较完再写回，保证比较基准始终是原来的地图视角。
    if (covered) {
      if (slot < parent.keyframes.size() &&
          (!replacements.count(slot) || best < replacements.at(slot).first)) {
        replacements[slot] = {best, i};
      }
      continue;
    }
    // 旧图没有覆盖的新视角还要与本批已选的新视角去重，避免跨日重复经过同一位置时索引持续增长。
    if (std::any_of(added.begin(), added.end(), [&](const auto& kf) {
          return std::isfinite(overlap_cost(cam, kf.T_map_base * cal.T_base_camera));
        })) continue;
    index_frame(*obs.frame, cal, vocabulary, record);
    added.push_back(std::move(record));
  }
  for (const auto& [slot, choice] : replacements) {
    auto& obs = observations[choice.second];
    index_frame(*obs.frame, cal, vocabulary, obs.record);
    // 继承旧位置的锚点标记。新记录使用自己的 ID、时间戳和位姿，才能准确找到对应的重融归档。
    obs.record.is_identity_anchor = parent.keyframes[slot].is_identity_anchor;
    parent.keyframes[slot] = std::move(obs.record);
  }
  sensor_msgs::msg::CameraInfo camera;
  camera.width = cal.width;
  camera.height = cal.height;
  camera.k = cal.K;
  GlobalTsdfDsgRebuilder builder(config, labels, camera, cal.T_base_camera);
  builder.reset();
  builder.integrate(frames, poses);
  parent.dsg = builder.extract(frames);
  // 归档遮罩和索引重建已经处理过本轮变化。此处传空变化列表，避免旧版低分辨率填充逻辑
  // 再次修改深度，尤其不能把被遮挡的未知像素改成穿过新增物体的远射线。
  auto candidate = build_candidate_map_revision(parent, version, {}, added);
  check_route(candidate, route);
  const auto path = stage_map_package(root, candidate, 0.36, frames);
  std::cout << "Candidate " << path << " parent=" << parent.map_version << " confirmed_voxels="
            << changes.size() << " reviewed=" << observations.size() << " masked_old=" << affected.size()
            << " replaced=" << replacements.size() << " appended=" << added.size()
            << " fusion_frames=" << frames.size() << " total=" << candidate.keyframes.size() << '\n';
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc < 2 || std::string(argv[1]) == "--help") {
    std::cout << "relnav_map_maintain rebuild-candidate ROOT VERSION OLD_ARCHIVE APPROVED_DIR ROUTE HYDRA_YAML LABEL_YAML VOCAB\n"
              << "relnav_map_maintain places-report VERSION_DIR [REBUILT_DSG]\n"
              << "relnav_map_maintain switch ROOT VERSION ROUTE\n"
              << "relnav_map_maintain rollback ROOT ROUTE\n"
              << "Use switch/rollback only offline. For a running session use relnav.sh map-switch/map-rollback.\n";
    return argc < 2 ? 2 : 0;
  }
  const std::string command(argv[1]);
  if (command == "places-report" && (argc == 3 || argc == 4)) {
    auto pkg = load_map_package_dir(argv[2]);
    if (argc == 4) {
      pkg.dsg = Graph::load(argv[3]);
      if (!pkg.dsg) throw std::runtime_error("Cannot load rebuilt DSG");
    }
    auto report = detail::places_coverage(pkg, 0.36);
    if (argc == 4) report["rebuilt_dsg"] = argv[3];
    std::cout << report.dump(2) << '\n';
    detail::require_connected_places(report);
    return 0;
  }
  if (command == "rebuild-candidate" && argc == 10) {
    rebuild(argv[2], argv[3], argv[4], argv[5], read_json(argv[6]), argv[7], argv[8], argv[9]);
    return 0;
  }
  const bool rollback = command == "rollback";
  const bool preflight = argc > 2 && std::string(argv[argc - 1]) == "--check";
  if (preflight) --argc;
  if ((command != "switch" && !rollback) || argc != (rollback ? 4 : 5)) {
    throw std::invalid_argument("Invalid arguments. See --help");
  }
  const fs::path root(argv[2]);
  const auto current = read_json(root / "active_version.json");
  const std::string version = rollback ? current.at("previous_version").get<std::string>() : argv[3];
  if (version.empty() || fs::path(version).has_parent_path() || version == "." || version == "..") {
    throw std::invalid_argument("Missing or invalid target version");
  }
  auto pkg = load_map_package_dir(root / "versions" / version);
  if (pkg.map_version != version) throw std::runtime_error("Version directory mismatch");
  check_route(pkg, read_json(argv[argc - 1]));
  const auto report = detail::places_coverage(pkg, 0.36);
  if (preflight) std::cout << report.dump(2) << '\n';
  detail::require_connected_places(report);
  if (preflight) return 0;
  if (rollback) rollback_map_package(root, pkg.calibration);
  else activate_map_package(root, version);
  std::cout << "Activated " << version << " floor=" << pkg.floor_id << '\n';
  return 0;
} catch (const std::exception& e) {
  std::cerr << "Map maintenance failed: " << e.what() << '\n';
  return 1;
}
