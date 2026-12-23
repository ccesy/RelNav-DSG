#include "dsg_reasoner_bridge/map_change_evaluator.hpp"

#include <Eigen/SVD>
#include <opencv2/imgcodecs.hpp>
#include <spark_dsg/node_attributes.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace dsg_reasoner_bridge {
namespace {

struct VoxelKeyHash {
  size_t operator()(const VoxelKey& k) const noexcept {
    size_t h = static_cast<size_t>(static_cast<uint32_t>(k.ix)) * 73856093ULL;
    h ^= static_cast<size_t>(static_cast<uint32_t>(k.iy)) * 19349663ULL;
    h ^= static_cast<size_t>(static_cast<uint32_t>(k.iz)) * 83492791ULL;
    return h;
  }
};

template <typename T>
void push_unique(std::vector<T>& vec, const T& val) {
  if (std::find(vec.begin(), vec.end(), val) == vec.end()) {
    vec.push_back(val);
  }
}

VoxelKey quantize_voxel(const Eigen::Vector3d& p, double voxel_size_m) {
  const double inv = 1.0 / std::max(0.05, voxel_size_m);
  return {
      static_cast<int32_t>(std::floor(p.x() * inv)),
      static_cast<int32_t>(std::floor(p.y() * inv)),
      static_cast<int32_t>(std::floor(p.z() * inv)),
  };
}

struct DepthPatch {
  double nearest = std::numeric_limits<double>::infinity();
  bool consistent = false;
  bool smooth = false;
};

// Do not average across an occlusion boundary. A matching sample on either
// side explains the projection, but only a continuous surface can vote for change.
DepthPatch depth_patch(const cv::Mat& depth, int u, int v, double expected_m, double tol_m) {
  DepthPatch patch;
  // A clipped or incomplete patch may explain a match, but cannot
  // establish free space behind an unobserved part of a thin obstacle.
  int valid = 0;
  double farthest = 0.0;
  for (int y = std::max(0, v - 1); y <= std::min(depth.rows - 1, v + 1); ++y) {
    const float* row = depth.ptr<float>(y);
    for (int x = std::max(0, u - 1); x <= std::min(depth.cols - 1, u + 1); ++x) {
      const double z = row[x];
      if (!std::isfinite(z) || z <= 0.15) continue;
      ++valid;
      patch.nearest = std::min(patch.nearest, z);
      farthest = std::max(farthest, z);
      patch.consistent |= std::abs(z - expected_m) <= tol_m;
    }
  }
  const double center = depth.at<float>(v, u);
  patch.smooth = valid == 9 &&
                 farthest - patch.nearest <= std::max(0.15, 0.05 * center);
  // Archived 6 m samples mean free only up to the 5.5 m sensor range.
  // A projected point beyond that range has no measured background.
  patch.nearest = std::min(patch.nearest, 5.5);
  return patch;
}

// Central differences give the normal in the source camera frame. The viewing
// ray must use the other camera's optical center in that same frame.
bool visible_surface(const cv::Mat& depth, int u, int v, const cv::Matx33d& K,
                     const Eigen::Vector3d& ray) {
  if (u == 0 || v == 0 || u + 1 >= depth.cols || v + 1 >= depth.rows) return false;
  const auto point = [&](int x, int y) {
    const double z = depth.at<float>(y, x);
    return Eigen::Vector3d((x - K(0, 2)) * z / K(0, 0), (y - K(1, 2)) * z / K(1, 1), z);
  };
  const auto left = point(u - 1, v), right = point(u + 1, v);
  const auto up = point(u, v - 1), down = point(u, v + 1);
  if (!(left.z() > 0.15 && right.z() > 0.15 && up.z() > 0.15 && down.z() > 0.15)) return false;
  const Eigen::Vector3d normal = (right - left).cross(down - up);
  return std::abs(normal.dot(ray)) >= 0.25 * normal.norm() * ray.norm() && normal.squaredNorm() > 0;
}

// A foreground hit on a reprojected background can be a static disocclusion.
// Its own ray must have traversed free space in the historical camera.
bool in_historical_free_space(const cv::Mat& ref, const cv::Matx33d& K,
                              const Eigen::Vector3d& p_ref, const ChangeEvalConfig& cfg) {
  if (p_ref.z() <= 0.25) return false;
  const int u = cvRound(K(0, 0) * p_ref.x() / p_ref.z() + K(0, 2));
  const int v = cvRound(K(1, 1) * p_ref.y() / p_ref.z() + K(1, 2));
  if (u < 0 || u >= ref.cols || v < 0 || v >= ref.rows ||
      !(ref.at<float>(v, u) > p_ref.z() + cfg.occlusion_margin_m)) return false;
  const auto patch = depth_patch(ref, u, v, p_ref.z(), cfg.surface_tol_m);
  return patch.smooth && !patch.consistent && patch.nearest > p_ref.z() + cfg.occlusion_margin_m;
}

// 为历史相机生成新增物体的遮挡深度阈值图。每条射线只保留最近交点的阈值，单位为米。
// 无候选投影时返回空图，图内未命中的像素保持最大浮点值。该阈值只用于判定旧观测能否保留。
cv::Mat added_depth(const std::vector<ConfirmedVoxelChange>& changes, double size,
                    const Eigen::Isometry3d& pose, const cv::Matx33d& K, cv::Size image) {
  cv::Mat result;
  const auto inverse = pose.inverse();
  const double pad = 0.25 * size;  // Sub-voxel envelope for quantization at silhouettes.
  for (const auto& change : changes) {
    if (change.kind != ConfirmedChangeKind::ADDED_STRUCTURE) continue;
    const auto& k = change.voxel;
    const Eigen::Vector3d center = size * Eigen::Vector3d(k.ix + .5, k.iy + .5, k.iz + .5);
    const double half = size / 2 + pad;
    const auto cam = inverse * center;
    if (cam.z() + 2 * half <= .25 || cam.z() - 2 * half >= 5.5) continue;
    // 保持体素与地图坐标轴对齐，只把原点移到光心。若扩张后的体素包住光心，
    // 射线在盒内起步，无法确定入射表面，跳过该盒以免整幅深度被清空。
    const Eigen::Vector3d lo = (center - pose.translation()).array() - half;
    const Eigen::Vector3d hi = (center - pose.translation()).array() + half;
    if (lo.maxCoeff() <= 0 && hi.minCoeff() >= 0) continue;
    int x0 = image.width, x1 = -1, y0 = image.height, y1 = -1;
    for (int j = 0; j < 8; ++j) {
      const Eigen::Vector3d corner = pose.linear().transpose() *
          Eigen::Vector3d(j & 1 ? lo.x() : hi.x(), j & 2 ? lo.y() : hi.y(), j & 4 ? lo.z() : hi.z());
      // 角点靠近或越过相机平面时，透视除法无法给出可靠的矩形界限。
      // 退回全图求交，仍由后续逐射线检测决定哪些像素受遮挡。
      if (corner.z() <= .01) {
        x0 = y0 = 0;
        x1 = image.width - 1;
        y1 = image.height - 1;
        break;
      }
      const int u = cvRound(K(0, 0) * corner.x() / corner.z() + K(0, 2));
      const int v = cvRound(K(1, 1) * corner.y() / corner.z() + K(1, 2));
      x0 = std::min(x0, u);
      x1 = std::max(x1, u);
      y0 = std::min(y0, v);
      y1 = std::max(y1, v);
    }
    if (x1 < 0 || y1 < 0 || x0 >= image.width || y0 >= image.height) continue;
    if (result.empty()) result = cv::Mat(image, CV_32F, cv::Scalar(std::numeric_limits<float>::max()));
    for (int v = std::max(0, y0); v <= std::min(image.height - 1, y1); ++v) {
      for (int u = std::max(0, x0); u <= std::min(image.width - 1, x1); ++u) {
        // 相机系射线的 z 分量固定为 1，旋转到地图系后也不做单位化。
        // 这样射线参数 t 直接等于相机光轴深度，可与深度 PNG 解码出的 z 比较。
        const Eigen::Vector3d ray = pose.linear() *
            Eigen::Vector3d((u - K(0, 2)) / K(0, 0), (v - K(1, 2)) / K(1, 1), 1);
        // 在每个地图轴上求射线位于两平面之间的参数区间，再取三个区间与传感器量程的交集。
        // 若射线平行于某对平面且光心在区间外，令交集为空，还能避免除零。
        double enter = 0, leave = 5.5;
        for (int axis = 0; axis < 3; ++axis) {
          if (std::abs(ray[axis]) < 1e-12) {
            if (lo[axis] > 0 || hi[axis] < 0) leave = -1;
            continue;
          }
          const double a = lo[axis] / ray[axis], b = hi[axis] / ray[axis];
          enter = std::max(enter, std::min(a, b));
          leave = std::min(leave, std::max(a, b));
        }
        if (enter <= leave && leave > .25) {
          auto& z = result.at<float>(v, u);
          // 包络向外扩张用于覆盖轮廓量化误差。对入口深度加回一段余量，
          // 下游还会叠加表面容差，保护与新表面接近的旧观测。
          z = std::min(z, static_cast<float>(enter + pad));
        }
      }
    }
  }
  return result;
}

// 深度 PNG 中的 12000 表示 6 m 远射线。每个远射线按扫描顺序占 far_finite 的一位，
// 位值为 1 时才在 far_depth_m 中占一个浮点数。遮罩删除远射线后，两份附加数据必须同时重排。
void compact_far_rays(CompressedKeyframe& frame, const cv::Mat& before, const cv::Mat& after) {
  std::vector<uchar> bits;
  std::vector<float> values;
  // old 和 kept 分别指向输入、输出位图的下一位，finite 指向原始有限深度数组。
  // 即使某条有限远射线被删除，也要推进 finite，否则后续像素会读到前一条射线的深度。
  size_t old = 0, kept = 0, finite = 0;
  for (int v = 0; v < before.rows; ++v) {
    for (int u = 0; u < before.cols; ++u) {
      if (before.at<uint16_t>(v, u) != 12000) continue;
      const bool measured = frame.far_finite.at(old / 8) & (1u << (old % 8));
      ++old;
      if (after.at<uint16_t>(v, u)) {
        if (kept % 8 == 0) bits.push_back(0);
        if (measured) {
          bits.back() |= 1u << (kept % 8);
          values.push_back(frame.far_depth_m.at(finite));
        }
        ++kept;
      }
      finite += measured;
    }
  }
  frame.far_finite = std::move(bits);
  frame.far_depth_m = std::move(values);
}

}  // namespace

bool mask_revision_depth(CompressedKeyframe& frame, const Eigen::Isometry3d& T_map_base,
                         const MapCalibrationSpec& cal,
                         const std::vector<ConfirmedVoxelChange>& changes,
                         const MapKeyframeRecord* historical_ref, const ChangeEvalConfig& cfg) {
  std::unordered_map<VoxelKey, ConfirmedChangeKind, VoxelKeyHash> confirmed;
  for (const auto& change : changes) {
    confirmed.emplace(change.voxel, change.kind);
  }
  if (!historical_ref) {
    // 历史移除体素向外扩一圈以覆盖量化边界。先登记所有确认体素，再用 emplace 填充邻域，
    // 使相邻的已确认新增表面保持原类别。复核帧不使用这圈扩张。
    if (changes.empty()) return false;
    for (const auto& change : changes) {
      if (change.kind != ConfirmedChangeKind::REMOVED_SURFACE) continue;
      const auto& k = change.voxel;
      for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
          for (int dz = -1; dz <= 1; ++dz) {
            confirmed.emplace(VoxelKey{k.ix + dx, k.iy + dy, k.iz + dz}, change.kind);
          }
        }
      }
    }
  }
  auto depth = cv::imdecode(frame.depth_png, cv::IMREAD_UNCHANGED);
  if (depth.type() != CV_16UC1 || depth.size() != cv::Size(cal.width, cal.height)) {
    throw std::runtime_error("Archive depth does not match the map camera");
  }
  const auto pose = T_map_base * cal.T_base_camera;
  Eigen::Isometry3d T_ref_map;
  const cv::Matx33d K(cal.K.data());
  const cv::Mat occluder = historical_ref ? cv::Mat() :
      added_depth(changes, cfg.voxel_size_m, pose, K, depth.size());
  const cv::Mat original = occluder.empty() ? cv::Mat() : depth.clone();
  cv::Matx33d K_ref;
  cv::Mat original_m;
  Eigen::Vector3d ref_origin;
  if (historical_ref) {
    const auto ref_pose = historical_ref->T_map_base * cal.T_base_camera;
    T_ref_map = ref_pose.inverse();
    ref_origin = pose.inverse() * ref_pose.translation();
    const auto& ref = historical_ref->depth_lowres_m;
    if (ref.empty() || ref.type() != CV_32FC1) {
      throw std::invalid_argument("Expected historical depth in metres");
    }
    const double sx = double(ref.cols) / cal.width, sy = double(ref.rows) / cal.height;
    K_ref = cv::Matx33d(K(0, 0) * sx, 0, K(0, 2) * sx, 0, K(1, 1) * sy, K(1, 2) * sy, 0, 0, 1);
    // 保留本帧未经清零的米制副本。邻域梯度和法向都从该副本计算，结果不受逐行修改顺序影响。
    depth.convertTo(original_m, CV_32F, 0.0005);
  }
  bool changed = false;
  for (int v = 0; v < depth.rows; ++v) {
    auto* row = depth.ptr<uint16_t>(v);
    for (int u = 0; u < depth.cols; ++u) {
      const double z = row[u] * 0.0005;
      // 必须先处理遮挡，再跳过超量程深度，否则旧的 6 m 射线仍会穿过新增物体。
      // 置零使该方向变为未知，保留近处真实前景，避免向 TSDF 写入虚假的自由空间。
      if (!occluder.empty() && z > occluder.at<float>(v, u) + cfg.surface_tol_m) {
        row[u] = 0;  // Unknown behind a new surface, including old open rays.
        changed = true;
        continue;
      }
      if (z <= 0.25 || z >= 5.5) continue;
      const Eigen::Vector3d p((u - cal.K[2]) * z / cal.K[0], (v - cal.K[5]) * z / cal.K[4], z);
      const Eigen::Vector3d point_map = pose * p;
      const auto it = confirmed.find(quantize_voxel(point_map, cfg.voxel_size_m));
      const bool removed = it != confirmed.end() && it->second == ConfirmedChangeKind::REMOVED_SURFACE;
      if (!removed) {
        if (!historical_ref) continue;
        if (it != confirmed.end() && it->second == ConfirmedChangeKind::ADDED_STRUCTURE) continue;
        const auto& ref = historical_ref->depth_lowres_m;
        // 未确认的复核前景需同时满足历史视角下该处可见且为空、当前表面连续、历史视线非掠射。
        // 静态墙角在换视角后也可能首次可见，单凭当前深度更近不足以删除它。
        if (!in_historical_free_space(ref, K_ref, T_ref_map * point_map, cfg) ||
            !depth_patch(original_m, u, v, z, cfg.surface_tol_m).smooth ||
            !visible_surface(original_m, u, v, K, p - ref_origin)) continue;
      }
      row[u] = 0;
      changed = true;
    }
  }
  if (changed && !cv::imencode(".png", depth, frame.depth_png)) {
    throw std::runtime_error("Cannot encode masked archive depth");
  }
  if (changed && !occluder.empty()) compact_far_rays(frame, original, depth);
  return changed;
}

DepthProjectionChangeReport evaluate_depth_projection_change(
    const cv::Mat& ref_depth_lowres_m,
    const Eigen::Isometry3d& T_map_ref_cam,
    const cv::Mat& query_depth_lowres_m,
    const Eigen::Isometry3d& T_map_query_cam,
    const cv::Matx33d& K_lowres,
    const ChangeEvalConfig& cfg) {
  DepthProjectionChangeReport report;
  if (ref_depth_lowres_m.empty() || query_depth_lowres_m.empty() ||
      ref_depth_lowres_m.type() != CV_32FC1 || query_depth_lowres_m.type() != CV_32FC1) {
    return report;
  }

  const double fx = K_lowres(0, 0);
  const double fy = K_lowres(1, 1);
  const double cx = K_lowres(0, 2);
  const double cy = K_lowres(1, 2);
  if (fx <= 1.0e-6 || fy <= 1.0e-6) {
    return report;
  }

  const Eigen::Isometry3d T_q_r = T_map_query_cam.inverse() * T_map_ref_cam;
  const Eigen::Isometry3d T_r_q = T_q_r.inverse();
  std::vector<double> signed_residuals;
  const size_t rays = size_t((ref_depth_lowres_m.cols + 1) / 2) * ((ref_depth_lowres_m.rows + 1) / 2);
  signed_residuals.reserve(rays);
  report.samples.reserve(rays);

  for (int v = 0; v < ref_depth_lowres_m.rows; v += 2) {
    const float* ref_row = ref_depth_lowres_m.ptr<float>(v);
    for (int u = 0; u < ref_depth_lowres_m.cols; u += 2) {
      const float zr = ref_row[u];
      if (!std::isfinite(zr) || zr < 0.25f || zr >= 5.5f) {
        continue;
      }
      const Eigen::Vector3d p_r(
          (static_cast<double>(u) - cx) / fx * static_cast<double>(zr),
          (static_cast<double>(v) - cy) / fy * static_cast<double>(zr),
          static_cast<double>(zr));
      const Eigen::Vector3d p_q = T_q_r * p_r;
      if (p_q.z() <= 0.25) {
        continue;
      }
      const int uq = static_cast<int>(std::lround(fx * p_q.x() / p_q.z() + cx));
      const int vq = static_cast<int>(std::lround(fy * p_q.y() / p_q.z() + cy));
      if (uq < 0 || uq >= query_depth_lowres_m.cols ||
          vq < 0 || vq >= query_depth_lowres_m.rows) {
        continue;
      }

      ++report.valid_projected_pixels;
      const Eigen::Vector3d p_ref_map = T_map_ref_cam * p_r;
      const float zq = query_depth_lowres_m.at<float>(vq, uq);
      if (!std::isfinite(zq) || zq <= 0.15f) {
        ++report.invalid_depth_pixels;
        report.samples.push_back({p_ref_map, SurfacePixelChange::INVALID_UNKNOWN});
        continue;
      }

      const double dz = static_cast<double>(zq) - p_q.z();
      const auto query = depth_patch(query_depth_lowres_m, uq, vq, p_q.z(), cfg.surface_tol_m);
      // 先允许 3×3 邻域内任一匹配解释投影误差。只有完全找不到匹配时才检查两侧深度边界与掠射角。
      // 被拒绝的投影也不参与后面的系统性深度偏差统计。
      if (!query.consistent &&
          (!query.smooth || !depth_patch(ref_depth_lowres_m, u, v, zr, cfg.surface_tol_m).smooth ||
           !visible_surface(ref_depth_lowres_m, u, v, K_lowres, p_r - T_r_q.translation()))) {
        report.samples.push_back({p_ref_map, SurfacePixelChange::INVALID_UNKNOWN});
        continue;
      }
      signed_residuals.push_back(dz);
      if (query.consistent) {
        ++report.consistent_pixels;
        report.samples.push_back({p_ref_map, SurfacePixelChange::CONSISTENT});
      } else if (dz < -cfg.occlusion_margin_m) {
        ++report.occluded_behind_pixels;
        const Eigen::Vector3d p_fg_q(
            (static_cast<double>(uq) - cx) / fx * static_cast<double>(zq),
            (static_cast<double>(vq) - cy) / fy * static_cast<double>(zq),
            static_cast<double>(zq));
        if (in_historical_free_space(ref_depth_lowres_m, K_lowres, T_r_q * p_fg_q, cfg)) {
          ++report.added_occlusion_pixels;
          report.samples.push_back({T_map_query_cam * p_fg_q, SurfacePixelChange::ADDED_OCCLUSION});
        }
        report.samples.push_back({p_ref_map, SurfacePixelChange::OCCLUDED_BEHIND});
      } else if (query.nearest > p_q.z() + cfg.cleared_margin_m) {
        // 这里已经要求查询邻域完整、平滑。用最小深度比较，确保九条射线都越过原表面及清空余量。
        ++report.cleared_free_space_pixels;
        report.samples.push_back({p_ref_map, SurfacePixelChange::CLEARED_FREE_SPACE});
      } else {
        report.samples.push_back({p_ref_map, SurfacePixelChange::INVALID_UNKNOWN});
      }
    }
  }

  if (signed_residuals.size() >= 32) {
    std::sort(signed_residuals.begin(), signed_residuals.end());
    const double med = signed_residuals[signed_residuals.size() / 2];
    report.median_signed_residual_m = med;
    if (std::abs(med) > cfg.systematic_bias_median_m) {
      size_t same_dir = 0;
      for (const double r : signed_residuals) {
        if (med * r > 0.0 && std::abs(r) > cfg.surface_tol_m) {
          ++same_dir;
        }
      }
      const double same_dir_ratio =
          static_cast<double>(same_dir) / static_cast<double>(signed_residuals.size());
      const double consistent_ratio =
          static_cast<double>(report.consistent_pixels) / static_cast<double>(signed_residuals.size());
      if (same_dir_ratio >= 0.65 && consistent_ratio < 0.35) {
        report.systematic_bias_suspected = true;
      }
    }
  }
  return report;
}

MapChangeAggregator::MapChangeAggregator(ChangeEvalConfig cfg) : cfg_(cfg) {}

VoxelKey MapChangeAggregator::to_voxel(const Eigen::Vector3d& p) const {
  return quantize_voxel(p, cfg_.voxel_size_m);
}

Eigen::Vector3d MapChangeAggregator::voxel_center(const VoxelKey& k) const {
  const double s = std::max(0.05, cfg_.voxel_size_m);
  return Eigen::Vector3d(
      (static_cast<double>(k.ix) + 0.5) * s,
      (static_cast<double>(k.iy) + 0.5) * s,
      (static_cast<double>(k.iz) + 0.5) * s);
}

bool MapChangeAggregator::ingest_observation(
    const std::string& day_tag,
    uint64_t session_id,
    const std::string& map_version,
    uint64_t ref_keyframe_id,
    const Eigen::Isometry3d& T_map_query_cam,
    const DepthProjectionChangeReport& report) {
  if (report.systematic_bias_suspected || day_tag.empty() || session_id == 0 ||
      map_version.empty() || report.samples.empty()) {
    return false;
  }
  if (bound_map_version_.empty()) {
    bound_map_version_ = map_version;
  } else if (bound_map_version_ != map_version) {
    return false;
  }

  const Eigen::Vector3d pos = T_map_query_cam.translation();
  const Eigen::Vector3d fwd = T_map_query_cam.linear().col(2).normalized();
  for (const auto& prev : accepted_views_) {
    if (prev.session_id != session_id) {
      continue;
    }
    const double baseline = (prev.pos_map_m - pos).norm();
    const double cos_ang = std::clamp(prev.forward_map.dot(fwd), -1.0, 1.0);
    const double ang = std::acos(cos_ang);
    if (baseline < cfg_.min_view_baseline_m && ang < cfg_.min_view_angle_rad) {
      return false;  // High-rate consecutive frame from same session & pose
    }
  }
  accepted_views_.push_back({session_id, pos, fwd});

  // Assign a cross-session geometric viewpoint cluster ID so zero-parallax revisits from the
  // exact same stationary pose on different days count as 1 viewpoint until a 2nd angle/baseline observes it.
  size_t cluster_idx = view_clusters_.size();
  for (size_t c = 0; c < view_clusters_.size(); ++c) {
    const double baseline = (view_clusters_[c].pos_map_m - pos).norm();
    const double cos_ang = std::clamp(view_clusters_[c].forward_map.dot(fwd), -1.0, 1.0);
    const double ang = std::acos(cos_ang);
    if (baseline < cfg_.min_view_baseline_m && ang < cfg_.min_view_angle_rad) {
      cluster_idx = c;
      break;
    }
  }
  if (cluster_idx == view_clusters_.size()) {
    view_clusters_.push_back({pos, fwd});
  }

  // Aggregate at most one dominant vote per voxel from this frame.
  struct FrameVoxelVote {
    uint16_t consistent{0};
    uint16_t added{0};
    uint16_t cleared{0};
    uint16_t occluded{0};
  };
  std::unordered_map<VoxelKey, FrameVoxelVote, VoxelKeyHash> frame_votes;
  for (const auto& sample : report.samples) {
    if (sample.kind == SurfacePixelChange::INVALID_UNKNOWN || !sample.point_map_m.allFinite()) {
      continue;
    }
    auto& fv = frame_votes[to_voxel(sample.point_map_m)];
    switch (sample.kind) {
      case SurfacePixelChange::CONSISTENT:
        ++fv.consistent;
        break;
      case SurfacePixelChange::ADDED_OCCLUSION:
        ++fv.added;
        break;
      case SurfacePixelChange::CLEARED_FREE_SPACE:
        ++fv.cleared;
        break;
      case SurfacePixelChange::OCCLUDED_BEHIND:
        ++fv.occluded;
        break;
      case SurfacePixelChange::INVALID_UNKNOWN:
        break;
    }
  }

  for (const auto& [vk, fv] : frame_votes) {
    auto it = std::find_if(voxels_.begin(), voxels_.end(),
                           [&](const auto& kv) { return kv.first == vk; });
    if (it == voxels_.end()) {
      voxels_.emplace_back(vk, VoxelAccumulator{});
      it = std::prev(voxels_.end());
    }
    auto& acc = it->second;
    push_unique(acc.ref_keyframes, ref_keyframe_id);
    if (fv.consistent >= fv.added && fv.consistent >= fv.cleared && fv.consistent > 0) {
      ++acc.consistent_votes;
    } else if (fv.cleared > fv.added && fv.cleared > 0) {
      ++acc.cleared_votes;
      push_unique(acc.cleared_days, day_tag);
      push_unique(acc.cleared_sessions, session_id);
      push_unique(acc.cleared_views, cluster_idx);
    } else if (fv.added > 0) {
      ++acc.added_votes;
      push_unique(acc.added_days, day_tag);
      push_unique(acc.added_sessions, session_id);
      push_unique(acc.added_views, cluster_idx);
    } else if (fv.occluded > 0) {
      ++acc.occluded_votes;
    }
  }
  return true;
}

std::vector<ConfirmedVoxelChange> MapChangeAggregator::confirmed_changes() const {
  std::vector<ConfirmedVoxelChange> out;
  for (const auto& [vk, acc] : voxels_) {
    if (acc.cleared_days.size() >= cfg_.min_distinct_days &&
        acc.cleared_sessions.size() >= cfg_.min_distinct_sessions &&
        acc.cleared_views.size() >= cfg_.min_distinct_views) {
      const double denom = static_cast<double>(acc.cleared_votes + acc.consistent_votes);
      if (denom > 0.0 &&
          (static_cast<double>(acc.cleared_votes) / denom) >= cfg_.confirm_vote_ratio) {
        out.push_back({
            vk,
            voxel_center(vk),
            ConfirmedChangeKind::REMOVED_SURFACE,
            acc.cleared_days.size(),
            acc.cleared_sessions.size(),
            acc.cleared_views.size(),
            acc.cleared_votes,
            acc.consistent_votes,
            acc.ref_keyframes,
        });
        continue;
      }
    }
    if (acc.added_days.size() >= cfg_.min_distinct_days &&
        acc.added_sessions.size() >= cfg_.min_distinct_sessions &&
        acc.added_views.size() >= cfg_.min_distinct_views) {
      const double denom = static_cast<double>(acc.added_votes + acc.consistent_votes);
      if (denom > 0.0 &&
          (static_cast<double>(acc.added_votes) / denom) >= cfg_.confirm_vote_ratio) {
        out.push_back({
            vk,
            voxel_center(vk),
            ConfirmedChangeKind::ADDED_STRUCTURE,
            acc.added_days.size(),
            acc.added_sessions.size(),
            acc.added_views.size(),
            acc.added_votes,
            acc.consistent_votes,
            acc.ref_keyframes,
        });
      }
    }
  }
  return out;
}

RigidMigrationAlignment estimate_rigid_map_alignment(
    const std::vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>>& control_old_to_new,
    const std::vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>>& holdout_old_to_new,
    double max_allowed_holdout_m) {
  RigidMigrationAlignment res;
  if (control_old_to_new.size() < 3) {
    return res;
  }

  Eigen::Vector3d mu_old = Eigen::Vector3d::Zero();
  Eigen::Vector3d mu_new = Eigen::Vector3d::Zero();
  for (const auto& [p_old, p_new] : control_old_to_new) {
    mu_old += p_old;
    mu_new += p_new;
  }
  const double inv_n = 1.0 / static_cast<double>(control_old_to_new.size());
  mu_old *= inv_n;
  mu_new *= inv_n;

  Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
  for (const auto& [p_old, p_new] : control_old_to_new) {
    H += (p_old - mu_old) * (p_new - mu_new).transpose();
  }
  Eigen::JacobiSVD<Eigen::Matrix3d> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
  const Eigen::Matrix3d U = svd.matrixU();
  const Eigen::Matrix3d V = svd.matrixV();
  Eigen::Matrix3d D = Eigen::Matrix3d::Identity();
  if ((V * U.transpose()).determinant() < 0.0) {
    D(2, 2) = -1.0;
  }
  const Eigen::Matrix3d R = V * D * U.transpose();
  const Eigen::Vector3d t = mu_new - R * mu_old;

  res.T_new_old = Eigen::Isometry3d::Identity();
  res.T_new_old.linear() = R;
  res.T_new_old.translation() = t;

  double sq_sum = 0.0;
  for (const auto& [p_old, p_new] : control_old_to_new) {
    sq_sum += (res.T_new_old * p_old - p_new).squaredNorm();
  }
  res.control_rmse_m = std::sqrt(sq_sum * inv_n);

  double max_holdout = 0.0;
  for (const auto& [p_old, p_new] : holdout_old_to_new) {
    max_holdout = std::max(max_holdout, (res.T_new_old * p_old - p_new).norm());
  }
  res.max_holdout_residual_m = max_holdout;
  res.requires_zone_review = (max_holdout > max_allowed_holdout_m);
  res.valid = true;
  return res;
}

MapPackageData build_candidate_map_revision(
    const MapPackageData& parent_pkg,
    const std::string& new_map_version,
    const std::vector<ConfirmedVoxelChange>& confirmed_changes,
    const std::vector<MapKeyframeRecord>& approved_new_keyframes,
    const Eigen::Isometry3d& T_new_old,
    double robot_radius_m,
    double voxel_size_m) {
  if (new_map_version.empty() || new_map_version == parent_pkg.map_version) {
    throw std::invalid_argument("Candidate revision requires a distinct non-empty new_map_version");
  }
  if (!parent_pkg.dsg) {
    throw std::invalid_argument("Parent MapPackageData has null DSG");
  }

  MapPackageData candidate = parent_pkg;
  candidate.parent_version = parent_pkg.map_version;
  candidate.map_version = new_map_version;
  candidate.dsg = parent_pkg.dsg->clone();

  const bool moved = !T_new_old.isApprox(Eigen::Isometry3d::Identity(), 1.0e-9);
  if (moved) {
    for (const auto& [layer_id, layer_ptr] : candidate.dsg->layers()) {
      (void)layer_id;
      for (const auto& [node_id, node_ptr] : layer_ptr->nodes()) {
        (void)node_id;
        node_ptr->attributes().position = T_new_old * node_ptr->attributes().position;
      }
    }
    if (candidate.dsg->hasMesh()) {
      auto mesh = candidate.dsg->mesh();
      for (size_t i = 0; i < mesh->numVertices(); ++i) {
        const Eigen::Vector3d p_old = mesh->pos(i).cast<double>();
        mesh->setPos(i, (T_new_old * p_old).cast<float>());
      }
    }
  }

  // 坐标系迁移也要更新仅参与重融的归档位姿，让下一次插值和视觉索引使用同一地图系。
  for (auto& f : candidate.fusion_order) f.T_map_base = T_new_old * f.T_map_base;
  for (auto& cp : candidate.checkpoints) {
    cp.T_map_goal = T_new_old * cp.T_map_goal;
  }
  for (auto& fz : candidate.forbidden_zones) {
    fz.center_map_m = T_new_old * fz.center_map_m;
  }
  for (auto& ac : candidate.ambiguous_corridors) {
    ac.center_map_m = T_new_old * ac.center_map_m;
  }

  voxel_size_m = std::max(0.05, voxel_size_m);
  std::unordered_map<VoxelKey, bool, VoxelKeyHash> removed_voxels;
  for (const auto& ch : confirmed_changes) {
    if (ch.kind == ConfirmedChangeKind::REMOVED_SURFACE) {
      const Eigen::Vector3d p_new = T_new_old * ch.center_map_m;
      removed_voxels[quantize_voxel(p_new, voxel_size_m)] = true;
    }
  }

  for (auto& kf : candidate.keyframes) {
    kf.T_map_base = T_new_old * kf.T_map_base;
    kf.orb_descriptors = kf.orb_descriptors.clone();
    kf.depth_lowres_m = kf.depth_lowres_m.clone();
    if (removed_voxels.empty()) {
      continue;
    }
    const Eigen::Isometry3d T_map_cam = kf.T_map_base * candidate.calibration.T_base_camera;
    for (auto& pt : kf.camera_points) {
      if (!std::isfinite(pt.z)) continue;
      const Eigen::Vector3d p_map =
          T_map_cam * Eigen::Vector3d(pt.x, pt.y, pt.z);
      if (removed_voxels.count(quantize_voxel(p_map, voxel_size_m))) {
        pt.z = std::numeric_limits<float>::quiet_NaN();
      }
    }
    if (!kf.depth_lowres_m.empty() && kf.depth_lowres_m.type() == CV_32FC1) {
      const double sx =
          static_cast<double>(kf.depth_lowres_m.cols) / std::max(1U, candidate.calibration.width);
      const double sy =
          static_cast<double>(kf.depth_lowres_m.rows) / std::max(1U, candidate.calibration.height);
      const double fx = candidate.calibration.K[0] * sx;
      const double fy = candidate.calibration.K[4] * sy;
      const double cx = candidate.calibration.K[2] * sx;
      const double cy = candidate.calibration.K[5] * sy;
      for (int v = 0; v < kf.depth_lowres_m.rows; ++v) {
        float* row = kf.depth_lowres_m.ptr<float>(v);
        for (int u = 0; u < kf.depth_lowres_m.cols; ++u) {
          const float z = row[u];
          if (!std::isfinite(z) || z < 0.25f || z >= 5.5f) continue;
          const Eigen::Vector3d p_cam(
              (static_cast<double>(u) - cx) / fx * static_cast<double>(z),
              (static_cast<double>(v) - cy) / fy * static_cast<double>(z),
              static_cast<double>(z));
          if (removed_voxels.count(quantize_voxel(T_map_cam * p_cam, voxel_size_m))) {
            row[u] = 6.0f;  // Replace confirmed-removed obstacle surface with open-ray sentinel
          }
        }
      }
    }
  }

  for (const auto& extra : approved_new_keyframes) {
    candidate.keyframes.push_back(extra);
  }

  // Verify migrated checkpoints remain outside forbidden zones and near traversable PLACES.
  if (candidate.dsg->hasLayer(spark_dsg::DsgLayers::PLACES)) {
    const auto& places = candidate.dsg->getLayer(spark_dsg::DsgLayers::PLACES);
    for (const auto& cp : candidate.checkpoints) {
      const Eigen::Vector3d goal_p = cp.T_map_goal.translation();
      for (const auto& fz : candidate.forbidden_zones) {
        if ((goal_p - fz.center_map_m).norm() <= fz.radius_m + robot_radius_m) {
          throw std::runtime_error("Migrated checkpoint '" + cp.checkpoint_id +
                                   "' intersects forbidden zone '" + fz.label + "'");
        }
      }
      bool covered = false;
      for (const auto& [nid, nptr] : places.nodes()) {
        (void)nid;
        const auto* attrs = nptr->tryAttributes<spark_dsg::PlaceNodeAttributes>();
        if (!attrs || attrs->distance <= robot_radius_m) continue;
        if ((nptr->attributes().position - goal_p).head<2>().norm() + robot_radius_m <=
            attrs->distance + 0.5) {
          covered = true;
          break;
        }
      }
      if (!covered) {
        throw std::runtime_error("Migrated checkpoint '" + cp.checkpoint_id +
                                 "' has no traversable Place coverage");
      }
    }
  }

  return candidate;
}

}  // namespace dsg_reasoner_bridge
