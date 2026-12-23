#pragma once

#include "dsg_reasoner_bridge/map_package.hpp"
#include "dsg_reasoner_bridge/keyframe_store.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <opencv2/core.hpp>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace dsg_reasoner_bridge {

struct VoxelKey {
  int32_t ix{0};
  int32_t iy{0};
  int32_t iz{0};
  bool operator==(const VoxelKey& other) const {
    return ix == other.ix && iy == other.iy && iz == other.iz;
  }
};

enum class SurfacePixelChange : uint8_t {
  CONSISTENT = 0,
  ADDED_OCCLUSION = 1,
  CLEARED_FREE_SPACE = 2,
  OCCLUDED_BEHIND = 3,
  INVALID_UNKNOWN = 4,
};

struct VoxelObservationSample {
  Eigen::Vector3d point_map_m{Eigen::Vector3d::Zero()};
  SurfacePixelChange kind{SurfacePixelChange::CONSISTENT};
};

struct DepthProjectionChangeReport {
  size_t valid_projected_pixels{0};
  size_t consistent_pixels{0};
  size_t added_occlusion_pixels{0};
  size_t cleared_free_space_pixels{0};
  size_t occluded_behind_pixels{0};
  size_t invalid_depth_pixels{0};
  double median_signed_residual_m{0.0};
  bool systematic_bias_suspected{false};
  std::vector<VoxelObservationSample> samples;
};

// 深度阈值使用相机光轴方向的米制深度。surface_tol_m 用于邻域表面匹配，
// occlusion_margin_m 与 cleared_margin_m 分别限制新增和移除证据，中间的差值区间不投变化票。
// 跨日、跨会话和跨视角三个条件独立判定，同一位置反复采样无法代替视角变化。
struct ChangeEvalConfig {
  double voxel_size_m{0.25};
  double surface_tol_m{0.15};
  double occlusion_margin_m{0.25};
  double cleared_margin_m{0.30};
  double systematic_bias_median_m{0.18};
  double min_view_baseline_m{0.35};
  double min_view_angle_rad{12.0 * M_PI / 180.0};
  size_t min_distinct_days{2};
  size_t min_distinct_sessions{2};
  size_t min_distinct_views{2};
  double confirm_vote_ratio{0.70};
};

// Stage 7.1: Project historical reference surface into current query depth at matching resolution.
// Unknown/NaN query depths are recorded as INVALID_UNKNOWN (never cleared free space).
// Foreground occlusions record ADDED_OCCLUSION at the new surface and OCCLUDED_BEHIND at the old surface.
DepthProjectionChangeReport evaluate_depth_projection_change(
    const cv::Mat& ref_depth_lowres_m,
    const Eigen::Isometry3d& T_map_ref_cam,
    const cv::Mat& query_depth_lowres_m,
    const Eigen::Isometry3d& T_map_query_cam,
    const cv::Matx33d& K_lowres,
    const ChangeEvalConfig& cfg = {});

enum class ConfirmedChangeKind : uint8_t {
  REMOVED_SURFACE = 0,
  ADDED_STRUCTURE = 1,
};

struct ConfirmedVoxelChange {
  VoxelKey voxel;
  Eigen::Vector3d center_map_m{Eigen::Vector3d::Zero()};
  ConfirmedChangeKind kind{ConfirmedChangeKind::REMOVED_SURFACE};
  size_t distinct_days{0};
  size_t distinct_sessions{0};
  size_t distinct_views{0};
  size_t positive_votes{0};
  size_t consistent_votes{0};
  std::vector<uint64_t> supporting_ref_keyframes;
};

// Stage 7.2: Multi-day, multi-session, multi-view spatial evidence aggregator.
// Rejects systematic pose/extrinsic bias frames and deduplicates high-rate consecutive frames.
class MapChangeAggregator {
 public:
  explicit MapChangeAggregator(ChangeEvalConfig cfg = {});

  bool ingest_observation(const std::string& day_tag,
                          uint64_t session_id,
                          const std::string& map_version,
                          uint64_t ref_keyframe_id,
                          const Eigen::Isometry3d& T_map_query_cam,
                          const DepthProjectionChangeReport& report);

  std::vector<ConfirmedVoxelChange> confirmed_changes() const;

 private:
  struct AcceptedView {
    uint64_t session_id{0};
    Eigen::Vector3d pos_map_m{Eigen::Vector3d::Zero()};
    Eigen::Vector3d forward_map{Eigen::Vector3d::UnitZ()};
  };

  struct ViewCluster {
    Eigen::Vector3d pos_map_m{Eigen::Vector3d::Zero()};
    Eigen::Vector3d forward_map{Eigen::Vector3d::UnitZ()};
  };

  struct VoxelAccumulator {
    size_t consistent_votes{0};
    size_t added_votes{0};
    size_t cleared_votes{0};
    size_t occluded_votes{0};
    std::vector<std::string> added_days;
    std::vector<uint64_t> added_sessions;
    std::vector<size_t> added_views;
    std::vector<std::string> cleared_days;
    std::vector<uint64_t> cleared_sessions;
    std::vector<size_t> cleared_views;
    std::vector<uint64_t> ref_keyframes;
  };

  VoxelKey to_voxel(const Eigen::Vector3d& p) const;
  Eigen::Vector3d voxel_center(const VoxelKey& k) const;

  ChangeEvalConfig cfg_;
  std::string bound_map_version_;
  std::vector<AcceptedView> accepted_views_;
  std::vector<ViewCluster> view_clusters_;
  std::vector<std::pair<VoxelKey, VoxelAccumulator>> voxels_;
};

struct RigidMigrationAlignment {
  bool valid{false};
  bool requires_zone_review{false};
  Eigen::Isometry3d T_new_old{Eigen::Isometry3d::Identity()};
  double control_rmse_m{0.0};
  double max_holdout_residual_m{0.0};
};

// 原地更新内存中归档帧的深度 PNG 及远射线附加数据。返回真表示有像素被置零，
// 调用方需要同步更新受影响的视觉特征，避免旧的三维点继续参与定位。
// historical_ref 为空时处理旧观测，剔除已移除表面和新增物体挡住的背景。
// 传入历史参考时处理复核帧，保留已确认的新增表面，并用历史自由空间识别临时前景。
bool mask_revision_depth(CompressedKeyframe& frame, const Eigen::Isometry3d& T_map_base,
                         const MapCalibrationSpec& cal,
                         const std::vector<ConfirmedVoxelChange>& changes,
                         const MapKeyframeRecord* historical_ref = nullptr,
                         const ChangeEvalConfig& cfg = {});

// Stage 7.4: Estimate SE(3) rigid transform from independent control points and check holdouts.
RigidMigrationAlignment estimate_rigid_map_alignment(
    const std::vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>>& control_old_to_new,
    const std::vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>>& holdout_old_to_new,
    double max_allowed_holdout_m = 0.12);

// Stage 7.3-7.5: Build non-destructive candidate MapPackage linked to parent_version,
// masking confirmed-removed surfaces in legacy keyframes and migrating checkpoints/zones.
MapPackageData build_candidate_map_revision(
    const MapPackageData& parent_pkg,
    const std::string& new_map_version,
    const std::vector<ConfirmedVoxelChange>& confirmed_changes,
    const std::vector<MapKeyframeRecord>& approved_new_keyframes,
    const Eigen::Isometry3d& T_new_old = Eigen::Isometry3d::Identity(),
    double robot_radius_m = 0.36,
    double voxel_size_m = 0.25);

}  // namespace dsg_reasoner_bridge
