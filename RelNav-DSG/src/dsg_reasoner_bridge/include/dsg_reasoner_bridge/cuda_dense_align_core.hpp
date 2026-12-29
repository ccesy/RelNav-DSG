#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace dsg_reasoner_bridge {

// Strictly right-perturbation in [tx, ty, tz, rx, ry, rz] tangent order.
Eigen::Isometry3d se3_exp_tr(const Eigen::Matrix<double, 6, 1>& xi);

Eigen::Matrix<double, 6, 6> se3_adjoint_tr(const Eigen::Isometry3d& T);

// Exact residual r = n_i^T (T_cam_i_cam_t(X) * p_t - p_i) and analytical right-perturbation
// Jacobian J_X = d r / d delta_xi_X in [t, r] order.
double compute_shared_point_plane_jacobian(const Eigen::Isometry3d& A_i_E_i,
                                           const Eigen::Isometry3d& O_t_E_t,
                                           const Eigen::Isometry3d& X_map_odom,
                                           const Eigen::Vector3d& p_i,
                                           const Eigen::Vector3d& n_i,
                                           const Eigen::Vector3d& p_t,
                                           Eigen::Matrix<double, 1, 6>& J_X_out);

struct LowresCameraIntrinsics {
  double fx{84.3};
  double fy{84.3};
  double cx{80.0};
  double cy{60.0};
  int width{160};  // Legacy defaults. 848x480 RGB-D uses a 212x120 grid.
};

// 输入为连续存储的 160×120 或 212×120 米制深度图，输出按同样的行优先顺序逐像素标记深度跳变。
// 深度被重新采样或遮罩后需要重新生成掩膜，否则边界位置会与投影查表错位。
std::vector<uint8_t> depth_edge_mask(const float* depth, int width);
std::vector<uint8_t> depth_edge_mask_160x120(const float* depth);

// 参考帧和查询帧都只借用深度与边缘数组，调用方需保证它们在筛选和配准期间有效。
// edges 可为空，此时 CPU 视图筛选会临时计算。GPU 参考缓存以 keyframe_id 为键，
// 同一缓存中的一个 ID 必须始终对应同一份深度数据。
struct ReferenceViewInput {
  uint64_t keyframe_id{0};
  Eigen::Isometry3d T_map_cam{Eigen::Isometry3d::Identity()};  // A_i * E_i
  const float* depth_160x120{nullptr};                          // row-major 120 x K.width meters (legacy field name)
  const uint8_t* edges{nullptr};
};

struct TrackingMatch {
  size_t reference_index;
  Eigen::Vector3d reference_point;  // Optical frame, metres.
  Eigen::Vector3d query_point;
};

struct QueryViewInput {
  Eigen::Isometry3d T_odom_cam{Eigen::Isometry3d::Identity()};  // O_t * E_t
  const float* depth_160x120{nullptr};                          // row-major 120 x K.width meters (legacy field name)
  std::vector<size_t> reference_indices{};  // Indices in refs. Empty selects all views.
  std::vector<TrackingMatch> matches{};
  const uint8_t* edges{nullptr};
};

struct SharedAlignOptions {
  static constexpr double occlusion_margin_m = 0.25;
  static constexpr double max_reprojection_px = 2.5;
  int max_iterations{8};
  double huber_delta_m{0.05};
  double damping{1e-4};
  double max_occlusion_ratio{0.03};
  double min_joint_coverage{0.45};
  double max_rmse_m{0.035};
  double min_normal_eigenvalue{0.03};
  // Calibrated on (dx, dy, L * dyaw), L = RMS horizontal lever arm.
  double min_planar_eigenvalue{0.03};
  double max_planar_condition{21.0};
  bool use_vio_prior{false};  // Tracking only. X_init is the last verified map-to-odom transform.
  Eigen::Vector2d focal_px{Eigen::Vector2d::Zero()};  // Full-resolution ORB pixels.
  int min_visual_inliers{12};
  std::optional<Eigen::Isometry3d> tracking_seed;  // Local PnP initialization, independent of X_init prior.
};

struct ViewPairSupport {
  size_t query_index;
  uint64_t keyframe_id;
  int supported;
  int forward_visible;
  int forward_conflicts;
  int reverse_visible;
  int reverse_conflicts;
  int unexplained_conflicts;
  int plane_residuals;
};

struct SharedAlignResult {
  bool accepted{false};
  bool degenerate_corridor{false};
  Eigen::Isometry3d T_map_odom{Eigen::Isometry3d::Identity()};
  double joint_coverage{0.0};
  double max_occlusion{0.0};
  double robust_rmse_m{0.0};
  double huber_cost{0.0};
  double min_normal_eigenvalue{0.0};
  double min_planar_eigenvalue{0.0};
  double xy_uncertainty_m{1.0};
  int valid_query_pixels{0};
  double planar_condition{0.0};
  bool geometry_consistent{false};
  std::vector<ViewPairSupport> pairs;
  int visual_inliers{0};
};

// CPU double-precision reference solver (also used to cross-check GPU reduction).
SharedAlignResult solve_shared_alignment_cpu(
    const LowresCameraIntrinsics& K,
    const std::vector<ReferenceViewInput>& refs,
    const std::vector<QueryViewInput>& queries,
    const Eigen::Isometry3d& X_init,
    const SharedAlignOptions& opts = {});

// Evaluate a fixed T_map_odom against holdout query frame(s) without updating X.
SharedAlignResult evaluate_shared_alignment_cpu(
    const LowresCameraIntrinsics& K,
    const std::vector<ReferenceViewInput>& refs,
    const std::vector<QueryViewInput>& holdouts,
    const Eigen::Isometry3d& X_map_odom,
    const SharedAlignOptions& opts = {});

// X_seed 将查询相机从里程计系变换到地图系。先按位姿缩小候选范围，再按深度覆盖和法向互补性选取最多 max_views 帧。
// 返回值是 candidate_refs 中的原始下标，可直接用于查回对应特征。排序名次、关键帧 ID 和求解器局部下标各有不同用途。
// fully_occluded 仅在有可见采样且全部正向可见采样均冲突时置真。没有候选或缺少有效深度时保持假。
std::vector<size_t> select_complementary_views(
    const LowresCameraIntrinsics& K,
    const std::vector<ReferenceViewInput>& candidate_refs,
    const QueryViewInput& latest_query,
    const Eigen::Isometry3d& X_seed,
    size_t max_views = 3,
    double max_baseline_m = 3.2,
    double max_conflict = 0.08,
    bool* fully_occluded = nullptr);

class CudaDenseAlignCore {
 public:
  explicit CudaDenseAlignCore(size_t max_cached_refs = 64);
  ~CudaDenseAlignCore();

  void clear_cache();
  size_t cached_reference_count() const;

  SharedAlignResult solve(const LowresCameraIntrinsics& K,
                          const std::vector<ReferenceViewInput>& refs,
                          const std::vector<QueryViewInput>& queries,
                          const Eigen::Isometry3d& X_init,
                          const SharedAlignOptions& opts = {});

  SharedAlignResult evaluate(const LowresCameraIntrinsics& K,
                             const std::vector<ReferenceViewInput>& refs,
                             const std::vector<QueryViewInput>& holdouts,
                             const Eigen::Isometry3d& X_map_odom,
                             const SharedAlignOptions& opts = {});

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace dsg_reasoner_bridge
