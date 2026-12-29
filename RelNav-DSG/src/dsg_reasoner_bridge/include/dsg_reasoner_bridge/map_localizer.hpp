#pragma once

#include "dsg_reasoner_bridge/cuda_dense_align_core.hpp"
#include "dsg_reasoner_bridge/map_package.hpp"

#include <DBoW2/DBoW2.h>
#include <Eigen/Geometry>
#include <opencv2/core.hpp>

#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <unordered_map>
#include <string>
#include <vector>

namespace dsg_reasoner_bridge {

// 8 x 8 spatial cells, each with eight gradient orientation bins.
std::vector<float> spatial_gradient_descriptor(const cv::Mat& rgb);

enum class RelocState : uint8_t {
  UNINITIALIZED = 0,
  AMBIGUOUS = 1,
  TRACKING = 2,
  LOST = 3,
  VIO_DEGRADED = 4,
};

struct LocalizerQueryFrame {
  int64_t stamp_ns{0};
  uint64_t session_id{0};
  Eigen::Isometry3d T_odom_base{Eigen::Isometry3d::Identity()};
  cv::Mat orb_descriptors;                // ORB bytes or PLNet floats
  std::vector<cv::KeyPoint> keypoints;    // full-res pixel coordinates
  DBoW2::BowVector bow_words;
  std::vector<float> global_descriptor;   // optional Channel-B global descriptor
  cv::Mat depth_full_or_lowres_m;         // CV_32FC1 meters
  bool vio_degraded{false};
  bool outdoor{false}, on_stairs{false};
  // Separate sparse geometry. It never certifies valid RGB-D support.
  std::vector<cv::Point3f> camera_points;
  // Optional provenance, one byte per keypoint. The online frontend sets
  // a bit only for rays independently triangulated by the rectified pair.
  std::vector<uint8_t> triangulated;
  // Atlas ambiguity overrides the single-map solver. A registered AprilTag or
  // verified transition supplies a metric prior, never a direct motion permit.
  bool atlas_ambiguous{false};
  bool registered_station{false};
  std::optional<Eigen::Isometry3d> atlas_seed;
  std::string atlas_reason;
  // Raw VIO positions strictly between the previous and current RGB-D queries.
  std::vector<Eigen::Vector3d> intermediate_odom_positions;
};

struct LocalizerConfig {
  size_t short_window_capacity{4};
  size_t complementary_views_k{3};
  size_t top_clusters_per_channel{4};
  double cluster_radius_m{2.5};
  double cluster_yaw_rad{45.0 * M_PI / 180.0};
  double competing_separation_m{2.0};
  double competing_yaw_rad{30.0 * M_PI / 180.0};
  // Cold-start calibration includes multiple sampling phases in periodic corridors.
  double cost_margin_ratio{6.0};
  double min_cold_planar_eigenvalue{0.045};
  double max_cold_planar_condition{15.0};
  double max_unique_planar_condition{30.0};
  double disambig_min_dist_m{0.80};
  double disambig_min_yaw_rad{15.0 * M_PI / 180.0};
  int min_pnp_inliers{12};
  double pnp_reproj_px{3.5};
  double alignment_indoor_m{8.}, alignment_stair_m{12.}, alignment_outdoor_m{25.};
  SharedAlignOptions align_opts{};
};

struct LocalizerDecision {
  uint64_t session_id{0};
  std::string map_version;
  std::string floor_id;
  int64_t stamp_ns{0};
  bool valid{false};
  bool publish_alignment{true};
  int64_t last_alignment_stamp_ns{0};
  RelocState state{RelocState::UNINITIALIZED};
  Eigen::Isometry3d T_map_odom{Eigen::Isometry3d::Identity()};
  double joint_coverage{0.0};
  double xy_uncertainty_m{1.0};
  size_t competing_hypotheses{0};
  std::string reason;
};

class MapLocalizer {
 public:
  MapLocalizer(MapPackageData map_pkg, LocalizerConfig cfg = {});

  void reset_session(uint64_t new_session_id);
  // Transfer only query-side state. Reference indices belong to the old map.
  void handover_from_tracking(MapLocalizer& previous);

  // Check the previous verified pose before evicting this submap for a handover.
  bool can_propagate(const LocalizerQueryFrame& frame) const;
  LocalizerDecision observe(const LocalizerQueryFrame& frame);

  const MapPackageData& map_package() const { return map_; }
  size_t short_window_size() const { return window_.size(); }
  size_t keyframe_count() const { return map_.keyframes.size(); }

 private:
  // 每次曝光拥有一份深度、边缘掩膜和匹配缓存。帧移出滑窗或会话重置时，这些数据随之释放。
  // 相邻窗口共享历史曝光，因此同一帧可先用于独立验证，再在后续窗口参与拟合。
  struct WindowEntry {
    int64_t stamp_ns{0};
    Eigen::Isometry3d T_odom_base{Eigen::Isometry3d::Identity()};
    Eigen::Isometry3d T_odom_cam{Eigen::Isometry3d::Identity()};
    cv::Mat orb_descriptors;
    std::vector<cv::KeyPoint> keypoints;
    std::vector<Eigen::Vector3d> camera_points;
    std::vector<uint8_t> triangulated;
    DBoW2::BowVector bow_words;
    std::vector<float> global_descriptor;
    cv::Mat depth_160x120;
    std::vector<uint8_t> edges;
    // 查询帧由当前 WindowEntry 确定，只需再用参考帧 ID 区分匹配对。空结果也缓存。
    // mutable 允许只读查询延迟计算匹配，调用方仍需串行访问同一个定位器。
    mutable std::unordered_map<uint64_t, std::vector<cv::DMatch>> matches;
    // 参考视图选择依赖位姿初值。把当时的 T_map_odom 与 candidates_ 下标一起保存，
    // 后续用它们判断是否可复用。这里不能存每次求解时临时分配的 refs 下标。
    struct Selection {
      Eigen::Isometry3d seed;
      std::vector<size_t> indices;
    };
    std::optional<Selection> tracking_views;

    const std::vector<cv::DMatch>& match(const MapKeyframeRecord& ref) const;
  };

  struct Hypothesis {
    struct Evidence {
      Eigen::Isometry3d T_odom_base;
      double cost;
      double max_occlusion;
      bool contested;
    };
    std::deque<Evidence> evidence;
    double mean_cost{0.0};
    bool contested{false};
    int verified_frames{0};
    Eigen::Isometry3d T_map_odom{Eigen::Isometry3d::Identity()};
    SharedAlignResult fit;
    SharedAlignResult verify;
  };

  std::vector<size_t> retrieve_candidate_clusters(const WindowEntry& latest) const;
  double propagation_limit(const LocalizerQueryFrame& frame) const;
  bool stereo_consensus(Eigen::Isometry3d& result, bool& ambiguous);
  bool estimate_cluster_seed(size_t cluster_center_idx, const WindowEntry& query,
                             Eigen::Isometry3d& X_seed_out, bool sparse = false);
  void match_tracking_view(const WindowEntry& frame, const MapKeyframeRecord& ref,
                           size_t slot, QueryViewInput& query) const;
  bool in_ambiguous_zone(const Eigen::Vector3d& p_map) const;
  double window_motion_dist_m() const;
  double window_motion_yaw_rad() const;

  MapPackageData map_;
  LocalizerConfig cfg_;
  // 三张表共用稠密视图下标。跳过无深度的关键帧后，该下标可能与 map_.keyframes 的位置不同。
  // candidates_ 借用 reference_edges_ 和地图深度的内存，candidate_records_ 指向对应的地图记录。
  // 定位期间保持这些存储稳定，换图时应重建定位器及其缓存。
  std::vector<std::vector<uint8_t>> reference_edges_;
  std::vector<ReferenceViewInput> candidates_;
  std::vector<const MapKeyframeRecord*> candidate_records_;
  LowresCameraIntrinsics lowres_K_;
  cv::Matx33d full_K_;
  CudaDenseAlignCore gpu_aligner_;

  uint64_t session_id_{0};
  RelocState state_{RelocState::UNINITIALIZED};
  Eigen::Isometry3d active_T_map_odom_{Eigen::Isometry3d::Identity()};
  int consecutive_losses_{0};
  bool stair_since_fix_{false};
  double last_uncertainty_m_{.20};
  int64_t last_strong_stamp_ns_{0};
  double distance_since_strong_m_{0.0};
  Eigen::Vector2d distance_anchor_xy_{Eigen::Vector2d::Zero()};
  bool has_disambig_origin_{false};
  Eigen::Isometry3d disambig_origin_odom_{Eigen::Isometry3d::Identity()};
  double max_disambig_dist_m_{0.0};
  double max_disambig_yaw_rad_{0.0};
  std::deque<WindowEntry> window_;
  std::vector<Hypothesis> active_hypotheses_;
};

}  // namespace dsg_reasoner_bridge
