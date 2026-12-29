#pragma once

#include "dsg_reasoner_bridge/keyframe_store.hpp"
#include <DBoW2/BowVector.h>
#include <Eigen/Geometry>
#include <opencv2/core.hpp>
#include <spark_dsg/dynamic_scene_graph.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace dsg_reasoner_bridge {

struct MapCalibrationSpec {
  uint32_t width{640};
  uint32_t height{480};
  std::array<double, 9> K{337.2, 0.0, 320.0, 0.0, 337.2, 240.0, 0.0, 0.0, 1.0};
  Eigen::Isometry3d T_base_camera{Eigen::Isometry3d::Identity()};
  uint32_t vocabulary_size{0};
  int num_orb_features{500};
};

struct PatrolCheckpointSpec {
  std::string checkpoint_id;
  Eigen::Isometry3d T_map_goal{Eigen::Isometry3d::Identity()};
  double dwell_s{2.0};
  bool require_photo{true};
};

struct SpatialZoneSpec {
  Eigen::Vector3d center_map_m{Eigen::Vector3d::Zero()};
  double radius_m{0.5};
  std::string label;
};

struct MapKeyframeRecord {
  uint64_t keyframe_id{0};
  int64_t stamp_ns{0};
  Eigen::Isometry3d T_map_base{Eigen::Isometry3d::Identity()};
  cv::Mat orb_descriptors;                  // legacy name: ORB u8[N,32] or PLNet f32[N,257]
  std::vector<cv::Point3f> camera_points;   // length N, optical camera frame (meters, NaN if invalid)
  DBoW2::BowVector bow_words;
  std::vector<float> global_descriptor;     // optional L2-normalized float32 global vector (e.g. 512-D)
  cv::Mat depth_lowres_m;                   // CV_32FC1 [120 x (160 or 212)], >= 5.5 m preserved for free-space check
  bool is_identity_anchor{false};
};

// 一个归档组由关键帧和它之前的 mapping_before 中间帧组成。重融时需要相邻两组的原始位姿和时间，
// 才能插值中间帧的地图位姿。跨日替换视觉参考后，仍须按原归档顺序保留这些插值端点。
struct FusionFrame {
  uint64_t keyframe_id;
  int64_t stamp_ns;
  Eigen::Isometry3d T_map_base;
  uint64_t session_id{0};  // Zero for legacy mapping frames.
};

struct MapPackageData {
  std::string map_version;
  std::string floor_id;
  std::string parent_version;
  MapCalibrationSpec calibration;
  spark_dsg::DynamicSceneGraph::Ptr dsg;
  std::vector<PatrolCheckpointSpec> checkpoints;
  std::vector<SpatialZoneSpec> forbidden_zones;
  std::vector<SpatialZoneSpec> ambiguous_corridors;
  // keyframes 供定位检索，fusion_order 供离线重融。二者通过 keyframe_id 关联，长度和顺序可以不同。
  // 旧包没有独立顺序表，首次修订时按旧视觉索引还原归档顺序。
  std::vector<MapKeyframeRecord> keyframes;
  std::vector<FusionFrame> fusion_order;  // Legacy packages use the visual index order.
};

std::string sha256_hex(const void* data, size_t size);

// Read exactly the bytes covered by the version manifest. A missing atlas
// is valid only for a legacy package, never for a declared atlas member.
std::optional<std::string> verified_atlas(const std::filesystem::path& version_dir);

struct AtlasFiles {
  std::string index;  // primary only
  std::vector<uint8_t> retrieval;
};

// An offline rebuild publishes an immutable directory without changing the live pointer.
std::filesystem::path stage_map_package(const std::filesystem::path& root_dir,
                                        const MapPackageData& data, double robot_radius_m = 0.36,
                                        const KeyframeStore::Snapshot& archive = {},
                                        const AtlasFiles& atlas = {});
void activate_map_package(const std::filesystem::path& root_dir, const std::string& version);

// Atomically writes, fsyncs, self-verifies and publishes a versioned read-only map package.
std::filesystem::path publish_map_package(const std::filesystem::path& root_dir,
                                          const MapPackageData& data,
                                          double robot_radius_m = 0.36);

// Loads and validates a specific version directory against expected calibration & vocabulary.
MapPackageData load_map_package_dir(const std::filesystem::path& version_dir,
                                    const std::optional<MapCalibrationSpec>& expected = std::nullopt,
                                    double robot_radius_m = 0.36);

// Loads the currently active approved map package from root_dir.
MapPackageData load_active_map_package(const std::filesystem::path& root_dir,
                                       const std::optional<MapCalibrationSpec>& expected = std::nullopt,
                                       double robot_radius_m = 0.36);

// Atomically rolls back active_version.json to the previous approved version after full verification.
MapPackageData rollback_map_package(const std::filesystem::path& root_dir,
                                    const std::optional<MapCalibrationSpec>& expected = std::nullopt,
                                    double robot_radius_m = 0.36);

}  // namespace dsg_reasoner_bridge
