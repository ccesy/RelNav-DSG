#pragma once
#include "dsg_reasoner_bridge/keyframe_store.hpp"
#include <sensor_msgs/msg/camera_info.hpp>
#include <spark_dsg/dynamic_scene_graph.h>
#include <filesystem>
#include "dsg_reasoner_bridge/region_layout.hpp"

namespace hydra {
class Camera;
class VolumetricMap;
class ProjectiveIntegrator;
class MeshIntegrator;
class GraphBuilder;
struct SharedDsgInfo;
struct SharedModuleState;
}  // namespace hydra

namespace dsg_reasoner_bridge {
using Graph = spark_dsg::DynamicSceneGraph;
using Trajectory = std::vector<Eigen::Isometry3d>;

Eigen::Isometry3d interpolate_mapping_pose(const CompressedKeyframe& prev,
                                          const CompressedKeyframe& next,
                                          const Eigen::Isometry3d& prev_pose,
                                          const Eigen::Isometry3d& next_pose,
                                          const CompressedKeyframe& sample);

// Copy before masking. Other RGB-D consumers (notably the obstacle layer) need the full depth.
cv::Mat static_depth_for_fusion(const cv::Mat& depth_m, const cv::Mat& person_mask);

class GlobalTsdfDsgRebuilder {
 public:
  GlobalTsdfDsgRebuilder(const std::string& config_path, const std::string& label_path,
                         const sensor_msgs::msg::CameraInfo& info,
                         const Eigen::Isometry3d& base_T_camera);
  ~GlobalTsdfDsgRebuilder();
  void reset();
  void integrate(const KeyframeStore::Snapshot& frames, const Trajectory& poses);
  Graph::Ptr rebuild_regions(const KeyframeStore::Snapshot& frames, const Trajectory& poses,
                             const RegionLayout& layout, const std::filesystem::path& scratch,
                             RegionGraphs& graphs);
  Graph::Ptr extract(const KeyframeStore::Snapshot& frames);
  Graph::Ptr deform(Graph::Ptr graph, const KeyframeStore::Snapshot& frames,
                    const Trajectory& poses, bool online);
  static void save(const Graph& graph, const std::filesystem::path& directory);

 private:
  Graph::Ptr update_layers(Graph::Ptr source, uint64_t stamp_ns);
  std::string config_path_;
  std::shared_ptr<hydra::Camera> camera_;
  std::shared_ptr<hydra::VolumetricMap> map_;
  std::shared_ptr<hydra::ProjectiveIntegrator> tsdf_;
  std::shared_ptr<hydra::MeshIntegrator> mesh_;
  std::shared_ptr<hydra::SharedDsgInfo> source_;
  std::shared_ptr<hydra::SharedModuleState> state_;
  std::unique_ptr<hydra::GraphBuilder> builder_;
  // Weak graph references let the last snapshot owner reclaim its files.
  struct BakedRegion {
    std::vector<int64_t> stamps;
    Trajectory poses;
    std::weak_ptr<const std::filesystem::path> file;
  };
  std::map<std::string,BakedRegion> baked_;
  sensor_msgs::msg::CameraInfo calibration_;
  Eigen::Isometry3d base_camera_;
  Trajectory integrated_;
  size_t extracted_agents_ = 0;
};
}  // namespace dsg_reasoner_bridge
