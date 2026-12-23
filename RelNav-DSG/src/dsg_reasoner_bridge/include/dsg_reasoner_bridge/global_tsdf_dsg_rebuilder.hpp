#pragma once
#include "dsg_reasoner_bridge/keyframe_store.hpp"
#include <sensor_msgs/msg/camera_info.hpp>
#include <spark_dsg/dynamic_scene_graph.h>
#include <filesystem>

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

class GlobalTsdfDsgRebuilder {
 public:
  GlobalTsdfDsgRebuilder(const std::string& config_path, const std::string& label_path,
                         const sensor_msgs::msg::CameraInfo& info,
                         const Eigen::Isometry3d& base_T_camera);
  ~GlobalTsdfDsgRebuilder();
  void reset();
  void integrate(const KeyframeStore::Snapshot& frames, const Trajectory& poses);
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
  Trajectory integrated_;
  size_t extracted_agents_ = 0;
};
}  // namespace dsg_reasoner_bridge
