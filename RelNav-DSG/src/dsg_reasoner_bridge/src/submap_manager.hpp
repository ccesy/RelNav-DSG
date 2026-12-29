#pragma once
#include "dsg_reasoner_bridge/map_package.hpp"
#include "dsg_reasoner_bridge/region_layout.hpp"
#include <functional>

namespace dsg_reasoner_bridge {
struct TagObservation {
  int id;
  double size_m;
  Eigen::Isometry3d T_cam_tag;
  double reprojection_px;
};

// Rectified RGB-D, tag36h11, axes per SOLVEPNP_IPPE_SQUARE.
std::vector<TagObservation> detect_station_tags(const cv::Mat& gray, const cv::Matx33d& K,
                                               double size_m);

struct SubmapSelection {
  std::string id;
  bool ambiguous{false};
  std::optional<Eigen::Isometry3d> seed;
  std::string reason;
  bool registered_station{false};
};

class SubmapManager {
 public:
  using TagsByKey = std::map<uint64_t, std::vector<TagObservation>>;
  // Populate only the selected region's records. An empty callback means
  // the caller already supplied complete keyframes, e.g. an offline fixture.
  using FeatureLoader = std::function<void(MapKeyframeRecord&)>;
  static std::filesystem::path publish(const std::filesystem::path& root,
      const MapPackageData& map, const TagsByKey& tags, bool outdoor, double floor_height_m,
      const RegionGraphs& graphs = {}, const FeatureLoader& populate = {});
  explicit SubmapManager(const std::filesystem::path& root);
  void verify_members(const MapCalibrationSpec& calibration) const;
  MapPackageData load(const std::string& id);
  const std::string& active() const { return active_; }
  // Loading a candidate does not grant floor authority. Commit only after
  // MapLocalizer has independently validated its pose.
  void confirm_tracking() { locked_floor_ = regions_.at(active_).floor; }
  // A cold query compares all submaps, even those outside the resident neighbourhood.
  SubmapSelection select(const std::vector<TagObservation>& tags,
                         const std::vector<float>& descriptor, const Eigen::Isometry3d& odom_base,
                         const Eigen::Isometry3d& base_cam, const std::optional<Eigen::Isometry3d>& tracking);
  size_t resident_count() const { return resident_count_; }
  static std::string outdoor_tile(const Eigen::Vector3d& point);
 private:
  struct Region {
    std::string floor;
    std::filesystem::path path, retrieval;
    std::string digest;
    Eigen::Vector3d center;
    bool outdoor;
  };
  struct Link {
    std::string from, to;
    Eigen::Vector3d entry, exit;
    double height_m;
  };
  struct Anchor {
    std::string owner;
    double size_m;
    Eigen::Isometry3d T_map_tag;
  };
  std::map<std::string, Region> regions_;
  std::vector<Link> edges_;
  std::map<int, Anchor> anchors_;
  std::string active_, version_, locked_floor_;
  double height_{3.};
  size_t resident_count_{0};
  // Reset this origin at the entrance, never infer a floor from absolute odometry z.
  std::optional<std::pair<size_t, double>> stair_;
};
}  // namespace dsg_reasoner_bridge
