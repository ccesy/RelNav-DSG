#pragma once

#include <map>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <pose_graph_tools_msgs/msg/pose_graph.hpp>
#include <rclcpp/time.hpp>
#include <relnav_msgs/msg/keyframe_info.hpp>
#include <relnav_msgs/msg/localization_status.hpp>

namespace relnav_pgo {
using Graph = pose_graph_tools_msgs::msg::PoseGraph;
using Edge = pose_graph_tools_msgs::msg::PoseGraphEdge;
using Info = relnav_msgs::msg::KeyframeInfo;

using Localization = relnav_msgs::msg::LocalizationStatus;

double alignment_path_m(const std::map<int64_t, Eigen::Vector3d>& positions,
                        int64_t alignment_ns, int64_t odom_ns);
bool accepts_alignment(const Localization& current, const Localization& incoming);
Localization make_heartbeat_status(Localization status, bool localization_mode, bool has_odom,
                                   const builtin_interfaces::msg::Time& latest_odom_stamp,
                                   bool tf_published, double distance_since_alignment_m,
                                   const rclcpp::Time& current_time, double budget_m = 8.0);

geometry_msgs::msg::Pose to_msg(const gtsam::Pose3& pose);

class TrajectoryPgo {
 public:
  explicit TrajectoryPgo(std::string map_frame = "map") : map_frame_(std::move(map_frame)) {}
  void append(const Graph& increment, const Info& info);
  const Graph& graph() const { return graph_; }
  const gtsam::Pose3& correction() const { return map_T_odom_; }
  // Recovery is counted at odometry frequency, not at keyframe frequency.
  void set_max_speed(double v) { max_speed_mps_ = v; }
  bool observe_motion(bool healthy) {
    if (!degraded_) return false;
    healthy_frames_ = healthy ? healthy_frames_ + 1 : 0;
    if (healthy_frames_ < 30) return false;
    consecutive_jumps_ = healthy_frames_ = 0;
    degraded_ = false;
    return true;
  }
  bool degraded() const { return degraded_; }
  double solve_ms() const { return solve_ms_; }
  double jump_m() const { return jump_m_; }
  double jump_yaw_rad() const { return jump_yaw_rad_; }

 private:
  struct Candidate {
    size_t edge_index;
    bool regular;
    double overlap;
    bool confirmed = false;
  };
  bool regular_gate(const Edge& loop) const;
  bool tight_prior(const Edge& loop) const;
  bool consistent(const Edge& a, const Edge& b, double distance, double angle) const;
  bool confirm();
  void optimize();
  std::string map_frame_;
  Graph graph_;
  std::vector<gtsam::Pose3> odom_;
  std::vector<gtsam::Matrix6> prefix_;
  std::vector<gtsam::Matrix6> screening_prefix_;
  std::vector<Candidate> pending_;
  std::vector<size_t> verified_;
  gtsam::NonlinearFactorGraph chain_;
  gtsam::Values poses_;
  gtsam::Pose3 map_T_odom_;
  size_t consecutive_jumps_ = 0, healthy_frames_ = 0;
  bool degraded_ = false;
  double max_speed_mps_ = 1.8;
  double solve_ms_ = 0, jump_m_ = 0, jump_yaw_rad_ = 0;
};
}  // namespace relnav_pgo
