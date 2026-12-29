#include "../src/trajectory_pgo.hpp"

#include <algorithm>
#include <limits>
#include <relnav_msgs/odometry_health.hpp>
#include <iostream>

using namespace relnav_pgo;

namespace {
void append(TrajectoryPgo& pgo, std::pair<double, double>& odom_last,
            double x, double y, int match = -1, bool jump = false, double loop_dy = 0.0, double overlap = .98) {
  Graph input;
  Info info;
  info.velocity_jump = jump;
  const auto j = pgo.graph().nodes.size();
  input.header.stamp.sec = int(j)+1;
  auto& node = input.nodes.emplace_back();
  node.header = input.header;
  node.key = j;
  node.pose.orientation.w = 1.0;
  node.pose.position.x = x;
  node.pose.position.y = y;
  if (j) {
    auto& edge = input.edges.emplace_back();
    edge.key_from = j - 1;
    edge.key_to = j;
    edge.type = Edge::ODOM;
    edge.pose.orientation.w = 1.0;
    const auto& prev = odom_last;
    edge.pose.position.x = x - prev.first;
    edge.pose.position.y = y - prev.second;
    const double var_scale = jump ? 1e4 : 1.0;
    for (int i = 0; i < 6; ++i) edge.covariance[7 * i] = (i < 3 ? 0.0004 : 0.000009) * var_scale;
  }
  odom_last = {x, y};
  if (match >= 0) {
    auto& edge = input.edges.emplace_back();
    edge.key_from = match;
    edge.key_to = j;
    edge.type = Edge::LOOPCLOSE;
    edge.pose.position.y = loop_dy;
    edge.pose.orientation.w = 1.0;
    for (int i = 0; i < 6; ++i) edge.covariance[7 * i] = i < 3 ? 0.000225 : 0.00005;
    info.loop_overlaps.push_back(overlap);
  }
  pgo.append(input, info);
}

int loops(const TrajectoryPgo& pgo) {
  const auto& edges = pgo.graph().edges;
  return std::count_if(edges.begin(), edges.end(), [](const Edge& e) { return e.type == Edge::LOOPCLOSE; });
}
}  // namespace

int main() {
  {
    relnav_msgs::OdometryHealth health;
    geometry_msgs::msg::Quaternion q;
    q.w = 1.;
    std::array<double,36> cov{};
    int64_t ns = 0;
    auto sample = [&](double x) { health.update(ns += 100000000, x, 0., 0., q, cov, 1.8); };
    sample(0.);
    sample(.4);
    if (!health.degraded()) throw std::runtime_error("High-rate jump missed");
    for (int i=0; i<29; ++i) sample(.4);
    if (!health.degraded()) throw std::runtime_error("29 samples cleared VIO degradation");
    sample(.4);
    if (!health.recovered() || health.degraded()) throw std::runtime_error("Recovery not observed");
    for (int i=1; i<=3; ++i) {
      sample(.4 + i*.2);
      if (health.degraded() != (i==3)) throw std::runtime_error("Moderate jump streak");
    }
    for (int i=0;i<30;++i) sample(1.);
    cov[7] = 1000.;
    sample(1.);
    if (!health.degraded()) throw std::runtime_error("Invalid covariance authorized motion");
    cov[7] = 0.;
    for (int i=0;i<31;++i) sample(1.);
    sample(std::numeric_limits<double>::quiet_NaN());
    if (!health.degraded()) throw std::runtime_error("NaN authorized motion");
  }
  {
    TrajectoryPgo stereo;
    std::pair<double,double> previous{0,0};
    for (int i=0;i<8;++i) append(stereo,previous,.25*i,0.);
    append(stereo,previous,.3,.3);
    append(stereo,previous,.05,.02,0,false,.02,0.);
    if (loops(stereo)) throw std::runtime_error("Single stereo loop on a turn");
    append(stereo,previous,.30,.02,1,false,.02,0.);
    if (loops(stereo)!=2) throw std::runtime_error("Consistent stereo pair rejected");
  }
  Localization current;
  current.session_id = 17;
  current.map_version = "v1";
  current.floor_id = "F1";
  current.header.stamp.sec = 5;
  current.state = Localization::STATE_LOST;
  auto alignment = current;
  alignment.valid = true;
  alignment.state = Localization::STATE_TRACKING;
  if (accepts_alignment(current, alignment)) throw std::runtime_error("Loss overwritten at same stamp");
  alignment.header.stamp.sec = 6;
  if (!accepts_alignment(current, alignment)) throw std::runtime_error("New observation rejected");
  auto upstairs = alignment;
  upstairs.floor_id = upstairs.submap_id = "F2";
  if (!accepts_alignment(current, upstairs)) throw std::runtime_error("Atlas transition rejected");
  upstairs.valid = false;
  if (accepts_alignment(current, upstairs)) throw std::runtime_error("Invalid transition accepted");
  for (int i = 0; i < 4; ++i) {
    auto stale = alignment;
    if (i == 0) stale.header.stamp.sec = 4;
    if (i == 1) stale.session_id = 16;
    if (i == 2) stale.floor_id = "F2";
    if (i == 3) stale.map_version = "v0";
    if (accepts_alignment(current, stale)) throw std::runtime_error("Stale or unbound alignment");
  }

  // Propagation is bounded by displacement. A stationary robot may dwell while
  // header.stamp is refreshed to the latest aligned odometry timestamp for 0.5 s liveness.
  {
    Localization verified = alignment;
    verified.header.stamp.sec = 10;
    verified.last_alignment_stamp.sec = 10;
    builtin_interfaces::msg::Time odom_stamp;
    odom_stamp.sec = 13;
    const auto alive = make_heartbeat_status(
        verified, true, true, odom_stamp, true, 1.2, rclcpp::Time(13, 0, RCL_ROS_TIME));
    if (!alive.valid || alive.header.stamp.sec != 13 || alive.last_alignment_stamp.sec != 10) {
      throw std::runtime_error("Heartbeat did not decouple odom stamp from last_alignment_stamp");
    }
    if (!accepts_alignment(verified, alive) || accepts_alignment(alive, verified) ||
        accepts_alignment(alive, alive)) {
      throw std::runtime_error("Tracking observations must advance without refreshing the strong stamp");
    }
    const std::map<int64_t, Eigen::Vector3d> path = {
        {100, {0, 0, 0}}, {166, {0.122, 0, 0}}, {200, {0.122, 1.496, 0}}, {300, {0.122, 0, 0}}};
    const double travelled = alignment_path_m(path, 100, 300);
    if (std::abs(travelled - 3.114) > 1e-9 || std::abs(alignment_path_m(path, 133, 200) - 1.557) > 1e-9) {
      throw std::runtime_error("Lost odometry before alignment application or between heartbeat ticks");
    }
    const std::map<int64_t, Eigen::Vector3d> noisy = {
        {100, {0, 0, 0}}, {110, {0.01, 0, 0.1}}, {120, {-0.01, 0, -0.1}},
        {130, {0.06, 0, 0}}, {140, {0.06, 2.92, 0.2}}, {150, {0.03, 2.92, 0}},
        {160, {0.06, 2.92, 0}}};
    if (std::abs(alignment_path_m(noisy, 100, 160) - 3.01) > 1e-9) {
      throw std::runtime_error("XY anchor integrated jitter or missed an excursion past 3 m");
    }
    const auto exhausted = make_heartbeat_status(
        alive, true, true, odom_stamp, true, travelled+5., rclcpp::Time(13, 0, RCL_ROS_TIME));
    if (exhausted.valid || exhausted.state != Localization::STATE_LOST ||
        accepts_alignment(exhausted, alive)) {
      throw std::runtime_error("Weak tracking extended the 8 m alignment lifetime");
    }
    auto ambiguous = verified;
    ambiguous.valid = false;
    ambiguous.state = Localization::STATE_AMBIGUOUS;
    for (bool has_odom : {false, true}) {
      const auto heartbeat = make_heartbeat_status(
          ambiguous, true, has_odom, odom_stamp, false, 0, rclcpp::Time(13, 0, RCL_ROS_TIME));
      if (heartbeat.valid || heartbeat.state != Localization::STATE_AMBIGUOUS ||
          heartbeat.header.stamp.sec != (has_odom ? 13 : 10) ||
          heartbeat.last_alignment_stamp.sec != 10) {
        throw std::runtime_error("Ambiguous heartbeat must only refresh from odometry");
      }
    }
    odom_stamp.sec = 16;
    const auto still = make_heartbeat_status(
        verified, true, true, odom_stamp, true, 0., rclcpp::Time(16, 0, RCL_ROS_TIME));
    if (!still.valid) throw std::runtime_error("Stationary alignment expired");
    for (double budget : {8., 12., 25.}) {
      for (double offset : {-.01, .01}) {
        auto check = make_heartbeat_status(verified,true,true,odom_stamp,true,budget+offset,
                                          rclcpp::Time(16,0,RCL_ROS_TIME),budget);
        if (check.valid!=(offset<0)) throw std::runtime_error("Bad propagation bound");
      }
    }
    auto warm = verified;
    verified.submap_id="F1";
    warm.floor_id=warm.submap_id="F2";
    warm.header.stamp.sec=16;
    if (!accepts_alignment(verified,warm)) throw std::runtime_error("Warm landing rejected");
  }

  TrajectoryPgo straight;
  std::pair<double, double> last_s{0, 0};
  for (int i = 0; i <= 32; ++i) append(straight, last_s, 0.3 * i, 0, i - 30);
  if (loops(straight) || straight.solve_ms() || straight.correction().translation().norm() != 0) {
    throw std::runtime_error("Three consistent 9 m corridor aliases passed");
  }

  TrajectoryPgo revisit;
  std::pair<double, double> last_r{0, 0};
  append(revisit, last_r, 0, 0);
  append(revisit, last_r, 0.3, 0);
  append(revisit, last_r, 0.3, 1);
  append(revisit, last_r, 0, 1);
  append(revisit, last_r, 0.06, 0, 0);
  if (loops(revisit) || revisit.solve_ms()) throw std::runtime_error("Single frame accepted");
  append(revisit, last_r, 0.36, 0, 1);
  if (loops(revisit) != 2 || std::abs(revisit.graph().nodes.back().pose.position.x - 0.3) >= 0.02) {
    throw std::runtime_error("Confirmed revisits were not refined");
  }
  // A single moderate estimator outlier is downweighted.
  append(revisit, last_r, 0.96, 0, -1, true);
  append(revisit, last_r, 1.26, 0, -1, false);
  if (revisit.degraded()) {
    throw std::runtime_error("Single moderate EKF jump prematurely killed localization");
  }
  // Excessive speed freezes the correction until odometry recovers.
  const auto correction = revisit.correction();
  append(revisit, last_r, 20, 0, -1, true);
  if (!revisit.degraded() || !revisit.correction().equals(correction)) {
    throw std::runtime_error("TF changed after a catastrophic VIO jump");
  }

  // Large relocation (3-frame turn gate: 0.85 m drift over 40 steps has d2 = 44.5 > 41.74,
  // failing regular_gate initially; after 3-frame turn closure, a pure straight revisit passes!).
  TrajectoryPgo reloc;
  std::pair<double, double> last_l{0, 0};
  append(reloc, last_l, 0.0, 0.0);
  append(reloc, last_l, 0.3, 0.0);
  append(reloc, last_l, 0.6, 0.0);
  append(reloc, last_l, 0.9, 0.0);
  for (int i = 1; i <= 36; ++i) append(reloc, last_l, 0.9 + 0.01 * i, 0.01 * i);
  append(reloc, last_l, 0.85, 0.05, 0, false, 0.05);
  append(reloc, last_l, 1.15, 0.0, 1);
  if (loops(reloc)) throw std::runtime_error("Out-of-ellipsoid pair accepted before 3rd frame");
  append(reloc, last_l, 1.45, 0.0, 2);  // Turn (9.5 deg) between segments triggers 3-frame relocation
  if (loops(reloc) != 3) throw std::runtime_error("3-frame large relocation failed");
  append(reloc, last_l, 1.75, 0.0, 3);  // Pure straight revisit right after closure (turned == false)
  if (loops(reloc) != 4) throw std::runtime_error("Post-closure straight revisit was rejected");

  // Three consecutive moderate velocity jumps must also latch degraded.
  TrajectoryPgo streak;
  std::pair<double, double> last_k{0, 0};
  append(streak, last_k, 0.0, 0.0);
  append(streak, last_k, 0.7, 0.0, -1, true);
  append(streak, last_k, 1.4, 0.0, -1, true);
  if (streak.degraded()) throw std::runtime_error("Two jumps latched too early");
  append(streak, last_k, 2.1, 0.0, -1, true);
  if (!streak.degraded()) throw std::runtime_error("Three consecutive velocity jumps did not latch degraded");

  for (int i=0;i<29;++i) streak.observe_motion(true);
  if (!streak.degraded() || streak.observe_motion(false)) throw std::runtime_error("Premature recovery");
  for (int i=0;i<30;++i) streak.observe_motion(true);
  if (streak.degraded()) throw std::runtime_error("Failed to recover after 30 frames");
  append(streak,last_k,2.2,0.);
  // Severe localized slip (~4.0 m drift across tight 0.012 m sigma empirical odom edges):
  // Upstream GncOptimizer::initializeMu() crushed mu_init -> 0.12 from known-inlier odom residual
  // and rejected 100% of true loops. Verify 3-frame turn closure pulls endpoint error < 5 cm.
  TrajectoryPgo heavy_drift;
  std::pair<double, double> last_h{0, 0};
  append(heavy_drift, last_h, 0.0, 0.0);
  append(heavy_drift, last_h, 0.35, 0.0);
  append(heavy_drift, last_h, 0.70, 0.0);
  for (int i = 1; i <= 68; ++i) {
    // Tight 1.2 cm translation std (var = 0.000144) accumulating 3.95 m drift by frame 71.
    Graph g;
    Info inf;
    const auto j = heavy_drift.graph().nodes.size();
    auto& node = g.nodes.emplace_back();
    node.key = j;
    node.pose.orientation.w = 1.0;
    const double x = 0.70 + 0.04 * i;
    const double y = (3.95 / 68.0) * i;
    node.pose.position.x = x;
    node.pose.position.y = y;
    auto& e = g.edges.emplace_back();
    e.key_from = j - 1;
    e.key_to = j;
    e.type = Edge::ODOM;
    e.pose.orientation.w = 1.0;
    e.pose.position.x = x - last_h.first;
    e.pose.position.y = y - last_h.second;
    for (int d = 0; d < 6; ++d) e.covariance[7 * d] = d < 3 ? 0.000144 : 0.000009;
    last_h = {x, y};
    heavy_drift.append(g, inf);
  }
  // Revisit nodes 0, 1, 2 with a turn while raw VIO sits at ~3.95 m offset.
  append(heavy_drift, last_h, 0.0, 3.95, 0, false, 0.0);
  append(heavy_drift, last_h, 0.35, 3.95, 1, false, 0.0);
  append(heavy_drift, last_h, 0.70, 4.02, 2, false, 0.07);
  const auto& h_nodes = heavy_drift.graph().nodes;
  const double loop_res_2_73 = (h_nodes.at(73).pose.position.y - h_nodes.at(2).pose.position.y) - 0.07;
  if (loops(heavy_drift) != 3 || std::abs(h_nodes.at(71).pose.position.y) > 0.05 || std::abs(loop_res_2_73) > 0.04) {
    throw std::runtime_error("4 m drift true loop clique was falsely rejected or poorly refined by GNC");
  }

  // High-overlap (>= 0.85), in-ellipsoid turning revisit separated by >= 8 keyframes with tight
  // non-jumped odometry prior should trigger immediate single-frame PGO without waiting a 2nd frame,
  // whereas a jump-inflated ellipsoid must still reject single-frame aliases.
  TrajectoryPgo turn_revisit;
  std::pair<double, double> last_t{0, 0};
  for (int i = 0; i < 8; ++i) append(turn_revisit, last_t, 0.25 * i, 0.0);
  append(turn_revisit, last_t, 0.30, 0.30);  // Turn back toward origin
  append(turn_revisit, last_t, 0.05, 0.02, 0, false, 0.02);
  if (loops(turn_revisit) != 1 || std::abs(turn_revisit.graph().nodes.back().pose.position.x) > 0.02) {
    throw std::runtime_error("High-confidence turning revisit was delayed past first frame");
  }

  // A small sideways wobble on the 20 cm leg of a straight walk makes
  // consecutive chord directions differ by > 2 degrees (long-1, 32.47 s).
  TrajectoryPgo straight_wobble;
  std::pair<double, double> prev{0, 0};
  append(straight_wobble, prev, 0, 0);
  append(straight_wobble, prev, 0.20, -0.030);
  append(straight_wobble, prev, 0.56, -0.064);
  for (int i = 1; i <= 30; ++i) append(straight_wobble, prev, 0.56 + i * 0.30, -0.064);
  append(straight_wobble, prev, 10, 0, 0);
  append(straight_wobble, prev, 10.20, -0.030, 1);
  append(straight_wobble, prev, 10.56, -0.064, 2);
  if (loops(straight_wobble)) throw std::runtime_error("Straight gait oscillation authorized a periodic triple");

  // Fixed pitch and body roll can produce a nonzero Z rotation vector
  // even though the robot never changes heading.
  TrajectoryPgo body_roll;
  gtsam::Pose3 previous;
  for (int j = 0; j <= 8; ++j) {
    Graph graph;
    Info info;
    auto& node = graph.nodes.emplace_back();
    node.key = j;
    const double roll = (j - 7) * 7.5 * M_PI / 180;
    const auto R = gtsam::Rot3::Ypr(0, 10 * M_PI / 180, j < 6 ? 0.0 : roll);
    const gtsam::Pose3 current_pose(R, gtsam::Point3(0.01 * j, 0, 0));
    auto encode = [](const gtsam::Pose3& p, auto& pose) {
      const auto q = p.rotation().toQuaternion();
      pose.orientation.w = q.w(); pose.orientation.x = q.x();
      pose.orientation.y = q.y(); pose.orientation.z = q.z();
      pose.position.x = p.x(); pose.position.y = p.y(); pose.position.z = p.z();
    };
    encode(current_pose, node.pose);
    if (j) {
      auto& e = graph.edges.emplace_back();
      e.type = Edge::ODOM;
      e.key_from = j - 1;
      e.key_to = j;
      encode(previous.between(current_pose), e.pose);
      for (int d = 0; d < 6; ++d) e.covariance[7 * d] = 0.0004;
    }
    if (j == 8) {
      auto& e = graph.edges.emplace_back();
      e.type = Edge::LOOPCLOSE;
      e.key_from = 0;
      e.key_to = j;
      encode(gtsam::Pose3(gtsam::Rot3::Ypr(0, 10 * M_PI / 180, 0), gtsam::Point3::Zero())
                 .between(current_pose), e.pose);
      for (int d = 0; d < 6; ++d) e.covariance[7 * d] = 0.0004;
      info.loop_overlaps.push_back(0.98);
    }
    body_roll.append(graph, info);
    previous = current_pose;
  }
  if (loops(body_roll)) throw std::runtime_error("Body roll misclassified as a turn");

  TrajectoryPgo jumped_alias;
  std::pair<double, double> last_j{0, 0};
  for (int i = 0; i < 7; ++i) append(jumped_alias, last_j, 0.25 * i, 0.0);
  append(jumped_alias, last_j, 2.00, 0.0, -1, true);  // Soft-disconnected jump inflates P_rel >> 0.64 m^2
  append(jumped_alias, last_j, 0.30, 0.30);
  append(jumped_alias, last_j, 0.50, 0.02, 0, false, 0.02);
  if (loops(jumped_alias) != 0) {
    throw std::runtime_error("Jump-inflated ellipsoid accepted single-frame alias");
  }

  append(jumped_alias, last_j, 0.75, 0.02, 1, false, 0.02);
  if (loops(jumped_alias) != 0) {
    throw std::runtime_error("Soft disconnection admitted two mutually consistent periodic aliases");
  }

  std::cout << "Rejected periodic aliases, refined paired/immediate-turn/post-reloc/4m-drift loops, and validated jump hysteresis\n";
}
