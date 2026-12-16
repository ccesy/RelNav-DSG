#include "../src/trajectory_pgo.hpp"

#include <algorithm>
#include <iostream>

using namespace relnav_pgo;

namespace {
void append(TrajectoryPgo& pgo, std::pair<double, double>& odom_last,
            double x, double y, int match = -1, bool jump = false, double loop_dy = 0.0) {
  Graph input;
  Info info;
  info.velocity_jump = jump;
  const auto j = pgo.graph().nodes.size();
  auto& node = input.nodes.emplace_back();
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
    info.loop_overlaps.push_back(0.98);
  }
  pgo.append(input, info);
}

int loops(const TrajectoryPgo& pgo) {
  const auto& edges = pgo.graph().edges;
  return std::count_if(edges.begin(), edges.end(), [](const Edge& e) { return e.type == Edge::LOOPCLOSE; });
}
}  // namespace

int main() {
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
  // Transient < 2.5 m single-step jump must soft-disconnect without killing localization.
  append(revisit, last_r, 0.96, 0, -1, true);
  append(revisit, last_r, 1.26, 0, -1, false);
  if (revisit.degraded()) {
    throw std::runtime_error("Single moderate EKF jump prematurely killed localization");
  }
  // Catastrophic jump (>= 2.5 m) must latch degraded and freeze TF correction.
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

  TrajectoryPgo jumped_alias;
  std::pair<double, double> last_j{0, 0};
  for (int i = 0; i < 7; ++i) append(jumped_alias, last_j, 0.25 * i, 0.0);
  append(jumped_alias, last_j, 2.00, 0.0, -1, true);  // Soft-disconnected jump inflates P_rel >> 0.64 m^2
  append(jumped_alias, last_j, 0.30, 0.30);
  append(jumped_alias, last_j, 0.50, 0.02, 0, false, 0.02);
  if (loops(jumped_alias) != 0) {
    throw std::runtime_error("Jump-inflated ellipsoid accepted single-frame alias");
  }

  std::cout << "Rejected periodic aliases, refined paired/immediate-turn/post-reloc/4m-drift loops, and validated jump hysteresis\n";
}
