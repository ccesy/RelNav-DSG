#include "trajectory_pgo.hpp"

#include <boost/math/distributions/chi_squared.hpp>
#include <gtsam/inference/Symbol.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>
#include <kimera_rpgo/rpgo.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>

namespace relnav_pgo {
using namespace gtsam;
namespace {
constexpr double degree = M_PI / 180.0;
Key key(size_t index) { return Symbol('a', index); }

Pose3 from_msg(const geometry_msgs::msg::Pose& pose) {
  const auto& p = pose.position;
  const auto& q = pose.orientation;
  return {Rot3::Quaternion(q.w, q.x, q.y, q.z), Point3(p.x, p.y, p.z)};
}

Matrix6 covariance(const Edge& edge) {
  Matrix6 cov;
  for (int r = 0; r < 6; ++r) {
    for (int c = 0; c < 6; ++c) {
      cov(r, c) = edge.covariance[6 * ((r + 3) % 6) + (c + 3) % 6];
    }
  }
  return cov;
}

void add_factor(NonlinearFactorGraph& graph, const Edge& edge, const SharedNoiseModel& noise) {
  graph.emplace_shared<BetweenFactor<Pose3>>(key(edge.key_from), key(edge.key_to),
                                            from_msg(edge.pose), noise);
}
}  // namespace

geometry_msgs::msg::Pose to_msg(const Pose3& pose) {
  geometry_msgs::msg::Pose msg;
  const auto q = pose.rotation().toQuaternion();
  msg.orientation.x = q.x();
  msg.orientation.y = q.y();
  msg.orientation.z = q.z();
  msg.orientation.w = q.w();
  msg.position.x = pose.x();
  msg.position.y = pose.y();
  msg.position.z = pose.z();
  return msg;
}

bool TrajectoryPgo::regular_gate(const Edge& loop) const {
  const auto i = loop.key_from;
  const auto j = loop.key_to;
  const auto B = odom_[j].inverse().AdjointMap();
  const Matrix6 S = B * (screening_prefix_[j] - screening_prefix_[i]) * B.transpose() + covariance(loop);
  // Compare against current posterior poses_ (equals odom_ prior to first accepted loop).
  const Pose3 current_rel = poses_.at<Pose3>(key(i)).between(poses_.at<Pose3>(key(j)));
  const Vector6 error = Pose3::Logmap(from_msg(loop.pose).between(current_rel));
  const double d2 = error.dot(S.ldlt().solve(error));
  return d2 <= 18.55 * 1.5 * 1.5;
}

bool TrajectoryPgo::tight_prior(const Edge& loop) const {
  const auto i = loop.key_from;
  const auto j = loop.key_to;
  const auto B = odom_[j].inverse().AdjointMap();
  const Matrix6 P_rel = B * (prefix_[j] - prefix_[i]) * B.transpose();
  return P_rel.topLeftCorner<3, 3>().trace() <= 0.08 &&
         P_rel.bottomRightCorner<3, 3>().trace() <= 0.64;
}

void TrajectoryPgo::append(const Graph& increment, const Info& info) {
  const size_t j = odom_.size();
  if (increment.nodes.empty() || increment.nodes.back().key != j ||
      increment.edges.size() != info.loop_overlaps.size() + (j != 0)) {
    throw std::invalid_argument("Non-contiguous key or inconsistent loop metadata");
  }
  solve_ms_ = jump_m_ = jump_yaw_rad_ = 0;
  const auto& node = increment.nodes.back();
  const Pose3 curr_odom = from_msg(node.pose);
  if (j) {
    const Edge& odom_edge = increment.edges.front();
    if (odom_edge.type != Edge::ODOM || odom_edge.key_from != j - 1 || odom_edge.key_to != j) {
      throw std::invalid_argument("Missing adjacent ODOM edge");
    }
    const double step_m = from_msg(odom_edge.pose).translation().norm();
    const auto dt = (rclcpp::Time(increment.header.stamp) - rclcpp::Time(graph_.header.stamp)).seconds();
    // Compare motion to the actual interval. A flagged discontinuity
    // without increasing timestamps cannot be certified as a slow step.
    if (info.velocity_jump) {
      ++consecutive_jumps_;
      if (!(dt>0) || step_m / dt > 2. * max_speed_mps_ ||
          consecutive_jumps_ >= 3) {
        degraded_ = true;
        healthy_frames_ = 0;
      }
    } else {
      consecutive_jumps_ = 0;
    }
  } else if (info.velocity_jump) {
    degraded_ = true;
  }
  // Retain the graph key sequence, but never optimize through a degraded frame.
  odom_.push_back(curr_odom);
  const Pose3 predicted = map_T_odom_ * odom_.back();
  poses_.insert(key(j), predicted);
  graph_.header = increment.header;
  graph_.header.frame_id = map_frame_;
  graph_.nodes.push_back(node);
  graph_.nodes.back().header.frame_id = map_frame_;
  graph_.nodes.back().pose = to_msg(predicted);
  if (!j) {
    chain_.emplace_shared<PriorFactor<Pose3>>(key(0), predicted, noiseModel::Isotropic::Sigma(6, 1e-3));
    prefix_.push_back(Matrix6::Zero());
    screening_prefix_.push_back(Matrix6::Zero());
    return;
  }
  const Edge& odom = increment.edges.front();
  graph_.edges.push_back(odom);
  const auto cov = covariance(odom);
  add_factor(chain_, odom, noiseModel::Gaussian::Covariance(cov));
  // Cache the sums in odom. Ad(T_j^-1) Ad(T_k) transports each right error to j.
  const auto A = odom_.back().AdjointMap();
  const Matrix6 propagated = A * cov * A.transpose();
  prefix_.push_back(prefix_.back() + propagated);
  // Soft disconnection reduces the factor weight, not the evidence required
  // to verify an alias. Keep the full jump penalty in tight_prior().
  const double inflation = info.velocity_jump ? 1e4 : 1.0;
  screening_prefix_.push_back(screening_prefix_.back() + propagated / inflation);
  if (degraded_) { pending_.clear(); return; }
  pending_.erase(std::remove_if(pending_.begin(), pending_.end(), [&](const Candidate& c) {
    return graph_.edges[c.edge_index].key_to + 2 < j;
  }), pending_.end());
  for (size_t k = 1; k < increment.edges.size(); ++k) {
    const Edge& loop = increment.edges[k];
    const auto i = loop.key_from;
    if (loop.type != Edge::LOOPCLOSE || i >= j || loop.key_to != j) {
      throw std::invalid_argument("Invalid loop endpoints");
    }
    graph_.edges.push_back(loop);
    graph_.edges.back().type = Edge::REJECTED_LOOPCLOSE;
    pending_.push_back({graph_.edges.size() - 1, regular_gate(loop), info.loop_overlaps[k - 1]});
  }
  if (!info.loop_overlaps.empty() && confirm()) {
    optimize();
    // Re-evaluate unconfirmed pending edges at current frame against updated posterior poses_.
    for (auto& c : pending_) {
      if (!c.confirmed) c.regular = regular_gate(graph_.edges[c.edge_index]);
    }
    if (confirm()) optimize();
  }
}

bool TrajectoryPgo::consistent(const Edge& a, const Edge& b, double distance, double angle) const {
  const Pose3 history = poses_.at<Pose3>(key(a.key_from)).between(poses_.at<Pose3>(key(b.key_from)));
  if (history.translation().norm() > 2.5) return false;
  const Pose3 current = odom_[a.key_to].between(odom_[b.key_to]);
  const Pose3 cycle = (history * from_msg(b.pose)).between(from_msg(a.pose) * current);
  return cycle.translation().norm() < distance && Rot3::Logmap(cycle.rotation()).norm() < angle;
}

bool TrajectoryPgo::confirm() {
  const size_t j = odom_.size() - 1;
  // Straight motion through periodic doors cannot validate a large relocation.
  bool turned = false;
  if (j >= 2) {
    // Evaluate the turn in the gravity plane. Roll/pitch and vertical gait
    // oscillations are not heading changes. Measure lateral bending against
    // the common two-step chord, not a single noisy short-step direction.
    const Vector3 a = odom_[j-1].translation() - odom_[j-2].translation();
    const Vector3 b = odom_[j].translation() - odom_[j-1].translation();
    const double yaw = odom_[j].rotation().yaw() - odom_[j-2].rotation().yaw();
    const double rotation = Rot3::Logmap(odom_[j-2].between(odom_[j]).rotation()).norm();
    const double area = std::abs(a.x() * b.y() - a.y() * b.x());
    const double chord = (a + b).head<2>().norm();
    const double scale = std::max(a.norm() * b.norm(), chord * std::max(a.head<2>().norm(), b.head<2>().norm()));
    turned = (rotation > 2 * degree && std::abs(std::remainder(yaw, 2 * M_PI)) > 2 * degree) ||
             area > std::sin(2 * degree) * scale;
  }
  const auto count = verified_.size();
  auto accept = [&](Candidate& c) {
    if (!c.confirmed) verified_.push_back(c.edge_index);
    c.confirmed = true;
  };
  for (auto& a : pending_) {
    const auto& x = graph_.edges[a.edge_index];
    if (x.key_to != j) continue;
    if (a.regular && a.overlap >= 0.85 && turned && x.key_to >= x.key_from + 8 && tight_prior(x)) {
      accept(a);
    }
    for (auto& b : pending_) {
      const auto& y = graph_.edges[b.edge_index];
      if (y.key_to == j) continue;
      const bool b_trusted = b.regular || y.type == Edge::LOOPCLOSE;
      // A zero overlap encodes a stereo-only edge. Even on a turn it
      // needs a second regular observation at a distinct acquisition time.
      const bool sparse_pair = a.overlap == 0. || b.overlap == 0.;
      if (sparse_pair && (!a.regular || !b_trusted ||
          rclcpp::Time(graph_.nodes[x.key_to].header.stamp) <=
          rclcpp::Time(graph_.nodes[y.key_to].header.stamp))) continue;
      if (a.regular && b_trusted && consistent(x, y, 0.15, 3 * degree)) {
        accept(a);
        if (b.regular) accept(b);
      }
      if (!turned || y.key_to + 1 != j || std::min(a.overlap, b.overlap) <= 0.55 ||
          !consistent(x, y, 0.10, 2 * degree)) continue;
      for (auto& c : pending_) {
        const auto& z = graph_.edges[c.edge_index];
        if (z.key_to + 2 == j && c.overlap > 0.55 &&
            consistent(x, z, 0.10, 2 * degree) && consistent(y, z, 0.10, 2 * degree)) {
          accept(a);
          accept(b);
          accept(c);
        }
      }
    }
  }
  return verified_.size() != count;
}

void TrajectoryPgo::optimize() {
  const auto start = std::chrono::steady_clock::now();
  NonlinearFactorGraph graph = chain_;
  const auto noise = noiseModel::Diagonal::Sigmas((Vector6() << 0.025, 0.025, 0.025, 0.06, 0.06, 0.06).finished());
  for (auto idx : verified_) add_factor(graph, graph_.edges[idx], noise);

  kimera_rpgo::PcmConfig pcm_cfg;
  pcm_cfg.trans_threshold = 0.15;
  pcm_cfg.rot_threshold = 0.05;
  kimera_rpgo::Pcm pcm(pcm_cfg);
  pcm.processBatch(graph);
  const auto& indices = pcm.getInlierIndices();
  const auto& inlier_graph = pcm.getInlierGraph();

  // Upstream gtsam::GncOptimizer::initializeMu() iterates over ALL factors including knownInliers,
  // allowing a single drifted odometry edge to crush mu_init -> 0; furthermore, optimizing with the
  // softened 6 cm screening sigma leaves a large elastic pullback residual under multi-meter drift.
  // Solve pullback with each loop's measured ICP covariance while gating GNC-TLS on the screening model.
  NonlinearFactorGraph base_opt_graph;
  base_opt_graph.resize(inlier_graph.size());
  for (size_t i = 0; i < inlier_graph.size(); ++i) {
    if (!inlier_graph[i]) continue;
    const size_t orig = indices.at(i);
    if (orig < chain_.size()) {
      base_opt_graph[i] = inlier_graph[i];
    } else {
      const auto& edge = graph_.edges[verified_.at(orig - chain_.size())];
      base_opt_graph[i] = boost::make_shared<BetweenFactor<Pose3>>(
          key(edge.key_from), key(edge.key_to), from_msg(edge.pose),
          noiseModel::Gaussian::Covariance(covariance(edge)));
    }
  }

  const double barc_sq = 0.5 * boost::math::quantile(boost::math::chi_squared_distribution<double>(6), 0.90);
  Values screening_result = LevenbergMarquardtOptimizer(base_opt_graph, poses_).optimize();
  std::vector<double> w(inlier_graph.size(), 1.0);
  double mu = std::numeric_limits<double>::infinity();
  size_t unknown_count = 0;
  for (size_t i = 0; i < inlier_graph.size(); ++i) {
    if (indices.at(i) < chain_.size() || !inlier_graph[i]) continue;
    ++unknown_count;
    const double rk = inlier_graph[i]->error(screening_result);
    if (2.0 * rk > barc_sq) {
      mu = std::min(mu, barc_sq / (2.0 * rk - barc_sq));
    }
  }
  if (unknown_count > 0 && !std::isinf(mu)) {
    if (mu < 1e-6) mu = 1e-6;
    double prev_cost = base_opt_graph.error(screening_result);
    for (size_t iter = 0; iter < 100; ++iter) {
      const double upper = (mu + 1.0) / mu * barc_sq;
      const double lower = mu / (mu + 1.0) * barc_sq;
      for (size_t i = 0; i < inlier_graph.size(); ++i) {
        if (indices[i] < chain_.size() || !inlier_graph[i]) continue;
        const double u2 = inlier_graph[i]->error(screening_result);
        if (u2 >= upper) {
          w[i] = 0.0;
        } else if (u2 <= lower) {
          w[i] = 1.0;
        } else {
          w[i] = std::clamp(std::sqrt(barc_sq * mu * (mu + 1.0) / u2) - mu, 0.0, 1.0);
        }
      }
      NonlinearFactorGraph weighted;
      weighted.resize(base_opt_graph.size());
      for (size_t i = 0; i < base_opt_graph.size(); ++i) {
        if (!base_opt_graph[i]) continue;
        const auto factor = boost::dynamic_pointer_cast<NoiseModelFactor>(base_opt_graph[i]);
        const auto gauss = boost::dynamic_pointer_cast<noiseModel::Gaussian>(factor->noiseModel());
        weighted[i] = factor->cloneWithNewNoiseModel(
            noiseModel::Gaussian::Information(w[i] * gauss->information()));
      }
      screening_result = LevenbergMarquardtOptimizer(weighted, screening_result).optimize();
      const double cost = weighted.error(screening_result);
      bool binary = true;
      for (size_t i = 0; i < inlier_graph.size(); ++i) {
        if (indices[i] >= chain_.size() && std::abs(w[i] - std::round(w[i])) > 1e-4) {
          binary = false;
          break;
        }
      }
      if (binary || (iter > 0 && std::abs(cost - prev_cost) / std::max(prev_cost, 1e-7) < 1e-5)) break;
      mu *= 1.6;
      prev_cost = cost;
    }
  }
  std::vector<double> weights(graph.size(), 0.0);
  for (size_t i = 0; i < inlier_graph.size(); ++i) {
    weights.at(indices.at(i)) = w[i];
  }

  NonlinearFactorGraph refined = chain_;
  for (size_t k = 0; k < verified_.size(); ++k) {
    auto& edge = graph_.edges[verified_[k]];
    edge.type = weights.at(chain_.size() + k) > 0.90 ? Edge::LOOPCLOSE : Edge::REJECTED_LOOPCLOSE;
    if (edge.type == Edge::LOOPCLOSE) add_factor(refined, edge, noiseModel::Gaussian::Covariance(covariance(edge)));
  }
  LevenbergMarquardtParams params;
  params.maxIterations = 5;
  if (refined.size() > chain_.size()) {
    poses_ = LevenbergMarquardtOptimizer(refined, screening_result, params).optimize();
  } else {
    for (size_t i = 0; i < odom_.size(); ++i) poses_.update(key(i), odom_[i]);
  }
  for (auto& node : graph_.nodes) {
    const auto& pose = poses_.at<Pose3>(key(node.key));
    const Pose3 delta = from_msg(node.pose).between(pose);
    jump_m_ = std::max(jump_m_, delta.translation().norm());
    jump_yaw_rad_ = std::max(jump_yaw_rad_, std::abs(delta.rotation().yaw()));
    node.pose = to_msg(pose);
  }
  map_T_odom_ = poses_.at<Pose3>(key(odom_.size() - 1)) * odom_.back().inverse();
  solve_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}
}  // namespace relnav_pgo
