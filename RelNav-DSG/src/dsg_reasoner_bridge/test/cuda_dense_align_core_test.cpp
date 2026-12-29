#include "dsg_reasoner_bridge/cuda_dense_align_core.hpp"
#include "dsg_reasoner_bridge/map_localizer.hpp"

#include <spark_dsg/node_attributes.h>

#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace dsg_reasoner_bridge;

namespace {

cv::Mat render_box_room_160x120(const LowresCameraIntrinsics& K,
                                const Eigen::Isometry3d& T_map_cam,
                                double room_half_x, double room_half_y,
                                double pillar_x, double pillar_y, double pillar_r) {
  cv::Mat depth(120, 160, CV_32FC1, cv::Scalar(6.0f));
  const Eigen::Vector3d o = T_map_cam.translation();
  const Eigen::Matrix3d R = T_map_cam.linear();
  for (int v = 0; v < 120; ++v) {
    for (int u = 0; u < 160; ++u) {
      const Eigen::Vector3d ray_c((u - K.cx) / K.fx, (v - K.cy) / K.fy, 1.0);
      const Eigen::Vector3d d = R * ray_c;
      double best_t = 6.0;
      auto hit_plane = [&](double coord_o, double coord_d, double bound) {
        if (std::abs(coord_d) < 1e-6) return;
        const double t = (bound - coord_o) / coord_d;
        if (t > 0.30 && t < best_t) best_t = t;
      };
      hit_plane(o.x(), d.x(), room_half_x);
      hit_plane(o.x(), d.x(), -room_half_x);
      hit_plane(o.y(), d.y(), room_half_y);
      hit_plane(o.y(), d.y(), -room_half_y);
      hit_plane(o.z(), d.z(), -0.35);  // floor
      hit_plane(o.z(), d.z(), 2.10);   // ceiling

      // Asymmetric vertical pillar in map XY for unique 6-DoF observability.
      if (pillar_r > 0.0) {
        const Eigen::Vector2d oc(o.x() - pillar_x, o.y() - pillar_y);
        const Eigen::Vector2d dc(d.x(), d.y());
        const double a = dc.squaredNorm();
        if (a > 1e-8) {
          const double b = 2.0 * oc.dot(dc);
          const double c = oc.squaredNorm() - pillar_r * pillar_r;
          const double disc = b * b - 4.0 * a * c;
          if (disc >= 0.0) {
            const double t = (-b - std::sqrt(disc)) / (2.0 * a);
            if (t > 0.30 && t < best_t) best_t = t;
          }
        }
      }
      depth.at<float>(v, u) = static_cast<float>(best_t);
    }
  }
  return depth;
}

Eigen::Isometry3d make_pose(double x, double y, double z, double roll, double pitch, double yaw) {
  Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
  T.translation() = Eigen::Vector3d(x, y, z);
  T.linear() = (Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) *
                Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()) *
                Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX()))
                   .toRotationMatrix();
  return T;
}

}  // namespace

int main() {
  // 1. Central finite-difference verification of [t, r] shared Jacobian (< 1e-6).
  {
    std::mt19937 rng(20261217);
    std::uniform_real_distribution<double> pos_dist(-2.5, 2.5);
    std::uniform_real_distribution<double> ang_dist(-0.6, 0.6);
    for (int trial = 0; trial < 25; ++trial) {
      const auto A_E = make_pose(pos_dist(rng), pos_dist(rng), pos_dist(rng),
                                 ang_dist(rng), ang_dist(rng), ang_dist(rng));
      const auto O_E = make_pose(pos_dist(rng), pos_dist(rng), pos_dist(rng),
                                 ang_dist(rng), ang_dist(rng), ang_dist(rng));
      const auto X = make_pose(pos_dist(rng), pos_dist(rng), pos_dist(rng),
                               ang_dist(rng), ang_dist(rng), ang_dist(rng));
      const Eigen::Vector3d p_i(pos_dist(rng), pos_dist(rng), 2.2);
      const Eigen::Vector3d n_i = Eigen::Vector3d(pos_dist(rng), pos_dist(rng), -1.5).normalized();
      const Eigen::Vector3d p_t(0.2 * pos_dist(rng), 0.2 * pos_dist(rng), 2.1);

      Eigen::Matrix<double, 1, 6> J_analytic;
      (void)compute_shared_point_plane_jacobian(A_E, O_E, X, p_i, n_i, p_t, J_analytic);

      constexpr double eps = 1e-6;
      for (int k = 0; k < 6; ++k) {
        Eigen::Matrix<double, 6, 1> delta = Eigen::Matrix<double, 6, 1>::Zero();
        delta[k] = eps;
        Eigen::Matrix<double, 1, 6> unused;
        const double r_plus = compute_shared_point_plane_jacobian(
            A_E, O_E, X * se3_exp_tr(delta), p_i, n_i, p_t, unused);
        const double r_minus = compute_shared_point_plane_jacobian(
            A_E, O_E, X * se3_exp_tr(-delta), p_i, n_i, p_t, unused);
        const double fd = (r_plus - r_minus) / (2.0 * eps);
        if (std::abs(J_analytic(0, k) - fd) >= 1e-6) {
          throw std::runtime_error("Analytical [t,r] shared Jacobian failed finite-difference check");
        }
      }
    }
  }

  // 2. GPU CudaDenseAlignCore vs CPU double-precision parity (< 1e-4 m / 1e-4 rad) & convergence.
  const LowresCameraIntrinsics K{84.3, 84.3, 80.0, 60.0};
  const Eigen::Isometry3d E_opt =
      make_pose(0.34, 0.0, 0.055, -M_PI / 2, 0.0, -M_PI / 2);  // base -> optical camera
  {
    const Eigen::Isometry3d A0 = make_pose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    const Eigen::Isometry3d A1 = make_pose(0.4, 0.1, 0.0, 0.0, 0.0, 0.20);
    const cv::Mat ref0 = render_box_room_160x120(K, A0 * E_opt, 3.2, 2.4, 1.6, -0.5, 0.35);
    const cv::Mat ref1 = render_box_room_160x120(K, A1 * E_opt, 3.2, 2.4, 1.6, -0.5, 0.35);

    const Eigen::Isometry3d X_true = make_pose(1.25, -0.75, 0.02, 0.01, -0.02, 0.35);
    const Eigen::Isometry3d O0 = X_true.inverse() * make_pose(0.15, 0.05, 0.0, 0.0, 0.0, 0.08);
    const Eigen::Isometry3d O1 = X_true.inverse() * make_pose(0.35, 0.08, 0.0, 0.0, 0.0, 0.15);
    const cv::Mat q0 = render_box_room_160x120(K, (X_true * O0) * E_opt, 3.2, 2.4, 1.6, -0.5, 0.35);
    const cv::Mat q1 = render_box_room_160x120(K, (X_true * O1) * E_opt, 3.2, 2.4, 1.6, -0.5, 0.35);

    std::vector<ReferenceViewInput> refs = {
        {10, A0 * E_opt, ref0.ptr<float>()},
        {11, A1 * E_opt, ref1.ptr<float>()},
    };
    std::vector<QueryViewInput> queries = {
        {O0 * E_opt, q0.ptr<float>()},
        {O1 * E_opt, q1.ptr<float>()},
    };
    const Eigen::Isometry3d X_init = X_true * make_pose(0.08, -0.06, 0.02, 0.0, 0.0, -0.06);

    const auto cpu_res = solve_shared_alignment_cpu(K, refs, queries, X_init);
    CudaDenseAlignCore gpu_core(16);
    const auto gpu_res = gpu_core.solve(K, refs, queries, X_init);
    if (!cpu_res.accepted || !gpu_res.accepted || gpu_core.cached_reference_count() != 2) {
      throw std::runtime_error("Shared IRLS alignment failed to accept valid room view");
    }
    const Eigen::Isometry3d cpu_gpu_diff = cpu_res.T_map_odom.inverse() * gpu_res.T_map_odom;
    const double trans_diff = cpu_gpu_diff.translation().norm();
    const double rot_diff = Eigen::AngleAxisd(cpu_gpu_diff.linear()).angle();
    if (trans_diff >= 1e-4 || rot_diff >= 1e-4) {
      throw std::runtime_error("CUDA vs CPU IRLS parity exceeded 1e-4 threshold");
    }
    const Eigen::Isometry3d err_true = X_true.inverse() * gpu_res.T_map_odom;
    if (err_true.translation().norm() > 0.015 || Eigen::AngleAxisd(err_true.linear()).angle() > 0.01) {
      throw std::runtime_error("Converged T_map_odom inaccurate against ground truth");
    }
  }

  // 3. Normalized planar observability gate must reject infinite parallel corridor without end wall.
  {
    cv::Mat corridor(120, 160, CV_32FC1, cv::Scalar(6.0f));
    for (int v = 0; v < 120; ++v) {
      for (int u = 0; u < 160; ++u) {
        const double nx = (u - K.cx) / K.fx;
        const double ny = (v - K.cy) / K.fy;
        double z = 6.0;
        if (std::abs(nx) > 1e-3) z = std::min(z, 1.1 / std::abs(nx));
        if (ny > 1e-3) z = std::min(z, 0.4 / ny);
        corridor.at<float>(v, u) = static_cast<float>(z);
      }
    }
    std::vector<ReferenceViewInput> refs = {{1, E_opt, corridor.ptr<float>()}};
    std::vector<QueryViewInput> queries = {{E_opt, corridor.ptr<float>()}};
    CudaDenseAlignCore gpu_core(8);
    const auto degen = gpu_core.solve(K, refs, queries, Eigen::Isometry3d::Identity());
    if (degen.accepted || !degen.degenerate_corridor) {
      throw std::runtime_error("CUDA solver failed to reject degenerate parallel corridor");
    }

    SharedAlignOptions tracking;
    tracking.use_vio_prior = true;
    const auto prior = make_pose(0.04, 0.025, 0.0, 0.0, 0.0, 0.01);
    const auto weak_cpu = solve_shared_alignment_cpu(K, refs, queries, prior, tracking);
    const auto weak_gpu = gpu_core.solve(K, refs, queries, prior, tracking);
    for (const auto& weak : {weak_cpu, weak_gpu}) {
      if (!weak.geometry_consistent || weak.accepted ||
          std::abs(weak.T_map_odom.translation().x() - 0.04) > 0.005 ||
          std::abs(weak.T_map_odom.translation().y()) >= 0.025 ||
          !weak.T_map_odom.matrix().isApprox(weak_cpu.T_map_odom.matrix(), 1e-4)) {
        throw std::runtime_error("VIO prior corrupted the free axis or faked corridor observability");
      }
    }

    // A textured corridor supplies parallax along the free axis. Perturb
    // about a distant odom origin to exercise both projection Jacobians.
    const auto anchor = make_pose(14.0, -7.0, 0.0, 0, 0, 0.3);
    queries.front().T_odom_cam = anchor.inverse() * E_opt;
    for (double x : {-1.1, 1.1}) {
      for (double y : {-0.6, -0.2, 0.1, 0.3}) {
        for (double z : {1.7, 2.1, 2.8, 3.2}) {
          const Eigen::Vector3d p(x, y, z);
          queries.front().matches.push_back({0, p, p});
        }
      }
    }
    // Reject a descriptor match whose two viewing rays disagree.
    queries.front().matches.push_back({0, {0.08, 0, 4}, {0.08, 0, 0.8}});
    tracking.focal_px = {4 * K.fx, 4 * K.fy};
    const auto offset = make_pose(0.014, 0, 0, 0, 0, 0) * anchor;
    const auto joint_cpu = solve_shared_alignment_cpu(K, refs, queries, offset, tracking);
    const auto joint_gpu = gpu_core.solve(K, refs, queries, offset, tracking);
    for (const auto& joint : {joint_cpu, joint_gpu}) {
      if (!joint.accepted || joint.visual_inliers != 32 ||
          (joint.T_map_odom * anchor.inverse()).translation().norm() > 0.004 ||
          !joint.T_map_odom.matrix().isApprox(joint_cpu.T_map_odom.matrix(), 1e-4)) {
        throw std::runtime_error("Bilateral ORB did not constrain the corridor axis");
      }
    }
    if (gpu_core.solve(K, refs, queries, anchor).accepted ||
        gpu_core.evaluate(K, refs, queries, anchor, tracking).accepted) {
      throw std::runtime_error("Tracking features leaked into cold-start or holdout");
    }

    // At 12 m each pixel of off-axis displacement gives 1/12 px/m of
    // axial sensitivity. This grid has sum((u^2+v^2)/12^2) = 451.4 / m^2.
    // Twelve of those rays repeated across views must not simulate that precision.
    auto& matches = queries.front().matches;
    matches.clear();
    for (int u = -12; u <= 12; ++u) {
      for (int v = -12; v <= 12; ++v) {
        if (!u && !v) continue;
        const Eigen::Vector3d p(12.0 * u / tracking.focal_px.x(), 12.0 * v / tracking.focal_px.y(), 12.0);
        matches.push_back({0, p, p});
      }
    }
    const auto grid_cpu = solve_shared_alignment_cpu(K, refs, queries, anchor, tracking);
    const auto grid_gpu = gpu_core.solve(K, refs, queries, anchor, tracking);
    for (const auto& grid : {grid_cpu, grid_gpu}) {
      if (!grid.accepted || grid.visual_inliers != 624 ||
          std::abs(grid.xy_uncertainty_m - 1.0 / std::sqrt(451.389)) > 0.001) {
        throw std::runtime_error("Tracking lost the metric information of independent visual observations");
      }
    }
    for (size_t i = 12; i < matches.size(); ++i) matches[i] = matches[i % 12];
    if (solve_shared_alignment_cpu(K, refs, queries, anchor, tracking).accepted ||
        gpu_core.solve(K, refs, queries, anchor, tracking).accepted) {
      throw std::runtime_error("Repeated observations of the same weak rays renewed tracking");
    }

    // 3b. [P1-2] Orthogonal 90-degree L-corner complementary views:
    // Ref 0 looks along +X at front wall x=+2.2 + floor (all local camera normals have nx_cam == 0);
    // Ref 1 looks along +Y at side wall y=+2.2 + floor (all local camera normals ALSO have nx_cam == 0!).
    // In map frame their normals span X, Y, Z orthogonally -> MUST be accepted with min_normal_eigenvalue > 0.15!
    auto render_front_wall_and_floor = [&]() {
      cv::Mat d(120, 160, CV_32FC1, cv::Scalar(6.0f));
      for (int v = 0; v < 120; ++v) {
        const double ny = (v - K.cy) / K.fy;
        double z = 2.2;  // Front wall perpendicular to camera optical +Z (nx_cam = 0, ny_cam = 0, nz_cam = -1)
        if (ny > 1e-3) z = std::min(z, 0.45 / ny);  // Floor (nx_cam = 0)
        for (int u = 0; u < 160; ++u) d.at<float>(v, u) = static_cast<float>(z);
      }
      return d;
    };
    const cv::Mat wall_floor = render_front_wall_and_floor();
    const Eigen::Isometry3d T_base_north = make_pose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    const Eigen::Isometry3d T_base_east = make_pose(0.0, 0.0, 0.0, 0.0, 0.0, M_PI / 2.0);
    std::vector<ReferenceViewInput> l_refs = {
        {10, T_base_north * E_opt, wall_floor.ptr<float>()},
        {11, T_base_east * E_opt, wall_floor.ptr<float>()},
    };
    std::vector<QueryViewInput> l_queries = {
        {T_base_north * E_opt, wall_floor.ptr<float>()},
        {T_base_east * E_opt, wall_floor.ptr<float>()},
    };
    const auto hold = gpu_core.evaluate(K, {l_refs[0]}, {l_queries[0]}, Eigen::Isometry3d::Identity());
    if (!hold.geometry_consistent || !hold.degenerate_corridor || hold.accepted) {
      throw std::runtime_error("Single-plane holdout must verify the surface without proving observability");
    }
    const auto l_cpu = solve_shared_alignment_cpu(K, l_refs, l_queries, Eigen::Isometry3d::Identity());
    const auto l_gpu = gpu_core.solve(K, l_refs, l_queries, Eigen::Isometry3d::Identity());
    if (!l_cpu.accepted || l_cpu.degenerate_corridor || l_cpu.min_normal_eigenvalue < 0.15 ||
        !l_gpu.accepted || l_gpu.degenerate_corridor || !std::isfinite(l_gpu.planar_condition) ||
        std::abs(l_gpu.planar_condition - l_cpu.planar_condition) > 1e-4 ||
        std::abs(l_cpu.min_normal_eigenvalue - l_gpu.min_normal_eigenvalue) > 1e-4) {
      throw std::runtime_error("Orthogonal 90-degree L-corner views falsely rejected due to camera-local normal covariance");
    }
    // Scale the entire scene while preserving the 0.12 m normal stencil.
    // Doubling the depth here would remove floor samples near the horizon.
    cv::Mat half_depth = wall_floor * 0.5;
    for (size_t i = 0; i < l_refs.size(); ++i) {
      l_queries[i].reference_indices = {i};
    }
    const auto original = evaluate_shared_alignment_cpu(K, l_refs, l_queries, Eigen::Isometry3d::Identity());
    for (size_t i = 0; i < l_refs.size(); ++i) {
      l_refs[i].keyframe_id += 2;
      l_refs[i].T_map_cam.translation() *= 0.5;
      l_queries[i].T_odom_cam.translation() *= 0.5;
      l_queries[i].depth_160x120 = l_refs[i].depth_160x120 = half_depth.ptr<float>();
    }
    const auto scaled = gpu_core.evaluate(K, l_refs, l_queries, Eigen::Isometry3d::Identity());
    if (!scaled.accepted || original.pairs.size() != 2 || scaled.pairs.size() != 2 ||
        scaled.pairs[0].plane_residuals != original.pairs[0].plane_residuals ||
        scaled.pairs[1].keyframe_id != 13 || scaled.pairs[1].query_index != 1 ||
        std::abs(scaled.planar_condition - original.planar_condition) > 1e-4 ||
        std::abs(scaled.min_planar_eigenvalue - original.min_planar_eigenvalue) > 1e-5) {
      throw std::runtime_error("Planar condition changed with scene scale or cross-query references");
    }
  }

  // A background view cannot contradict a foreground already seen by another camera.
  {
    cv::Mat wall(120, 160, CV_32F, cv::Scalar(2.f));
    cv::Mat background(120, 160, CV_32F, cv::Scalar(3.f));
    const auto X = Eigen::Isometry3d::Identity();
    const std::vector<QueryViewInput> query = {{E_opt, wall.ptr<float>()}};
    const std::vector<ReferenceViewInput> refs = {
        {20, E_opt, wall.ptr<float>()}, {21, E_opt, background.ptr<float>()}};
    CudaDenseAlignCore gpu(8);
    for (const auto& observation : {evaluate_shared_alignment_cpu(K, refs, query, X),
                                    gpu.evaluate(K, refs, query, X)}) {
      if (!observation.geometry_consistent || observation.pairs.size() != 2 ||
          observation.pairs[0].supported != 19200 || observation.pairs[1].forward_conflicts != 19200 ||
          observation.pairs[1].unexplained_conflicts || observation.max_occlusion != 0.0) {
        throw std::runtime_error("Joint surface support did not suppress self-occlusion");
      }
    }
    const std::vector<QueryViewInput> separate = {
        {E_opt, wall.ptr<float>(), {0}}, {E_opt, background.ptr<float>(), {1}}};
    for (const auto& observation : {evaluate_shared_alignment_cpu(K, refs, separate, X),
                                    gpu.evaluate(K, refs, separate, X)}) {
      if (!observation.geometry_consistent || observation.pairs.size() != 2 ||
          observation.max_occlusion != 0.0 || observation.joint_coverage != 1.0) {
        throw std::runtime_error("A reference from a different query introduced a reverse conflict");
      }
    }
    for (int visible : {299, 300}) {
      cv::Mat patch = cv::Mat::zeros(wall.size(), CV_32F);
      patch.reshape(1, 1).colRange(0, visible).setTo(2.f);
      const std::vector<ReferenceViewInput> small = {{uint64_t(visible), E_opt, patch.ptr<float>()}};
      const std::vector<QueryViewInput> far = {{E_opt, background.ptr<float>()}};
      for (const auto& observation : {evaluate_shared_alignment_cpu(K, small, far, X),
                                      gpu.evaluate(K, small, far, X)}) {
        const auto& pair = observation.pairs.at(0);
        if (pair.reverse_visible != visible || pair.reverse_conflicts != visible ||
            observation.max_occlusion != (visible == 300 ? 1.0 : 0.0)) {
          throw std::runtime_error("Reverse support threshold changed the raw count or suppression boundary");
        }
      }
    }
    cv::Mat step = wall.clone();
    step.colRange(80, 160).setTo(3.f);
    const ReferenceViewInput edge{22, E_opt, step.ptr<float>()};
    for (const auto& observation : {evaluate_shared_alignment_cpu(K, {edge}, query, X),
                                    gpu.evaluate(K, {edge}, query, X)}) {
      if (observation.geometry_consistent || observation.pairs[0].forward_conflicts != 79 * 120 ||
          observation.pairs[0].unexplained_conflicts != 79 * 120 || observation.max_occlusion != 0.5) {
        throw std::runtime_error("Depth edge exclusion hid genuine free-space conflicts");
      }
    }
    cv::Mat opposite = background.clone();
    opposite.colRange(80, 160).setTo(2.f);
    const std::vector<ReferenceViewInput> complementary = {{22, E_opt, step.ptr<float>()},
                                                          {23, E_opt, opposite.ptr<float>()}};
    const auto selected = select_complementary_views(K, complementary, query.front(), X);
    if (selected.size() != 2 || !gpu.evaluate(K, complementary, query, X).geometry_consistent ||
        !select_complementary_views(K, {edge}, query.front(), X).empty()) {
      throw std::runtime_error("Preselection failed to distinguish complementary views from penetration");
    }
    auto distant = E_opt;
    distant.translation() -= E_opt.linear().col(2);
    const ReferenceViewInput far_wall{25, distant, background.ptr<float>()};
    if (select_complementary_views(K, {far_wall, refs.front()}, query.front(), X, 1) !=
        std::vector<size_t>{1}) {
      throw std::runtime_error("Equivalent flat-wall coverage selected the distant view");
    }
    // 把能解释平墙的远帧放在输入首位，但按位姿它应排在 12 个近帧之后。
    // 第一轮所有近帧都有冲突，预期结果为空。第二轮把输入末项换成有效近帧，
    // 返回值应为其原始下标 12，借此同时检查候选上限和排序后的下标映射。
    const auto cached_edges = depth_edge_mask_160x120(wall.ptr<float>());
    auto near = refs.front();
    near.edges = cached_edges.data();
    auto cached_query = query.front();
    cached_query.edges = cached_edges.data();
    std::vector<ReferenceViewInput> shortlist(12, edge);
    shortlist.insert(shortlist.begin(), far_wall);
    if (!select_complementary_views(K, shortlist, cached_query, X, 1).empty()) {
      throw std::runtime_error("Distant thirteenth view reached pixel scoring");
    }
    shortlist.back() = near;
    if (select_complementary_views(K, shortlist, cached_query, X, 1) != std::vector<size_t>{12}) {
      throw std::runtime_error("Cached edge or shortlist index mismatch");
    }
    // 窄条深度冲突应通过粗筛，但在完整像素的 3% 冲突检查中被拒绝。
    // 这条断言防止为了加速视图选择而意外放宽最终验证条件。
    cv::Mat small_conflict = wall.clone();
    small_conflict.colRange(0, 9).setTo(3.f);
    const ReferenceViewInput biased{24, E_opt, small_conflict.ptr<float>()};
    if (select_complementary_views(K, {biased}, query.front(), X).empty() ||
        gpu.evaluate(K, {biased}, query, X).geometry_consistent) {
      throw std::runtime_error("Reference prefilter and final 3% conflict test must be independent");
    }
    cv::Mat last_row = cv::Mat::zeros(wall.size(), CV_32F);
    last_row.row(119).setTo(2.f);
    const std::vector<QueryViewInput> partial = {{E_opt, last_row.ptr<float>()}};
    for (const auto& observation : {evaluate_shared_alignment_cpu(K, {refs[0]}, partial, X),
                                    gpu.evaluate(K, {refs[0]}, partial, X)}) {
      if (observation.pairs[0].supported != 160 || observation.pairs[0].plane_residuals != 0) {
        throw std::runtime_error("Boundary depths counted as independent point-plane constraints");
      }
    }
  }

  // 4. Stage 3 & 4 MapLocalizer: ambiguous 9m periodic corridor -> motion disambiguation -> tracking,
  //    plus wrong-map negative query -> 0 false acceptances.
  {
    MapPackageData pkg;
    pkg.map_version = "F1_reloc_v1";
    pkg.floor_id = "F1";
    pkg.calibration.width = 160;
    pkg.calibration.height = 120;
    pkg.calibration.K = {K.fx, 0, K.cx, 0, K.fy, K.cy, 0, 0, 1};
    pkg.calibration.T_base_camera = E_opt;
    pkg.dsg = std::make_shared<spark_dsg::DynamicSceneGraph>();

    // Two periodic bays at x = 0 m and x = 9 m:
    // Both bays share identical doorway pillars at local dx = +2.2 m, dy = +-1.35 m (3D observable),
    // while bay 0 continues open to x = 8.5 m and bay 9 has an end wall at x = 15.1 m (5.76 m from
    // x = 9.0 camera -> beyond 5.5 m range at start, entering < 5.0 m range once robot moves +0.9 m!).
    auto make_corridor_world_depth = [&](const Eigen::Isometry3d& T_map_base) {
      const Eigen::Isometry3d T_map_cam = T_map_base * E_opt;
      cv::Mat depth(120, 160, CV_32FC1, cv::Scalar(6.0f));
      const Eigen::Vector3d o = T_map_cam.translation();
      const Eigen::Matrix3d R = T_map_cam.linear();
      const std::vector<Eigen::Vector2d> pillars = {
          {2.2, 1.35}, {2.2, -1.35}, {11.2, 1.35}, {11.2, -1.35}};
      for (int v = 0; v < 120; ++v) {
        for (int u = 0; u < 160; ++u) {
          const Eigen::Vector3d d = R * Eigen::Vector3d((u - K.cx) / K.fx, (v - K.cy) / K.fy, 1.0);
          double best_t = 6.0;
          auto hit_plane = [&](double co, double cd, double bound) {
            if (std::abs(cd) < 1e-6) return;
            const double t = (bound - co) / cd;
            if (t > 0.30 && t < best_t) best_t = t;
          };
          hit_plane(o.x(), d.x(), -3.0);
          hit_plane(o.x(), d.x(), 15.1);   // End wall at x = 15.1 m (only reachable near bay 9 + 0.9 m)
          hit_plane(o.y(), d.y(), 2.0);
          hit_plane(o.y(), d.y(), -2.0);
          hit_plane(o.z(), d.z(), -0.35);
          hit_plane(o.z(), d.z(), 2.10);
          for (const auto& c : pillars) {
            const Eigen::Vector2d oc(o.x() - c.x(), o.y() - c.y());
            const Eigen::Vector2d dc(d.x(), d.y());
            const double a = dc.squaredNorm();
            if (a > 1e-8) {
              const double b = 2.0 * oc.dot(dc);
              const double cc = oc.squaredNorm() - 0.45 * 0.45;
              const double disc = b * b - 4.0 * a * cc;
              if (disc >= 0.0) {
                const double t = (-b - std::sqrt(disc)) / (2.0 * a);
                if (t > 0.30 && t < best_t) best_t = t;
              }
            }
          }
          depth.at<float>(v, u) = static_cast<float>(best_t);
        }
      }
      return depth;
    };

    struct Spec { uint64_t id; double x; float g0; float g1; };
    const std::vector<Spec> specs = {
        {0, 0.0, 1.0f, 0.0f},
        {1, 1.0, 0.95f, 0.31f},
        {2, 9.0, 1.0f, 0.0f},   // Identical observations to Kf 0 at x = 0 / 9 (< 5.5 m)!
        {3, 10.0, 0.80f, 0.60f},
    };
    for (const auto& sp : specs) {
      MapKeyframeRecord r;
      r.keyframe_id = sp.id;
      r.T_map_base = make_pose(sp.x, 0.0, 0.0, 0.0, 0.0, 0.0);
      r.bow_words[100] = 0.7;
      r.bow_words[200] = 0.3;
      r.global_descriptor = {sp.g0, sp.g1};
      r.depth_lowres_m = make_corridor_world_depth(r.T_map_base);
      r.is_identity_anchor = true;
      pkg.keyframes.push_back(std::move(r));
    }
    pkg.ambiguous_corridors.push_back({Eigen::Vector3d(0.0, 0.0, 0.0), 1.5, "bay0"});
    pkg.ambiguous_corridors.push_back({Eigen::Vector3d(9.0, 0.0, 0.0), 1.5, "bay9"});

    MapLocalizer localizer(pkg);
    localizer.reset_session(42);

    // Robot actually wakes up at x = 9.0 m with arbitrary odom origin (X_true = translate(9.0, 0, 0)).
    const Eigen::Isometry3d X_true = make_pose(9.0, 0.0, 0.0, 0.0, 0.0, 0.0);

    // Step A: Static / micro-motion at x = 9.0 and x = 9.1 (< 0.8 m) -> MUST remain STATE_AMBIGUOUS (valid == false)!
    for (int step = 0; step < 2; ++step) {
      LocalizerQueryFrame q;
      q.session_id = 42;
      q.stamp_ns = (step + 1) * 100000000LL;
      q.T_odom_base = make_pose(0.10 * step, 0.0, 0.0, 0.0, 0.0, 0.0);
      q.bow_words[100] = 0.7;
      q.bow_words[200] = 0.3;
      q.global_descriptor = {1.0f, 0.0f};
      q.depth_full_or_lowres_m = make_corridor_world_depth(X_true * q.T_odom_base);
      const auto dec = localizer.observe(q);
      if (dec.valid || dec.state != RelocState::AMBIGUOUS) {
        throw std::runtime_error("Periodic 9m corridor falsely accepted static/micro-motion start");
      }
    }

    // Step B: [P1-6] Slow realistic 4 Hz motion (0.13 m per step -> 4-frame window only spans 0.39 m < 0.80 m,
    // while cumulative travel reaches 1.17 m >= 0.80 m) MUST disambiguate and lock onto bay 9!
    LocalizerDecision confirmed;
    int64_t ts_ns = 300000000LL;
    for (int step = 1; step <= 9; ++step) {
      const double dx = 0.13 * step;
      LocalizerQueryFrame q;
      q.session_id = 42;
      ts_ns += 250000000LL;
      q.stamp_ns = ts_ns;
      q.T_odom_base = make_pose(dx, 0.0, 0.0, 0.0, 0.0, 0.0);
      q.bow_words[100] = 0.7;
      q.bow_words[200] = 0.3;
      q.global_descriptor = (dx >= 0.85) ? std::vector<float>{0.80f, 0.60f}
                                         : std::vector<float>{1.0f, 0.0f};
      q.depth_full_or_lowres_m = make_corridor_world_depth(X_true * q.T_odom_base);
      confirmed = localizer.observe(q);
    }
    if (!confirmed.valid || confirmed.state != RelocState::TRACKING ||
        (confirmed.T_map_odom.translation() - X_true.translation()).norm() > 0.05) {
      throw std::runtime_error("Slow 4Hz cumulative motion disambiguation failed to lock onto true 9m bay");
    }

    // A visible but mismatched holdout must advance the window even when
    // the preceding fit passed. A fully blocked lens is tested separately.
    LocalizerQueryFrame shifted;
    shifted.session_id = 42;
    shifted.T_odom_base = make_pose(1.18, 0, 0, 0, 0, 0);
    shifted.stamp_ns = (ts_ns += 250000000LL);
    shifted.depth_full_or_lowres_m = cv::Mat(120, 160, CV_32F, cv::Scalar(4.9f));
    const size_t full_window = localizer.short_window_size();
    const auto miss = localizer.observe(shifted);
    if (!miss.valid || miss.publish_alignment || localizer.short_window_size() != full_window) {
      throw std::runtime_error("A displaced holdout stalled the fitting window");
    }
    shifted.stamp_ns = (ts_ns += 250000000LL);
    shifted.depth_full_or_lowres_m = make_corridor_world_depth(X_true * shifted.T_odom_base);
    const auto resumed = localizer.observe(shifted);
    if (!resumed.valid || !resumed.publish_alignment) {
      throw std::runtime_error("Fresh complementary views failed to restore the fitting window");
    }

    // Step B2: [P1-5] Single-frame transient occlusion during TRACKING must hold TRACKING
    // (publish_alignment == false) without dropping to AMBIGUOUS; 4 consecutive losses -> LOST!
    {
      cv::Mat blocked_lens(120, 160, CV_32FC1, cv::Scalar(0.35f));
      LocalizerQueryFrame occ;
      occ.session_id = 42;
      ts_ns += 250000000LL;
      occ.stamp_ns = ts_ns;
      occ.T_odom_base = make_pose(1.18, 0.0, 0.0, 0.0, 0.0, 0.0);
      occ.depth_full_or_lowres_m = blocked_lens;
      const auto hold_dec = localizer.observe(occ);
      if (!hold_dec.valid || hold_dec.state != RelocState::TRACKING || hold_dec.publish_alignment ||
          localizer.short_window_size() != full_window - 1) {
        throw std::runtime_error("Single-frame tracking occlusion dropped out of TRACKING instead of holding");
      }
      LocalizerQueryFrame clear = occ;
      clear.depth_full_or_lowres_m = make_corridor_world_depth(X_true * clear.T_odom_base);
      ts_ns += 250000000LL;
      clear.stamp_ns = ts_ns;
      const auto recovered = localizer.observe(clear);
      if (!recovered.valid || !recovered.publish_alignment || recovered.state != RelocState::TRACKING) {
        throw std::runtime_error("A single rejected holdout poisoned subsequent tracking");
      }
      ts_ns += 250000000LL;
      occ.stamp_ns = ts_ns;
      const auto blocked = localizer.observe(occ);
      if (!blocked.valid || blocked.publish_alignment) throw std::runtime_error("Unexpected hold status");
      LocalizerDecision lost_dec;
      for (int k = 0; k < 3; ++k) {
        ts_ns += 250000000LL;
        occ.stamp_ns = ts_ns;
        lost_dec = localizer.observe(occ);
      }
      if (lost_dec.valid || lost_dec.state != RelocState::LOST || !lost_dec.publish_alignment) {
        throw std::runtime_error("4 consecutive tracking losses did not transition cleanly to STATE_LOST");
      }
    }

    // A turn from an observable room into a parallel corridor. Only
    // weak depth updates are available once the turn leaves the fit.
    MapPackageData route = pkg;
    route.ambiguous_corridors.clear();
    route.keyframes.resize(2);
    auto& room = route.keyframes[0];
    auto& hall = route.keyframes[1];
    room.depth_lowres_m = render_box_room_160x120(K, E_opt, 2.2, 1.4, 0, 0, 0);
    hall.T_map_base = make_pose(0, 0, 0, 0, 0, M_PI / 2);
    hall.depth_lowres_m = render_box_room_160x120(K, hall.T_map_base * E_opt, 1.4, 20, 0, 0, 0);
    hall.bow_words.clear();
    MapLocalizer tracker(route);
    for (bool stationary : {true, false}) {
      tracker.reset_session(44);
      LocalizerQueryFrame q;
      q.session_id = 44;
      q.bow_words = room.bow_words;
      q.depth_full_or_lowres_m = room.depth_lowres_m;
      LocalizerDecision decision;
      for (int i = 0; i < 4; ++i) {
        q.stamp_ns += 250000000LL;
        decision = tracker.observe(q);
        if (i == 2 && decision.valid) {
          throw std::runtime_error("A single cold-start holdout authorized tracking");
        }
      }
      if (!decision.valid) throw std::runtime_error("Room failed to initialize tracking");
      q.T_odom_base = hall.T_map_base;
      q.depth_full_or_lowres_m = hall.depth_lowres_m;
      int64_t strong = 0;
      for (int step = 0; step < 9; ++step) {
        q.stamp_ns += 250000000LL;
        decision = tracker.observe(q);
        if (step == 3) strong = decision.last_alignment_stamp_ns;
        if (!decision.valid || !decision.publish_alignment ||
            (step >= 3 && decision.last_alignment_stamp_ns != strong)) {
          throw std::runtime_error("Weak corridor tracking lost or renewed its strong alignment");
        }
      }
      if (stationary) {
        q.stamp_ns = strong + 5000000001LL;
      } else {
        q.stamp_ns += 250000000LL;
        // The next query is at the same pose after an 8.02 m round trip.
        q.intermediate_odom_positions.push_back(Eigen::Vector3d(0, 4.01, 0));
      }
      const auto expired = tracker.observe(q);
      if (stationary) {
        if (!expired.valid || expired.last_alignment_stamp_ns!=strong)
          throw std::runtime_error("Stationary dwell lost or reset its prior");
      } else if (expired.valid || expired.state != RelocState::LOST || !expired.publish_alignment) {
        throw std::runtime_error("Weak corridor tracking bypassed strong alignment lifetime");
      }
    }

    // Step C: Wrong-map negative query (completely different room geometry) -> 0 false acceptances!
    localizer.reset_session(43);
    for (int step = 0; step < 3; ++step) {
      LocalizerQueryFrame neg;
      neg.session_id = 43;
      neg.stamp_ns = (step + 1) * 100000000LL;
      neg.T_odom_base = make_pose(0.45 * step, 0.0, 0.0, 0.0, 0.0, 0.0);
      neg.bow_words[100] = 0.7;
      neg.global_descriptor = {1.0f, 0.0f};
      neg.depth_full_or_lowres_m = render_box_room_160x120(
          K, neg.T_odom_base * E_opt, 1.3, 0.9, 0.7, 0.2, 0.45);
      const auto neg_dec = localizer.observe(neg);
      if (neg_dec.valid) {
        throw std::runtime_error("Negative wrong-map query falsely authorized motion");
      }
    }
  }

  std::cout << "CUDA/CPU [t,r] Jacobian FD (<1e-6), IRLS parity (<1e-4), corridor gate, 9m disambiguation and H0 rejection passed\n";
  return 0;
}
