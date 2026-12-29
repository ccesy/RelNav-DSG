#include "../src/observation_day.hpp"
#include "../src/places_coverage.hpp"
#include "dsg_reasoner_bridge/dense_loop_verifier.hpp"
#include "dsg_reasoner_bridge/map_change_evaluator.hpp"
#include "dsg_reasoner_bridge/map_corrector.hpp"
#include "dsg_reasoner_bridge/map_package.hpp"
#include "dsg_reasoner_bridge/odom_covariance_adapter.hpp"

#include <spark_dsg/node_attributes.h>
#include <fstream>

#include <spark_dsg/mesh.h>
#include <iostream>
#include <cstring>

using namespace dsg_reasoner_bridge;

int main(int, char** argv) {
  if (observation_day_utc(86399999999999LL) != "1970-01-01" ||
      observation_day_utc(86400000000000LL) != "1970-01-02") {
    throw std::runtime_error("Evidence grouped by playback day instead of capture day");
  }
  // Two catchups add six frames but must not move the first frame's TSDF baseline.
  Trajectory optimized(1, Eigen::Isometry3d::Identity()), baked;
  detail::record_integrated_poses(baked, optimized, true);
  for (int step = 1; step <= 3; ++step) {
    optimized.front().translation().x() += 0.02;
    optimized.resize(optimized.size() + 3, Eigen::Isometry3d::Identity());
    optimized.back().translation().y() = step;
    const bool reset = detail::needs_reintegration(baked, optimized);
    if (reset != (step == 3)) throw std::runtime_error("Incorrect cumulative TSDF drift");
    detail::record_integrated_poses(baked, optimized, reset);
    // A service arriving during catchup must not certify even a 2 cm stale prefix.
    if (detail::matches_integrated_poses(baked, optimized) != reset) {
      throw std::runtime_error("Final save certified a different integrated trajectory");
    }
    if (baked.size() != optimized.size() || baked.back().translation().y() != step ||
        baked.front().translation().x() != (reset ? optimized.front().translation().x() : 0.0) ||
        detail::needs_reintegration(baked, optimized)) {
      throw std::runtime_error("Incorrect TSDF integration prefix");
    }
  }

  OdomCovarianceAdapter odom;
  nav_msgs::msg::Odometry sample;
  sample.pose.covariance[7] = 0.3;
  odom.push(sample);
  bool jump;
  auto pose = Eigen::Isometry3d::Identity();
  odom.advance(0, pose, 250, 1.8, jump);
  sample.header.stamp.sec = 1;
  sample.pose.covariance[0] = 0.1;
  sample.pose.covariance[7] = 0.1;
  sample.pose.covariance[3] = sample.pose.covariance[18] = 0.02;
  sample.pose.covariance[21] = 0.01;
  odom.push(sample);
  pose.rotate(Eigen::AngleAxisd(M_PI / 2, Eigen::Vector3d::UnitZ()));
  const auto cov = odom.advance(1000000000, pose, 250, 1.8, jump);
  if (jump || std::abs(cov(1, 1) - 0.100064) > 1e-10 || std::abs(cov(1, 4) - 0.02) > 1e-10 ||
      std::abs(cov(0, 0) - 0.000064) > 1e-10) throw std::runtime_error("Posterior rotation or PSD projection");
  pose.translation().x() = 2;
  const auto inflated = odom.advance(2000000000, pose, 250, 1.8, jump);
  if (!jump || std::abs(inflated(0, 0) - 25.64) > 1e-8) throw std::runtime_error("Velocity inflation");

  // Pure rigid step under existing global yaw uncertainty Sigma_theta_z = 0.04 rad^2 must NOT
  // double-count lever-arm lateral spread (dp_x^2 * Sigma_theta_z = 0.04 m^2) as new local noise.
  {
    OdomCovarianceAdapter lever;
    nav_msgs::msg::Odometry s0, s1;
    s0.pose.covariance[35] = 0.04;  // var(theta_z) = (0.2 rad)^2
    lever.push(s0);
    auto p0 = Eigen::Isometry3d::Identity();
    lever.advance(0, p0, 250, 1.8, jump);
    s1.header.stamp.sec = 1;
    // Exact zero-new-noise rigid propagation over dx = 1.0 m: var(y) = dx^2 * 0.04, cov(y, theta_z) = dx * 0.04
    s1.pose.covariance[7] = 0.04;
    s1.pose.covariance[11] = s1.pose.covariance[31] = 0.04;
    s1.pose.covariance[35] = 0.04;
    lever.push(s1);
    auto p1 = Eigen::Isometry3d::Identity();
    p1.translation().x() = 1.0;
    const auto step_cov = lever.advance(1000000000, p1, 250, 1.8, jump);
    const double expected_base_var = 0.008 * 0.008 + 0.025 * 0.025;
    if (jump || std::abs(step_cov(1, 1) - expected_base_var) > 1e-10) {
      throw std::runtime_error("Historical yaw uncertainty double-counted in translation step");
    }
  }

  // Zero-covariance stereo odometry must select the calibrated stereo drift floor.
  {
    OdomCovarianceAdapter stereo;
    nav_msgs::msg::Odometry z0, z1;
    stereo.push(z0);
    auto p0 = Eigen::Isometry3d::Identity();
    stereo.advance(0, p0, 250, 1.8, jump);
    z1.header.stamp.sec = 1;
    stereo.push(z1);
    auto p1 = Eigen::Isometry3d::Identity();
    p1.translation().x() = 1.0;
    const auto scov = stereo.advance(1000000000, p1, 250, 1.8, jump);
    const double expected_stereo_var = 0.004 * 0.004 + 0.12 * 0.12;
    const double expected_stereo_yaw = 0.0015 * 0.0015 + 0.01 * 0.01;
    if (jump || std::abs(scov(0, 0) - expected_stereo_var) > 1e-10 ||
        std::abs(scov(5, 5) - expected_stereo_yaw) > 1e-10) {
      throw std::runtime_error("Stereo zero-covariance floor mismatch");
    }
    z1.header.stamp.sec = 2;
    stereo.push(z1);
    const auto low = stereo.advance(2000000000, p0, 0, 1.8, jump);
    if (jump || std::abs(low(0, 0) - 3.0 * scov(0, 0)) > 1e-10 ||
        std::abs(low(5, 5) - 3.0 * scov(5, 5)) > 1e-10) {
      throw std::runtime_error("Unbounded stereo variance for low-texture keyframes");
    }
  }

  pose.setIdentity();
  sensor_msgs::msg::CameraInfo info;
  info.width = 160;
  info.height = 120;
  info.k = {100, 0, 80, 0, 100, 60, 0, 0, 1};
  cv::Mat depth(120, 160, CV_32F);
  for (int v = 0; v < depth.rows; ++v) {
    for (int u = 0; u < depth.cols; ++u) {
      depth.at<float>(v, u) = 2.5 + 0.2 * std::sin(0.06 * u) + 0.1 * std::cos(0.1 * v);
    }
  }
  const cv::Matx33d K(info.k.data());
  const auto match = verify_dense_loop(depth, depth, K, pose, pose);
  if (!match.accepted || match.rmse_m > 1e-6) throw std::runtime_error("Dense identity alignment");
  const auto conflict = verify_dense_loop(depth, depth + 0.5, K, pose, pose);
  if (conflict.accepted || conflict.occlusion < 0.99) throw std::runtime_error("Reverse penetration");

  // Pure parallel corridor (left/right walls + floor, no end wall) lacks longitudinal normals.
  cv::Mat corridor_depth(120, 160, CV_32F, cv::Scalar(10.0f));
  for (int v = 0; v < corridor_depth.rows; ++v) {
    for (int u = 0; u < corridor_depth.cols; ++u) {
      const double nx = (u - info.k[2]) / info.k[0];
      const double ny = (v - info.k[5]) / info.k[4];
      double z = 10.0;
      if (std::abs(nx) > 1e-3) z = std::min(z, 1.2 / std::abs(nx));  // Side walls at x = +-1.2 m
      if (ny > 1e-3) z = std::min(z, 0.5 / ny);                      // Floor at y = +0.5 m
      corridor_depth.at<float>(v, u) = static_cast<float>(z);
    }
  }
  const auto degen = verify_dense_loop(corridor_depth, corridor_depth, K, pose, pose);
  if (degen.accepted || degen.min_normal_eigenvalue >= 0.03) {
    throw std::runtime_error("Degenerate parallel corridor loop was accepted");
  }

  // A textured front wall can constrain tangential motion through reprojection.
  {
    const cv::Mat wall(depth.size(), CV_32F, cv::Scalar(2.f));
    std::vector<LoopCorrespondence> features;
    for (int v = 5; v < 120; v += 10) {
      for (int u = 5; u < 160; u += 10) {
        Eigen::Vector3d p((u - 80) * 0.02, (v - 60) * 0.02, 2.0);
        features.push_back({p, p});
      }
    }
    const auto joint = verify_dense_loop(wall, wall, K, pose, pose, features, 15);
    if (!joint.accepted || !joint.used_visual_information || joint.min_normal_eigenvalue >= 0.03) {
      throw std::runtime_error("Distributed inliers did not constrain tangential motion");
    }
    features.resize(32);
    if (verify_dense_loop(wall, wall, K, pose, pose, features, 15).accepted) {
      throw std::runtime_error("Concentrated inliers bypassed the degenerate plane check");
    }
  }

  KeyframeStore store;
  cv::Mat color(depth.size(), CV_8UC3, cv::Scalar(240, 10, 20));
  cv::Mat labels(depth.size(), CV_16U, cv::Scalar(513));
  store.insert(1000000000, pose, color, depth, labels);
  cv::Mat decoded_color, decoded_depth, decoded_labels;
  store.frames()[0]->decode(decoded_color, decoded_depth, decoded_labels);
  if (decoded_labels.type() != CV_16UC1 || cv::countNonZero(decoded_labels != labels) ||
      cv::norm(decoded_depth, depth, cv::NORM_INF) > 0.000251 ||
      decoded_color.at<cv::Vec3b>(0, 0)[0] < 230) throw std::runtime_error("Keyframe codec");

  const auto snapshot = store.frames()[0];
  const cv::Mat delayed(depth.size(), CV_16U, cv::Scalar(7));
  store.attachLabels(1000000000, delayed);
  store.attachLabels(1000000001, labels);
  store.frames()[0]->decode(decoded_color, decoded_depth, decoded_labels);
  if (cv::countNonZero(decoded_labels != delayed)) throw std::runtime_error("Label timestamp mismatch");
  snapshot->decode(decoded_color, decoded_depth, decoded_labels);
  if (cv::countNonZero(decoded_labels != labels)) throw std::runtime_error("Mutated mapper snapshot");

  // Open far corridor (>= 5.5 m) encoded in KeyframeStore must catch near-wall free-space penetration.
  cv::Mat open_corridor = depth.clone();
  open_corridor(cv::Rect(40, 30, 80, 60)).setTo(8.0f);
  store.insert(2000000000, pose, color, open_corridor, labels);
  const auto far_conflict = verify_dense_loop(store.frames()[1]->depth_m(), depth, K, pose, pose);
  if (far_conflict.accepted || far_conflict.occlusion < 0.20) {
    throw std::runtime_error("Failed to detect near-wall penetration into >=5.5m open vista");
  }

  // Mixed finite/infinite sentinels span a bitmap byte boundary. Keep a live snapshot
  // while the writer releases its payload and the rebuilder reads the grouped archive.
  {
    KeyframeStore archived;
    const auto directory = std::filesystem::temp_directory_path() /
        ("relnav-keyframes-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    archived.set_archive(directory);
    auto rays = depth.clone();
    for (int x = 0; x < 17; ++x) {
      rays.at<float>(0, x) = x % 3 ? std::numeric_limits<float>::infinity() : 5.5f + x * 0.12345f;
    }
    archived.insert(1, pose, color, rays, labels);
    const auto snapshot = archived.frames();
    archived.insertMappingFrame(2, pose, color, rays, labels);
    auto moved = pose;
    moved.translation().x() = 0.1;
    archived.insert(3, moved, color, rays, labels);
    archived.flush();
    const auto group = CompressedKeyframe::read(archived.frames().back()->archive);
    if (!archived.frames().front()->rgb_jpeg.empty() || snapshot.front()->rgb_jpeg.empty() ||
        group->stamp_ns != 3 || group->odom_T_base.matrix() != moved.matrix() ||
        group->mapping_before.size() != 1 || group->mapping_before[0]->stamp_ns != 2 ||
        group->far_finite.size() != 3 || group->far_depth_m.size() != 6 ||
        archived.pending_size() != 0) throw std::runtime_error("Grouped keyframe archive");
    archived.frames().front()->decode(decoded_color, decoded_depth, decoded_labels);
    if (std::memcmp(rays.ptr<float>(), decoded_depth.ptr<float>(), 17 * sizeof(float)) ||
        cv::countNonZero(decoded_labels != labels)) throw std::runtime_error("Far-ray archive round trip");
    std::filesystem::remove_all(directory);
  }

  KeyframeStore room;
  labels.setTo(0);
  room.insert(1000000000, pose, color, depth, labels);
  auto second_pose = pose;
  second_pose.translation().x() = 6.0;
  room.insert(2000000000, second_pose, color, depth, labels);
  GlobalTsdfDsgRebuilder builder(argv[1], argv[2], info, pose);
  builder.reset();
  KeyframeStore::Snapshot first_only{room.frames()[0]};
  builder.integrate(first_only, {pose});
  auto graph = builder.extract(first_only);
  const size_t first_vertices = graph->mesh()->numVertices();
  if (!first_vertices) throw std::runtime_error("Empty TSDF mesh");
  // Incremental catchup without reset() must preserve frame 0 geometry and add frame 1 geometry.
  builder.integrate(room.frames(), {pose, second_pose});
  auto incremental = builder.extract(room.frames());
  if (incremental->mesh()->numVertices() < first_vertices * 3 / 2) {
    throw std::runtime_error("Incremental extract lost previous blocks or failed to append new blocks");
  }

  builder.reset();
  builder.integrate(first_only, {pose});
  graph = builder.extract(first_only);
  const Eigen::Vector3f original = graph->mesh()->pos(0);
  pose.translation().x() = 0.15;
  auto deformed = builder.deform(graph, first_only, {pose}, false);
  if (std::abs(deformed->mesh()->pos(0).x() - original.x() - 0.15) > 1e-5) {
    throw std::runtime_error("Trajectory deformation");
  }

  // A forced two-floor rebuild archives each regional mesh independently.
  {
    auto first = Eigen::Isometry3d::Identity();
    auto second = first;
    second.translation().z() = 3.;
    RegionGraphs regions;
    const auto temp = std::filesystem::temp_directory_path() / "relnav_region_graphs";
    auto active = builder.rebuild_regions(room.frames(), {first, second},
        {first.translation(), "F1", false, 3.}, temp, regions);
    if (regions.size() != 2 || !active->mesh()->numVertices())
      throw std::runtime_error("Missing active regional mesh");
    const auto inactive = *regions.at("F1");
    auto saved = Graph::load(inactive);
    if (saved->mesh()->numVertices() != first_vertices ||
        active->mesh()->pos(0).z() < saved->mesh()->pos(0).z() + 2.9)
      throw std::runtime_error("Cross-floor TSDF contamination");
    const auto upstairs=*regions.at("F2");
    // Only the F2 pose has changed by more than five centimetres.
    second.translation().x()+=.06;
    builder.rebuild_regions(room.frames(),{first,second},
        {first.translation(),"F1",false,3.},temp,regions);
    if (*regions.at("F1")!=inactive || *regions.at("F2")==upstairs)
      throw std::runtime_error("Regional replay did not isolate the changed submap");
    regions.clear();
    if (std::filesystem::exists(inactive)) throw std::runtime_error("Stale scratch graph");
  }

  // Stage 2 MapPackage: atomic publish, checksum/calibration verification, and rollback.
  {
    namespace fs = std::filesystem;
    const fs::path pkg_root = fs::temp_directory_path() / "relnav_map_pkg_test";
    fs::remove_all(pkg_root);

    // Keep the reconstructed mesh, but give the serialization fixture a
    // known Places topology independent of the GVD sampling resolution.
    auto test_dsg = std::make_shared<Graph>();
    test_dsg->setMesh(std::make_shared<spark_dsg::Mesh>(*graph->mesh()));
    auto p_attr = std::make_unique<spark_dsg::PlaceNodeAttributes>(0.9, 1);
    p_attr->position = Eigen::Vector3d(1.0, 2.0, 0.0);
    test_dsg->emplaceNode(spark_dsg::DsgLayers::PLACES, 90001ULL, std::move(p_attr));

    MapPackageData v1;
    v1.map_version = "F1_20261217_v1";
    v1.floor_id = "F1";
    v1.calibration.width = 160;
    v1.calibration.height = 120;
    v1.calibration.K = {100, 0, 80, 0, 100, 60, 0, 0, 1};
    v1.calibration.T_base_camera = Eigen::Isometry3d::Identity();
    v1.calibration.T_base_camera.translation() = Eigen::Vector3d(0.34, -0.025, 0.055);
    v1.calibration.vocabulary_size = 1000000;
    v1.dsg = test_dsg;

    PatrolCheckpointSpec cp;
    cp.checkpoint_id = "CP_01";
    cp.T_map_goal = Eigen::Isometry3d::Identity();
    cp.T_map_goal.translation() = Eigen::Vector3d(1.1, 2.0, 0.0);
    v1.checkpoints.push_back(cp);
    v1.forbidden_zones.push_back({Eigen::Vector3d(10.0, 10.0, 0.0), 0.8, "stairwell"});

    MapKeyframeRecord rec;
    rec.keyframe_id = 0;
    rec.stamp_ns = 123456789LL;
    rec.T_map_base.translation() = Eigen::Vector3d(1.0, 2.0, 0.0);
    rec.orb_descriptors = cv::Mat(3, 32, CV_8UC1);
    for (int i = 0; i < 96; ++i) rec.orb_descriptors.data[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFF);
    rec.camera_points = {{0.1f, -0.2f, 2.5f}, {0.3f, 0.4f, 3.1f},
                         {0.0f, 0.0f, std::numeric_limits<float>::quiet_NaN()}};
    rec.bow_words[42] = 0.625;
    rec.bow_words[1024] = 0.375;
    rec.global_descriptor = {0.6f, 0.8f};
    rec.depth_lowres_m = open_corridor.clone();
    rec.is_identity_anchor = true;
    v1.keyframes.push_back(rec);

    auto island = v1;
    island.dsg = v1.dsg->clone();
    auto detached = std::make_unique<spark_dsg::PlaceNodeAttributes>(0.9, 1);
    detached->position = Eigen::Vector3d(5, 2, 0);
    island.checkpoints.front().T_map_goal.translation() = detached->position;
    island.dsg->emplaceNode(spark_dsg::DsgLayers::PLACES, 90002ULL, std::move(detached));
    // Separate a disconnected component, a bottleneck, an uncovered goal
    // and a disc that covers the anchor but cannot fit the robot.
    auto probe = island;
    auto append = [&](uint64_t id, double x) {
      auto frame = rec;
      frame.keyframe_id = id;
      frame.T_map_base.translation().x() = x;
      probe.keyframes.push_back(frame);
    };
    append(1, 5.0);
    append(2, 8.0);
    append(3, 1.8);
    append(4, 3.0);
    probe.dsg = island.dsg->clone();
    auto narrow = std::make_unique<spark_dsg::PlaceNodeAttributes>(0.9, 1);
    narrow->position = Eigen::Vector3d(3, 2, 0);
    probe.dsg->emplaceNode(spark_dsg::DsgLayers::PLACES, 90003ULL, std::move(narrow));
    probe.dsg->insertEdge(90001, 90003, std::make_unique<spark_dsg::EdgeAttributes>(0.35));
    const auto stats = detail::places_coverage(probe, 0.36);
    const auto& misses = stats.at("unreachable_keyframes");
    if (stats.at("from_start") != 1 || misses.at("raw_island") != nlohmann::json::array({1}) ||
        misses.at("no_coverage") != nlohmann::json::array({2}) ||
        misses.at("attachment") != nlohmann::json::array({3}) ||
        misses.at("clearance") != nlohmann::json::array({4})) {
      throw std::runtime_error("Incorrect Places reachability buckets: " + stats.dump());
    }

    auto obstacle = v1;
    obstacle.calibration.T_base_camera.linear() =
        Eigen::AngleAxisd(M_PI / 2, Eigen::Vector3d::UnitY()).toRotationMatrix();
    obstacle.calibration.T_base_camera.translation().setZero();
    obstacle.keyframes[0].depth_lowres_m = cv::Mat(120, 160, CV_32F, cv::Scalar(0.4f));
    if (!detail::places_coverage(obstacle, 0.36).at("obstructed_checkpoints").empty()) {
      throw std::runtime_error("A single noisy view vetoed a checkpoint");
    }
    auto other_view = obstacle.keyframes.front();
    other_view.keyframe_id = 1;
    other_view.T_map_base.translation().y() += 0.1;
    obstacle.keyframes.push_back(other_view);
    if (detail::places_coverage(obstacle, 0.36).at("obstructed_checkpoints").empty()) {
      throw std::runtime_error("Elevated Place concealed a body-height obstacle");
    }
    bool rejected_island = false;
    try {
      publish_map_package(pkg_root, island, 0.36);
    } catch (const std::runtime_error& e) {
      rejected_island = std::string(e.what()).find("checkpoints_off_main") != std::string::npos;
    }
    if (!rejected_island || fs::exists(pkg_root / "active_version.json")) {
      throw std::runtime_error("Detached checkpoint reached publication");
    }
    const auto v1_dir = publish_map_package(pkg_root, v1, 0.36);
    if (!fs::exists(v1_dir / "places_summary.json")) {
      throw std::runtime_error("Missing main-component coverage report");
    }
    const auto loaded = load_active_map_package(pkg_root, v1.calibration, 0.36);
    if (loaded.map_version != "F1_20261217_v1" || loaded.keyframes.size() != 1 ||
        cv::countNonZero(loaded.keyframes[0].orb_descriptors != rec.orb_descriptors) != 0 ||
        !std::isnan(loaded.keyframes[0].camera_points[2].z) ||
        std::abs(loaded.keyframes[0].bow_words.at(42) - 0.625) > 1e-12 ||
        loaded.keyframes[0].global_descriptor != rec.global_descriptor ||
        !loaded.dsg->mesh() || loaded.dsg->mesh()->numVertices() != first_vertices) {
      throw std::runtime_error("MapPackage v1 roundtrip mismatch");
    }

    // Calibration/vocabulary mismatch must be rejected.
    auto bad_cal = v1.calibration;
    bad_cal.vocabulary_size = 999;
    bool rejected_vocab = false;
    try {
      (void)load_active_map_package(pkg_root, bad_cal, 0.36);
    } catch (const std::exception&) {
      rejected_vocab = true;
    }
    if (!rejected_vocab) throw std::runtime_error("Accepted incompatible vocabulary");

    // Publish v2, verify active is v2, corrupt a copy to test checksum rejection, and rollback to v1.
    auto v2 = v1;
    v2.parent_version = v1.map_version;
    v2.map_version = "F1_20261217_v2";
    const auto v2_dir = publish_map_package(pkg_root, v2, 0.36);
    if (load_active_map_package(pkg_root, v2.calibration, 0.36).map_version != "F1_20261217_v2") {
      throw std::runtime_error("Active pointer did not advance to v2");
    }

    const auto rolled = rollback_map_package(pkg_root, v1.calibration, 0.36);
    if (rolled.map_version != "F1_20261217_v1" ||
        load_active_map_package(pkg_root, v1.calibration, 0.36).map_version != "F1_20261217_v1") {
      throw std::runtime_error("Rollback to v1 failed");
    }

    // Corrupt v2 visual_index.cbor and verify load_map_package_dir rejects it.
    {
      std::fstream corrupt(v2_dir / "visual_index.cbor", std::ios::in | std::ios::out | std::ios::binary);
      corrupt.seekp(4);
      corrupt.put(static_cast<char>(0xFF));
    }
    bool rejected_corrupt = false;
    try {
      (void)load_map_package_dir(v2_dir, v2.calibration, 0.36);
    } catch (const std::exception&) {
      rejected_corrupt = true;
    }
    if (!rejected_corrupt) throw std::runtime_error("Accepted corrupted visual_index.cbor");

    // Stage 7: Cross-day change detection (temporary occlusion vs persistent removal, unknown depth,
    // high-rate deduplication, systematic bias rejection, holdout alignment check, and candidate revision).
    {
      cv::Mat ref_wall(120, 160, CV_32F, cv::Scalar(3.5f));
      // Historical cabinet box in center [45..75, 60..100] at z = 2.0 m.
      ref_wall(cv::Rect(60, 45, 40, 30)).setTo(2.0f);
      const Eigen::Isometry3d T_cam0 = Eigen::Isometry3d::Identity();

      // 1) Unknown/NaN depth and single temporary foreground occlusion must NEVER confirm surface removal!
      cv::Mat temp_occ = ref_wall.clone();
      temp_occ(cv::Rect(60, 45, 20, 30)).setTo(1.2f);  // Temporary pedestrian in front of cabinet
      temp_occ(cv::Rect(80, 45, 20, 30)).setTo(std::numeric_limits<float>::quiet_NaN());  // Invalid depth
      const auto occ_rep = evaluate_depth_projection_change(ref_wall, T_cam0, temp_occ, T_cam0, K);
      if (occ_rep.cleared_free_space_pixels != 0 || occ_rep.added_occlusion_pixels == 0 ||
          occ_rep.invalid_depth_pixels == 0) {
        throw std::runtime_error("Temporary occlusion or NaN depth misclassified as cleared free space");
      }

      // A one-pixel edge displacement has a matching neighbor. A thin
      // foreground and a depth jump behind the old surface cannot vote.
      auto edge = ref_wall.clone();
      edge.col(60).setTo(3.5f);
      edge.col(20).setTo(1.0f);
      edge.col(120).setTo(4.5f);
      const auto boundary = evaluate_depth_projection_change(ref_wall, T_cam0, edge, T_cam0, K);
      if (boundary.cleared_free_space_pixels || boundary.added_occlusion_pixels ||
          boundary.consistent_pixels != boundary.valid_projected_pixels) {
        throw std::runtime_error("Static depth boundaries generated change evidence");
      }
      // Even on a smooth patch, the nearest neighbor must clear the strict margin.
      cv::Mat marginal(120, 160, CV_32F, cv::Scalar(2.35f));
      marginal.at<float>(59, 79) = 2.25f;
      const auto partial = evaluate_depth_projection_change(ref_wall, T_cam0, marginal, T_cam0, K);
      if (std::any_of(partial.samples.begin(), partial.samples.end(), [](const auto& sample) {
            return sample.kind == SurfacePixelChange::CLEARED_FREE_SPACE &&
                   sample.point_map_m.head(2).norm() < 1e-8;
          })) throw std::runtime_error("One deep ray bypassed the patch clearance margin");
      cv::Mat grazing = cv::Mat::zeros(ref_wall.size(), CV_32F);
      for (int u = 79; u <= 81; ++u) {
        grazing(cv::Rect(u, 59, 1, 3)).setTo(1.0f + (u - 80) * 0.05f);
      }
      const auto slanted = evaluate_depth_projection_change(grazing, T_cam0, ref_wall, T_cam0, K);
      if (slanted.valid_projected_pixels != 1 || slanted.cleared_free_space_pixels) {
        throw std::runtime_error("Grazing surface voted for removal");
      }
      cv::Mat far_wall(120, 160, CV_32F, cv::Scalar(5.4f));
      cv::Mat open_ray(120, 160, CV_32F, cv::Scalar(6.0f));
      if (evaluate_depth_projection_change(far_wall, T_cam0, open_ray, T_cam0, K)
              .cleared_free_space_pixels) {
        throw std::runtime_error("Far sentinel gave clearance beyond sensor range");
      }

      // 2) Systematic full-frame bias (+0.30 m across whole image) must be flagged & rejected!
      cv::Mat biased = ref_wall + 0.30f;
      const auto bias_rep = evaluate_depth_projection_change(ref_wall, T_cam0, biased, T_cam0, K);
      if (!bias_rep.systematic_bias_suspected) {
        throw std::runtime_error("Failed to flag full-frame systematic extrinsic/localization bias");
      }

      MapChangeAggregator agg;
      if (agg.ingest_observation("2026-12-17", 1, v1.map_version, 0, T_cam0, bias_rep)) {
        throw std::runtime_error("Aggregator accepted systematically biased frame");
      }

      // Temporary pedestrian on Day 1 only, gone on Day 2 -> must NOT bake into confirmed changes!
      agg.ingest_observation("2026-12-17", 1, v1.map_version, 0, T_cam0, occ_rep);
      const auto day2_clean = evaluate_depth_projection_change(ref_wall, T_cam0, ref_wall, T_cam0, K);
      Eigen::Isometry3d T_cam_shift = Eigen::Isometry3d::Identity();
      T_cam_shift.translation().x() = 0.45;
      agg.ingest_observation("2026-12-18", 2, v1.map_version, 0, T_cam_shift,
                             evaluate_depth_projection_change(ref_wall, T_cam0, ref_wall, T_cam0, K));
      if (!agg.confirmed_changes().empty()) {
        throw std::runtime_error("Temporary single-day occlusion was falsely confirmed");
      }

      // 3) Cabinet permanently removed (background wall at 3.5 m now visible behind z = 2.0 m):
      // High-rate duplicate frames from identical pose on Day 1 AND identical stationary pose on Day 2
      // (zero baseline/angle difference across days: [P2-1]) must NOT satisfy distinct_views >= 2!
      cv::Mat cabinet_removed(120, 160, CV_32F, cv::Scalar(3.5f));
      MapChangeAggregator removal_agg;
      const auto rem_v0 = evaluate_depth_projection_change(ref_wall, T_cam0, cabinet_removed, T_cam0, K);
      removal_agg.ingest_observation("2026-12-17", 10, v1.map_version, 0, T_cam0, rem_v0);
      removal_agg.ingest_observation("2026-12-17", 10, v1.map_version, 0, T_cam0, rem_v0);  // 30fps dup
      removal_agg.ingest_observation("2026-12-18", 15, v1.map_version, 0, T_cam0, rem_v0);  // Day 2 same pose!
      if (!removal_agg.confirmed_changes().empty()) {
        throw std::runtime_error("Zero-parallax observations from identical viewpoint falsely passed distinct_views >= 2");
      }

      // Observe from a second viewpoint (+0.45 m lateral) on Day 2 (session 20) -> now confirmed!
      cv::Mat cabinet_removed_v1(120, 160, CV_32F, cv::Scalar(3.5f));
      const auto rem_v1 =
          evaluate_depth_projection_change(ref_wall, T_cam0, cabinet_removed_v1, T_cam_shift, K);
      removal_agg.ingest_observation("2026-12-18", 20, v1.map_version, 0, T_cam_shift, rem_v1);
      const auto confirmed = removal_agg.confirmed_changes();
      if (confirmed.empty() || confirmed[0].kind != ConfirmedChangeKind::REMOVED_SURFACE) {
        throw std::runtime_error("Persistent multi-day multi-view cabinet removal was not confirmed");
      }

      KeyframeStore observations;
      observations.insert(1, T_cam0, color, ref_wall, labels);
      observations.insert(2, T_cam0, color, temp_occ, labels);
      const auto archived_wall = observations.frames()[0]->depth_m();
      auto old_wall = *observations.frames()[0];
      auto reviewed_wall = old_wall;
      auto pedestrian = *observations.frames()[1];
      MapKeyframeRecord ref;
      ref.depth_lowres_m = ref_wall;
      const auto base = v1.calibration.T_base_camera.inverse();
      ref.T_map_base = base;
      if (!mask_revision_depth(old_wall, base, v1.calibration, confirmed) ||
          old_wall.depth_m().at<float>(60, 80) != 0 ||
          old_wall.depth_m().at<float>(5, 5) != archived_wall.at<float>(5, 5) ||
          !mask_revision_depth(reviewed_wall, base, v1.calibration, confirmed, &ref) ||
          reviewed_wall.depth_m().at<float>(60, 80) != 0 ||
          reviewed_wall.depth_m().at<float>(5, 5) != archived_wall.at<float>(5, 5) ||
          observations.frames()[0]->depth_m().at<float>(60, 80) != 2.0f ||
          !mask_revision_depth(pedestrian, base, v1.calibration, {}, &ref) ||
          pedestrian.depth_m().at<float>(60, 65) != 0) {
        throw std::runtime_error("Revision must exclude removed and transient surfaces without changing source frames");
      }

      ref.depth_lowres_m = ref_wall.clone();
      ref.depth_lowres_m.col(80).setTo(3.5f);
      auto edge_frame = *observations.frames()[0];
      if (mask_revision_depth(edge_frame, base, v1.calibration, {}, &ref)) {
        throw std::runtime_error("A one-pixel disocclusion masked a static edge");
      }
      ConfirmedVoxelChange removed, added;
      removed.voxel = {0, 0, 8};
      added.voxel = {-1, 0, 8};
      added.kind = ConfirmedChangeKind::ADDED_STRUCTURE;
      if (!mask_revision_depth(edge_frame, base, v1.calibration, {removed, added}) ||
          edge_frame.depth_m().at<float>(60, 94) != 0 ||
          edge_frame.depth_m().at<float>(60, 78) == 0 ||
          edge_frame.depth_m().at<float>(60, 62) == 0) {
        throw std::runtime_error("Invalid removal band or added surface was erased");
      }
      // 同一行放置近处前景、盒后背景和两组远射线。前一组应被遮住，后一组必须仍能解码为 7 m 和无穷远。
      // 同时检查实际深度值和位图顺序，单看 PNG 中的远射线标记无法发现附加数据错位。
      cv::Mat backdrop(120, 160, CV_32F, cv::Scalar(4.f));
      backdrop.at<float>(60, 80) = 1.f;
      backdrop.at<float>(60, 81) = 8.f;
      backdrop.at<float>(60, 82) = std::numeric_limits<float>::infinity();
      backdrop.at<float>(60, 130) = 7.f;
      backdrop.at<float>(60, 131) = std::numeric_limits<float>::infinity();
      KeyframeStore blocked;
      blocked.insert(1, base, color, backdrop, labels);
      auto archived = *blocked.frames().front();
      auto reviewed = archived;
      added.voxel = {0, 0, 8};
      added.center_map_m = {0.125, 0.125, 2.125};
      if (!mask_revision_depth(archived, base, v1.calibration, {added})) {
        throw std::runtime_error("Added cell failed to occlude historical background");
      }
      cv::Mat rgb_out, metric, labels_out;
      archived.decode(rgb_out, metric, labels_out);
      if (metric.at<float>(60, 80) != 1 || metric.at<float>(60, 81) != 0 ||
          metric.at<float>(60, 82) != 0 || metric.at<float>(60, 85) != 0 ||
          metric.at<float>(60, 130) != 7 || !std::isinf(metric.at<float>(60, 131)) ||
          metric.at<float>(20, 20) != 4) {
        throw std::runtime_error("Added-cell mask corrupted visible geometry or far rays");
      }
      ref.depth_lowres_m = backdrop;
      if (mask_revision_depth(reviewed, base, v1.calibration, {added}, &ref)) {
        throw std::runtime_error("Historical occlusion mask applied to a reviewed frame");
      }

      observations.insert(3, T_cam0, color, far_wall, labels);
      auto far_frame = *observations.frames().back();
      ref.depth_lowres_m = open_ray;
      if (mask_revision_depth(far_frame, base, v1.calibration, {}, &ref)) {
        throw std::runtime_error("Open-ray sentinel caused an unconfirmed foreground mask");
      }

      // 4) Rigid vs non-rigid coordinate migration verification + candidate MapPackage publish & rollback.
      Eigen::Isometry3d T_true = Eigen::Isometry3d::Identity();
      T_true.translation() = Eigen::Vector3d(0.10, -0.05, 0.0);
      std::vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>> ctrl = {
          {{0.0, 0.0, 0.0}, T_true * Eigen::Vector3d(0.0, 0.0, 0.0)},
          {{4.0, 0.0, 0.0}, T_true * Eigen::Vector3d(4.0, 0.0, 0.0)},
          {{0.0, 3.0, 0.0}, T_true * Eigen::Vector3d(0.0, 3.0, 0.0)},
          {{2.0, 2.0, 0.5}, T_true * Eigen::Vector3d(2.0, 2.0, 0.5)},
      };
      const auto rigid_ok = estimate_rigid_map_alignment(
          ctrl, {{{1.5, 1.0, 0.0}, T_true * Eigen::Vector3d(1.5, 1.0, 0.0)}}, 0.12);
      if (!rigid_ok.valid || rigid_ok.requires_zone_review ||
          (rigid_ok.T_new_old.translation() - T_true.translation()).norm() > 1e-6) {
        throw std::runtime_error("Rigid control-point alignment failed");
      }
      const auto warped_holdout = estimate_rigid_map_alignment(
          ctrl, {{{1.5, 1.0, 0.0}, T_true * Eigen::Vector3d(1.5, 1.0, 0.0) + Eigen::Vector3d(0.35, 0, 0)}},
          0.12);
      if (!warped_holdout.requires_zone_review) {
        throw std::runtime_error("Non-rigid holdout deformation failed to trigger zone review");
      }

      auto base_for_rev = v1;
      base_for_rev.keyframes[0].T_map_base =
          v1.calibration.T_base_camera.inverse();  // Place ref cam at map origin for direct overlap
      base_for_rev.keyframes[0].depth_lowres_m = ref_wall.clone();
      const auto candidate_v3 = build_candidate_map_revision(
          base_for_rev, "F1_20261218_v3", confirmed, {}, Eigen::Isometry3d::Identity(), 0.36);
      if (candidate_v3.parent_version != v1.map_version ||
          candidate_v3.keyframes[0].depth_lowres_m.at<float>(60, 80) <= 2.5f) {
        throw std::runtime_error("Candidate revision failed to clear confirmed-removed cabinet surface");
      }
      // 构造两个重融组和一个视觉记录。ID 为 42 的组只参与重融，落盘后仍应能按原 ID 找到。
      // 重新加载时还要保留第二组的会话号，供下一次修订识别重复曝光。
      auto compact = candidate_v3;
      compact.map_version = "compact";
      auto first_archive = std::make_shared<CompressedKeyframe>(archived);
      auto second_archive = std::make_shared<CompressedKeyframe>(reviewed);
      second_archive->stamp_ns = rec.stamp_ns;
      compact.fusion_order = {{42, first_archive->stamp_ns, base},
                              {rec.keyframe_id, rec.stamp_ns, base, 99}};
      const auto compact_dir = stage_map_package(pkg_root, compact, 0.36, {first_archive, second_archive});
      const auto roundtrip = load_map_package_dir(compact_dir);
      if (roundtrip.keyframes.size() != 1 || roundtrip.fusion_order.size() != 2 ||
          roundtrip.fusion_order.back().session_id != 99 ||
          CompressedKeyframe::read(compact_dir / "keyframes/42.cbor")->stamp_ns != 1) {
        throw std::runtime_error("Fusion order and compact visual index did not round-trip");
      }
      stage_map_package(pkg_root, candidate_v3, 0.36);
      if (load_active_map_package(pkg_root).map_version != v1.map_version) {
        throw std::runtime_error("Staging modified active_version.json");
      }
      activate_map_package(pkg_root, candidate_v3.map_version);
      if (load_active_map_package(pkg_root, v1.calibration, 0.36).map_version != "F1_20261218_v3") {
        throw std::runtime_error("Cold-switch publish to candidate_v3 failed");
      }
      if (rollback_map_package(pkg_root, v1.calibration, 0.36).map_version != v1.map_version) {
        throw std::runtime_error("Rollback from candidate_v3 to parent v1 failed");
      }
    }
    fs::remove_all(pkg_root);
  }
  std::cout << "Covariance, depth/far-ray conflict, MONO16, incremental TSDF, 15 cm deformation and MapPackage passed\n";
}
