#include "dsg_reasoner_bridge/dense_loop_verifier.hpp"
#include "dsg_reasoner_bridge/global_tsdf_dsg_rebuilder.hpp"
#include "dsg_reasoner_bridge/odom_covariance_adapter.hpp"

#include <spark_dsg/mesh.h>
#include <iostream>

using namespace dsg_reasoner_bridge;

int main(int, char** argv) {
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

  KeyframeStore store;
  cv::Mat color(depth.size(), CV_8UC3, cv::Scalar(240, 10, 20));
  cv::Mat labels(depth.size(), CV_16U, cv::Scalar(513));
  store.insert(1000000000, pose, color, depth, labels);
  cv::Mat decoded_color, decoded_depth, decoded_labels;
  store.frames()[0]->decode(decoded_color, decoded_depth, decoded_labels);
  if (decoded_labels.type() != CV_16UC1 || cv::countNonZero(decoded_labels != labels) ||
      cv::norm(decoded_depth, depth, cv::NORM_INF) > 0.000251 ||
      decoded_color.at<cv::Vec3b>(0, 0)[0] < 230) throw std::runtime_error("Keyframe codec");

  // Open far corridor (>= 5.5 m) encoded in KeyframeStore must catch near-wall free-space penetration.
  cv::Mat open_corridor = depth.clone();
  open_corridor(cv::Rect(40, 30, 80, 60)).setTo(8.0f);
  store.insert(2000000000, pose, color, open_corridor, labels);
  const auto far_conflict = verify_dense_loop(store.frames()[1]->depth_m(), depth, K, pose, pose);
  if (far_conflict.accepted || far_conflict.occlusion < 0.20) {
    throw std::runtime_error("Failed to detect near-wall penetration into >=5.5m open vista");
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
  std::cout << "Covariance, depth/far-ray conflict, MONO16, incremental TSDF and 15 cm deformation passed\n";
}
