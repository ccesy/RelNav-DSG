// SPDX-License-Identifier: GPL-3.0-or-later
#include "core/VioManager.h"
#include "state/Propagator.h"
#include "state/State.h"
#include "track/TrackBase.h"
#include "utils/sensor_data.h"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <unordered_map>

namespace fs = std::filesystem;

// Read protected tracker diagnostics without changing the pinned estimator.
class Replay : public ov_msckf::VioManager {
 public:
  using VioManager::VioManager;

  void log_frame(double stamp, bool processed, std::ostream& log) {
    log << stamp << ',' << processed << ',' << initialized();
    if (!processed) {
      log << ",,,,,,,,,,,,,,,,\n";
      return;
    }
    auto ids = trackFEATS->get_last_ids();
    auto points = trackFEATS->get_last_obs();
    std::unordered_map<size_t, float> right;
    for (size_t k = 0; k < ids[1].size(); ++k) right[ids[1][k]] = points[1][k].pt.x;
    std::unordered_map<size_t, int> ages;
    int stereo = 0;
    double disparity = 0, age = 0;
    for (size_t k = 0; k < ids[0].size(); ++k) {
      const auto id = ids[0][k];
      age += ages[id] = lifetime_[id] + 1;
      const auto match = right.find(id);
      if (match != right.end()) {
        ++stereo;
        disparity += points[0][k].pt.x - match->second;
      }
    }
    lifetime_.swap(ages);
    log << ',' << ids[0].size() << ',' << stereo << ',' << age / std::max<size_t>(1, ids[0].size())
        << ',' << disparity / std::max(1, stereo) << ',' << (timelastupdate == stamp)
        << ',' << (last_velocity_window_end_ == stamp) << ',' << params.calib_camimu_dt;
    if (initialized()) {
      for (const auto& v : {state->_imu->vel(), state->_imu->bias_g(), state->_imu->bias_a()})
        log << ',' << v.x() << ',' << v.y() << ',' << v.z();
    } else {
      log << ",,,,,,,,,";
    }
    log << '\n';
  }

  void write_prediction(double t, std::ostream& trajectory, std::ostream& covariance) {
    Eigen::Matrix<double, 13, 1> x;
    Eigen::Matrix<double, 12, 12> P;
    if (!initialized() || !propagator->predict_from_snapshot(t, x, P)) return;
    if (!x.allFinite() || !P.allFinite() || P.diagonal().head<6>().minCoeff() < 0)
      throw std::runtime_error("invalid propagated state at " + std::to_string(t));

    // Same Go2 IMU lever arm and [position, orientation] marginal as ROS2Visualizer.
    const Eigen::Vector3d lever(0.327, 0., 0.055);
    const Eigen::Quaterniond q = Eigen::Quaterniond(x[3], x[0], x[1], x[2]).normalized();
    const Eigen::Vector3d p = x.segment<3>(4) - q * lever;
    trajectory << t << ' ' << p.transpose() << ' ' << q.coeffs().transpose() << '\n';
    Eigen::Matrix<double, 6, 6> J;
    const auto R = q.toRotationMatrix();
    J << R * ov_core::skew_x(lever), Eigen::Matrix3d::Identity(), R, Eigen::Matrix3d::Zero();
    const Eigen::Matrix<double, 6, 6> cov = J * P.topLeftCorner<6, 6>() * J.transpose();
    // Existing raw_vio_cov.bin format: seconds followed by 21 upper-triangle doubles.
    double row[22] = {t};
    int k = 1;
    for (int i = 0; i < 6; ++i)
      for (int j = i; j < 6; ++j) row[k++] = cov(i, j);
    covariance.write(reinterpret_cast<const char*>(row), sizeof(row));
  }

 private:
  std::unordered_map<size_t, int> lifetime_;
};

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "usage: replay_openvins go2_openvins.yaml recording output\n";
    return 2;
  }
  auto parser = std::make_shared<ov_core::YamlParser>(argv[1]);
  ov_core::Printer::setPrintLevel("WARNING");
  ov_msckf::VioManagerOptions options;
  options.print_and_load(parser);
  if (!parser->successful() || !options.continuous_vio() || !options.use_stereo)
    throw std::runtime_error("expected Go2 continuous stereo configuration");
  Replay vio(options);
  const fs::path input(argv[2]), output(argv[3]);
  std::ifstream frames(input / "frames.txt"), imu(input / "imu.txt");
  std::ifstream left(input / "left.bin", std::ios::binary), right(input / "right.bin", std::ios::binary);
  if (!frames || !imu || !left || !right) throw std::runtime_error("missing stereo or IMU input");
  if (fs::exists(output) && fs::equivalent(input, output))
    throw std::invalid_argument("replay output would overwrite the recording");
  fs::create_directories(output);
  std::ofstream trajectory(output / "raw_vio.txt"), log(output / "tracking.csv");
  std::ofstream covariance(output / "raw_vio_cov.bin", std::ios::binary);
  for (auto* file : {&trajectory, &log, &covariance}) file->exceptions(std::ios::failbit | std::ios::badbit);
  trajectory << std::setprecision(17);
  log << std::setprecision(17)
      << "t,processed,initialized,left,stereo,mean_age_frames,mean_disparity_px,visual_update,zupt,dt_cam_imu_s,"
         "imu_vx_odom,imu_vy_odom,imu_vz_odom,bgx,bgy,bgz,bax,bay,baz\n";

  ov_core::CameraData pair;
  pair.sensor_ids = {0, 1};
  for (int id : pair.sensor_ids) {
    const auto& cam = options.camera_intrinsics.at(id);
    pair.masks.emplace_back(cv::Mat::zeros(cam->h(), cam->w(), CV_8UC1));
  }
  ov_core::ImuData sample;
  sample.timestamp = -std::numeric_limits<double>::infinity();
  double previous = sample.timestamp;
  double last_frame = previous;
  auto feed_imu = [&] {
    if (imu.peek() == EOF) return false;
    const double last_imu = sample.timestamp;
    if (!(imu >> sample.timestamp >> sample.am.x() >> sample.am.y() >> sample.am.z()
              >> sample.wm.x() >> sample.wm.y() >> sample.wm.z()))
      throw std::runtime_error("malformed IMU row");
    if (!(sample.timestamp > last_imu)) throw std::runtime_error("non-monotonic IMU timestamps");
    imu >> std::ws;
    vio.feed_measurement_imu(sample);
    vio.write_prediction(sample.timestamp, trajectory, covariance);
    return true;
  };
  while (frames >> pair.timestamp) {
    if (!(pair.timestamp > last_frame)) throw std::runtime_error("non-monotonic frame timestamps");
    last_frame = pair.timestamp;
    pair.images.clear();
    for (auto* file : {&left, &right}) {
      cv::Mat image(pair.masks.at(pair.images.size()).size(), CV_8UC1);
      if (!file->read(reinterpret_cast<char*>(image.data), image.total()))
        throw std::runtime_error("truncated stereo recording");
      pair.images.push_back(image);
    }
    // The ROS worker releases a pair only after a strictly later IMU observation.
    const double exposure = pair.timestamp + options.calib_camimu_dt;
    while (sample.timestamp <= exposure && feed_imu()) {}
    const bool process = sample.timestamp > exposure && pair.timestamp >= previous + 1. / options.track_frequency;
    if (process) {
      vio.feed_measurement_camera(pair);
      previous = pair.timestamp;
    }
    vio.log_frame(pair.timestamp, process, log);
  }
  if (!frames.eof() || left.peek() != EOF || right.peek() != EOF)
    throw std::runtime_error("frame count or timestamp mismatch");
  while (feed_imu()) {}
  if (!std::isfinite(last_frame) || !std::isfinite(sample.timestamp))
    throw std::runtime_error("empty stereo or IMU input");
  trajectory.close();
  log.close();
  covariance.close();
}
