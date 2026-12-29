// SPDX-License-Identifier: GPL-3.0-or-later
#include "StationaryDetector.h"

#include "feat/Feature.h"
#include "feat/FeatureDatabase.h"
#include "state/Propagator.h"
#include "state/State.h"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ov_msckf {
namespace {
// Go2 simulation profile: 15 Hz images and 500 Hz IMU. Entry needs an uninterrupted
// quiet window. Motion or loss of support removes the constraint immediately.
constexpr double kWindowS = 0.5;
constexpr double kMaxCameraGapS = 0.1;
constexpr double kMaxImuGapS = 0.003;
constexpr double kMaxGyroRadS = 0.006;
constexpr double kMaxAccelDeviationMS2 = 0.06;
constexpr double kSlowSpeedMS = 0.05;
constexpr size_t kMinTracks = 4;
} // namespace

StationaryDetector::StationaryDetector(const State &state, double gravity, double flow_limit_px, double accel_noise_density)
    : gravity_(gravity), flow_limit_px_(flow_limit_px), offset_s_(state._calib_dt_CAMtoIMU->value()(0)),
      accel_noise_density_(accel_noise_density) {
  const auto &left = state._calib_IMUtoCAM.at(0);
  const auto &right = state._calib_IMUtoCAM.at(1);
  const Eigen::Vector3d separation = left->pos() - right->pos();
  baseline_m_ = separation.x();
  lever_m_ = std::max(left->pos().norm(), right->pos().norm());
  focal_px_ = state._cam_intrinsics_cameras.at(0)->get_value().block<2, 1>(0, 0);
  if (!left->Rot().isApprox(right->Rot()) || separation.tail<2>().norm() > 1e-9 || !(baseline_m_ > 0) ||
      !focal_px_.isApprox(state._cam_intrinsics_cameras.at(1)->get_value().block<2, 1>(0, 0)) ||
      !std::isfinite(flow_limit_px_) || flow_limit_px_ <= 0 || !std::isfinite(offset_s_) ||
      !std::isfinite(accel_noise_density_) || accel_noise_density_ <= 0)
    throw std::invalid_argument("stationarity requires rectified horizontal stereo and a positive pixel limit");
}

double StationaryDetector::oldest_imu_time(double camera_time, double oldest_clone) const {
  // A denser clone window must not evict the leading samples of the next decision.
  return std::min(camera_time - kWindowS - kMaxCameraGapS, oldest_clone) + offset_s_;
}

const char *StationaryDetector::name(Motion motion) {
  if (motion == Motion::Stationary) return "stationary";
  if (motion == Motion::Moving) return "moving";
  return "unknown";
}

StationaryDetector::Decision StationaryDetector::observe(double stamp, ov_core::FeatureDatabase &db, Propagator &propagator) {
  Decision result;
  result.end = result.start = stamp;
  if (!history_.empty() && (stamp <= history_.back().stamp || stamp - history_.back().stamp > kMaxCameraGapS)) {
    history_.clear();
    result.reason = "camera_gap";
  }
  Frame current{stamp, {}};
  for (const auto &feature : db.features_containing(stamp, false, true)) {
    const auto &times = feature->timestamps;
    if (!times.count(0) || !times.count(1) || times.at(0).empty() || times.at(1).empty() ||
        times.at(0).back() != stamp || times.at(1).back() != stamp)
      continue;
    const auto &l = feature->uvs_norm.at(0).back();
    const auto &r = feature->uvs_norm.at(1).back();
    // Use undistorted rays. The 2 px minimum disparity is a candidate range criterion, separate from epipolar error.
    Eigen::Vector4d uv(l(0) * focal_px_.x(), l(1) * focal_px_.y(), r(0) * focal_px_.x(), r(1) * focal_px_.y());
    if (uv.allFinite() && uv(0) - uv(2) > 2 && std::abs(uv(1) - uv(3)) <= 2)
      current.stereo.emplace(feature->featid, uv);
  }
  result.pairs = current.stereo.size();
  if (result.pairs < kMinTracks) {
    history_.clear();
    result.reason = "insufficient_stereo";
    return result;
  }
  history_.push_back(std::move(current));
  while (history_.size() > 1 && stamp - history_[1].stamp >= kWindowS)
    history_.pop_front();
  const auto &first = history_.front();
  result.start = first.stamp;
  const double duration = stamp - first.stamp;
  if (duration < kWindowS) return result;

  // A common ID must survive in both eyes at every intervening camera time.
  std::vector<double> disparities;
  std::vector<Eigen::Vector4d> anchors;
  std::vector<double> flow2(history_.size(), 0);
  double radius = 0;
  for (const auto &entry : first.stereo) {
    if (!std::all_of(history_.begin(), history_.end(), [&](const Frame &frame) { return frame.stereo.count(entry.first); }))
      continue;
    ++result.tracks;
    const auto &uv = entry.second;
    double disparity = uv(0) - uv(2);
    for (size_t j = 1; j < history_.size(); ++j) {
      const auto &obs = history_[j].stereo.at(entry.first);
      for (int eye : {0, 2})
        radius = std::max(radius, obs.segment<2>(eye).cwiseQuotient(focal_px_).norm());
      flow2[j] += (obs - uv).squaredNorm();
      disparity = std::min(disparity, obs(0) - obs(2));
    }
    disparities.push_back(disparity);
    anchors.push_back(uv);
  }
  if (result.tracks < kMinTracks) {
    result.reason = "insufficient_tracks";
    return result;
  }
  result.flow_px = std::sqrt(*std::max_element(flow2.begin(), flow2.end()) / (2.0 * result.tracks));
  // Cap the leverage of repeated-texture matches at the lower median, before
  // squaring. Reserve one pixel of disparity (half a pixel per rectified eye).
  auto sorted = disparities;
  const auto middle = sorted.begin() + (sorted.size() - 1) / 2;
  std::nth_element(sorted.begin(), middle, sorted.end());
  Eigen::Matrix3d info = Eigen::Matrix3d::Zero();
  double max_sensitivity = 0;
  for (size_t i = 0; i < anchors.size(); ++i) {
    const double inv_z = (std::min(disparities[i], *middle) - 1.) / (focal_px_.x() * baseline_m_);
    for (int eye : {0, 2}) {
      const Eigen::Vector2d uv = anchors[i].segment<2>(eye);
      radius = std::max(radius, uv.cwiseQuotient(focal_px_).norm());
      Eigen::Matrix<double, 2, 3> J;
      J << focal_px_.x(), 0, -uv.x(), 0, focal_px_.y(), -uv.y();
      // Exact perspective denominator is Z - tz. Use the receding case.
      const double scale = inv_z / (1 + (kSlowSpeedMS + lever_m_ * kMaxGyroRadS) * duration * inv_z);
      max_sensitivity = std::max(max_sensitivity, scale * J.norm());
      info.noalias() += scale * scale * J.transpose() * J;
    }
  }
  result.sensitivity_px_m = std::sqrt(std::max(0.0, info.selfadjointView<Eigen::Upper>().eigenvalues().minCoeff()) /
                                      (2 * result.tracks));

  const double begin = first.stamp + offset_s_, end = stamp + offset_s_;
  const auto samples = propagator.imu_window(begin, end);
  result.samples = samples.size();
  if (samples.empty()) {
    result.reason = "no_imu";
    return result;
  }
  result.imu_start = samples.front().timestamp;
  result.imu_end = samples.back().timestamp;
  double previous = begin;
  Eigen::Vector3d mean = Eigen::Vector3d::Zero();
  for (const auto &sample : samples) {
    if (sample.timestamp - previous > kMaxImuGapS || !sample.am.allFinite() || !sample.wm.allFinite()) {
      result.reason = "invalid_imu";
      return result;
    }
    mean += sample.am;
    previous = sample.timestamp;
    result.gyro_peak_rad_s = std::max(result.gyro_peak_rad_s, sample.wm.norm());
  }
  if (end - previous > kMaxImuGapS) {
    result.reason = "imu_gap";
    return result;
  }
  mean /= samples.size();
  result.accel_peak_m_s2 = std::abs(mean.norm() - gravity_);
  for (const auto &sample : samples)
    result.accel_peak_m_s2 = std::max(result.accel_peak_m_s2, (sample.am - mean).norm());

  // A small acceleration step can pass the sample-peak test once the window
  // mean shifts. Compare endpoint means over one camera interval (white IMU noise).
  const size_t count = samples.size() / (history_.size() - 1);
  if (!count) {
    result.reason = "insufficient_imu";
    return result;
  }
  Eigen::Vector3d change = Eigen::Vector3d::Zero();
  for (size_t j = 0; j < count; ++j)
    change += samples[samples.size() - count + j].am - samples[j].am;
  result.accel_change_m_s2 = change.norm() / count;
  const double sigma_change = accel_noise_density_ * std::sqrt(2 * samples.size() / (duration * count));
  result.motion = Motion::Moving;
  if (result.gyro_peak_rad_s > kMaxGyroRadS)
    result.reason = "rotation";
  else if (result.accel_peak_m_s2 > kMaxAccelDeviationMS2 || result.accel_change_m_s2 > 6 * sigma_change)
    result.reason = "acceleration";
  else if (result.flow_px >= flow_limit_px_)
    result.reason = "flow";
  else {
    // A ray at angle beta moves by at most f*(tan(beta+theta)-tan(beta)).
    // Use the measured angular path bound and the worst field angle in this
    // window. No assumed attitude, direction of rotation or estimated velocity.
    const double theta = result.gyro_peak_rad_s * duration;
    result.rotation_bound_px = focal_px_.maxCoeff() * (std::tan(std::atan(radius) + theta) - radius);
    const double translation_px = result.sensitivity_px_m * duration * kSlowSpeedMS - max_sensitivity * lever_m_ * theta;
    result.motion = Motion::Unknown;
    if (translation_px <= flow_limit_px_ + .5 + result.rotation_bound_px)
      result.reason = "weak_geometry";
    else if (result.flow_px + result.rotation_bound_px >= flow_limit_px_)
      result.reason = "rotation_ambiguity";
    else {
      result.motion = Motion::Stationary;
      result.reason = "quiet_window";
    }
  }
  return result;
}
} // namespace ov_msckf
