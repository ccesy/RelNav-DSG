// SPDX-License-Identifier: GPL-3.0-or-later
#include "cam/CamRadtan.h"
#include "feat/FeatureDatabase.h"
#include "state/Propagator.h"
#include "state/State.h"
#include "state/StateHelper.h"
#include "update/StationaryDetector.h"
#include "update/UpdaterZeroVelocity.h"

#include <Eigen/Cholesky>
#include <cstring>
#include <iostream>
#include <stdexcept>

using namespace ov_msckf;

namespace {
void require(bool ok, const char *message) {
  if (!ok) throw std::runtime_error(message);
}

std::shared_ptr<State> make_state() {
  StateOptions options;
  options.num_cameras = 2;
  auto state = std::make_shared<State>(options);
  for (int eye : {0, 1}) {
    auto camera = std::make_shared<ov_core::CamRadtan>(424, 240);
    Eigen::VectorXd k(8);
    k << 223.4, 223.4, 212., 120., 0., 0., 0., 0.;
    camera->set_value(k);
    state->_cam_intrinsics_cameras[eye] = camera;
    Eigen::VectorXd pose(7);
    pose << 0, 0, 0, 1, eye == 0 ? .025 : -.025, 0, 0;
    state->_calib_IMUtoCAM.at(eye)->set_value(pose);
  }
  state->_timestamp = 1.0;
  return state;
}

ov_core::ImuData imu(double t) {
  ov_core::ImuData m;
  m.timestamp = t;
  m.am << 0, 0, 9.81;
  m.wm.setZero();
  return m;
}

void test_snapshot() {
  auto state = make_state();
  state->_calib_dt_CAMtoIMU->set_value(Eigen::VectorXd::Constant(1, .01));
  Eigen::VectorXd x = state->_imu->value();
  x(7) = 0.5;
  state->_imu->set_value(x);
  Propagator prop(NoiseManager{}, 9.81);
  Eigen::Matrix<double, 13, 1> output;
  Eigen::Matrix<double, 12, 12> covariance;
  for (int i = 0; i <= 50; ++i) prop.feed_imu(imu(1.0 + i * .002));
  require(!prop.predict_from_snapshot(1.02, output, covariance), "publication before first snapshot");
  prop.publish_fast_snapshot(state);
  x(4) = 123; // a later camera update cannot leak into the published copy
  state->_imu->set_value(x);
  require(prop.predict_from_snapshot(1.02, output, covariance), "first prediction");
  require(std::abs(output(4) - .005) < 1e-12 && covariance.allFinite(), "camera offset must be applied once");
  require(!prop.predict_from_snapshot(1.02, output, covariance), "duplicate timestamp");
  require(!prop.predict_from_snapshot(1.01, output, covariance), "timestamp regression");
  require(prop.predict_from_snapshot(1.04, output, covariance) && std::abs(output(4) - .015) < 1e-12, "cache time drift");
  state->_timestamp = 1.04;
  prop.publish_fast_snapshot(state);
  require(prop.predict_from_snapshot(1.06, output, covariance) && std::abs(output(4) - 123.005) < 1e-12, "stale posterior");
  require(!prop.predict_from_snapshot(1.12, output, covariance), "extrapolated beyond last IMU");
  std::cout << "snapshot: no premature state, offset=0.010, first dx=0.005, second dx=0.015, posterior refreshed\n";
}

void test_retention() {
  for (double offset : {-.011, .011}) {
    auto state = make_state();
    state->_calib_dt_CAMtoIMU->set_value(Eigen::VectorXd::Constant(1, offset));
    StationaryDetector detector(*state, 9.81, .5, .0004472135955);
    Propagator prop(NoiseManager{}, 9.81);
    const double empty = detector.oldest_imu_time(1., state->margtimestep());
    require(std::abs(empty - (.4 + offset)) < 1e-12, "empty clone table discarded IMU history");
    require(std::abs(detector.oldest_imu_time(2., 1.) - (1. + offset)) < 1e-12, "older clone lost");
    // 30 Hz camera, 11 clones, 500 Hz IMU. Exercise actual buffer cleanup.
    for (int k = 0; k < 1500; ++k) {
      double t = 1. + .002 * k;
      double camera = std::floor((t - offset) * 30) / 30;
      prop.feed_imu(imu(t), detector.oldest_imu_time(camera, camera - 10. / 30));
    }
    const auto samples = prop.imu_window(3.3 + offset, 3.9 + offset);
    require(samples.size() == 300, "high-rate camera cropped detection support");
    std::cout << "retention offset=" << offset << " samples=" << samples.size() << " empty=" << empty << "\n";
  }
}

StationaryDetector::Decision classify(const std::string &scenario) {
  auto state = make_state();
  StationaryDetector detector(*state, 9.81, .5, .0004472135955);
  Propagator prop(NoiseManager{}, 9.81);
  ov_core::FeatureDatabase db;
  for (int j = 0; j <= 300; ++j) {
    if (scenario == "imu_gap" && j == 220) continue;
    auto m = imu(1.0 + .002 * j);
    if (scenario == "turn") m.wm.z() = .03;
    if (scenario == "start" && j >= 263) m.am.x() = .25;
    prop.feed_imu(m);
  }
  StationaryDetector::Decision result;
  for (int j = 0; j <= 8; ++j) {
    if (scenario == "camera_gap" && j == 7) continue;
    const double t = 1.0 + .066 * j;
    for (int i = 0; i < 12; ++i) {
      if (scenario == "wall" && j == 8) break;
      const float shift = scenario == "slide" ? .05 * .066 * j * 223.4 / 2.0 : 0;
      const float u = (scenario == "cluster" ? 200 + i : 48 + 100 * (i % 4)) + shift;
      const float v = scenario == "cluster" ? 120 : 40 + 75 * (i / 4);
      const size_t id = scenario == "new_ids" ? 100 * j + i : i;
      db.update_feature(id, t, 0, u, v, (u - 212) / 223.4, (v - 120) / 223.4);
      const float r = u - 223.4 * .05 / 2;
      if (scenario != "mono") db.update_feature(id, t, 1, r, v, (r - 212) / 223.4, (v - 120) / 223.4);
    }
    result = detector.observe(t, db, prop);
    if (j < 8) require(result.motion != StationaryDetector::Motion::Stationary, "premature stationary");
  }
  std::cout << scenario << " " << StationaryDetector::name(result.motion) << " " << result.reason << " tracks=" << result.tracks
            << " flow=" << result.flow_px << " sensitivity=" << result.sensitivity_px_m << "\n";
  return result;
}

void test_repeat_budget() {
  const auto d = classify("still");
  constexpr double c = .0011393570540236637 * .0011393570540236637;
  constexpr double sigma = .0035, R = sigma * sigma, accel = .0004472135955;
  const double last = d.start - .066, Q = accel * accel * (d.end - last);
  const double cap = c + c * c / Q;
  const auto identical = [](const Eigen::MatrixXd &a, const Eigen::MatrixXd &b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
  };
  auto check = [&](const char *label, const Eigen::Matrix3d &V, const Eigen::Matrix3d &U, Eigen::Vector3d lambda,
                   Eigen::Vector3d noise, double speed) {
    Eigen::MatrixXd P = .01 * Eigen::MatrixXd::Identity(15, 15);
    P.block<3, 3>(6, 6) = V;
    P.block<3, 3>(3, 6) = P.block<3, 3>(6, 3) = .2 * V;
    const Eigen::Vector3d v = U * Eigen::Vector3d(speed, .5 * speed, -.25 * speed);
    auto update = [&](const char *level) {
      ov_core::Printer::setPrintLevel(level);
      auto state = make_state();
      state->_timestamp = d.end;
      Eigen::VectorXd x = state->_imu->value();
      x.segment<3>(7) = v;
      state->_imu->set_value(x);
      state->_imu->set_fej(x);
      StateHelper::set_initial_covariance(state, P, {state->_imu});
      UpdaterZeroVelocity::observe_velocity(state, d, sigma, accel, last);
      return state;
    };
    auto quiet = update("INFO"), debug = update("DEBUG");
    auto post = StateHelper::get_full_covariance(debug);
    require(identical(quiet->_imu->value(), debug->_imu->value()) && identical(quiet->_imu->fej(), debug->_imu->fej()) &&
            identical(StateHelper::get_full_covariance(quiet), post) && quiet->_timestamp == debug->_timestamp,
            "innovation diagnostics changed state");
    const Eigen::Vector3d gain = lambda.cwiseQuotient(lambda + noise);
    const Eigen::Vector3d dv = -U * gain.asDiagonal() * U.transpose() * v;
    const Eigen::Matrix3d expected = U * gain.cwiseProduct(noise).asDiagonal() * U.transpose();
    const double error = (debug->_imu->vel() - v - dv).norm();
    std::cout << "budget " << label << " diagnostic_identical=1 dv_error=" << error << " dv=" << dv.norm() << std::endl;
    require(error < 1e-14 && (debug->_imu->pos() - .2 * dv).norm() < 1e-14, "directional repeat gain");
    require((post.block<3, 3>(6, 6) - expected).norm() < 1e-18, "directional repeat posterior");
  };
  const Eigen::Matrix3d I = Eigen::Matrix3d::Identity();
  const Eigen::Vector3d low(.5 * c, c - .01 * Q, c), high(c + .01 * Q, c + 1.2 * Q, 2 * c);
  check("at_or_below", low.asDiagonal(), I, low, {R, R, R}, .48);
  check("above", high.asDiagonal(), I, high, {cap, c + c * c / (1.2 * Q), R}, .001);
  Eigen::Matrix3d U;
  U << .6, -.8, 0, .8, .6, 0, 0, 0, 1;
  const Eigen::Vector3d mixed(.75 * c, c + .5 * Q, 2 * c);
  check("rotated", U * mixed.asDiagonal() * U.transpose(), U, mixed, {R, cap, R}, .48);
  // Exact eigenvalue a - (a - c) = c; the eigensolver can round it up by one ULP.
  const double a = 1.005 * c, s = std::sqrt(.5);
  Eigen::Matrix3d V;
  V << a, a - c, 0, a - c, a, 0, 0, 0, 2 * c;
  U << s, s, 0, -s, s, 0, 0, 0, 1;
  check("rotated_equal", V, U, {c, 2 * a - c, 2 * c}, {R, cap, R}, .48);
}

void test_update() {
  auto state = make_state();
  Eigen::VectorXd x = state->_imu->value();
  x(7) = .5;
  state->_imu->set_value(x);
  state->_imu->set_fej(x);
  Eigen::MatrixXd jacobian(3, 15);
  for (int j = 0; j < 15; ++j) {
    Eigen::VectorXd dx = Eigen::VectorXd::Zero(15);
    const double eps = 1e-6;
    dx(j) = eps;
    state->_imu->update(dx);
    const Eigen::Vector3d plus = state->_imu->vel();
    state->_imu->set_value(x);
    state->_imu->update(-dx);
    jacobian.col(j) = (plus - state->_imu->vel()) / (2 * eps);
    state->_imu->set_value(x);
  }
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(3, 15);
  H.middleCols(6, 3).setIdentity();
  const double jac_error = (jacobian - H).cwiseAbs().maxCoeff();
  require(jac_error < 1e-9, "velocity Jacobian");
  Eigen::MatrixXd P = .01 * Eigen::MatrixXd::Identity(15, 15);
  P(3, 6) = P(6, 3) = .0002;
  P(9, 6) = P(6, 9) = .0001;
  StateHelper::set_initial_covariance(state, P, {state->_imu});
  const double sigma = .0035;
  const Eigen::Matrix3d R = sigma * sigma * Eigen::Matrix3d::Identity();
  const Eigen::MatrixXd K = P * H.transpose() * (H * P * H.transpose() + R).inverse();
  const Eigen::VectorXd dx = -K * state->_imu->vel();
  const Eigen::MatrixXd A = Eigen::MatrixXd::Identity(15, 15) - K * H;
  const Eigen::MatrixXd expected = A * P * A.transpose() + K * R * K.transpose();
  auto decision = classify("still");
  state->_timestamp = decision.end;
  auto rejects = [&](StationaryDetector::Decision d, double noise, double accel, double last) {
    try {
      UpdaterZeroVelocity::observe_velocity(state, d, noise, accel, last);
    } catch (const std::invalid_argument &) {
      require(state->_imu->value() == x && StateHelper::get_full_covariance(state) == P, "invalid input changed state");
      return;
    }
    throw std::runtime_error("accepted invalid velocity inputs");
  };
  for (double invalid : {0., -1., double(NAN), double(INFINITY)}) {
    rejects(decision, invalid, .0004472135955, -1);
    rejects(decision, sigma, invalid, -1);
  }
  rejects(decision, sigma, .0004472135955, decision.start);
  auto invalid = decision;
  invalid.end += .002;
  rejects(invalid, sigma, .0004472135955, -1);
  invalid = decision;
  invalid.start = NAN;
  rejects(invalid, sigma, .0004472135955, -1);
  invalid = decision;
  invalid.motion = StationaryDetector::Motion::Unknown;
  rejects(invalid, sigma, .0004472135955, -1);
  std::cout << "velocity boundary: 12 invalid inputs rejected before mutation\n";
  UpdaterZeroVelocity::observe_velocity(state, decision, sigma, .0004472135955, -1.);
  auto observed = StateHelper::get_full_covariance(state);
  require((observed - expected).norm() < 1e-12 && observed.llt().info() == Eigen::Success, "inconsistent EKF covariance");
  require((state->_imu->pos() - dx.segment<3>(3)).norm() < 1e-12, "position cross gain");
  require((state->_imu->bias_g() - dx.segment<3>(9)).norm() < 1e-12, "bias cross gain");
  require((state->_imu->vel() - x.segment<3>(7) - dx.segment<3>(6)).norm() < 1e-12, "velocity gain");
  require(state->_imu->vel().norm() > 0 && state->_imu->vel().norm() < .02, "large velocity recovery");
  require(state->_imu->fej().isApprox(x), "FEJ changed");
  std::cout << "jacobian_max_error=" << jac_error << " covariance_error=" << (observed - expected).norm()
            << " speed=0.5->" << state->_imu->vel().norm() << " dx=" << state->_imu->pos().x() << "\n";
  StateHelper::augment_clone(state, Eigen::Vector3d::Zero());
  const auto cloned = StateHelper::get_full_covariance(state);
  Eigen::MatrixXd nullspace = Eigen::MatrixXd::Zero(21, 6);
  nullspace.topRows(6).setIdentity();
  nullspace.bottomRows(6) = -Eigen::MatrixXd::Identity(6, 6);
  require((cloned * nullspace).norm() == 0., "deterministic clone nullspace");
  std::cout << "full_P_after_clone_llt=" << (cloned.llt().info() == Eigen::Success)
            << " dim=" << cloned.rows() << " six_null_residual=" << (cloned * nullspace).norm()
            << " imu_llt=" << (cloned.topLeftCorner(15, 15).llt().info() == Eigen::Success) << "\n";
  require(cloned.topLeftCorner(15, 15).llt().info() == Eigen::Success, "IMU covariance after clone");

  // StaticInitializer and a deliberately overconfident prior. Check the exact
  // gain, including the case where one observation cannot recover the speed.
  for (const double variance : {1e-4, 1e-6}) {
    auto prior = make_state();
    prior->_imu->set_value(x);
    prior->_timestamp = decision.end;
    P = .01 * Eigen::MatrixXd::Identity(15, 15);
    P.block<3, 3>(6, 6) = variance * Eigen::Matrix3d::Identity();
    StateHelper::set_initial_covariance(prior, P, {prior->_imu});
    UpdaterZeroVelocity::observe_velocity(prior, decision, sigma, .0004472135955, -1.);
    const double speed = prior->_imu->vel().norm();
    require(std::abs(speed - .5 * R(0, 0) / (variance + R(0, 0))) < 1e-12, "prior sensitivity");
    std::cout << "Pvv=" << variance << " speed=0.5->" << speed << "\n";
  }
}
} // namespace

int main() {
  ov_core::Printer::setPrintLevel("DEBUG");
  test_snapshot();
  test_retention();
  using Motion = StationaryDetector::Motion;
  require(classify("still").motion == Motion::Stationary, "stationary not detected");
  for (const auto &scenario : {"slide", "turn", "start"})
    require(classify(scenario).motion == Motion::Moving, "movement not recognized");
  for (const auto &scenario : {"wall", "mono", "new_ids", "cluster", "imu_gap", "camera_gap"})
    require(classify(scenario).motion == Motion::Unknown, "ambiguous evidence accepted");
  test_update();
  test_repeat_budget();
  return 0;
}
