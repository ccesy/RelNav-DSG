// SPDX-License-Identifier: GPL-3.0-or-later
#include "cam/CamRadtan.h"
#include "feat/FeatureDatabase.h"
#include "state/Propagator.h"
#include "state/State.h"
#include "state/StateHelper.h"
#include "update/StationaryDetector.h"
#include "update/UpdaterZeroVelocity.h"
#include "utils/quat_ops.h"
#include <Eigen/Cholesky>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace ov_msckf;

namespace {
constexpr double f = 223.401386559564;
constexpr double dt = .066;
constexpr double sigma = .0035;
const Eigen::Matrix3d R_IC = (Eigen::Matrix3d() << 0, 0, 1, -1, 0, 0, 0, -1, 0).finished();

void check(bool ok, const char *reason) {
  if (!ok) throw std::runtime_error(reason);
}

NoiseManager go2_noise() {
  NoiseManager n;
  n.sigma_w = .00000894427191;
  n.sigma_a = .0004472135955;
  n.sigma_wb = n.sigma_ab = 0;
  return n;
}

std::shared_ptr<State> go2(double offset) {
  StateOptions options;
  options.num_cameras = 2;
  options.max_clone_size = 11;
  auto state = std::make_shared<State>(options);
  state->_timestamp = 1;
  state->_calib_dt_CAMtoIMU->set_value(Eigen::VectorXd::Constant(1, offset));
  for (int i : {0, 1}) {
    auto cam = std::make_shared<ov_core::CamRadtan>(424, 240);
    Eigen::VectorXd k(8);
    k << f, f, 212, 120, 0, 0, 0, 0;
    cam->set_value(k);
    state->_cam_intrinsics_cameras[i] = cam;
    const Eigen::Vector3d lever(.016, i ? -.025 : .025, 0);
    Eigen::VectorXd pose(7);
    pose << ov_core::rot_2_quat(R_IC.transpose()), -R_IC.transpose() * lever;
    state->_calib_IMUtoCAM.at(i)->set_value(pose);
  }
  return state;
}

struct Scene {
  const char *name;
  double z, cx, half_width, half_height, speed, yaw, offset;
  double disparity_bias = 0;
  int mismatches = 0;
  bool first_only = false;
  double lateral = 0;
};

// Project fixed landmarks from the initial left ray into both moving cameras.
// Only the pixels and IMU samples go into the detector.
void project(ov_core::FeatureDatabase &db, const Scene &scene, double t, double travel, double yaw) {
  const Eigen::Matrix3d R = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  for (int id = 0; id < 12; ++id) {
    const double x = scene.cx + scene.half_width * (2. * (id % 4) / 3. - 1);
    const double y = scene.half_height * (id / 4 - 1);
    const Eigen::Vector3d pt = R_IC * Eigen::Vector3d(x / f, y / f, 1) * scene.z + Eigen::Vector3d(.016, .025, 0);
    const Eigen::Vector3d body = R.transpose() * (pt - Eigen::Vector3d(travel, -scene.lateral * t, 0));
    for (int eye : {0, 1}) {
      const Eigen::Vector3d ray = R_IC.transpose() * (body - Eigen::Vector3d(.016, eye ? -.025 : .025, 0));
      double u = f * ray.x() / ray.z(), v = f * ray.y() / ray.z();
      if (scene.first_only && t == 0) u += (eye ? -.5 : .5) * scene.disparity_bias;
      if (!scene.first_only && eye) u -= scene.disparity_bias;
      if (eye && id < scene.mismatches) u -= 35.;
      check(std::abs(u) < 212 && std::abs(v) < 120, "projection outside sensor");
      db.update_feature(id, 1 + t, eye, u + 212, v + 120, u / f, v / f);
    }
  }
}

bool apply(const std::shared_ptr<State> &state, const StationaryDetector::Decision &d, double &last) {
  if (d.motion != StationaryDetector::Motion::Stationary || d.start <= last) return false;
  UpdaterZeroVelocity::observe_velocity(state, d, sigma, go2_noise().sigma_a, last);
  last = d.end;
  return true;
}

bool projection_case(const Scene &scene) {
  auto state = go2(scene.offset);
  StationaryDetector detector(*state, 9.81, .5, go2_noise().sigma_a);
  Propagator prop(go2_noise(), 9.81);
  ov_core::FeatureDatabase db;
  for (int k = -10; k <= 275; ++k) {
    ov_core::ImuData m;
    m.timestamp = 1 + k * .002;
    double t = m.timestamp - scene.offset - 1;
    m.wm << 0, 0, (t < -1e-9 || t > 8 * dt + 1e-9) ? .1 : scene.yaw;
    m.am << 0, 0, 9.81;
    prop.feed_imu(m);
  }
  StationaryDetector::Decision d;
  for (int j = 0; j <= 8; ++j) {
    const double t = dt * j;
    project(db, scene, t, scene.speed * t, scene.yaw * t);
    state->_timestamp = 1 + t;
    d = detector.observe(state->_timestamp, db, prop);
  }
  double last = -1;
  bool applied = apply(state, d, last);
  std::cout << "CASE " << scene.name << " " << StationaryDetector::name(d.motion) << " " << d.reason
            << " flow=" << d.flow_px << " sensitivity=" << d.sensitivity_px_m << " gyro=" << d.gyro_peak_rad_s
            << " imu=" << d.imu_start << "," << d.imu_end << " applied=" << applied << '\n';
  return applied;
}

struct Result {
  int updates = 0, false_updates = 0;
  double first_step = 0, first_release = -1;
};

// Every profile gets the same seeded 500 Hz white noise. Covariance, clones,
// IMU propagation and velocity updates are real OpenVINS operations.
Result sequence(const char *name, double variance, double cross_time, double initial_speed, bool uncertain) {
  auto state = go2(0);
  const auto n = go2_noise();
  Propagator prop(n, 9.81);
  StationaryDetector detector(*state, 9.81, .5, go2_noise().sigma_a);
  ov_core::FeatureDatabase db;
  const Scene target{"near", 1.8, 0, 145, 85, 0, 0, 0};
  Eigen::VectorXd x = state->_imu->value();
  x(7) = initial_speed;
  state->_imu->set_value(x);
  state->_imu->set_fej(x);
  Eigen::MatrixXd P = (uncertain ? .0004 : 1e-10) * Eigen::MatrixXd::Identity(15, 15);
  P.block<3, 3>(3, 3) = (.0025 + cross_time * cross_time * variance) * Eigen::Matrix3d::Identity();
  P.block<3, 3>(6, 6) = variance * Eigen::Matrix3d::Identity();
  P(3, 6) = P(6, 3) = cross_time * variance;
  StateHelper::set_initial_covariance(state, P, {state->_imu});
  std::mt19937 gen(123);
  std::normal_distribution<double> normal;
  Result result;
  double last = -1;
  int k = 0;
  // Start just after frame 454. First acceleration interval precedes the
  // next disjoint-window opportunity. Then coast, brake and stand again.
  const double start = 30.;
  auto ramp = [](double t) { return std::min(1., std::max(0., t)); };
  auto distance = [&](double t) { return .025 * ramp(t) * ramp(t) + .05 * std::max(0., t - 1); };
  for (int frame = 0; frame <= 525; ++frame) {
    const double t = frame * dt;
    for (; k <= 33 * frame + 1; ++k) {
      ov_core::ImuData m;
      m.timestamp = 1 + k * .002;
      const double elapsed = k * .002 - start;
      m.am << (elapsed >= 0 && elapsed < 1 ? .05 : elapsed >= 2 && elapsed < 3 ? -.05 : 0.), 0, 9.81;
      for (int j = 0; j < 3; ++j) {
        m.am(j) += n.sigma_a * std::sqrt(500.) * normal(gen);
        m.wm(j) = n.sigma_w * std::sqrt(500.) * normal(gen);
      }
      prop.feed_imu(m, 1 + t - 1);
    }
    const double travel = distance(t - start) - distance(t - start - 2);
    const double speed = .05 * (ramp(t - start) - ramp(t - start - 2));
    project(db, target, t, travel, 0);
    if (frame) prop.propagate_and_clone(state, 1 + t);
    auto d = detector.observe(1 + t, db, prop);
    if (t > start && d.motion != StationaryDetector::Motion::Stationary && result.first_release < 0)
      result.first_release = t - start;
    const Eigen::Vector3d v = state->_imu->vel(), p = state->_imu->pos();
    const Eigen::MatrixXd prior = StateHelper::get_marginal_covariance(state, {state->_imu});
    bool applied = apply(state, d, last);
    const Eigen::MatrixXd post = StateHelper::get_marginal_covariance(state, {state->_imu});
    check(post.allFinite() && post.llt().info() == Eigen::Success, "IMU marginal failure");
    if (applied && t < start && ++result.updates == 1) result.first_step = (state->_imu->pos() - p).norm();
    if (applied && speed > 0) ++result.false_updates;
    const Eigen::Vector3d error = state->_imu->vel() - Eigen::Vector3d(speed, 0, 0);
    double nees = error.dot(post.block<3, 3>(6, 6).llt().solve(error));
    std::cout << "FRAME " << name << ' ' << t << ' ' << speed << ' ' << travel << ' ' << StationaryDetector::name(d.motion)
              << ' ' << d.reason << ' ' << applied << ' ' << p.transpose() << ' ' << state->_imu->pos().transpose()
              << ' ' << v.transpose() << ' ' << state->_imu->vel().transpose() << ' ' << prior(3, 6) << ' ' << prior(6, 6)
              << ' ' << post(6, 6) << ' ' << nees << ' ' << d.flow_px << '\n';
    StateHelper::marginalize_old_clone(state);
    db.cleanup_measurements(1 + t);
  }
  std::cout << "SEQ " << name << " updates=" << result.updates << " first_dp=" << result.first_step
            << " release=" << result.first_release << " moving_updates=" << result.false_updates << '\n';
  return result;
}
} // namespace

int main() {
  ov_core::Printer::setPrintLevel("DEBUG");
  std::cout << std::setprecision(17);
  const Scene scenes[] = {
      {"single_side", 4,-130,60,60,.06,.0055,0}, {"cancel",4,-80,50,90,.05,.0055,.011},
      {"mirror",4,80,50,90,.05,-.0055,-.009}, {"opposite",4,-80,50,90,.05,-.0055,0},
      {"reverse",3.5,-80,60,70,-.05,-.0055,.01}, {"faster",4,-80,50,90,.08,.0055,0},
      {"turn_ambiguity",1.8,0,145,85,0,.0027,0},
      {"weak_axis",4,-80,50,90,.046,0,0,0,0,false,-.020},
      {"far",5.5,0,94,60,.05,0,0}, {"bias",5.5,0,94,60,.05,0,0,.5},
      {"first_bias",5.5,0,94,60,.05,0,0,.5,0,true}, {"outlier",5.5,0,94,60,.05,0,0,0,1},
      {"two_outliers",4.5,0,78,45,.05,0,0,0,2}, {"far_fast",5.5,0,94,60,.10,0,0,.5},
      {"near_fast",4.5,0,78,45,.10,0,0,0,2}};
  int false_positives = 0;
  for (const auto &scene : scenes) false_positives += projection_case(scene);
  const auto still = sequence("still", 1e-4, .4, 0, false);
  const auto large = sequence("large", .00574, .4, .48, false);
  const auto mid = sequence("init", 1e-4, .4, .48, false);
  const auto small = sequence("small", 1e-6, .4, .48, false);
  const auto cross = sequence("negative", .00574, -.8, .48, false);
  const auto coupled = sequence("coupled", 1e-4, 0, .48, true);
  // R2 regression assertions
  check(false_positives == 0, "false stationary projection");
  for (const Result &r : {still, large, mid, small, cross, coupled}) {
    check(r.updates > 0 && r.false_updates == 0, "incorrect velocity observation");
    check(r.first_release >= 0 && r.first_release <= dt, "did not release on restart");
  }
  // R1 takes almost the entire 0.48 * (0.4 + 0.528) m projected shift.
  // Check the analytic 95% influence radius, not a navigation acceptance limit.
  const double first_Pxx = .0025 + .00574 * std::pow(.4 + 8 * dt, 2);
  check(std::abs(large.first_step - std::sqrt(7.814727903251179 * first_Pxx)) < 1e-5, "position influence");
}
