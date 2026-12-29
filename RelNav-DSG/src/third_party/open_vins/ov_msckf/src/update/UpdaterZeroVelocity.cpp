/*
 * OpenVINS: An Open Platform for Visual-Inertial Research
 * Copyright (C) 2018-2023 Patrick Geneva
 * Copyright (C) 2018-2023 Guoquan Huang
 * Copyright (C) 2018-2023 OpenVINS Contributors
 * Copyright (C) 2018-2019 Kevin Eckenhoff
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#include "UpdaterZeroVelocity.h"

#include "UpdaterHelper.h"

#include "feat/FeatureDatabase.h"
#include "feat/FeatureHelper.h"
#include "state/Propagator.h"
#include "state/State.h"
#include "state/StateHelper.h"
#include "utils/colors.h"
#include "utils/print.h"
#include "utils/quat_ops.h"

#include <Eigen/Eigenvalues>
#include <boost/date_time/posix_time/posix_time.hpp>
#include <boost/math/distributions/chi_squared.hpp>
#include <limits>

using namespace ov_core;
using namespace ov_type;
using namespace ov_msckf;

UpdaterZeroVelocity::UpdaterZeroVelocity(UpdaterOptions &options, NoiseManager &noises, std::shared_ptr<ov_core::FeatureDatabase> db,
                                         std::shared_ptr<Propagator> prop, double gravity_mag, double zupt_max_velocity,
                                         double zupt_noise_multiplier, double zupt_max_disparity, double zupt_velocity_noise)
    : _options(options), _noises(noises), _db(db), _prop(prop), _zupt_max_velocity(zupt_max_velocity),
      _zupt_noise_multiplier(zupt_noise_multiplier), _zupt_max_disparity(zupt_max_disparity),
      _zupt_velocity_noise(zupt_velocity_noise) {

  // Gravity
  _gravity << 0.0, 0.0, gravity_mag;

  // Save our raw pixel noise squared
  _noises.sigma_w_2 = std::pow(_noises.sigma_w, 2);
  _noises.sigma_a_2 = std::pow(_noises.sigma_a, 2);
  _noises.sigma_wb_2 = std::pow(_noises.sigma_wb, 2);
  _noises.sigma_ab_2 = std::pow(_noises.sigma_ab, 2);

  // Initialize the chi squared test table with confidence level 0.95
  // https://github.com/KumarRobotics/msckf_vio/blob/050c50defa5a7fd9a04c1eed5687b405f02919b5/src/msckf_vio.cpp#L215-L221
  for (int i = 1; i < 1000; i++) {
    boost::math::chi_squared chi_squared_dist(i);
    chi_squared_table[i] = boost::math::quantile(chi_squared_dist, 0.95);
  }
}

static void log_covariance(const std::shared_ptr<State> &state, double timestamp, const char *stage = "zupt covariance") {
  if (Printer::current_print_level <= Printer::PrintLevel::DEBUG) {
    const Eigen::MatrixXd covariance = StateHelper::get_full_covariance(state);
    const Eigen::LLT<Eigen::MatrixXd> factor(covariance);
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(covariance, Eigen::EigenvaluesOnly);
    const Eigen::LLT<Eigen::MatrixXd> imu_factor(StateHelper::get_marginal_covariance(state, {state->_imu}));
    PRINT_DEBUG("[%s] stamp=%.9f dimension=%ld symmetry_error=%.17g min_diagonal=%.17g llt_success=%d "
                "min_eigenvalue=%.17g max_eigenvalue=%.17g imu_llt_success=%d\n",
                stage, timestamp, static_cast<long>(covariance.rows()), (covariance - covariance.transpose()).cwiseAbs().maxCoeff(),
                covariance.diagonal().minCoeff(), factor.info() == Eigen::Success,
                spectrum.eigenvalues().minCoeff(), spectrum.eigenvalues().maxCoeff(), imu_factor.info() == Eigen::Success);
  }
}

void UpdaterZeroVelocity::observe_velocity(const std::shared_ptr<State> &state,
                                           const StationaryDetector::Decision &decision, double sigma_velocity_m_s,
                                           double accel_noise_density, double last_window_end) {
  if (decision.motion != StationaryDetector::Motion::Stationary || !std::isfinite(decision.start) ||
      !std::isfinite(decision.end) || decision.end != state->_timestamp || decision.start >= decision.end ||
      !std::isfinite(last_window_end) || decision.start <= last_window_end)
    throw std::invalid_argument("velocity observation requires a fresh stationary window at the propagated state time");
  if (!(sigma_velocity_m_s > 0) || !std::isfinite(sigma_velocity_m_s) ||
      !(accel_noise_density > 0) || !std::isfinite(accel_noise_density))
    throw std::invalid_argument("invalid stationary velocity or accelerometer noise");

  // h(x) = v_I^G. IMU::update adds dv in G. The compact order selects only
  // velocity; StateHelper retains the cross gain for all other state variables.
  const std::vector<std::shared_ptr<Type>> order{state->_imu->v()};
  const Eigen::Vector3d v = state->_imu->vel(), p = state->_imu->pos();
  const Eigen::MatrixXd joint = StateHelper::get_marginal_covariance(state, {state->_imu->p(), state->_imu->v()});
  const Eigen::Matrix3d Pvv = joint.bottomRightCorner<3, 3>();
  const Eigen::Matrix3d H = Eigen::Matrix3d::Identity();
  const Eigen::Vector3d residual = -v;
  const double variance = sigma_velocity_m_s * sigma_velocity_m_s;
  if (!(variance > 0) || !std::isfinite(variance))
    throw std::invalid_argument("stationary velocity variance outside numerical range");
  Eigen::Matrix3d nominal_R = variance * Eigen::Matrix3d::Identity();
  if (last_window_end >= 0) {
    // Go2 IMU-centre stationary second moment (GLOBAL_NAVIGATION_VALIDATION §1.2).
    // Budget this component as persistent. For the scalar random walk,
    // P=(P+Q)R/(P+Q+R) gives R=P+P^2/Q. This limits repeated information
    // without altering the actual propagation or clamping the posterior.
    constexpr double shared_sigma = .0011393570540236637;
    constexpr double shared = shared_sigma * shared_sigma;
    const double Q = accel_noise_density * accel_noise_density * (decision.end - last_window_end);
    // In direction i, posterior = lambda_i R_i / (lambda_i + R_i).
    // Only a prior above shared can cross it. For those directions
    // R < shared + shared^2/(lambda - shared) is the crossing condition.
    // Q caps the discount close to the boundary.
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> spectral(Pvv);
    if (!(Q > 0) || !std::isfinite(Q) || spectral.info() != Eigen::Success || spectral.eigenvalues().minCoeff() <= 0)
      throw std::runtime_error("invalid velocity prior or propagation variance");
    // A rotated eigenvalue equal to shared can round upward. Only act on
    // differences resolved at the numerical precision of this 3x3 spectrum.
    const double resolution = Pvv.rows() * std::numeric_limits<double>::epsilon() * spectral.eigenvalues().maxCoeff();
    for (int i = 0; i < 3; ++i) {
      const double lambda = spectral.eigenvalues()(i);
      if (lambda - shared <= resolution) continue;
      const double budget = shared + shared * shared / std::max(Q, lambda - shared);
      const auto direction = spectral.eigenvectors().col(i);
      if (budget > variance)
        nominal_R.noalias() += (budget - variance) * direction * direction.transpose();
    }
  }

  // Huber influence on the proposed position correction in prior position
  // units. Scaling the whole innovation covariance divides *all* gain rows
  // by the same factor. High velocity NIS alone never inhibits recovery.
  const Eigen::Matrix3d S = Pvv + nominal_R;
  const Eigen::LLT<Eigen::Matrix3d> factor(S);
  if (factor.info() != Eigen::Success || !S.allFinite() || !joint.allFinite() || !p.allFinite() || !v.allFinite())
    throw std::runtime_error("invalid state or innovation covariance for velocity observation");
  const Eigen::Vector3d solved = factor.solve(residual);
  const Eigen::Vector3d proposed = joint.topRightCorner<3, 3>() * solved;
  const Eigen::LLT<Eigen::Matrix3d> position_factor(joint.topLeftCorner<3, 3>());
  if (position_factor.info() != Eigen::Success || !solved.allFinite())
    throw std::runtime_error("invalid covariance for velocity observation");
  static const double chi2 = boost::math::quantile(boost::math::chi_squared(3), .95);
  const double scale = std::max(1., std::sqrt(proposed.dot(position_factor.solve(proposed)) / chi2));
  const Eigen::Matrix3d R = nominal_R + (scale - 1) * S;
  if (!R.allFinite()) throw std::runtime_error("non-finite effective velocity covariance");
  log_covariance(state, state->_timestamp, "velocity prior covariance");
  StateHelper::EKFUpdate(state, order, H, residual, R);

  if (Printer::current_print_level <= Printer::PrintLevel::DEBUG) {
    // Pre-discount, pre-Huber reference for comparing innovations. Diagnostic only.
    const double base_nis = residual.dot((Pvv + variance * Eigen::Matrix3d::Identity()).llt().solve(residual));
    const double nis = residual.dot((Pvv + R).llt().solve(residual));
    const Eigen::Matrix3d posterior = StateHelper::get_marginal_covariance(state, order);
    const Eigen::Vector3d v1 = state->_imu->vel(), p1 = state->_imu->pos(), dp = p1 - p;
    PRINT_DEBUG("[velocity observation] start=%.9f stamp=%.9f sigma=%.17g nis=%.17g nominal_nis=%.17g "
                "base_nis=%.17g base_nis_gt95=%d variance=%.17g scale=%.17g proposed_dp=%.17g,%.17g,%.17g R_upper=%.17g,%.17g,%.17g,%.17g,%.17g,%.17g "
                "p0=%.17g,%.17g,%.17g p1=%.17g,%.17g,%.17g dp=%.17g,%.17g,%.17g "
                "v0=%.17g,%.17g,%.17g v1=%.17g,%.17g,%.17g "
                "Pvv0_upper=%.17g,%.17g,%.17g,%.17g,%.17g,%.17g Pvv1_upper=%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
                decision.start, state->_timestamp, sigma_velocity_m_s, nis, residual.dot(solved), base_nis, base_nis > chi2,
                variance, scale,
                proposed.x(), proposed.y(), proposed.z(), R(0,0), R(0,1), R(0,2), R(1,1), R(1,2), R(2,2),
                p.x(), p.y(), p.z(), p1.x(), p1.y(), p1.z(),
                dp.x(), dp.y(), dp.z(), v.x(), v.y(), v.z(), v1.x(), v1.y(), v1.z(),
                Pvv(0,0), Pvv(0,1), Pvv(0,2), Pvv(1,1), Pvv(1,2), Pvv(2,2),
                posterior(0,0), posterior(0,1), posterior(0,2), posterior(1,1), posterior(1,2), posterior(2,2));
    log_covariance(state, state->_timestamp);
  }
}

bool UpdaterZeroVelocity::try_update(std::shared_ptr<State> state, double timestamp) {

  // The IMU callback appends while the camera worker selects this interval.
  std::unique_lock<std::mutex> imu_lock(imu_data_mtx);

  // Return if we don't have any imu data yet
  if (imu_data.empty()) {
    last_zupt_state_timestamp = 0.0;
    return false;
  }

  // Return if the state is already at the desired time
  if (state->_timestamp == timestamp) {
    last_zupt_state_timestamp = 0.0;
    return false;
  }

  // Set the last time offset value if we have just started the system up
  if (!have_last_prop_time_offset) {
    last_prop_time_offset = state->_calib_dt_CAMtoIMU->value()(0);
    have_last_prop_time_offset = true;
  }

  // assert that the time we are requesting is in the future
  // assert(timestamp > state->_timestamp);

  // Get what our IMU-camera offset should be (t_imu = t_cam + calib_dt)
  double t_off_new = state->_calib_dt_CAMtoIMU->value()(0);

  // First lets construct an IMU vector of measurements we need
  // double time0 = state->_timestamp+t_off_new;
  double time0 = state->_timestamp + last_prop_time_offset;
  double time1 = timestamp + t_off_new;

  // Select bounding inertial measurements
  std::vector<ov_core::ImuData> imu_recent = Propagator::select_imu_readings(imu_data, time0, time1);
  PRINT_ALL("[zupt imu window] camera=%.9f requested=%.9f,%.9f raw=%.9f,%.9f selected=%.9f,%.9f count=%zu\n",
            timestamp, time0, time1, imu_data.front().timestamp, imu_data.back().timestamp,
            imu_recent.empty() ? -1.0 : imu_recent.front().timestamp,
            imu_recent.empty() ? -1.0 : imu_recent.back().timestamp, imu_recent.size());
  imu_lock.unlock();
  Printer::printImuWindow("zupt", time0, time1, imu_recent);

  // Move forward in time
  last_prop_time_offset = t_off_new;

  // Check that we have at least one measurement to propagate with
  if (imu_recent.size() < 2) {
    PRINT_WARNING(RED "[ZUPT]: There are no IMU data to check for zero velocity with!!\n" RESET);
    last_zupt_state_timestamp = 0.0;
    return false;
  }

  // If we should integrate the acceleration and say the velocity should be zero
  // Also if we should still inflate the bias based on their random walk noises
  bool integrated_accel_constraint = false; // untested
  bool model_time_varying_bias = true;
  bool override_with_disparity_check = true;
  bool explicitly_enforce_zero_motion = false;

  // Order of our Jacobian
  std::vector<std::shared_ptr<Type>> Hx_order;
  Hx_order.push_back(state->_imu->q());
  Hx_order.push_back(state->_imu->bg());
  Hx_order.push_back(state->_imu->ba());
  if (integrated_accel_constraint) {
    Hx_order.push_back(state->_imu->v());
  }

  // Large final matrices used for update (we will compress these)
  int h_size = (integrated_accel_constraint) ? 12 : 9;
  int m_size = 6 * ((int)imu_recent.size() - 1);
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(m_size, h_size);
  Eigen::VectorXd res = Eigen::VectorXd::Zero(m_size);

  // IMU intrinsic calibration estimates (static)
  Eigen::Matrix3d Dw = State::Dm(state->_options.imu_model, state->_calib_imu_dw->value());
  Eigen::Matrix3d Da = State::Dm(state->_options.imu_model, state->_calib_imu_da->value());
  Eigen::Matrix3d Tg = State::Tg(state->_calib_imu_tg->value());

  // Loop through all our IMU and construct the residual and Jacobian
  // TODO: should add jacobians here in respect to IMU intrinsics!!
  // State order is: [q_GtoI, bg, ba, v_IinG]
  // Measurement order is: [w_true = 0, a_true = 0 or v_k+1 = 0]
  // w_true = w_m - bw - nw
  // a_true = a_m - ba - R*g - na
  // v_true = v_k - g*dt + R^T*(a_m - ba - na)*dt
  double dt_summed = 0;
  for (size_t i = 0; i < imu_recent.size() - 1; i++) {

    // Precomputed values
    double dt = imu_recent.at(i + 1).timestamp - imu_recent.at(i).timestamp;
    Eigen::Vector3d a_hat = state->_calib_imu_ACCtoIMU->Rot() * Da * (imu_recent.at(i).am - state->_imu->bias_a());
    Eigen::Vector3d w_hat = state->_calib_imu_GYROtoIMU->Rot() * Dw * (imu_recent.at(i).wm - state->_imu->bias_g() - Tg * a_hat);

    // Measurement noise (convert from continuous to discrete)
    // NOTE: The dt time might be different if we have "cut" any imu measurements
    // NOTE: We are performing "whittening" thus, we will decompose R_meas^-1 = L*L^t
    // NOTE: This is then multiplied to the residual and Jacobian (equivalent to just updating with R_meas)
    // NOTE: See Maybeck Stochastic Models, Estimation, and Control Vol. 1 Equations (7-21a)-(7-21c)
    double w_omega = std::sqrt(dt) / _noises.sigma_w;
    double w_accel = std::sqrt(dt) / _noises.sigma_a;
    double w_accel_v = 1.0 / (std::sqrt(dt) * _noises.sigma_a);

    // Measurement residual (true value is zero)
    res.block(6 * i + 0, 0, 3, 1) = -w_omega * w_hat;
    if (!integrated_accel_constraint) {
      res.block(6 * i + 3, 0, 3, 1) = -w_accel * (a_hat - state->_imu->Rot() * _gravity);
    } else {
      res.block(6 * i + 3, 0, 3, 1) = -w_accel_v * (state->_imu->vel() - _gravity * dt + state->_imu->Rot().transpose() * a_hat * dt);
    }

    // Measurement Jacobian
    Eigen::Matrix3d R_GtoI_jacob = (state->_options.do_fej) ? state->_imu->Rot_fej() : state->_imu->Rot();
    H.block(6 * i + 0, 3, 3, 3) = -w_omega * Eigen::Matrix3d::Identity();
    if (!integrated_accel_constraint) {
      H.block(6 * i + 3, 0, 3, 3) = -w_accel * skew_x(R_GtoI_jacob * _gravity);
      H.block(6 * i + 3, 6, 3, 3) = -w_accel * Eigen::Matrix3d::Identity();
    } else {
      H.block(6 * i + 3, 0, 3, 3) = -w_accel_v * R_GtoI_jacob.transpose() * skew_x(a_hat) * dt;
      H.block(6 * i + 3, 6, 3, 3) = -w_accel_v * R_GtoI_jacob.transpose() * dt;
      H.block(6 * i + 3, 9, 3, 3) = w_accel_v * Eigen::Matrix3d::Identity();
    }
    dt_summed += dt;
  }

  // Compress the system (we should be over determined)
  UpdaterHelper::measurement_compress_inplace(H, res);
  if (H.rows() < 1) {
    return false;
  }

  // Multiply our noise matrix by a fixed amount
  // We typically need to treat the IMU as being "worst" to detect / not become overconfident
  Eigen::MatrixXd R = _zupt_noise_multiplier * Eigen::MatrixXd::Identity(res.rows(), res.rows());

  // Next propagate the biases forward in time
  // NOTE: G*Qd*G^t = dt*Qd*dt = dt*(1/dt*Qc)*dt = dt*Qc
  Eigen::MatrixXd Q_bias = Eigen::MatrixXd::Identity(6, 6);
  Q_bias.block(0, 0, 3, 3) *= dt_summed * _noises.sigma_wb_2;
  Q_bias.block(3, 3, 3, 3) *= dt_summed * _noises.sigma_ab_2;

  // Chi2 distance check
  // NOTE: we also append the propagation we "would do before the update" if this was to be accepted (just the bias evolution)
  // NOTE: we don't propagate first since if we fail the chi2 then we just want to return and do normal logic
  Eigen::MatrixXd P_marg = StateHelper::get_marginal_covariance(state, Hx_order);
  if (model_time_varying_bias) {
    P_marg.block(3, 3, 6, 6) += Q_bias;
  }
  Eigen::MatrixXd S = H * P_marg * H.transpose() + R;
  double chi2 = res.dot(S.llt().solve(res));

  // Get our threshold (we precompute up to 1000 but handle the case that it is more)
  double chi2_check;
  if (res.rows() < 1000) {
    chi2_check = chi_squared_table[res.rows()];
  } else {
    boost::math::chi_squared chi_squared_dist(res.rows());
    chi2_check = boost::math::quantile(chi_squared_dist, 0.95);
    PRINT_WARNING(YELLOW "[ZUPT]: chi2_check over the residual limit - %d\n" RESET, (int)res.rows());
  }

  // Check if the image disparity
  bool disparity_passed = false;
  int num_features = 0;
  double disp_avg = 0.0;
  double disp_var = 0.0;
  if (override_with_disparity_check) {

    // Get the disparity statistics from this image to the previous
    double time0_cam = state->_timestamp;
    double time1_cam = timestamp;
    FeatureHelper::compute_disparity(_db, time0_cam, time1_cam, disp_avg, disp_var, num_features);

    // Check if this disparity is enough to be classified as moving
    disparity_passed = (disp_avg < _zupt_max_disparity && num_features > 20);
    if (disparity_passed) {
      PRINT_INFO(CYAN "[ZUPT]: passed disparity (%.3f < %.3f, %d features)\n" RESET, disp_avg, _zupt_max_disparity, (int)num_features);
    } else {
      PRINT_DEBUG(YELLOW "[ZUPT]: failed disparity (%.3f > %.3f, %d features)\n" RESET, disp_avg, _zupt_max_disparity, (int)num_features);
    }
  }

  // Check if we are currently zero velocity
  // We need to pass the chi2 and not be above our velocity threshold
  const bool is_accepted = !(!disparity_passed &&
                             (chi2 > _options.chi2_multipler * chi2_check || state->_imu->vel().norm() > _zupt_max_velocity));
  PRINT_DEBUG("[zupt decision] stamp=%.9f state_stamp=%.9f accepted=%d disparity_passed=%d disparity=%.17g features=%d "
              "chi2=%.17g limit=%.17g velocity_limit=%.17g\n", timestamp, state->_timestamp, is_accepted, disparity_passed,
              disp_avg, num_features, chi2, _options.chi2_multipler * chi2_check, _zupt_max_velocity);
  const auto log_zupt_state = [&](const char *phase) {
    const Eigen::Vector3d v = state->_imu->vel(), p = state->_imu->pos();
    const Eigen::Vector3d bg = state->_imu->bias_g(), ba = state->_imu->bias_a();
    PRINT_DEBUG("[zupt state] phase=%s stamp=%.9f v=%.17g,%.17g,%.17g p=%.17g,%.17g,%.17g "
                "bg=%.17g,%.17g,%.17g ba=%.17g,%.17g,%.17g\n", phase, timestamp,
                v(0), v(1), v(2), p(0), p(1), p(2), bg(0), bg(1), bg(2), ba(0), ba(1), ba(2));
  };
  log_zupt_state("before");
  if (!is_accepted) {
    last_zupt_state_timestamp = 0.0;
    last_zupt_count = 0;
    PRINT_DEBUG(YELLOW "[ZUPT]: rejected |v_IinG| = %.3f (chi2 %.3f > %.3f)\n" RESET, state->_imu->vel().norm(), chi2,
                _options.chi2_multipler * chi2_check);
    return false;
  }
  PRINT_INFO(CYAN "[ZUPT]: accepted |v_IinG| = %.3f (chi2 %.3f < %.3f)\n" RESET, state->_imu->vel().norm(), chi2,
             _options.chi2_multipler * chi2_check);

  // Do our update, only do this update if we have previously detected
  // If we have succeeded, then we should remove the current timestamp feature tracks
  // This is because we will not clone at this timestep and instead do our zero velocity update
  // NOTE: We want to keep the tracks from the second time we have called the zv-upt since this won't have a clone
  // NOTE: All future times after the second call to this function will also *not* have a clone, so we can remove those
  if (last_zupt_count >= 2) {
    _db->cleanup_measurements_exact(last_zupt_state_timestamp);
  }

  // Else we are good, update the system
  // 1) update with our IMU measurements directly
  // 2) propagate and then explicitly say that our ori, pos, and vel should be zero
  if (!explicitly_enforce_zero_motion) {

    // Next propagate the biases forward in time
    // NOTE: G*Qd*G^t = dt*Qd*dt = dt*Qc
    if (model_time_varying_bias) {
      Eigen::MatrixXd Phi_bias = Eigen::MatrixXd::Identity(6, 6);
      std::vector<std::shared_ptr<Type>> Phi_order;
      Phi_order.push_back(state->_imu->bg());
      Phi_order.push_back(state->_imu->ba());
      StateHelper::EKFPropagation(state, Phi_order, Phi_order, Phi_bias, Q_bias);
    }

    // Stationary angular-rate and specific-force observations retain their
    // original covariance coupling to velocity, pose, and IMU biases.
    StateHelper::EKFUpdate(state, Hx_order, H, res, R);
    state->_timestamp = timestamp;

  } else {

    // Propagate the state forward in time
    double time0_cam = last_zupt_state_timestamp;
    double time1_cam = timestamp;
    _prop->propagate_and_clone(state, time1_cam);

    // Create the update system!
    H = Eigen::MatrixXd::Zero(9, 15);
    res = Eigen::VectorXd::Zero(9);
    R = Eigen::MatrixXd::Identity(9, 9);

    // residual (order is ori, pos, vel)
    Eigen::Matrix3d R_GtoI0 = state->_clones_IMU.at(time0_cam)->Rot();
    Eigen::Vector3d p_I0inG = state->_clones_IMU.at(time0_cam)->pos();
    Eigen::Matrix3d R_GtoI1 = state->_clones_IMU.at(time1_cam)->Rot();
    Eigen::Vector3d p_I1inG = state->_clones_IMU.at(time1_cam)->pos();
    res.block(0, 0, 3, 1) = -log_so3(R_GtoI0 * R_GtoI1.transpose());
    res.block(3, 0, 3, 1) = p_I1inG - p_I0inG;
    res.block(6, 0, 3, 1) = state->_imu->vel();
    res *= -1;

    // jacobian (order is q0, p0, q1, p1, v0)
    Hx_order.clear();
    Hx_order.push_back(state->_clones_IMU.at(time0_cam));
    Hx_order.push_back(state->_clones_IMU.at(time1_cam));
    Hx_order.push_back(state->_imu->v());
    if (state->_options.do_fej) {
      R_GtoI0 = state->_clones_IMU.at(time0_cam)->Rot_fej();
    }
    H.block(0, 0, 3, 3) = Eigen::Matrix3d::Identity();
    H.block(0, 6, 3, 3) = -R_GtoI0;
    H.block(3, 3, 3, 3) = -Eigen::Matrix3d::Identity();
    H.block(3, 9, 3, 3) = Eigen::Matrix3d::Identity();
    H.block(6, 12, 3, 3) = Eigen::Matrix3d::Identity();

    // noise (order is ori, pos, vel)
    R.block(0, 0, 3, 3) *= std::pow(1e-2, 2);
    R.block(3, 3, 3, 3) *= std::pow(1e-1, 2);
    R.block(6, 6, 3, 3) *= std::pow(1e-1, 2);

    // finally update and remove the old clone
    StateHelper::EKFUpdate(state, Hx_order, H, res, R);
    StateHelper::marginalize(state, state->_clones_IMU.at(time1_cam));
    state->_clones_IMU.erase(time1_cam);
  }

  log_covariance(state, timestamp);
  log_zupt_state("after");

  // Finally return
  last_zupt_state_timestamp = timestamp;
  last_zupt_count++;
  return true;
}
