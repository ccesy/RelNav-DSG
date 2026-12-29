#include "dsg_reasoner_bridge/dense_loop_verifier.hpp"

#include <Eigen/Cholesky>
#include <bitset>
#include <Eigen/Eigenvalues>
#include <opencv2/imgproc.hpp>

namespace dsg_reasoner_bridge {
namespace {
using Point = Eigen::Vector3d;
using Matrix = Eigen::Matrix<double, 6, 6>;
using Vector = Eigen::Matrix<double, 6, 1>;
constexpr int height = 120;

struct View {
  cv::Mat depth;
  double fx, fy, cx, cy;
  View(const cv::Mat& image, const cv::Matx33d& K) {
    const int width = image.cols == 848 ? 212 : 160;
    cv::resize(image, depth, {width, height}, 0, 0, cv::INTER_NEAREST);
    fx = K(0, 0) * width / image.cols;
    fy = K(1, 1) * height / image.rows;
    cx = K(0, 2) * width / image.cols;
    cy = K(1, 2) * height / image.rows;
  }
  Point point(int u, int v) const {
    const double z = depth.at<float>(v, u);
    return {(u - cx) * z / fx, (v - cy) * z / fy, z};
  }
};

constexpr double kMinDepthM = 0.25, kMaxDepthM = 5.5, kOcclusionMarginM = 0.25;

bool valid_surface(double z) { return std::isfinite(z) && z > kMinDepthM && z < kMaxDepthM; }
bool open_far_ray(double z) { return (!std::isnan(z)) && z >= kMaxDepthM; }

struct Matches {
  int visible = 0, conflict = 0, overlap = 0, planes = 0;
  Matrix H = Matrix::Zero();
  Vector gradient = Vector::Zero();
  Eigen::Matrix3d normal_cov = Eigen::Matrix3d::Zero();
  double squared_error = 0;
};

Matches project(const View& target, const View& source, const Eigen::Isometry3d& T,
                bool linearize) {
  Matches m;
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < source.depth.cols; ++x) {
      const auto p = source.point(x, y);
      if (!valid_surface(p.z())) continue;
      const Point q = T * p;
      if (q.z() <= 0) continue;
      const int u = cvRound(target.fx * q.x() / q.z() + target.cx);
      const int v = cvRound(target.fy * q.y() / q.z() + target.cy);
      if (u < 0 || u >= target.depth.cols || v < 0 || v >= height) continue;
      const double obs_z = target.depth.at<float>(v, u);
      if (open_far_ray(obs_z)) {
        // Target observed open free space >= 5.5 m; a projected near surface violates free space.
        if (q.z() < kMaxDepthM - kOcclusionMarginM) {
          ++m.visible;
          ++m.conflict;
        }
        continue;
      }
      if (!valid_surface(obs_z)) continue;
      const auto observed = target.point(u, v);
      ++m.visible;
      const double dz = q.z() - observed.z();
      if (dz < -kOcclusionMarginM) ++m.conflict;
      if (std::abs(dz) >= 0.12) continue;
      ++m.overlap;
      if (!linearize || u + 1 == target.depth.cols || v + 1 == height) continue;
      const auto right = target.point(u + 1, v);
      const auto down = target.point(u, v + 1);
      if (!valid_surface(right.z()) || !valid_surface(down.z()) ||
          std::abs(right.z() - observed.z()) >= 0.12 ||
          std::abs(down.z() - observed.z()) >= 0.12) continue;
      const Point normal = (right - observed).cross(down - observed).normalized();
      const double residual = normal.dot(q - observed);
      // Right perturbation in the current camera, translation before rotation.
      const Point n = T.linear().transpose() * normal;
      Vector J;
      J << n, p.cross(n);
      m.H.noalias() += J * J.transpose();
      m.gradient += J * residual;
      m.normal_cov.noalias() += normal * normal.transpose();
      m.squared_error += residual * residual;
      ++m.planes;
    }
  }
  return m;
}
Eigen::Matrix3d skew_point(const Point& p) {
  Eigen::Matrix3d S;
  S << 0, -p.z(), p.y(), p.z(), 0, -p.x(), -p.y(), p.x(), 0;
  return S;
}

// Both projections use T_previous_current * Exp([dt, dr]). Multiplying
// normalized-image residuals by depth puts them in point-plane metre units.
struct VisualInformation {
  Matrix H = Matrix::Zero();
  Vector gradient = Vector::Zero();
  double squared_error = 0, squared_metric_error = 0;
  int count = 0;
  std::bitset<4> previous_quadrants, current_quadrants;

  void accumulate(const Point& predicted, const Point& observed,
                  const Eigen::Matrix<double, 3, 6>& motion,
                  const cv::Matx33d* pixels) {
    Eigen::Matrix<double, 2, 3> projection;
    projection << 1, 0, -predicted.x() / predicted.z(), 0, 1, -predicted.y() / predicted.z();
    Eigen::Vector2d residual = predicted.head<2>() -
        predicted.z() * observed.head<2>() / observed.z();
    if (pixels) {
      // Stereo-only edges use native pixel noise instead of the dense
      // point-plane units. Apply the same change of units to the Jacobian.
      const Eigen::Vector2d scale((*pixels)(0,0)/predicted.z(), (*pixels)(1,1)/predicted.z());
      residual.array() *= scale.array();
      projection.array().colwise() *= scale.array();
      squared_error += residual.squaredNorm();
    }
    const Eigen::Matrix<double, 2, 6> J = projection * motion;
    H.noalias() += J.transpose() * J;
    gradient.noalias() += J.transpose() * residual;
  }

  bool distributed(int minimum) const {
    return count >= minimum && previous_quadrants.count() >= 3 && current_quadrants.count() >= 3;
  }
};

VisualInformation visual_information(const std::vector<LoopCorrespondence>& matches,
                                     const cv::Matx33d& K, const Eigen::Isometry3d& T,
                                     bool stereo = false) {
  VisualInformation info;
  const Eigen::Isometry3d inverse = T.inverse();
  auto consistent = [&](const Point& projected, const Point& observed) {
    if (!(projected.z() > 0 && observed.z() > 0)) return false;
    const double du = K(0, 0) * (projected.x() / projected.z() - observed.x() / observed.z());
    const double dv = K(1, 1) * (projected.y() / projected.z() - observed.y() / observed.z());
    return du * du + dv * dv < (stereo ? 2.5 * 2.5 : 4.0);
  };
  for (const auto& m : matches) {
    const Point a = T * m.current, b = inverse * m.previous;
    if (!consistent(a, m.previous) || !consistent(b, m.current)) continue;
    if (stereo) {
      // Reprojection alone cannot distinguish two depths on the same ray.
      if (!(m.current.z()>=.5 && m.previous.z()>=.5 &&
            m.current.z()<=30 && m.previous.z()<=30)) continue;
      const double error = (a-m.previous).norm();
      if (error > std::max(.10, .15 * std::min(a.z(), m.previous.z()))) continue;
      info.squared_metric_error += error * error;
    }
    info.previous_quadrants.set((m.previous.x() >= 0) + 2 * (m.previous.y() >= 0));
    info.current_quadrants.set((m.current.x() >= 0) + 2 * (m.current.y() >= 0));
    Eigen::Matrix<double, 3, 6> J;
    J << T.linear(), -T.linear() * skew_point(m.current);
    info.accumulate(a, m.previous, J, stereo ? &K : nullptr);
    J << -Eigen::Matrix3d::Identity(), skew_point(b);
    info.accumulate(b, m.current, J, stereo ? &K : nullptr);
    ++info.count;
  }
  return info;
}
}  // namespace

DenseLoop verify_dense_loop(const cv::Mat& previous, const cv::Mat& current,
                            const cv::Matx33d& intrinsics,
                            const Eigen::Isometry3d& previous_T_current_cam,
                            const Eigen::Isometry3d& base_T_camera) {
  return verify_dense_loop(previous, current, intrinsics, previous_T_current_cam, base_T_camera,
                           {}, 0);
}

DenseLoop verify_dense_loop(const cv::Mat& previous, const cv::Mat& current,
                            const cv::Matx33d& intrinsics,
                            const Eigen::Isometry3d& previous_T_current_cam,
                            const Eigen::Isometry3d& base_T_camera,
                            const std::vector<LoopCorrespondence>& inliers,
                            int min_inliers) {
  const View a(previous, intrinsics), b(current, intrinsics);
  auto T = previous_T_current_cam;
  DenseLoop result;
  auto check = [&](const Matches& forward) {
    const auto reverse = project(b, a, T.inverse(), false);
    // Preserve one-sided free-space contradictions even if the other image
    // has no valid near depth. Sparse fallback must not bypass this veto.
    result.occlusion = std::max(double(forward.conflict) / std::max(1, forward.visible),
                                double(reverse.conflict) / std::max(1, reverse.visible));
    if (!forward.visible || !reverse.visible) return false;
    result.overlap = std::min(double(forward.overlap) / forward.visible,
                              double(reverse.overlap) / reverse.visible);
    return result.overlap > 0.40 && result.occlusion < 0.03;
  };
  auto m = project(a, b, T, true);
  auto linearize = [&]() {
    if (!check(m) || !m.planes) return false;
    result.rmse_m = std::sqrt(m.squared_error / m.planes);
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> normal(m.normal_cov / m.planes);
    if (normal.info() != Eigen::Success) return false;
    result.min_normal_eigenvalue = normal.eigenvalues()[0];
    if (result.min_normal_eigenvalue >= 0.03 && !result.used_visual_information) return true;
    if (result.overlap < 0.55 || result.occlusion >= 0.025 || result.rmse_m >= 0.035) return false;
    const auto visual = visual_information(inliers, intrinsics, T);
    result.bilateral_inliers = visual.count;
    if (!visual.distributed(min_inliers)) return false;
    // Equal weight per modality after averaging the two image directions.
    const double scale = double(m.planes) / (2.0 * visual.count);
    m.H += scale * visual.H;
    m.gradient += scale * visual.gradient;
    // Normalize each tangent axis to remove length/angle unit dependence.
    if (m.H.diagonal().minCoeff() <= 0.0) return false;
    const Vector units = m.H.diagonal().cwiseSqrt().cwiseInverse();
    const Matrix joint = units.asDiagonal() * m.H * units.asDiagonal();
    const Eigen::SelfAdjointEigenSolver<Matrix> spectrum(joint, Eigen::EigenvaluesOnly);
    if (spectrum.info() != Eigen::Success || spectrum.eigenvalues()[0] < 0.01) return false;
    result.used_visual_information = true;
    return true;
  };
  for (int i = 0; i < 8; ++i) {
    if (!linearize()) return result;
    const Eigen::LLT<Matrix> chol(m.H);
    if (chol.info() != Eigen::Success) return result;
    const Vector step = chol.solve(-m.gradient);
    if (step.isZero()) break;
    T.translate(step.head<3>());
    T.rotate(Eigen::AngleAxisd(step.tail<3>().norm(), step.tail<3>().normalized()));
    m = project(a, b, T, true);
  }
  m = project(a, b, T, true);
  if (!linearize() || result.rmse_m >= 0.04) return result;
  const Eigen::LLT<Matrix> chol(m.H);
  if (chol.info() != Eigen::Success) return result;
  const auto t = base_T_camera.translation();
  Eigen::Matrix3d skew;
  skew << 0, -t.z(), t.y(), t.z(), 0, -t.x(), -t.y(), t.x(), 0;
  Matrix adj = Matrix::Zero();
  adj.topLeftCorner<3, 3>() = adj.bottomRightCorner<3, 3>() = base_T_camera.linear();
  adj.topRightCorner<3, 3>() = skew * base_T_camera.linear();
  result.covariance_ros = std::pow(result.rmse_m, 2) * adj * chol.solve(adj.transpose());
  result.covariance_ros.diagonal().head<3>().array() += 0.015 * 0.015;
  result.covariance_ros.diagonal().tail<3>().array() += std::pow(0.4 * M_PI / 180, 2);
  result.previous_T_current = base_T_camera * T * base_T_camera.inverse();
  result.accepted = true;
  return result;
}

DenseLoop verify_stereo_loop(const cv::Matx33d& K,
                             const Eigen::Isometry3d& T,
                             const Eigen::Isometry3d& base_T_camera,
                             const std::vector<LoopCorrespondence>& inliers,
                             int min_inliers) {
  DenseLoop result;
  if (!(K(0,0)>0 && K(1,1)>0) || !T.matrix().allFinite() ||
      !base_T_camera.matrix().allFinite()) return result;
  const auto info = visual_information(inliers, K, T, true);
  result.bilateral_inliers = info.count;
  if (info.count < std::max(25, min_inliers) || 2u*info.count < inliers.size() ||
      !info.previous_quadrants.all() || !info.current_quadrants.all() ||
      !info.H.allFinite() || info.H.diagonal().minCoeff()<=0) return result;

  // Normalize translation and rotation before testing observability. A
  // collection of nearly parallel rays must not generate a confident edge.
  const Vector units = info.H.diagonal().cwiseSqrt().cwiseInverse();
  const Matrix normalized = units.asDiagonal() * info.H * units.asDiagonal();
  const Eigen::SelfAdjointEigenSolver<Matrix> spectrum(normalized, Eigen::EigenvaluesOnly);
  if (spectrum.info()!=Eigen::Success || spectrum.eigenvalues()[0]<1e-4) return result;
  const Eigen::LLT<Matrix> chol(info.H);
  if (chol.info()!=Eigen::Success) return result;
  Matrix adj = Matrix::Zero();
  adj.topLeftCorner<3,3>() = adj.bottomRightCorner<3,3>() = base_T_camera.linear();
  adj.topRightCorner<3,3>() = skew_point(base_T_camera.translation()) * base_T_camera.linear();

  // Four scalar residuals per pair and six fitted pose parameters. Inflate
  // for correlated directions and leave a floor for stereo calibration error.
  const double variance = std::max(.25, info.squared_error/(4*info.count-6));
  result.covariance_ros = 2 * variance * adj * chol.solve(adj.transpose());
  result.covariance_ros.diagonal().head<3>().array() += .03*.03;
  result.covariance_ros.diagonal().tail<3>().array() += std::pow(.8*M_PI/180, 2);
  result.previous_T_current = base_T_camera*T*base_T_camera.inverse();
  result.rmse_m = std::sqrt(info.squared_metric_error/info.count);
  result.used_visual_information = true;
  result.accepted = result.covariance_ros.allFinite() && result.previous_T_current.matrix().allFinite();
  return result;
}
}  // namespace dsg_reasoner_bridge
