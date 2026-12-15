#include "dsg_reasoner_bridge/dense_loop_verifier.hpp"

#include <Eigen/Cholesky>
#include <opencv2/imgproc.hpp>

namespace dsg_reasoner_bridge {
namespace {
using Point = Eigen::Vector3d;
using Matrix = Eigen::Matrix<double, 6, 6>;
using Vector = Eigen::Matrix<double, 6, 1>;
constexpr int width = 160, height = 120;

struct View {
  cv::Mat depth;
  double fx, fy, cx, cy;
  View(const cv::Mat& image, const cv::Matx33d& K) {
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
  double squared_error = 0;
};

Matches project(const View& target, const View& source, const Eigen::Isometry3d& T,
                bool linearize) {
  Matches m;
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const auto p = source.point(x, y);
      if (!valid_surface(p.z())) continue;
      const Point q = T * p;
      if (q.z() <= 0) continue;
      const int u = cvRound(target.fx * q.x() / q.z() + target.cx);
      const int v = cvRound(target.fy * q.y() / q.z() + target.cy);
      if (u < 0 || u >= width || v < 0 || v >= height) continue;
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
      if (!linearize || u + 1 == width || v + 1 == height) continue;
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
      m.squared_error += residual * residual;
      ++m.planes;
    }
  }
  return m;
}
}  // namespace

DenseLoop verify_dense_loop(const cv::Mat& previous, const cv::Mat& current,
                            const cv::Matx33d& intrinsics,
                            const Eigen::Isometry3d& previous_T_current_cam,
                            const Eigen::Isometry3d& base_T_camera) {
  const View a(previous, intrinsics), b(current, intrinsics);
  auto T = previous_T_current_cam;
  DenseLoop result;
  auto check = [&](const Matches& forward) {
    const auto reverse = project(b, a, T.inverse(), false);
    if (!forward.visible || !reverse.visible) return false;
    result.overlap = std::min(double(forward.overlap) / forward.visible,
                              double(reverse.overlap) / reverse.visible);
    result.occlusion = std::max(double(forward.conflict) / forward.visible,
                                double(reverse.conflict) / reverse.visible);
    return result.overlap > 0.40 && result.occlusion < 0.03;
  };
  auto m = project(a, b, T, true);
  if (!check(m)) return result;
  for (int i = 0; i < 8; ++i) {
    const Eigen::LLT<Matrix> chol(m.H);
    if (chol.info() != Eigen::Success) return result;  // Unobservable point-to-plane directions
    const Vector step = chol.solve(-m.gradient);
    if (step.isZero()) break;
    T.translate(step.head<3>());
    T.rotate(Eigen::AngleAxisd(step.tail<3>().norm(), step.tail<3>().normalized()));
    m = project(a, b, T, true);
  }
  if (!m.planes || !check(m)) return result;
  result.rmse_m = std::sqrt(m.squared_error / m.planes);
  const Eigen::LLT<Matrix> chol(m.H);
  if (result.rmse_m >= 0.04 || chol.info() != Eigen::Success) return result;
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
}  // namespace dsg_reasoner_bridge
