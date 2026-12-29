#include "submap_manager.hpp"

#include <opencv2/aruco.hpp>
#include <opencv2/calib3d.hpp>
#include <cmath>

namespace dsg_reasoner_bridge {
std::vector<TagObservation> detect_station_tags(const cv::Mat& gray, const cv::Matx33d& K,
                                               double size_m) {
  if (!(size_m > 0.0) || !std::isfinite(size_m) || gray.type() != CV_8UC1 ||
      !(K(0, 0) > 0.0 && K(1, 1) > 0.0)) {
    throw std::invalid_argument("Invalid station tag calibration");
  }
  static const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
  auto params = cv::aruco::DetectorParameters::create();
  params->cornerRefinementMethod = cv::aruco::CORNER_REFINE_SUBPIX;
  std::vector<std::vector<cv::Point2f>> corners;
  std::vector<int> ids;
  cv::aruco::detectMarkers(gray, dictionary, corners, ids, params);
  std::vector<TagObservation> detections;
  const float h = static_cast<float>(0.5 * size_m);
  const std::vector<cv::Point3f> square{{-h, h, 0}, {h, h, 0}, {h, -h, 0}, {-h, -h, 0}};
  for (size_t i = 0; i < ids.size(); ++i) {
    cv::Vec3d r, t;
    // The camera stream is already rectified. Reject behind-camera or poor reprojections.
    if (!cv::solvePnP(square, corners[i], K, cv::noArray(), r, t, false, cv::SOLVEPNP_IPPE_SQUARE) ||
        !(t[2] > 0.1)) continue;
    cv::solvePnPRefineLM(square, corners[i], K, cv::noArray(), r, t);
    std::vector<cv::Point2f> projected;
    cv::projectPoints(square, r, t, K, cv::noArray(), projected);
    const double rms_px = cv::norm(projected, corners[i]) / 2;
    if (!(rms_px <= 1.5 && t[2] > 0.1)) continue;
    cv::Matx33d R;
    cv::Rodrigues(r, R);
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    for (int j = 0; j < 3; ++j) {
      pose.translation()[j] = t[j];
      for (int k = 0; k < 3; ++k) pose.linear()(j, k) = R(j, k);
    }
    detections.push_back({ids[i], size_m, pose, rms_px});
  }
  return detections;
}
}  // namespace dsg_reasoner_bridge
