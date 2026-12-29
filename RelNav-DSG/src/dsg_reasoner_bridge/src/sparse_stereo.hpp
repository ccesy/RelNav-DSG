#pragma once

#include <opencv2/core.hpp>
#include <opencv2/video/tracking.hpp>
#include <cmath>

namespace dsg_reasoner_bridge {
// Preserve descriptor row order even when subpixel keypoints round outside
// the image. Both the current loop query and the archived record use this.
inline void sample_metric_depth(const cv::Mat& depth, const cv::Mat& mask,
                                const cv::Matx33d& K, const std::vector<cv::KeyPoint>& keys,
                                std::vector<cv::Point3f>& points) {
  points.assign(keys.size(), cv::Point3f(NAN, NAN, NAN));
  if (depth.empty() || depth.type()!=CV_32FC1 || !(K(0,0)>0 && K(1,1)>0) ||
      (!mask.empty() && (mask.type()!=CV_8UC1 || mask.size()!=depth.size()))) return;
  for (size_t i=0; i<keys.size(); ++i) {
    const auto pt=keys[i].pt;
    if (!(pt.x>=0 && pt.y>=0 && pt.x<depth.cols && pt.y<depth.rows)) continue;
    const int x=cvRound(pt.x), y=cvRound(pt.y);
    if (x>=depth.cols || y>=depth.rows || (!mask.empty() && mask.at<uint8_t>(y,x))) continue;
    const float z=depth.at<float>(y,x);
    if (!(std::isfinite(z) && z>.25f && z<=30.f)) continue;
    points[i]={float((pt.x-K(0,2))*z/K(0,0)),float((pt.y-K(1,2))*z/K(1,1)),z};
  }
}

// Rectified stereo feature triangulation only. Never feed the inferred depth back
// into TSDF, obstacle clearing, or the dense verification image.
inline void triangulate_far_points(const cv::Mat& rgb_gray, const cv::Mat& left,
    const cv::Mat& right, const cv::Mat& person, const cv::Matx33d& K, double baseline_m,
    double color_offset_m, const std::vector<cv::KeyPoint>& points, std::vector<cv::Point3f>& metric,
    std::vector<uint8_t>* triangulated = nullptr) {
  if (triangulated) triangulated->assign(points.size(), 0);
  // A missing dynamic mask is normal during localization. A present but
  // misregistered mask must never be indexed with a feature pixel.
  if (rgb_gray.empty() || rgb_gray.type()!=CV_8UC1 || left.type()!=CV_8UC1 || right.type()!=CV_8UC1 ||
      (!person.empty() && (person.type()!=CV_8UC1 || person.size()!=rgb_gray.size())) ||
      !(K(0,0)>0 && K(1,1)>0) || rgb_gray.size() != left.size() || right.size() != left.size() ||
      metric.size() != points.size() || !(baseline_m > 0)) return;
  std::vector<cv::Point2f> px, a, b, back;
  std::vector<size_t> index;
  for (size_t i = 0; i < points.size(); ++i) {
    const auto pt = points[i].pt;
    if (!(pt.x>=0 && pt.y>=0 && pt.x<rgb_gray.cols && pt.y<rgb_gray.rows)) continue;
    const int x=cvRound(pt.x), y=cvRound(pt.y);
    if (x>=rgb_gray.cols || y>=rgb_gray.rows ||
        (!person.empty() && person.at<uint8_t>(y,x))) continue;
    if (std::isfinite(metric[i].z) && metric[i].z>.25f && metric[i].z<5.5f) continue;
    px.push_back(points[i].pt);
    index.push_back(i);
  }
  if (px.empty()) return;
  std::vector<uint8_t> ok_a, ok_b, ok_back;
  std::vector<float> errors;
  cv::calcOpticalFlowPyrLK(rgb_gray, left, px, a, ok_a, errors);
  cv::calcOpticalFlowPyrLK(left, right, a, b, ok_b, errors);
  cv::calcOpticalFlowPyrLK(right, left, b, back, ok_back, errors);
  for (size_t i = 0; i < px.size(); ++i) {
    if (!ok_a[i] || !ok_b[i] || !ok_back[i] || cv::norm(a[i] - back[i]) > .5 ||
        std::abs(a[i].y - b[i].y) > .75 || std::abs(a[i].y - px[i].y) > 1.) continue;
    const double disparity = a[i].x - b[i].x;
    // A depth hole can exist at any range in sunlight. Keep calibrated
    // near and far bounds and reject tracks outside either rectified image.
    const cv::Rect2f image(0,0,float(left.cols),float(left.rows));
    if (!image.contains(a[i]) || !image.contains(b[i]) || !image.contains(back[i])) continue;
    const double fb=K(0,0)*baseline_m;
    if (!(disparity >= fb/30. && disparity <= fb/.5)) continue;
    const double z = K(0, 0) * baseline_m / disparity;
    // In FLU a positive colour offset moves the optical centre left of the IR lens.
    if (std::abs(px[i].x - a[i].x - K(0, 0) * color_offset_m / z) > 1.) continue;
    if (triangulated) (*triangulated)[index[i]]=1;
    metric[index[i]] = cv::Point3f((px[i].x - K(0, 2)) * z / K(0, 0),
                                   (px[i].y - K(1, 2)) * z / K(1, 1), z);
  }
}
}  // namespace dsg_reasoner_bridge
