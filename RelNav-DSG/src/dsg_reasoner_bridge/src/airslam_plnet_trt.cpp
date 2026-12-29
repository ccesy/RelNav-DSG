#include "localization_vision.hpp"
#include "static_trt_plan.hpp"
#include <opencv2/features2d.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace dsg_reasoner_bridge {
AirslamPlnetTrt::AirslamPlnetTrt(const std::string& path)
    : plan_(new StaticTrtPlan(path, {{"input", 512 * 512}}, {"scores", "descriptors", "lines", "line_scores"})) {}
AirslamPlnetTrt::~AirslamPlnetTrt() = default;

void AirslamPlnetTrt::detect(const cv::Mat& gray, std::vector<cv::KeyPoint>& points, cv::Mat& descriptors) {
  if (gray.empty() || gray.type() != CV_8UC1)
    throw std::invalid_argument("PLNet expects rectified grayscale");
  cv::Mat input(512, 512, CV_32F, plan_->tensor("input").data());
  cv::Mat resized;
  cv::resize(gray, resized, input.size());
  resized.convertTo(input, CV_32F, 1.0 / 255);
  plan_->run();
  points.clear();
  descriptors.release();
  const auto& score = plan_->tensor("scores");
  const auto& field = plan_->tensor("descriptors");
  const auto& segments = plan_->tensor("lines");
  const auto& confidence = plan_->tensor("line_scores");
  if (score.size() != 512 * 512 || field.size() != 256 * 64 * 64 ||
      segments.size() != confidence.size() * 4) throw std::runtime_error("Unexpected PLNet output layout");

  // Sample the learned descriptor grid at the same sub-cell coordinates for
  // junctions and points. Convert back into *original* camera pixels for EPnP.
  auto add = [&](float x, float y, int kind) {
    if (!(x >= 4 && y >= 4 && x < 508 && y < 508)) return;
    const float gx = (x - 3.5f) * 63 / 507.5f, gy = (y - 3.5f) * 63 / 507.5f;
    const int u = int(gx), v = int(gy);
    const float a = gx - u, b = gy - v;
    cv::Mat row(1, 257, CV_32F);
    auto values = row.colRange(0, 256);
    for (int c = 0; c < 256; ++c) {
      const auto* d = &field[c * 4096 + 64 * v + u];
      values.at<float>(0, c) = (1 - b) * ((1 - a) * d[0] + a * d[1]) +
                              b * ((1 - a) * d[64] + a * d[65]);
    }
    if (!cv::checkRange(values) || cv::norm(values) < 1e-6) return;
    cv::normalize(values, values);
    // Channel 257 distinguishes corners and undirected endpoints only.
    row.at<float>(0, 256) = kind ? 4.f : 0.f;
    points.emplace_back(x * gray.cols / 512, y * gray.rows / 512, 1.f);
    descriptors.push_back(row);
  };
  std::vector<std::pair<float, int>> peaks;
  for (size_t i = 0; i < score.size(); ++i)
    if (score[i] >= .005f) peaks.emplace_back(score[i], i);
  // Greedy radius-four NMS. Suppress before taking the top 500 to avoid
  // exhausting the point budget on one bright junction or a flat score ridge.
  std::sort(peaks.rbegin(), peaks.rend());
  cv::Mat suppressed=cv::Mat::zeros(512,512,CV_8U);
  for (const auto& peak : peaks) {
    const int x=peak.second%512, y=peak.second/512;
    if (suppressed.at<uint8_t>(y,x)) continue;
    const int before=descriptors.rows;
    add(x,y,0);
    if (descriptors.rows==before) continue;
    cv::circle(suppressed,{x,y},4,cv::Scalar(255),cv::FILLED);
    if (points.size()==500) break;
  }
  for (size_t i = 0; i < confidence.size(); ++i) {
    if (!(confidence[i] >= .5f)) continue;
    const float* line = &segments[i * 4];
    const float dx = line[2] - line[0], dy = line[3] - line[1];
    if (std::hypot(dx, dy) < 3) continue;
    const int before=descriptors.rows;
    add(line[0] * 4, line[1] * 4, 1);
    add(line[2] * 4, line[3] * 4, 1);
    // Keep complete pairs for testing whether both endpoints project onto
    // the same line in the opposite view, independent of endpoint order.
    if (descriptors.rows==before+1) {
      descriptors.pop_back();
      points.pop_back();
    }
  }
}

std::vector<cv::DMatch> local_matches(const cv::Mat& reference, const cv::Mat& query) {
  std::vector<cv::DMatch> matches;
  if (reference.empty() || query.empty() || reference.type() != query.type() || reference.cols != query.cols)
    return matches;
  const bool plnet = reference.type() == CV_32F;
  // Normalize old maps with signed line endpoint labels (4 and 8).
  auto unsigned_lines=[](const cv::Mat& src) {
    cv::Mat d=src.clone();
    if (d.cols==257) d.col(256).setTo(4.f, d.col(256)!=0);
    return d;
  };
  cv::BFMatcher matcher(plnet ? cv::NORM_L2 : cv::NORM_HAMMING,true);
  if (plnet) matcher.match(unsigned_lines(reference),unsigned_lines(query),matches);
  else matcher.match(reference,query,matches);
  // Cross-check and reject dissimilar descriptors before geometric verification.
  if (plnet) matches.erase(std::remove_if(matches.begin(), matches.end(),
      [](const auto& m) { return !(m.distance <= .85f); }), matches.end());
  if (plnet && reference.cols==257) {
    // Collinearity check in image coordinates follows EPnP reprojection.
    // Here require paired matches to agree on a single target segment.
    const auto first=[](const cv::Mat& d) {
      int i=0;
      while (i<d.rows && d.at<float>(i,256)==0.f) ++i;
      return i;
    };
    const int r=first(reference), q=first(query);
    std::vector<int> forward(reference.rows,-1);
    for(const auto& m:matches) forward[m.queryIdx]=m.trainIdx;
    matches.erase(std::remove_if(matches.begin(),matches.end(),[&](const auto& m) {
      if (m.queryIdx<r) return m.trainIdx>=q;
      const int pair=r+((m.queryIdx-r)^1);
      return pair>=reference.rows || m.trainIdx<q || forward[pair]<q ||
             (forward[pair]-q)/2!=(m.trainIdx-q)/2;
    }),matches.end());
  }
  return matches;
}
cv::Mat verify_line_inliers(const cv::Mat& descriptors, const std::vector<int>& rows,
    const std::vector<cv::Point3f>& world, const std::vector<cv::Point2f>& measured,
    const cv::Matx33d& K, const cv::Mat& rvec, const cv::Mat& tvec,
    const cv::Mat& inliers, double tolerance) {
  if (descriptors.type()!=CV_32F || descriptors.cols!=257 || inliers.empty()) return inliers;
  int first=0;
  while (first<descriptors.rows && descriptors.at<float>(first,256)==0.f) ++first;
  if (first==descriptors.rows) return inliers;
  std::vector<cv::Point2f> projected;
  cv::projectPoints(world,rvec,tvec,K,cv::noArray(),projected);
  std::vector<int> seen(descriptors.rows,-1);
  for (int i=0;i<inliers.rows;++i) {
    const int j=inliers.at<int>(i);
    seen.at(rows.at(j))=j;
  }
  cv::Mat kept;
  for (int i=0;i<inliers.rows;++i) {
    const int j=inliers.at<int>(i);
    const int r=rows.at(j);
    if (r>=first) {
      const int partner=first+((r-first)^1);
      if (partner>=descriptors.rows || seen[partner]<0) continue;
      const int k=seen[partner];
      const auto axis=measured[k]-measured[j];
      const double length=cv::norm(axis);
      if (length<1 || std::abs(axis.cross(projected[j]-measured[j]))>tolerance*length ||
          std::abs(axis.cross(projected[k]-measured[j]))>tolerance*length) continue;
    }
    kept.push_back(j);
  }
  return kept;
}
}  // namespace dsg_reasoner_bridge
