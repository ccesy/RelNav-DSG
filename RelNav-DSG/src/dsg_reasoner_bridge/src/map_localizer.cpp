#include "dsg_reasoner_bridge/map_localizer.hpp"

#include "localization_vision.hpp"
#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace dsg_reasoner_bridge {
namespace {

double pose_yaw(const Eigen::Isometry3d& T) {
  return std::atan2(T.linear()(1, 0), T.linear()(0, 0));
}

double angle_diff(double a, double b) {
  const double d = a - b;
  return std::abs(std::atan2(std::sin(d), std::cos(d)));
}

// Exact L1 BoW score matching DBoW2::L1Scoring without requiring a mutable vocabulary.
double bow_l1_score(const DBoW2::BowVector& v1, const DBoW2::BowVector& v2) {
  if (v1.empty() || v2.empty()) return 0.0;
  auto i1 = v1.begin(), i2 = v2.begin();
  double score = 0.0;
  while (i1 != v1.end() && i2 != v2.end()) {
    if (i1->first == i2->first) {
      score += std::abs(i1->second - i2->second) - std::abs(i1->second) - std::abs(i2->second);
      ++i1;
      ++i2;
    } else if (i1->first < i2->first) {
      ++i1;
    } else {
      ++i2;
    }
  }
  return std::max(0.0, -0.5 * score);
}

double global_cosine_score(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.empty() || a.size() != b.size()) return -1.0;
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * b[i];
    na += static_cast<double>(a[i]) * a[i];
    nb += static_cast<double>(b[i]) * b[i];
  }
  if (na <= 1e-12 || nb <= 1e-12) return -1.0;
  return dot / std::sqrt(na * nb);
}

cv::Mat to_lowres(const cv::Mat& depth, int width) {
  if (depth.empty()) return {};
  cv::Mat f32;
  if (depth.type() == CV_32FC1) f32 = depth;
  else depth.convertTo(f32, CV_32FC1);
  if (f32.cols == width && f32.rows == 120) return f32.clone();
  cv::Mat out;
  cv::resize(f32, out, cv::Size(width, 120), 0, 0, cv::INTER_NEAREST);
  return out;
}

}  // namespace

std::vector<float> spatial_gradient_descriptor(const cv::Mat& rgb) {
  cv::Mat small, gray, dx, dy, magnitude, angle;
  cv::resize(rgb, small, {320, 240}, 0, 0, cv::INTER_AREA);
  cv::cvtColor(small, gray, cv::COLOR_RGB2GRAY);
  cv::Sobel(gray, dx, CV_32F, 1, 0);
  cv::Sobel(gray, dy, CV_32F, 0, 1);
  cv::cartToPolar(dx, dy, magnitude, angle, true);
  std::vector<float> descriptor(512);
  for (int v = 0; v < gray.rows; ++v) {
    for (int u = 0; u < gray.cols; ++u) {
      const int cell = (v / 30) * 8 + u / 40;
      const int bin = int(angle.at<float>(v, u) / 45.0f) % 8;
      descriptor[cell * 8 + bin] += magnitude.at<float>(v, u);
    }
  }
  cv::Mat hist(descriptor);
  cv::sqrt(hist, hist);
  cv::normalize(hist, hist);
  return descriptor;
}

MapLocalizer::MapLocalizer(MapPackageData map_pkg, LocalizerConfig cfg)
    : map_(std::move(map_pkg)), cfg_(cfg), gpu_aligner_(64) {
  // 每张地图只为有深度的参考帧计算一次边缘掩膜。后续多个滑窗、多个位姿假设共享同一份结果。
  // 底层投影按 v * width + u 访问，含行间距的 OpenCV 子图需先复制为连续数组。
  const int width = map_.calibration.width == 848 ? 212 : 160;
  lowres_K_.width = width;
  reference_edges_.reserve(map_.keyframes.size());
  candidates_.reserve(map_.keyframes.size());
  for (auto& kf : map_.keyframes) {
    if (kf.depth_lowres_m.empty()) continue;
    if (kf.depth_lowres_m.type() != CV_32FC1 || kf.depth_lowres_m.size() != cv::Size(width, 120)) {
      throw std::invalid_argument("Reference depth must be float32 and match the calibrated 1/4 grid");
    }
    if (!kf.depth_lowres_m.isContinuous()) kf.depth_lowres_m = kf.depth_lowres_m.clone();
    const auto* depth = kf.depth_lowres_m.ptr<float>();
    reference_edges_.push_back(depth_edge_mask(depth, width));
    candidates_.push_back({kf.keyframe_id, kf.T_map_base * map_.calibration.T_base_camera,
                           depth, reference_edges_.back().data()});
    candidate_records_.push_back(&kf);
  }
  const auto& cal = map_.calibration;
  const double sx = double(width) / std::max<uint32_t>(1, cal.width);
  const double sy = 120.0 / std::max<uint32_t>(1, cal.height);
  lowres_K_.fx = cal.K[0] * sx;
  lowres_K_.fy = cal.K[4] * sy;
  lowres_K_.cx = cal.K[2] * sx;
  lowres_K_.cy = cal.K[5] * sy;
  full_K_ = cv::Matx33d(cal.K[0], cal.K[1], cal.K[2],
                        cal.K[3], cal.K[4], cal.K[5],
                        cal.K[6], cal.K[7], cal.K[8]);
}

void MapLocalizer::handover_from_tracking(MapLocalizer& previous) {
  if (previous.state_!=RelocState::TRACKING || previous.map_.map_version!=map_.map_version ||
      !previous.session_id_ || previous.session_id_!=session_id_)
    throw std::invalid_argument("Unverified atlas handover");
  state_=RelocState::TRACKING;
  active_T_map_odom_=previous.active_T_map_odom_;
  last_strong_stamp_ns_=previous.last_strong_stamp_ns_;
  distance_since_strong_m_=previous.distance_since_strong_m_;
  distance_anchor_xy_=previous.distance_anchor_xy_;
  stair_since_fix_=previous.stair_since_fix_;
  last_uncertainty_m_=previous.last_uncertainty_m_;
  window_=std::move(previous.window_);
  for (auto& frame:window_) {
    frame.tracking_views.reset();
    frame.matches.clear();
  }
}

double MapLocalizer::propagation_limit(const LocalizerQueryFrame& frame) const {
  if (frame.on_stairs || stair_since_fix_) return cfg_.alignment_stair_m;
  return frame.outdoor ? cfg_.alignment_outdoor_m : cfg_.alignment_indoor_m;
}

void MapLocalizer::reset_session(uint64_t new_session_id) {
  if (new_session_id == 0) {
    throw std::invalid_argument("MapLocalizer session_id must be strictly positive");
  }
  session_id_ = new_session_id;
  state_ = RelocState::UNINITIALIZED;
  active_T_map_odom_ = Eigen::Isometry3d::Identity();
  consecutive_losses_ = 0;
  last_strong_stamp_ns_ = 0;
  stair_since_fix_ = false;
  distance_since_strong_m_ = 0.0;
  has_disambig_origin_ = false;
  max_disambig_dist_m_ = 0.0;
  max_disambig_yaw_rad_ = 0.0;
  window_.clear();
  active_hypotheses_.clear();
}

bool MapLocalizer::in_ambiguous_zone(const Eigen::Vector3d& p_map) const {
  for (const auto& z : map_.ambiguous_corridors) {
    if ((p_map - z.center_map_m).norm() <= z.radius_m) return true;
  }
  return false;
}

double MapLocalizer::window_motion_dist_m() const {
  if (window_.size() < 2) return 0.0;
  double max_d = 0.0;
  const Eigen::Vector3d p0 = window_.front().T_odom_base.translation();
  for (const auto& w : window_) {
    max_d = std::max(max_d, (w.T_odom_base.translation() - p0).norm());
  }
  return max_d;
}

double MapLocalizer::window_motion_yaw_rad() const {
  if (window_.size() < 2) return 0.0;
  double max_y = 0.0;
  const double y0 = pose_yaw(window_.front().T_odom_base);
  for (const auto& w : window_) {
    max_y = std::max(max_y, angle_diff(pose_yaw(w.T_odom_base), y0));
  }
  return max_y;
}

std::vector<size_t> MapLocalizer::retrieve_candidate_clusters(const WindowEntry& latest) const {
  std::vector<size_t> union_clusters;
  auto add_deduped = [&](const std::vector<std::pair<double, size_t>>& ranked) {
    std::vector<size_t> channel;
    for (const auto& [score, idx] : ranked) {
      if (score <= 0.0) break;
      const auto& cand = map_.keyframes[idx];
      bool same_cluster = false;
      for (size_t existing : channel) {
        const auto& ex = map_.keyframes[existing];
        const double dist = (cand.T_map_base.translation() - ex.T_map_base.translation()).norm();
        const double dyaw = angle_diff(pose_yaw(cand.T_map_base), pose_yaw(ex.T_map_base));
        if (dist <= cfg_.cluster_radius_m && dyaw <= cfg_.cluster_yaw_rad) {
          same_cluster = true;
          break;
        }
      }
      if (!same_cluster) {
        channel.push_back(idx);
        if (std::find(union_clusters.begin(), union_clusters.end(), idx) == union_clusters.end()) {
          union_clusters.push_back(idx);
        }
        if (channel.size() >= cfg_.top_clusters_per_channel) break;
      }
    }
  };

  // Channel A: DBoW2 full-index L1 scoring.
  if (!latest.bow_words.empty()) {
    std::vector<std::pair<double, size_t>> bow_ranked;
    bow_ranked.reserve(map_.keyframes.size());
    for (size_t i = 0; i < map_.keyframes.size(); ++i) {
      bow_ranked.emplace_back(bow_l1_score(latest.bow_words, map_.keyframes[i].bow_words), i);
    }
    std::sort(bow_ranked.rbegin(), bow_ranked.rend());
    add_deduped(bow_ranked);
  }

  // Channel B: Global descriptor cosine similarity union.
  if (!latest.global_descriptor.empty()) {
    std::vector<std::pair<double, size_t>> gd_ranked;
    gd_ranked.reserve(map_.keyframes.size());
    for (size_t i = 0; i < map_.keyframes.size(); ++i) {
      const double sim = global_cosine_score(latest.global_descriptor,
                                             map_.keyframes[i].global_descriptor);
      if (sim > 0.25) gd_ranked.emplace_back(sim, i);
    }
    std::sort(gd_ranked.rbegin(), gd_ranked.rend());
    add_deduped(gd_ranked);
  }
  return union_clusters;
}

const std::vector<cv::DMatch>& MapLocalizer::WindowEntry::match(const MapKeyframeRecord& ref) const {
  // BFMatcher 的第一个参数是地图描述子，因此 DMatch.queryIdx 指向地图点，trainIdx 指向当前曝光。
  // 只缓存双向一致的原始匹配。EPnP 和跟踪各自执行深度、距离和几何检查，位姿变化不要求重新匹配描述子。
  auto [it, inserted] = matches.try_emplace(ref.keyframe_id);
  if (inserted && !ref.orb_descriptors.empty() && !orb_descriptors.empty()) {
    it->second = local_matches(ref.orb_descriptors, orb_descriptors);
  }
  return it->second;
}

bool MapLocalizer::estimate_cluster_seed(size_t cluster_center_idx, const WindowEntry& query,
                                         Eigen::Isometry3d& X_seed_out, bool sparse) {
  const int required = sparse ? std::max(20,cfg_.min_pnp_inliers) : cfg_.min_pnp_inliers;
  const bool two_way = sparse || state_==RelocState::TRACKING;
  const auto& ref = map_.keyframes[cluster_center_idx];
  const Eigen::Isometry3d& E = map_.calibration.T_base_camera;

  // 1. Two-way PLNet point/line endpoints (legacy ORB) + EPnP seed when sparse correspondences are available.
  if (!ref.orb_descriptors.empty() && !query.orb_descriptors.empty() &&
      !ref.camera_points.empty() && !query.keypoints.empty()) {
    const auto& matches = query.match(ref);
    std::vector<cv::Point3f> pts3d;
    std::vector<cv::Point2f> px2d;
    std::vector<int> query_indices, reference_indices;
    for (const auto& m : matches) {
      if (m.distance > 55 || size_t(m.queryIdx)>=ref.camera_points.size() ||
          size_t(m.trainIdx)>=query.keypoints.size()) continue;
      const auto& pixel = query.keypoints[m.trainIdx].pt;
      if (!(pixel.x>=0 && pixel.y>=0 && pixel.x<map_.calibration.width &&
            pixel.y<map_.calibration.height)) continue;
      const auto& p3 = ref.camera_points[m.queryIdx];
      if (!std::isfinite(p3.x) || !std::isfinite(p3.y) ||
          !(p3.z>.25f && p3.z<=30.f)) continue;
      if (sparse && (size_t(m.trainIdx)>=query.triangulated.size() ||
                     !query.triangulated[m.trainIdx])) continue;
      if (two_way) {
        if (size_t(m.trainIdx)>=query.camera_points.size()) continue;
        const auto& point = query.camera_points[m.trainIdx];
        if (!(point.z() > 0.25) || !point.allFinite() ||
            (sparse && (point.z()<.5 || point.z()>30.))) continue;
        query_indices.push_back(m.trainIdx);
      }
      reference_indices.push_back(m.queryIdx);
      pts3d.push_back(p3);
      px2d.push_back(query.keypoints[m.trainIdx].pt);
    }
    if (static_cast<int>(pts3d.size()) >= required) {
      cv::Mat rvec, tvec, inliers;
      const double limit = two_way ?
          SharedAlignOptions::max_reprojection_px : cfg_.pnp_reproj_px;
      const bool ok = cv::solvePnPRansac(pts3d, px2d, full_K_, cv::noArray(), rvec, tvec,
                                         false, 100, limit, 0.99, inliers,
                                         cv::SOLVEPNP_EPNP);
      if (ok) inliers=verify_line_inliers(ref.orb_descriptors,reference_indices,
          pts3d,px2d,full_K_,rvec,tvec,inliers,limit);
      if (ok && inliers.rows >= required) {
        std::vector<cv::Point3f> in3;
        std::vector<cv::Point2f> in2;
        for (int i = 0; i < inliers.rows; ++i) {
          in3.push_back(pts3d[inliers.at<int>(i)]);
          in2.push_back(px2d[inliers.at<int>(i)]);
        }
        cv::solvePnPRefineLM(in3, in2, full_K_, cv::noArray(), rvec, tvec);
        cv::Mat R_mat;
        cv::Rodrigues(rvec, R_mat);
        Eigen::Isometry3d T_qcam_rcam = Eigen::Isometry3d::Identity();
        for (int r = 0; r < 3; ++r) {
          T_qcam_rcam.translation()[r] = tvec.at<double>(r);
          for (int c = 0; c < 3; ++c) T_qcam_rcam.linear()(r, c) = R_mat.at<double>(r, c);
        }
        if (two_way) {
          // A forward-only PnP solution can cross a depth edge. Require
          // the same two-way pixel support as in the joint solve.
          const Eigen::Vector2d focal(full_K_(0, 0), full_K_(1, 1));
          const auto T_rcam_qcam = T_qcam_rcam.inverse();
          int supported = 0;
          for (int i = 0; i < inliers.rows; ++i) {
            const int idx = inliers.at<int>(i);
            const auto& p = pts3d[idx];
            const Eigen::Vector3d r(p.x, p.y, p.z);
            const auto& q = query.camera_points[query_indices[idx]];
            const Eigen::Vector3d pr = T_rcam_qcam * q, pq = T_qcam_rcam * r;
            if (pr.z() > 0 && pq.z() > 0 &&
                focal.cwiseProduct(pr.hnormalized() - r.hnormalized()).squaredNorm() < limit * limit &&
                focal.cwiseProduct(pq.hnormalized() - q.hnormalized()).squaredNorm() < limit * limit) {
              ++supported;
            }
          }
          if (supported < required) return false;
          if (sparse) {
            // Validate both 3D-to-image directions on the same consensus.
            // A feature on the wrong side of an edge can fit forward EPnP
            // while its live triangulation projects far outside the map pixel.
            std::vector<cv::Point3f> reverse3;
            std::vector<cv::Point2f> reverse2;
            for (int i=0;i<inliers.rows;++i) {
              const int j=inliers.at<int>(i);
              const auto& q=query.camera_points[query_indices[j]];
              const auto& r=pts3d[j];
              reverse3.emplace_back(q.x(),q.y(),q.z());
              reverse2.emplace_back(full_K_(0,0)*r.x/r.z+full_K_(0,2),
                                    full_K_(1,1)*r.y/r.z+full_K_(1,2));
            }
            cv::Mat rv,tv,idx,rot;
            if (!cv::solvePnPRansac(reverse3,reverse2,full_K_,cv::noArray(),rv,tv,false,
                                    100,limit,.99,idx,cv::SOLVEPNP_EPNP) || idx.rows<required) return false;
            cv::Rodrigues(rv,rot);
            Eigen::Isometry3d reverse=Eigen::Isometry3d::Identity();
            for (int i=0;i<3;++i) {
              reverse.translation()[i]=tv.at<double>(i);
              for(int j=0;j<3;++j) reverse.linear()(i,j)=rot.at<double>(i,j);
            }
            const auto cycle=reverse*T_qcam_rcam;
            if (!(cycle.translation().norm()<.08 && Eigen::AngleAxisd(cycle.linear()).angle()<M_PI/60))
              return false;
          }
        }
        const Eigen::Isometry3d Z_base = E * T_qcam_rcam.inverse() * E.inverse();
        X_seed_out = ref.T_map_base * Z_base * query.T_odom_base.inverse();
        return true;
      }
    }
  }

  if (two_way) return false;
  // 2. Fallback anchor yaw-grid seed around reference pose when global descriptor recalled
  //    under cross-day illumination or textureless geometry.
  if (ref.depth_lowres_m.empty() || query.depth_160x120.empty()) return false;
  ReferenceViewInput rview{ref.keyframe_id, ref.T_map_base * E, ref.depth_lowres_m.ptr<float>()};
  QueryViewInput qview{query.T_odom_cam, query.depth_160x120.ptr<float>()};
  double best_score = -1.0;
  Eigen::Isometry3d best_X = Eigen::Isometry3d::Identity();
  for (double dyaw_deg : {0.0, -15.0, 15.0, -30.0, 30.0, 180.0}) {
    Eigen::Isometry3d dR = Eigen::Isometry3d::Identity();
    dR.linear() = Eigen::AngleAxisd(dyaw_deg * M_PI / 180.0, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    const Eigen::Isometry3d X_cand = (ref.T_map_base * dR) * query.T_odom_base.inverse();
    const auto ev = gpu_aligner_.evaluate(lowres_K_, {rview}, {qview}, X_cand, cfg_.align_opts);
    const double score = ev.joint_coverage - 3.0 * ev.max_occlusion;
    if (ev.joint_coverage >= 0.20 && score > best_score) {
      best_score = score;
      best_X = X_cand;
    }
  }
  if (best_score < 0.0) return false;
  X_seed_out = best_X;
  return true;
}

void MapLocalizer::match_tracking_view(const WindowEntry& frame, const MapKeyframeRecord& ref,
                                       size_t slot, QueryViewInput& query) const {
  if (frame.camera_points.empty() || ref.orb_descriptors.empty()) return;
  const auto& matches = frame.match(ref);
  for (const auto& match : matches) {
    if (match.distance>55 || size_t(match.queryIdx)>=ref.camera_points.size() ||
        size_t(match.trainIdx)>=frame.camera_points.size()) continue;
    const auto& p = ref.camera_points[match.queryIdx];
    const auto& q = frame.camera_points[match.trainIdx];
    // MapPackage retains metric ORB depths beyond the 5.5 m dense
    // surface band. Their angular information is still useful on a turn.
    if (!(p.z>.25 && q.z()>.25) || !std::isfinite(p.x) || !std::isfinite(p.y) ||
        !std::isfinite(p.z) || !q.allFinite()) continue;
    query.matches.push_back({slot, {p.x, p.y, p.z}, q});
  }
}

bool MapLocalizer::stereo_consensus(Eigen::Isometry3d& result, bool& ambiguous) {
  if (window_.size()<2) return false;
  const auto& a=window_[window_.size()-2];
  const auto& b=window_.back();
  if (b.stamp_ns<=a.stamp_ns || b.stamp_ns-a.stamp_ns>2000000000LL) return false;
  // Independently solve the last two exposures against the union of BoW and
  // SALAD candidates. A second spatially separate solution blocks a cold lock.
  std::vector<Eigen::Isometry3d> prior;
  for (size_t idx:retrieve_candidate_clusters(a)) {
    Eigen::Isometry3d seed;
    if (estimate_cluster_seed(idx,a,seed,true)) prior.push_back(seed);
  }
  if (prior.empty()) return false;
  bool found=false;
  const bool near_depth=cv::countNonZero((b.depth_160x120>.25f)&(b.depth_160x120<5.5f))>=300;
  for (size_t idx:retrieve_candidate_clusters(b)) {
    Eigen::Isometry3d seed;
    if (!estimate_cluster_seed(idx,b,seed,true)) continue;
    // Dense rank loss is expected over level ground. A contradiction in
    // observed free space at the stereo pose remains negative evidence.
    const auto& ref=map_.keyframes[idx];
    if (near_depth && !ref.depth_lowres_m.empty()) {
      ReferenceViewInput reference{ref.keyframe_id, ref.T_map_base*map_.calibration.T_base_camera,
                                   ref.depth_lowres_m.ptr<float>()};
      QueryViewInput live{b.T_odom_cam, b.depth_160x120.ptr<float>()};
      live.edges=b.edges.data();
      const auto check=gpu_aligner_.evaluate(lowres_K_, {reference}, {live}, seed, cfg_.align_opts);
      if (std::any_of(check.pairs.begin(),check.pairs.end(),[&](const auto& pair) {
            return (pair.forward_visible>=300 &&
                    pair.unexplained_conflicts>=cfg_.align_opts.max_occlusion_ratio*pair.forward_visible) ||
                   (pair.reverse_visible>=300 &&
                    pair.reverse_conflicts>=cfg_.align_opts.max_occlusion_ratio*pair.reverse_visible);
          })) continue;
    }
    const auto now=seed*b.T_odom_base;
    if (state_==RelocState::TRACKING) {
      const auto deviation=(active_T_map_odom_*b.T_odom_base).inverse()*now;
      if (deviation.translation().norm()>.35 || Eigen::AngleAxisd(deviation.linear()).angle()>.20) continue;
    } else if (in_ambiguous_zone(now.translation())) {
      ambiguous=true;
      return false;
    }
    for (const auto& prev:prior) {
      const auto residual=(prev*b.T_odom_base).inverse()*now;
      if (!(residual.translation().norm()<.08 && Eigen::AngleAxisd(residual.linear()).angle()<M_PI/60)) continue;
      if (found) {
        const auto delta=(result*b.T_odom_base).inverse()*now;
        if (delta.translation().norm()>.35 || Eigen::AngleAxisd(delta.linear()).angle()>.20) {
          ambiguous=true;
          return false;
        }
      }
      result=seed;
      found=true;
    }
  }
  return found;
}

// Count all intermediate turns, including steps below the odometry jitter
// threshold at the end of the sequence. Use the same gate before switching maps.
static bool advance_tracking_path(const LocalizerQueryFrame& frame, int64_t stamp,
                                  Eigen::Vector2d& anchor, double& distance, double limit) {
  if (frame.stamp_ns < stamp || !(limit>0 && std::isfinite(limit))) return false;
  auto advance = [&](const Eigen::Vector3d& p) {
    const double step = (p.head<2>() - anchor).norm();
    if (!p.allFinite() || distance + step > limit) return false;
    if (step >= .05) {
      distance += step;
      anchor = p.head<2>();
    }
    return true;
  };
  for (const auto& p : frame.intermediate_odom_positions) if (!advance(p)) return false;
  return advance(frame.T_odom_base.translation());
}

bool MapLocalizer::can_propagate(const LocalizerQueryFrame& frame) const {
  auto anchor = distance_anchor_xy_;
  double distance = distance_since_strong_m_;
  return state_ == RelocState::TRACKING && frame.session_id == session_id_ && !frame.vio_degraded &&
         advance_tracking_path(frame, last_strong_stamp_ns_, anchor, distance, propagation_limit(frame));
}

LocalizerDecision MapLocalizer::observe(const LocalizerQueryFrame& frame) {
  if (frame.session_id != 0 && frame.session_id != session_id_) {
    reset_session(frame.session_id);
  }
  LocalizerDecision out;
  out.session_id = session_id_;
  out.map_version = map_.map_version;
  out.floor_id = map_.floor_id;
  out.stamp_ns = frame.stamp_ns;
  out.last_alignment_stamp_ns = frame.stamp_ns;

  if (frame.vio_degraded) {
    window_.clear();
    active_hypotheses_.clear();
    has_disambig_origin_ = false;
    max_disambig_dist_m_ = 0.0;
    max_disambig_yaw_rad_ = 0.0;
    state_ = RelocState::VIO_DEGRADED;
    out.valid = false;
    out.state = state_;
    out.reason = "VIO degraded";
    return out;
  }
  if (frame.atlas_ambiguous) {
    reset_session(session_id_);
    out.state = state_ = RelocState::AMBIGUOUS;
    out.reason = frame.atlas_reason;
    return out;
  }
  if (map_.keyframes.empty() || (frame.depth_full_or_lowres_m.empty() && !frame.outdoor)) {
    out.valid = false;
    out.state = RelocState::UNINITIALIZED;
    out.reason = "Empty map index or missing depth";
    return out;
  }

  const Eigen::Isometry3d& E = map_.calibration.T_base_camera;
  WindowEntry entry;
  entry.stamp_ns = frame.stamp_ns;
  entry.T_odom_base = frame.T_odom_base;
  entry.T_odom_cam = frame.T_odom_base * E;
  // 上游可以在下一帧复用描述子缓冲区。滑窗保留独立副本，保证历史匹配的行号仍对应同一批关键点。
  entry.orb_descriptors = frame.orb_descriptors.clone();
  entry.keypoints = frame.keypoints;
  // Offline callers can supply their own triangulated 3-D point arrays.
  // Native RGB-D backprojections alone must not satisfy the stereo fallback.
  if (frame.outdoor && frame.camera_points.size()==frame.keypoints.size()) {
    entry.triangulated=frame.triangulated;
    if (entry.triangulated.empty()) entry.triangulated.assign(frame.camera_points.size(),1);
  }
  entry.bow_words = frame.bow_words;
  entry.global_descriptor = frame.global_descriptor;
  entry.depth_160x120 = to_lowres(frame.depth_full_or_lowres_m, lowres_K_.width);
  if (entry.depth_160x120.empty()) entry.depth_160x120=cv::Mat::zeros(120,lowres_K_.width,CV_32F);
  entry.edges = depth_edge_mask(entry.depth_160x120.ptr<float>(), lowres_K_.width);
  if (!entry.orb_descriptors.empty()) {
    // Sample the original aligned depth while the RGB-D buffer is alive.
    // The map stores the same optical-frame points for its ORB rows.
    const auto& depth = frame.depth_full_or_lowres_m;
    const auto& cal = map_.calibration;
    entry.camera_points.reserve(entry.keypoints.size());
    for (size_t i=0;i<entry.keypoints.size();++i) {
      if (frame.camera_points.size()==entry.keypoints.size()) {
        const auto& pt=frame.camera_points[i];
        entry.camera_points.emplace_back(pt.x,pt.y,pt.z);
        continue;
      }
      const auto& kp=entry.keypoints[i];
      if (depth.empty() || !std::isfinite(kp.pt.x) || !std::isfinite(kp.pt.y) ||
          kp.pt.x<0 || kp.pt.y<0 || kp.pt.x>=cal.width || kp.pt.y>=cal.height) {
        entry.camera_points.emplace_back(NAN,NAN,NAN);
        continue;
      }
      const int u = std::min(depth.cols - 1, cvRound(kp.pt.x * depth.cols / cal.width));
      const int v = std::min(depth.rows - 1, cvRound(kp.pt.y * depth.rows / cal.height));
      const double z = depth.at<float>(v, u);
      entry.camera_points.emplace_back((kp.pt.x - full_K_(0, 2)) * z / full_K_(0, 0),
                                       (kp.pt.y - full_K_(1, 2)) * z / full_K_(1, 1), z);
    }
  }
  window_.push_back(std::move(entry));
  while (window_.size() > std::max<size_t>(3, cfg_.short_window_capacity)) {
    window_.pop_front();
  }

  stair_since_fix_ |= frame.on_stairs;
  if (state_==RelocState::TRACKING &&
      !advance_tracking_path(frame,last_strong_stamp_ns_,distance_anchor_xy_,
                             distance_since_strong_m_,propagation_limit(frame))) {
    reset_session(session_id_);
    out.state=state_=RelocState::LOST;
    out.reason="Odometry propagation distance exhausted";
    return out;
  }

  if (frame.atlas_seed) {
    // Verify the metric seed in the chosen submap on the very first exposure.
    // Bound the correction at the camera, independent of odometry origin.
    const auto& live = window_.back();
    QueryViewInput q{live.T_odom_cam, live.depth_160x120.ptr<float>()};
    q.edges = live.edges.data();
    std::vector<ReferenceViewInput> refs;
    for (size_t index : select_complementary_views(lowres_K_, candidates_, q,
         *frame.atlas_seed, cfg_.complementary_views_k)) refs.push_back(candidates_[index]);
    if (!refs.empty()) {
      const auto solution = gpu_aligner_.solve(lowres_K_, refs, {q}, *frame.atlas_seed, cfg_.align_opts);
      const auto delta = (*frame.atlas_seed * live.T_odom_cam).inverse() * solution.T_map_odom * live.T_odom_cam;
      // Only a registered station supplies independent metric evidence on a
      // degenerate surface. An odometry-only seed must pass observability too.
      if ((solution.accepted || frame.registered_station) && solution.geometry_consistent &&
          solution.valid_query_pixels >= 300 &&
          delta.translation().norm() < .20 && Eigen::AngleAxisd(delta.linear()).angle() < .12) {
        active_hypotheses_.clear();
        active_T_map_odom_ = solution.accepted ? solution.T_map_odom : *frame.atlas_seed;
        last_strong_stamp_ns_ = frame.stamp_ns;
        consecutive_losses_ = 0;
        distance_since_strong_m_ = 0;
        distance_anchor_xy_ = frame.T_odom_base.translation().head<2>();
        out.valid = true;
        out.state = state_ = RelocState::TRACKING;
        out.T_map_odom = active_T_map_odom_;
        out.joint_coverage = solution.joint_coverage;
        out.xy_uncertainty_m = solution.accepted ? solution.xy_uncertainty_m : .20;
        last_uncertainty_m_=out.xy_uncertainty_m;
        stair_since_fix_=frame.on_stairs;
        out.reason = frame.atlas_reason + " verified with depth";
        return out;
      }
    }
    if (state_!=RelocState::TRACKING) {
      reset_session(session_id_);
      out.state = state_ = RelocState::AMBIGUOUS;
      out.reason = frame.atlas_reason + " failed dense verification";
      return out;
    }
  }
  // A downward-looking camera can see thousands of valid ground pixels
  // without constraining XY or yaw. Try stereo once per exposure, either
  // immediately in a dropout or after the dense solver finds no strong fit.
  bool stereo_attempted=false;
  auto try_stereo = [&]() {
    if (!frame.outdoor || stereo_attempted || window_.size()<2) return false;
    stereo_attempted=true;
    Eigen::Isometry3d solution;
    bool disputed=false;
    if (stereo_consensus(solution,disputed)) {
      last_strong_stamp_ns_=frame.stamp_ns;
      distance_since_strong_m_=0;
      distance_anchor_xy_=frame.T_odom_base.translation().head<2>();
      stair_since_fix_=frame.on_stairs;
      consecutive_losses_=0;
      active_hypotheses_.clear();
      has_disambig_origin_=false;
      max_disambig_dist_m_=max_disambig_yaw_rad_=0;
      out.valid=true;
      out.publish_alignment=true;
      out.last_alignment_stamp_ns=frame.stamp_ns;
      out.T_map_odom=active_T_map_odom_=solution;
      out.state=state_=RelocState::TRACKING;
      out.xy_uncertainty_m=last_uncertainty_m_=.08;
      out.competing_hypotheses=1;
      out.reason="Two-frame bidirectional stereo EPnP";
      return true;
    }
    if (!disputed) return false;
    reset_session(session_id_);
    out.state=state_=RelocState::AMBIGUOUS;
    out.reason="Competing stereo matches";
    return true;
  };
  if (frame.outdoor) {
    const auto& depth=window_.back().depth_160x120;
    const int pixels=cv::countNonZero((depth>.25f)&(depth<5.5f));
    if (pixels<300 && try_stereo()) return out;
  }
  if (window_.size() < 3 && state_ == RelocState::TRACKING) {
    out.state = state_;
    out.valid = true;
    out.xy_uncertainty_m=last_uncertainty_m_;
    out.publish_alignment = false;
    out.last_alignment_stamp_ns = last_strong_stamp_ns_;
    out.T_map_odom = active_T_map_odom_;
    return out;
  }
  if (window_.size() < 3) {
    state_ = RelocState::AMBIGUOUS;
    out.state = state_;
    out.reason = "Waiting for multi-frame fit and independent holdout";
    return out;
  }

  // 倒数第二帧是参与检索和拟合的最新曝光。最后一帧留给独立验证，
  // 避免用生成位姿假设的同一帧再次证明该假设。
  const auto& latest_fit = window_[window_.size() - 2];
  QueryViewInput holdout{window_.back().T_odom_cam, window_.back().depth_160x120.ptr<float>()};

  const bool tracking = state_ == RelocState::TRACKING;
  holdout.edges = window_.back().edges.data();
  const auto& candidates = candidates_;
  auto same_region = [&](const Eigen::Isometry3d& a, const Eigen::Isometry3d& b) {
    const Eigen::Isometry3d pa = a * latest_fit.T_odom_base, pb = b * latest_fit.T_odom_base;
    return (pa.translation() - pb.translation()).norm() < cfg_.competing_separation_m &&
           angle_diff(pose_yaw(pa), pose_yaw(pb)) < cfg_.competing_yaw_rad;
  };
  bool fully_occluded = false;
  auto try_alignment = [&](const Eigen::Isometry3d& initial, bool expanded, Hypothesis& hypothesis) {
    const double baseline = expanded ? 3.2 : cfg_.cluster_radius_m;
    auto options = cfg_.align_opts;
    options.use_vio_prior = tracking;
    options.focal_px = {full_K_(0, 0), full_K_(1, 1)};
    options.min_visual_inliers = cfg_.min_pnp_inliers;
    if (tracking && expanded) {
      // A local correction may start outside the 2.5 px convergence basin.
      // Reuse EPnP on the most similar co-visible reference. The VIO prior
      // stays at the last verified X; the held-out frame is never a seed.
      const Eigen::Isometry3d predicted = initial * latest_fit.T_odom_cam;
      double best_score = 0;
      size_t best_idx = 0;
      for (size_t i = 0; i < map_.keyframes.size(); ++i) {
        const auto& ref = map_.keyframes[i];
        const auto delta = (ref.T_map_base * E).inverse() * predicted;
        if (delta.translation().norm() > baseline ||
            delta.linear()(2, 2) < std::cos(cfg_.cluster_yaw_rad)) continue;
        const double score = bow_l1_score(latest_fit.bow_words, ref.bow_words);
        if (score > best_score) {
          best_score = score;
          best_idx = i;
        }
      }
      Eigen::Isometry3d visual;
      if (best_score > 0 && estimate_cluster_seed(best_idx, latest_fit, visual) &&
          same_region(visual, initial)) options.tracking_seed = visual;
    }
    const auto& seed = options.tracking_seed ? *options.tracking_seed : initial;
    auto select_holdout = [&](const Eigen::Isometry3d& X) {
      // 留出帧的粗筛允许高冲突候选进入验证。例如错误位姿可能把实体墙对准门洞，
      // 若提前剔除这类参考帧，最终验证就看不到穿墙的反证。下方 evaluate 仍使用原冲突阈值。
      return select_complementary_views(lowres_K_, candidates, holdout, X, cfg_.complementary_views_k,
                                        baseline, std::numeric_limits<double>::infinity(), &fully_occluded);
    };
    // refs 对本次拟合涉及的参考帧去重。slots[i] 将全图候选下标映射到本次求解的局部下标，
    // 初值 candidates.size() 表示尚未分配。每个曝光只记录自己选中的参考帧，避免转弯前后错误交叉配对。
    std::vector<ReferenceViewInput> refs;
    std::vector<size_t> slots(candidates.size(), candidates.size());
    std::vector<QueryViewInput> queries;
    // On local recovery keep the two most recent fitting exposures:
    // a pre-turn wall can be inconsistent with the new map neighborhood.
    const size_t first_fit = tracking && expanded ? window_.size() - 3 : 0;
    for (size_t t = first_fit; t + 1 < window_.size(); ++t) {
      QueryViewInput query{window_[t].T_odom_cam, window_[t].depth_160x120.ptr<float>()};
      query.edges = window_[t].edges.data();
      // 仅常规跟踪复用视图选择。冷启动的不同假设、扩大搜索范围的恢复过程及留出帧均重新选择。
      auto& cache = window_[t].tracking_views;
      const bool reusable = tracking && !expanded;
      // 将同一次曝光的光心分别用新旧初值变换到地图系。相机离里程计原点越远，
      // 微小转角引起的光心位移越大，因此只比较初值的平移分量会低估变化。
      // 同时要求光心位移小于 2 cm、旋转小于 1°。用 tr(R) = 1 + 2 cos(θ) 直接比较角度。
      const bool hit = reusable && cache &&
          ((seed * query.T_odom_cam.translation()) -
           (cache->seed * query.T_odom_cam.translation())).norm() < 0.02 &&
          (cache->seed.linear().transpose() * seed.linear()).trace() > 1 + 2 * std::cos(M_PI / 180);
      std::vector<size_t> selected;
      if (!hit) {
        selected = select_complementary_views(lowres_K_, candidates, query, seed,
                                              cfg_.complementary_views_k, baseline);
        // 只在重新筛选时更新基准位姿，防止连续小修正累积后仍命中旧选择。
        if (reusable) cache = WindowEntry::Selection{seed, selected};
      }
      for (size_t i : hit ? cache->indices : selected) {
        if (slots[i] == candidates.size()) {
          slots[i] = refs.size();
          refs.push_back(candidates[i]);
        }
        query.reference_indices.push_back(slots[i]);
        if (tracking) match_tracking_view(window_[t], *candidate_records_[i], slots[i], query);
      }
      // 求解器把空下标列表解释为使用全部参考帧。没有匹配视图的曝光必须直接跳过。
      if (!query.reference_indices.empty()) queries.push_back(std::move(query));
    }
    auto unsupported = [&] {
      if (tracking && expanded) select_holdout(seed);
      return false;
    };
    if (queries.size() < 2) return unsupported();
    if (!tracking) {
      // Competition is only known after every independent region has
      // been verified. Apply the stricter spectrum to competing places below.
      options.max_planar_condition = cfg_.max_unique_planar_condition;
    }
    auto& fit = hypothesis.fit;
    fit = gpu_aligner_.solve(lowres_K_, refs, queries, initial, options);
    // A weak but geometrically consistent region is still a competitor.
    // Only the winning cold-start hypothesis may authorize localization.
    if (!fit.geometry_consistent) return unsupported();
    size_t supported_frames = 0, last = queries.size();
    for (const auto& pair : fit.pairs) {
      if (pair.plane_residuals && pair.query_index != last) {
        last = pair.query_index;
        ++supported_frames;
      }
    }
    if (supported_frames < 2) return unsupported();
    std::vector<ReferenceViewInput> vrefs;
    for (auto i : select_holdout(fit.T_map_odom)) {
      vrefs.push_back(candidates[i]);
    }
    if (vrefs.empty()) return false;
    hypothesis.verify = gpu_aligner_.evaluate(lowres_K_, vrefs, {holdout}, fit.T_map_odom, cfg_.align_opts);
    hypothesis.T_map_odom = fit.T_map_odom;
    return hypothesis.verify.geometry_consistent;
  };

  auto record_strong_alignment = [&] {
    last_strong_stamp_ns_ = frame.stamp_ns;
    distance_since_strong_m_ = 0.0;
    distance_anchor_xy_ = frame.T_odom_base.translation().head<2>();
  };
  if (tracking) {

    for (bool expand : {false, true}) {

      Hypothesis attempt;
      if (!try_alignment(active_T_map_odom_, expand, attempt)) continue;
      if (!attempt.fit.accepted && try_stereo()) return out;
      if (attempt.fit.accepted) {
        record_strong_alignment();
        last_uncertainty_m_=attempt.fit.xy_uncertainty_m;
        stair_since_fix_=frame.on_stairs;
      }
      out.last_alignment_stamp_ns = last_strong_stamp_ns_;
      active_T_map_odom_ = attempt.T_map_odom;
      consecutive_losses_ = 0;
      out.valid = true;
      out.state = RelocState::TRACKING;
      out.T_map_odom = active_T_map_odom_;
      out.joint_coverage = attempt.verify.joint_coverage;
      out.xy_uncertainty_m = last_uncertainty_m_;
      out.competing_hypotheses = 1;
      out.reason = expand ? "Recovered with expanded history-map references" :
                            "Continuous history-map tracking";
      return out;
    }
    // A displaced but visible exposure becomes the next fit. Only an
    // entirely foreground-occluded exposure has no useful map geometry.
    // Distinguish an actually blocked lens from missing/weak depth on
    // reflective ground. Never use lack of returns as evidence of occlusion.
    const auto& d=window_.back().depth_160x120;
    const bool blocked=fully_occluded && cv::countNonZero((d>.25f)&(d<.50f)) > int(d.total()*.8);
    if (!blocked && try_stereo()) return out;
    consecutive_losses_=blocked ? consecutive_losses_+1 : 0;
    if (fully_occluded) window_.pop_back();
    if (consecutive_losses_>=4) {
      reset_session(session_id_);
      out.state=state_=RelocState::LOST;
      out.reason="Sensor blocked by sustained near foreground";
      return out;
    }
    // Failure count and elapsed wall time alone cannot invalidate a
    // stationary lock. Distance, VIO health and explicit ambiguity still do.
    out.valid = true;
    out.xy_uncertainty_m=last_uncertainty_m_;
    out.publish_alignment = false;
    out.last_alignment_stamp_ns = last_strong_stamp_ns_;
    out.state = RelocState::TRACKING;
    out.T_map_odom = active_T_map_odom_;
    out.competing_hypotheses = 1;
    out.reason = "Transient tracking miss; holding last verified alignment within expiry window";
    return out;
  }

  if (!has_disambig_origin_) {
    disambig_origin_odom_ = frame.T_odom_base;
    has_disambig_origin_ = true;
    max_disambig_dist_m_ = 0.0;
    max_disambig_yaw_rad_ = 0.0;
  } else {
    max_disambig_dist_m_ = std::max(
        max_disambig_dist_m_,
        (frame.T_odom_base.translation() - disambig_origin_odom_.translation()).norm());
    max_disambig_yaw_rad_ = std::max(
        max_disambig_yaw_rad_,
        angle_diff(pose_yaw(frame.T_odom_base), pose_yaw(disambig_origin_odom_)));
  }

  // Stage 3: Multi-hypothesis cold-start / recovery localization.
  std::vector<Hypothesis> seeds = std::move(active_hypotheses_);
  // A surviving X propagates with odometry even after its query images
  // leave the fitting window. A missing retrieval is not negative evidence.
  const auto retrieved = retrieve_candidate_clusters(latest_fit);
  for (size_t idx : retrieved) {
    Eigen::Isometry3d X_seed;
    if (!estimate_cluster_seed(idx, latest_fit, X_seed)) continue;
    if (std::none_of(seeds.begin(), seeds.end(), [&](const Hypothesis& h) {
          return same_region(h.T_map_odom, X_seed);
        })) {
      seeds.emplace_back().T_map_odom = X_seed;
    }
  }

  active_hypotheses_.clear();
  for (auto& candidate : seeds) {
    const Eigen::Isometry3d seed = candidate.T_map_odom;
    if (!try_alignment(seed, true, candidate)) continue;
    auto duplicate = std::find_if(active_hypotheses_.begin(), active_hypotheses_.end(),
                                 [&](const Hypothesis& h) {
      return same_region(h.T_map_odom, candidate.T_map_odom);
    });
    if (duplicate == active_hypotheses_.end()) {
      active_hypotheses_.push_back(std::move(candidate));
    } else if (candidate.fit.huber_cost < duplicate->fit.huber_cost) {
      *duplicate = std::move(candidate);
    }
  }

  auto& survivors = active_hypotheses_;
  out.competing_hypotheses = survivors.size();
  for (auto& h : survivors) {
    ++h.verified_frames;
    auto& history = h.evidence;
    const bool contested = survivors.size() > 1 ||
        in_ambiguous_zone((h.T_map_odom * frame.T_odom_base).translation()) ||
        in_ambiguous_zone((h.T_map_odom * window_.front().T_odom_base).translation());
    // Repeated views at one pose must not vote down a competing region.
    // Retain distinct positions across short windows, including turns.
    if (history.empty() ||
        (frame.T_odom_base.translation() - history.back().T_odom_base.translation()).head<2>().norm() >= 0.05 ||
        angle_diff(pose_yaw(frame.T_odom_base), pose_yaw(history.back().T_odom_base)) >= cfg_.disambig_min_yaw_rad) {
      history.push_back({frame.T_odom_base, 0.0, 0.0, false});
      if (history.size() > 3) history.pop_front();
    }
    auto& sample = history.back();
    // A free-space violation has at least the occlusion-margin
    // residual. Charge its Huber lower bound once per position.
    const double delta = cfg_.align_opts.huber_delta_m;
    constexpr double margin = SharedAlignOptions::occlusion_margin_m;
    const double violation_cost = delta >= margin ? 0.5 * margin * margin : delta * (margin - 0.5 * delta);
    sample.max_occlusion = std::max({sample.max_occlusion, h.fit.max_occlusion, h.verify.max_occlusion});
    sample.cost = h.fit.huber_cost + sample.max_occlusion * violation_cost;
    sample.contested |= contested;
    h.mean_cost = 0;
    h.contested = false;
    for (const auto& e : history) {
      h.mean_cost += e.cost;
      h.contested |= e.contested;
    }
    h.mean_cost /= history.size();
  }
  std::sort(survivors.begin(), survivors.end(), [](const Hypothesis& a, const Hypothesis& b) {
    return a.mean_cost < b.mean_cost;
  });
  out.state = state_ = state_ == RelocState::LOST ? RelocState::LOST : RelocState::AMBIGUOUS;
  if (survivors.empty()) {
    if (try_stereo()) return out;
    out.reason = "No hypothesis passed geometric coverage and free-space verification (H0)";
    return out;
  }
  const auto& best = survivors.front();
  out.joint_coverage = best.verify.joint_coverage;
  out.xy_uncertainty_m = last_uncertainty_m_ = best.fit.xy_uncertainty_m;
  const bool strict = best.fit.accepted &&
      best.fit.min_planar_eigenvalue >= cfg_.min_cold_planar_eigenvalue &&
      best.fit.planar_condition <= cfg_.max_cold_planar_condition;
  if (!best.fit.accepted || (best.contested && !strict)) {
    // No sparse shortcut past competing regions or an ambiguous corridor.
    if (!best.contested && !best.fit.accepted && try_stereo()) return out;
    out.reason = "Insufficient planar observability for cold start (H0)";
    return out;
  }
  // A strictly observable, unique static start can be confirmed by
  // successive held-out exposures. Repeated poses cannot disambiguate
  // competitors or qualify for the less restrictive spectrum.
  if (best.verified_frames < 2 ||
      (best.evidence.size() < 2 && (!strict || best.contested || max_disambig_dist_m_ >= 0.05))) {
    out.state = state_ = RelocState::AMBIGUOUS;
    out.reason = "Waiting for independent views to verify the location";
    return out;
  }
  if (survivors.size() > 1 &&
      survivors[1].mean_cost < cfg_.cost_margin_ratio * std::max(1e-7, best.mean_cost)) {
    out.state = state_ = RelocState::AMBIGUOUS;
    out.reason = "Multiple periodic/symmetric hypotheses alive; requires motion excitation";
    return out;
  }
  if (best.contested &&
      std::max(window_motion_dist_m(), max_disambig_dist_m_) < cfg_.disambig_min_dist_m &&
      std::max(window_motion_yaw_rad(), max_disambig_yaw_rad_) < cfg_.disambig_min_yaw_rad) {
    out.state = state_ = RelocState::AMBIGUOUS;
    out.reason = "In ambiguous periodic corridor; static/micro-motion release forbidden";
    return out;
  }

  state_ = RelocState::TRACKING;
  record_strong_alignment();
  active_T_map_odom_ = best.T_map_odom;
  active_hypotheses_.clear();
  consecutive_losses_ = 0;
  has_disambig_origin_ = false;
  max_disambig_dist_m_ = 0.0;
  max_disambig_yaw_rad_ = 0.0;
  out.valid = true;
  out.state = RelocState::TRACKING;
  out.T_map_odom = active_T_map_odom_;
  out.reason = "Cold-start localization verified";
  return out;
}

}  // namespace dsg_reasoner_bridge
