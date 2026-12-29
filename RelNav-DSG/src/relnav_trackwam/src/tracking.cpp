#include "trackwam_trt_engine.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <opencv2/core.hpp>
#include <stdexcept>

namespace relnav_trackwam {
Window History::append(int64_t stamp, std::vector<float> patches) {
  if (stamp <= 0 || (!entries_.empty() && stamp <= entries_.back().stamp) ||
      patches.size() != kTokens)
    throw std::invalid_argument("Noncausal frame or incorrect DINO dimensions");
  if (entries_.size() == 40) entries_.pop_front();
  entries_.push_back({stamp, std::move(patches)});
  Window result;
  // Upstream searchsorted(side=right)-1. Never choose a later frame, except
  // for padding with the oldest available observation at session startup.
  auto it = entries_.begin();
  for (int i = 0; i < 4; ++i) {
    const int64_t limit = stamp - (3 - i) * 500'000'000LL;
    while (std::next(it) != entries_.end() && std::next(it)->stamp <= limit) ++it;
    result.data[i] = it->patches.data();
    result.times[i] = (it->stamp - stamp) * 1e-9;
  }
  return result;
}

Descriptor appearance(const float* patches, const cv::Mat& mask, const cv::Rect& box) {
  Descriptor result{};
  // Each patch covers 1/16 of each original image dimension. Weight narrow
  // subjects by their covered pixels instead of discarding every partial patch.
  for (int y = 0; y < 16; ++y) {
    for (int x = 0; x < 16; ++x) {
      cv::Rect region(cv::Point(x * mask.cols / 16, y * mask.rows / 16),
                      cv::Point((x + 1) * mask.cols / 16, (y + 1) * mask.rows / 16));
      region &= box;
      if (region.empty()) continue;
      const int weight = cv::countNonZero(mask(region));
      if (!weight) continue;
      const float* token = patches + (16 * y + x) * 384;
      for (size_t i = 0; i < result.size(); ++i) result[i] += weight * token[i];
    }
  }
  const double norm = std::sqrt(std::inner_product(result.begin(), result.end(), result.begin(), 0.0));
  if (!std::isfinite(norm) || norm < 1e-6) throw std::runtime_error("Invalid person descriptor");
  for (float& channel : result) channel /= norm;
  return result;
}

float similarity(const Descriptor& a, const Descriptor& b) {
  return std::clamp(std::inner_product(a.begin(), a.end(), b.begin(), 0.f), 0.f, 1.f);
}

PolarInput polar(int64_t timestamp, int64_t measurement, double range, double bearing) {
  // A rejected UWB sample falls back to RGB without retaining raw stale data.
  if (measurement <= 0 || timestamp < measurement || timestamp - measurement > 500'000'000 ||
      !std::isfinite(range) || range <= 0 || range > 1000 ||
      !std::isfinite(bearing) || std::abs(bearing) > 3.141593)
    return {};
  return {float(range), float(bearing), float((timestamp - measurement) * 1e-9), 1.f};
}

void IdentityGate::halt() {
  state_ = State::Halt;
  confirmations_ = 0;
  last_seen_ = last_detection_ = 0;
  confidence_ = 0;
}

State IdentityGate::update(int64_t now, int64_t detection, const std::vector<Candidate>& people) {
  auto reject = [this]() { halt(); return state_; };
  if (detection <= 0 || detection < last_detection_ || detection > now ||
      now - detection > 200'000'000)
    return reject();  // A detector outage is not evidence of a short occlusion.
  const bool fresh = detection != last_detection_;
  last_detection_ = detection;
  Candidate best{0, false};
  float second = 0;
  for (const Candidate& candidate : people) {
    if (!std::isfinite(candidate.score)) return reject();
    if (candidate.score > best.score) {
      second = best.score;
      best = candidate;
    } else {
      second = std::max(candidate.score, second);
    }
  }
  confidence_ = best.score;
  // Compare *all* people, including those outside the predicted bearing.
  if (second >= .57f && best.score - second <= .080001f) return reject();
  // Bearing is a tie-breaker, not independent identity evidence. Pitch and
  // elevation changes can make the projected bearing miss an isolated target.
  if (best.score >= .65f && (second < .57f || best.on_ray)) {
    if (fresh) ++confirmations_;
    if (state_ == State::Stable || confirmations_ >= 3) {
      last_seen_ = detection;
      state_ = State::Stable;
      confirmations_ = 3;
    }
    // While rechecking an occluded target, the 3 s timeout still applies.
  } else {
    confirmations_ = 0;
    if (state_ == State::Stable) state_ = State::Predicting;
  }
  if (state_ == State::Predicting && now - last_seen_ > 3'000'000'000LL) return reject();
  return state_;
}

std::array<Pose2, 7> reference(const Prediction& p, Pose2 base, State state,
                              double range, double standoff, Guidance guide) {
  if (state == State::Halt || !std::isfinite(range) || range <= 0 ||
      !(standoff>=.75 && std::isfinite(standoff)) ||
      !(guide.horizon_s>=1. && guide.horizon_s<=1.5 && guide.speed_mps>0 &&
        std::isfinite(guide.speed_mps) && std::isfinite(guide.vx) && std::isfinite(guide.vy)))
    throw std::invalid_argument("Invalid trajectory state");
  const double c = std::cos(base.yaw), s = std::sin(base.yaw);
  // The 1–1.5 s lead is a geometric lookahead only. Keep the seven
  // reference samples 100 ms apart and bound travel at each individual time.
  const bool metric=guide.metric && state==State::Stable && range>standoff;
  const double theta=std::atan2(p.target[2],p.target[1]);
  const double tx=range*std::cos(theta), ty=range*std::sin(theta);
  const double vx=metric ? c*guide.vx+s*guide.vy : 0.;
  const double vy=metric ? c*guide.vy-s*guide.vx : 0.;
  const double fx=tx+guide.horizon_s*vx, fy=ty+guide.horizon_s*vy;
  const double anchor=std::max(0.,std::hypot(fx,fy)-standoff);
  const double angle=std::atan2(fy,fx);
  const double step=.1*(state==State::Predicting ? std::min(.35,guide.speed_mps) : guide.speed_mps);
  double travelled=0.;
  Pose2 prior{};
  std::array<Pose2, 7> out;
  for (int i = 0; i < 7; ++i) {
    const float* raw = p.poses.data() + 4 * i;
    for (int j = 0; j < 4; ++j)
      if (!std::isfinite(raw[j])) throw std::runtime_error("Nonfinite waypoint");
    if (std::hypot(raw[2], raw[3]) < 1e-5) throw std::runtime_error("Invalid waypoint yaw");
    double x=raw[0],y=raw[1],yaw=std::atan2(raw[2],raw[3]);
    if (metric) {
      // Retain the policy's lateral curvature around the calibrated chord.
      // Radial scale and terminal direction come from the actual observation.
      const double f=(i+1)/7.;
      const double lateral=-(x-f*p.poses[24])*std::sin(angle)+(y-f*p.poses[25])*std::cos(angle);
      const double lead=std::min((i+1)*step,anchor);
      x=lead*std::cos(angle)-lateral*std::sin(angle);
      y=lead*std::sin(angle)+lateral*std::cos(angle);
      yaw+=f*std::remainder(angle-std::atan2(p.poses[26],p.poses[27]),2*M_PI);
    }
    const double dx=x-prior.x,dy=y-prior.y;
    const double dist=std::hypot(dx,dy);
    // Arc length bounds Euclidean distance to the base. Use predicted range
    // at this sample, not at the farther lead point. If the target is
    // closing, reserve the minimum range over the rest of this window.
    const double dt=(i+1)*.1, speed2=vx*vx+vy*vy;
    const double nearest=speed2>0 ? std::clamp(-(tx*vx+ty*vy)/speed2,dt,.7+1e-12) : dt;
    const double clearance=std::hypot(tx+nearest*vx,ty+nearest*vy)-standoff;
    const double remaining=std::max(0.,clearance-travelled);
    const double allowed=std::min({dist,step,remaining});
    if (dist>0) {
      prior.x+=allowed*dx/dist;
      prior.y+=allowed*dy/dist;
      travelled+=allowed;
    }
    const double delta=std::remainder(yaw-prior.yaw,2*M_PI);
    prior.yaw += std::clamp(delta, -.15, .15);
    out[i] = {base.x + c * prior.x - s * prior.y, base.y + s * prior.x + c * prior.y,
              base.yaw + prior.yaw};
  }
  return out;
}
}  // namespace relnav_trackwam
