#include "reid_tracker.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace relnav_trackwam {
float Prototype::score(const Descriptor& d) const {
  const float anchor=similarity(initial,d);
  return anchor < .55f ? 0.f : std::max(anchor,similarity(ema,d));
}
void Prototype::adapt(const Descriptor& d,float runner_up) {
  if (runner_up >= .57f || score(d) < .80f) return;
  for (size_t i=0;i<ema.size();++i) ema[i]=.97f*ema[i]+.03f*d[i];
  const double norm=std::sqrt(std::inner_product(ema.begin(),ema.end(),ema.begin(),0.));
  if (norm>1.e-6) for (auto& f:ema) f/=norm;
}

cv::Mat masked_crop(const cv::Mat& rgb,const cv::Mat& mask,const cv::Rect& box) {
  if (rgb.type()!=CV_8UC3 || mask.type()!=CV_8UC1 || mask.size()!=rgb.size() ||
      box.empty() || (box & cv::Rect({},rgb.size()))!=box || !cv::countNonZero(mask(box)))
    throw std::invalid_argument("No valid person pixels");
  // Neutral ImageNet RGB suppresses the scene while preserving body edges.
  cv::Mat crop(box.size(),CV_8UC3,cv::Scalar(124,116,104));
  rgb(box).copyTo(crop,mask(box));
  return crop;
}

namespace {
double median(std::vector<double>& samples) {
  auto mid=samples.begin()+samples.size()/2;
  std::nth_element(samples.begin(),mid,samples.end());
  return *mid;
}
cv::Point2d walking_velocity(cv::Point2d v) {
  const double speed=cv::norm(v);
  return std::isfinite(speed) && speed>.08 && speed<=2.5 ?
      v*std::min(1.,1.5/speed) : cv::Point2d{};
}
}  // namespace

std::optional<PersonDepth> person_depth(const cv::Mat& depth,const cv::Mat& mask,const cv::Rect& box) {
  if (depth.empty() || depth.size()!=mask.size() || mask.type()!=CV_8UC1 ||
      (depth.type()!=CV_16UC1 && depth.type()!=CV_32FC1) || box.empty() ||
      (box & cv::Rect({},mask.size()))!=box) return {};
  std::vector<cv::Point3d> pixels;
  std::vector<double> depths, u, v;
  size_t foreground=0;
  for (int y=box.y;y<box.br().y;y+=2) for (int x=box.x;x<box.br().x;x+=2) {
    if (!mask.at<uint8_t>(y,x)) continue;
    ++foreground;
    const double z=depth.type()==CV_16UC1 ? depth.at<uint16_t>(y,x)*.001 : depth.at<float>(y,x);
    if (!(z>=.25 && z<=10.)) continue;  // Also excludes NaN, zero and infinity.
    pixels.emplace_back(x,y,z);
    depths.push_back(z);
  }
  if (depths.size()<12 || 5*depths.size()<foreground) return {};
  const double z=median(depths);
  // Reject dispersed depths rather than mixing an occluding wall with the body.
  std::vector<double> foot_u,foot_v,foot_z;
  for (const auto& pixel:pixels) {
    if (std::abs(pixel.z-z)>std::max(.25,.12*z)) continue;
    u.push_back(pixel.x);
    v.push_back(pixel.y);
    if (pixel.y>=box.br().y-std::max(4, box.height/16)) {
      foot_u.push_back(pixel.x);
      foot_v.push_back(pixel.y);
      foot_z.push_back(pixel.z);
    }
  }
  if (u.size()<12 || 2*u.size()<=pixels.size()) return {};
  PersonDepth result{{median(u),median(v),z},std::nullopt};
  if (foot_z.size()>=6)
    result.foot=cv::Point3d{median(foot_u),median(foot_v),median(foot_z)};
  return result;
}

std::optional<double> median_depth(const cv::Mat& depth,const cv::Mat& mask,const cv::Rect& box) {
  const auto measured=person_depth(depth,mask,box);
  if (!measured) return {};
  return measured->body.z;
}

bool TargetMotion::observe(int64_t ns,cv::Point2d point) {
  if (ns<=0 || !std::isfinite(point.x) || !std::isfinite(point.y)) return false;
  if (!samples_.empty()) {
    const double dt=(ns-samples_.back().stamp)*1.e-9;
    if (dt<=0) return false;
    // A depth discontinuity invalidates the velocity fit only. Seed the new
    // window with this exposure so a single bad median cannot pin the baseline.
    if (dt>.4 || cv::norm(point-samples_.back().p)>.25+2.*dt) reset();
  }
  samples_.push_back({ns,point});
  while (samples_.size()>8 || ns-samples_.front().stamp>600'000'000LL) samples_.pop_front();
  return true;
}

cv::Point2d TargetMotion::velocity() const {
  if (samples_.size()<3 || samples_.back().stamp-samples_.front().stamp<150'000'000LL)
    return {};
  // Regress the recent metric positions against relative exposure times.
  double t=0., tt=0.;
  cv::Point2d p{}, tp{};
  for (const auto& s:samples_) {
    const double elapsed=(s.stamp-samples_.front().stamp)*1.e-9;
    t+=elapsed;
    tt+=elapsed*elapsed;
    p+=s.p;
    tp+=s.p*elapsed;
  }
  const double n=samples_.size();
  return walking_velocity((tp*n-p*t)/(tt*n-t*t));
}

bool ModularTracker::update(int64_t ns,const std::vector<TrackObservation>& candidates) {
  if (ns<=predicted_) return false;
  if (last_ && ns-last_>3'000'000'000LL) reset();
  if (last_) {
    const double dt=(ns-predicted_)*1.e-9;
    filter_.transitionMatrix.at<double>(0,2)=filter_.transitionMatrix.at<double>(1,3)=dt;
    filter_.predict();
  }
  predicted_=ns;
  for (bool weak:{false,true}) {
    if (weak && !last_) break;
    const TrackObservation* chosen=nullptr;
    double best=-1;
    for (const auto& c:candidates) {
      if ((c.detector<.60f)!=weak || c.detector<.2f || c.identity<.65f ||
          !std::isfinite(c.odom.x) || !std::isfinite(c.odom.y)) continue;
      const double intersection=(c.box & box_).area();
      const double iou=intersection/(c.box.area()+box_.area()-intersection);
      if (weak && iou<.15) continue;
      const auto& prior=filter_.statePre;
      const double residual=last_ ? std::hypot(c.odom.x-prior.at<double>(0),c.odom.y-prior.at<double>(1)) : 0.;
      if (residual>(weak?.35:.75)+1.5*(ns-last_)*1.e-9) continue;
      double affinity=c.identity+.15*iou-.20*residual;
      if (affinity>best) { best=affinity; chosen=&c; }
    }
    if (!chosen) continue;
    const auto& p=chosen->odom;
    if (!last_) {
      filter_.init(4,2,0,CV_64F);
      cv::setIdentity(filter_.transitionMatrix);
      cv::setIdentity(filter_.measurementMatrix);
      cv::setIdentity(filter_.processNoiseCov,cv::Scalar(.004));
      cv::setIdentity(filter_.measurementNoiseCov,cv::Scalar(.025));
      cv::setIdentity(filter_.errorCovPost);
      filter_.statePost=(cv::Mat_<double>(4,1)<<p.x,p.y,0.,0.);
    } else {
      cv::Mat observation=(cv::Mat_<double>(2,1)<<p.x,p.y);
      filter_.correct(observation);
    }
    last_=ns;
    box_=chosen->box;
    return true;
  }
  return false;
}

cv::Point2d ModularTracker::velocity() const {
  if (!initialized()) return {};
  return walking_velocity({filter_.statePost.at<double>(2), filter_.statePost.at<double>(3)});
}

Prediction ModularTracker::predict(int64_t ns,Pose2 base,double standoff,
                                   double horizon_s,double speed_mps) const {
  if (!last_ || ns<last_ || ns-last_>3'000'000'000LL)
    throw std::runtime_error("No fresh modular track");
  const auto& state=filter_.statePost;
  const double dt=(ns-predicted_)*1.e-9;
  const double x=state.at<double>(0)+dt*state.at<double>(2)-base.x;
  const double y=state.at<double>(1)+dt*state.at<double>(3)-base.y;
  const double r=std::hypot(x,y), angle=std::remainder(std::atan2(y,x)-base.yaw,2*M_PI);
  if (!(r>.01 && std::isfinite(r))) throw std::runtime_error("Invalid modular geometry");
  Prediction p{};
  p.target={float(std::log(r)),float(std::cos(angle)),float(std::sin(angle))};
  // Keep target[] at observation time. The reference is directed toward
  // the future standoff point, never substituted as a fictitious longer range.
  const auto v=velocity();
  const double fx=x+horizon_s*v.x, fy=y+horizon_s*v.y;
  const double lookahead=std::remainder(std::atan2(fy,fx)-base.yaw,2*M_PI);
  for (int i=0;i<7;++i) {
    const double length=std::min(speed_mps*.1*(i+1),std::max(0.,std::hypot(fx,fy)-standoff));
    const double yaw=std::clamp(lookahead,-.1*(i+1),.1*(i+1));
    p.poses[i*4]=length*std::cos(lookahead);
    p.poses[i*4+1]=length*std::sin(lookahead);
    p.poses[i*4+2]=std::sin(yaw);
    p.poses[i*4+3]=std::cos(yaw);
  }
  return p;
}
}  // namespace relnav_trackwam
