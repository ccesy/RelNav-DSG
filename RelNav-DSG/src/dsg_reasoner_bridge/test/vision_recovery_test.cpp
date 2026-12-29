#include "../src/sparse_stereo.hpp"
#include "../src/localization_vision.hpp"
#include "dsg_reasoner_bridge/map_localizer.hpp"
#include "dsg_reasoner_bridge/dense_loop_verifier.hpp"
#include <Eigen/Cholesky>
#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>

namespace dsg_reasoner_bridge {
namespace {
using Pose = Eigen::Isometry3d;
constexpr int64_t second = 1000000000LL;

// Synthetic, non-coplanar optical landmarks observed by two calibrated exposures.
MapPackageData outdoor_map(int count=56) {
  MapPackageData map;
  map.map_version="campus";
  map.floor_id="F1";
  auto& k=map.keyframes.emplace_back();
  k.keyframe_id=1;
  k.stamp_ns=1;
  k.global_descriptor={1.f,0.f};
  k.orb_descriptors.create(count,32,CV_8U);
  cv::RNG rng(31415);
  rng.fill(k.orb_descriptors,cv::RNG::UNIFORM,0,256);
  for (int i=0;i<count;++i) {
    k.camera_points.emplace_back((i%8-3.5f)*.3f,(i/8-3)*.25f,3.f+.15f*((i*3)%11));
  }
  k.depth_lowres_m=cv::Mat::zeros(120,160,CV_32F);
  return map;
}

LocalizerQueryFrame query(const MapPackageData& map, int t, float x) {
  const auto& k=map.keyframes.front();
  LocalizerQueryFrame q;
  q.session_id=12;
  q.stamp_ns=t*second;
  q.outdoor=true;
  q.global_descriptor=k.global_descriptor;
  q.T_odom_base.translation().x()=x;
  q.orb_descriptors=k.orb_descriptors;
  q.depth_full_or_lowres_m=cv::Mat::zeros(480,640,CV_32F);
  for (auto pt:k.camera_points) {
    pt.x-=x;
    q.camera_points.push_back(pt);
    q.keypoints.emplace_back(320+337.2f*pt.x/pt.z,240+337.2f*pt.y/pt.z,1.f);
  }
  return q;
}

TEST(VisionRecovery, SparseStereoRequiresTwoConsistentExposures) {
  auto map=outdoor_map();
  MapLocalizer solver(map);
  const auto a=query(map,1,0), b=query(map,2,.14);
  EXPECT_FALSE(solver.observe(a).valid);
  auto solution=solver.observe(b);
  EXPECT_TRUE(solution.valid) << solution.reason;
  EXPECT_LT(solution.T_map_odom.translation().norm(),1e-4);
  EXPECT_EQ(solution.last_alignment_stamp_ns,2*second);
  auto bad=b;
  bad.T_odom_base.translation().x()+=.09;
  solver.reset_session(12);
  solver.observe(a);
  EXPECT_FALSE(solver.observe(bad).valid);
  auto few=outdoor_map(19);
  MapLocalizer other(few);
  other.observe(query(few,1,0));
  EXPECT_FALSE(other.observe(query(few,2,.14)).valid);
}

TEST(VisionRecovery, FlatRoadPixelsDoNotSuppressStereoColdStartAndRefresh) {
  auto map=outdoor_map();
  for (auto& p:map.keyframes.front().camera_points) p*=3.f;
  auto road=[&](int t) {
    auto q=query(map,t,.1f*t);
    q.triangulated.assign(q.keypoints.size(),1);
    // A camera pitched down 15 degrees, 35 cm above flat pavement.
    const double pitch=M_PI/12;
    for (int v=340; v<480; ++v)
      q.depth_full_or_lowres_m.row(v).setTo(.35/(std::sin(pitch)+(v-240)*std::cos(pitch)/337.2));
    return q;
  };
  // Reference has no overlapping near surface. The query still contains
  // 5,600 valid pixels at 1/4 resolution, far above the dropout threshold.
  MapLocalizer solver(map);
  EXPECT_FALSE(solver.observe(road(1)).valid);
  solver.observe(road(2));
  auto lock=solver.observe(road(3));
  ASSERT_TRUE(lock.valid) << lock.reason;
  EXPECT_EQ(lock.last_alignment_stamp_ns,3*second);
  const auto refresh=solver.observe(road(4));
  EXPECT_TRUE(refresh.valid);
  EXPECT_EQ(refresh.last_alignment_stamp_ns,4*second);
  EXPECT_TRUE(refresh.publish_alignment);
  EXPECT_LT(refresh.T_map_odom.translation().norm(),1e-3);
  solver.reset_session(12);
  for (int t=1;t<=4;++t) {
    auto q=road(t);
    q.triangulated.assign(q.keypoints.size(),0);
    EXPECT_FALSE(solver.observe(q).valid);
  }
  auto competing=map;
  auto duplicate=competing.keyframes.front();
  duplicate.keyframe_id=2;
  duplicate.T_map_base.translation().x()=10.;
  competing.keyframes.push_back(duplicate);
  MapLocalizer ambiguous(competing);
  ambiguous.observe(road(1));
  ambiguous.observe(road(2));
  const auto contest=ambiguous.observe(road(3));
  EXPECT_FALSE(contest.valid);
  EXPECT_EQ(contest.state,RelocState::AMBIGUOUS);
  // A dense reference with the same single plane lacks horizontal rank.
  cv::resize(road(1).depth_full_or_lowres_m,map.keyframes.front().depth_lowres_m,
             {160,120},0,0,cv::INTER_NEAREST);
  MapLocalizer planar(map);
  planar.observe(road(1));
  planar.observe(road(2));
  lock=planar.observe(road(3));
  EXPECT_TRUE(lock.valid) << lock.reason;
  EXPECT_EQ(lock.last_alignment_stamp_ns,3*second);
}

TEST(VisionRecovery, RoundedImageEdgesPreserveDescriptorRows) {
  const cv::Mat depth(480,848,CV_32F,cv::Scalar(2.f));
  const std::vector<cv::KeyPoint> keys{{847.6f,20,1},{10,479.6f,1},{847,479,1},
                                       {NAN,20,1},{-0.1f,30,1}};
  std::vector<cv::Point3f> points;
  sample_metric_depth(depth,{}, {450,0,424,0,450,240,0,0,1},keys,points);
  ASSERT_EQ(keys.size(),points.size());
  EXPECT_EQ(points[2].z,2.f);
  for (int i:{0,1,3,4}) EXPECT_TRUE(std::isnan(points[i].z));
}

TEST(VisionRecovery, StereoLoopNeedsIndependentDistributedMetricEvidence) {
  const cv::Matx33d K(450,0,424,0,450,240,0,0,1);
  Pose T=Pose::Identity();
  T.translation().x()=.12;
  std::vector<LoopCorrespondence> matches;
  for (int i=0;i<64;++i) {
    const Eigen::Vector3d p((i%8-3.5)*.8,(i/8-3.5)*.7,6.+(i*5)%17);
    matches.push_back({T*p,p});
  }
  auto verify=[&] {return verify_stereo_loop(K,T,Pose::Identity(),matches,25);};
  const auto edge=verify();
  ASSERT_TRUE(edge.accepted);
  EXPECT_EQ(edge.bilateral_inliers,64);
  EXPECT_EQ(edge.overlap,0.);  // Never bypass the PGO multi-frame gate.
  EXPECT_TRUE(edge.covariance_ros.allFinite());
  EXPECT_TRUE(edge.covariance_ros.isApprox(edge.covariance_ros.transpose()));
  EXPECT_EQ(edge.covariance_ros.llt().info(),Eigen::Success);
  const auto clean=matches;
  for (auto& m:matches) m.previous*=1.6;
  EXPECT_FALSE(verify().accepted);
  matches=clean;
  for (auto& m:matches) m.current.y()+=m.current.z()*.006;
  EXPECT_FALSE(verify().accepted);
  matches=clean;
  matches.resize(32); // Both lower quadrants are missing.
  EXPECT_FALSE(verify().accepted);
  matches.clear();
  for (size_t i=0;i<clean.size();i+=3) matches.push_back(clean[i]);
  EXPECT_FALSE(verify().accepted);
}

TEST(VisionRecovery, HotHandoverPreservesBudgetAndClearsReferenceIds) {
  auto map=outdoor_map();
  MapLocalizer prev(map);
  prev.observe(query(map,1,0));
  ASSERT_TRUE(prev.observe(query(map,2,.14)).valid);
  auto empty=query(map,3,.4);
  empty.orb_descriptors.release();
  empty.camera_points.clear();
  empty.keypoints.clear();
  ASSERT_TRUE(prev.observe(empty).valid);
  map.floor_id="F2";
  MapLocalizer next(map);
  next.reset_session(12);
  next.handover_from_tracking(prev);
  EXPECT_EQ(next.short_window_size(),3u);
  empty.stamp_ns=100*second;
  auto tracking=next.observe(empty);
  EXPECT_TRUE(tracking.valid);
  EXPECT_EQ(tracking.floor_id,"F2");
  EXPECT_EQ(tracking.last_alignment_stamp_ns,2*second);
  empty.T_odom_base.translation().x()=10.;
  empty.outdoor=false;
  EXPECT_FALSE(next.can_propagate(empty));
  empty.on_stairs=true;
  EXPECT_TRUE(next.can_propagate(empty));
  empty.T_odom_base.translation().x()=13.;
  EXPECT_FALSE(next.can_propagate(empty));
  empty.on_stairs=false;
  empty.outdoor=true;
  EXPECT_TRUE(next.can_propagate(empty));
  empty.T_odom_base.translation().x()=26.;
  EXPECT_FALSE(next.can_propagate(empty));
  EXPECT_EQ(next.observe(empty).state,RelocState::LOST);
}

TEST(VisionRecovery, MissingMaskAndNearDepthHole) {
  cv::Mat left(160,220,CV_8U),right=cv::Mat::zeros(left.size(),CV_8U);
  cv::RNG(101).fill(left,cv::RNG::UNIFORM,0,256);
  left.colRange(7,left.cols).copyTo(right.colRange(0,left.cols-7));
  std::vector<cv::KeyPoint> pts{{100,80,1},{-1,70,1},{219.8f,90,1},{75,80,1}};
  std::vector<cv::Point3f> metric(4,{NAN,NAN,NAN});
  metric[3].z=1.5;
  std::vector<uint8_t> flags;
  triangulate_far_points(left,left,right,{}, {420,0,110,0,420,80,0,0,1},.05,0,pts,metric,&flags);
  EXPECT_EQ(flags,(std::vector<uint8_t>{1,0,0,0}));
  EXPECT_NEAR(metric[0].z,3.,.03);
  EXPECT_TRUE(std::isnan(metric[1].z));
  EXPECT_TRUE(std::isnan(metric[2].z));
  EXPECT_EQ(metric[3].z,1.5);
}

TEST(VisionRecovery, UnorientedLineEndpoints) {
  cv::Mat a=cv::Mat::zeros(4,257,CV_32F);
  for (int i=0;i<4;++i) {
    a.at<float>(i,i)=1.f;
    a.at<float>(i,256)=i%2 ? 8.f : 4.f;
  }
  cv::Mat b;
  cv::flip(a,b,0);
  EXPECT_EQ(local_matches(a,b).size(),4u);
  auto temp=b.row(0).clone();
  b.row(2).copyTo(b.row(0));
  temp.copyTo(b.row(2));
  EXPECT_TRUE(local_matches(a,b).empty());
  cv::Mat inliers=(cv::Mat_<int>(4,1)<<0,1,2,3);
  const cv::Mat zero=cv::Mat::zeros(3,1,CV_64F);
  const auto verified=verify_line_inliers(a,{0,1,2,3},{{0,0,1},{5,0,1},{0,1,1},{5,8,1}},
      {{0,0},{5,0},{0,1},{5,1}},cv::Matx33d::eye(),zero,zero,inliers,2.);
  ASSERT_EQ(verified.rows,2);
  EXPECT_EQ(verified.at<int>(0),0);
  EXPECT_EQ(verified.at<int>(1),1);
}
}  // namespace
}  // namespace dsg_reasoner_bridge
