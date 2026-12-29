#include "trackwam_trt_engine.hpp"
#include "reid_tracker.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>

namespace relnav_trackwam {
TEST(History, MonotonicCausalAndBounded) {
  History history;
  Window window;
  for (int i = 1; i <= 53; ++i) {
    window = history.append(i * 100'000'000LL, std::vector<float>(kTokens, float(i)));
    if (i == 1) EXPECT_EQ(window.times[0], 0);
  }
  EXPECT_EQ(history.size(), 40u);
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(window.times[i], -1.5f + .5f * i);
    EXPECT_EQ(window.data[i][0], 38 + i * 5);
  }
  EXPECT_THROW(history.append(5'300'000'000, std::vector<float>(kTokens)), std::invalid_argument);
}

TEST(Follow, MaskedCosineAndUwbExpiry) {
  std::vector<float> patches(kTokens);
  patches[0] = 1.f;
  patches[385] = 1.f;
  cv::Mat mask(16, 16, CV_8UC1, cv::Scalar(255));
  auto a = appearance(patches.data(), mask, {0, 0, 1, 1});
  auto b = appearance(patches.data(), mask, {1, 0, 1, 1});
  EXPECT_FLOAT_EQ(similarity(a, a), 1);
  EXPECT_FLOAT_EQ(similarity(a, b), 0);
  EXPECT_EQ(polar(500000001, 1, 1, 0)[3], 1);
  EXPECT_EQ(polar(500000002, 1, 1, 0)[3], 0);
  EXPECT_EQ(polar(1, 2, 1, 0)[3], 0);
}

TEST(Follow, OcclusionExitAndDistractorRequireFreshConfirmation) {
  IdentityGate gate;
  const std::vector<Candidate> visible{{.65f, true}};
  const int64_t start = 1'000'000'000;
  EXPECT_EQ(gate.update(start, start, visible), State::Halt);
  EXPECT_EQ(gate.update(start+1, start, visible), State::Halt);
  EXPECT_EQ(gate.update(start+2, start+2, visible), State::Halt);
  EXPECT_EQ(gate.update(start+3, start+3, visible), State::Stable);
  const int64_t boundary = start + 3 + 3'000'000'000LL;
  EXPECT_EQ(gate.update(boundary, boundary, {}), State::Predicting);
  EXPECT_EQ(gate.update(boundary+1, boundary+1, {}), State::Halt);
  for (int i = 2; i <= 4; ++i)
    EXPECT_EQ(gate.update(boundary+i, boundary+i, visible), i == 4 ? State::Stable : State::Halt);
  EXPECT_EQ(gate.update(boundary+5, boundary+5, {{.91f, true}, {.89f, false}}), State::Halt);
  EXPECT_EQ(gate.update(boundary+6, boundary+6, {{.91f, false}}), State::Halt);
}

TEST(Follow, UniqueOffRayStaysStableAndConflictingCandidatesStop) {
  IdentityGate gate;
  for (int i=1;i<=3;++i) gate.update(i,i,{{.80f,true}});
  EXPECT_EQ(gate.update(4,4,{{.75f,false}}),State::Stable);
  EXPECT_EQ(gate.update(5,5,{{.85f,false},{.60f,true}}),State::Predicting);
  EXPECT_EQ(gate.update(6,6,{{.80f,true},{.72f,false}}),State::Halt);
}

TEST(Follow, FrozenAnchorRejectsDriftAndCompetitorsBlockEma) {
  Prototype proto;
  Descriptor init{}, candidate{};
  init[0]=1.f;
  proto.bind(init);
  candidate[0]=.8f;
  candidate[1]=.6f;
  proto.adapt(candidate,.60f);
  EXPECT_EQ(proto.ema,init);
  proto.adapt(candidate,.1f);
  EXPECT_GT(proto.ema[1],0.f);
  EXPECT_EQ(proto.initial,init);
  candidate[0]=.54f;
  candidate[1]=.84166f;
  proto.ema=candidate;
  EXPECT_EQ(proto.score(candidate),0.f);
}

TEST(Follow, MaskedMedianAndTwoPassAssociation) {
  const cv::Rect box(1,1,16,16);
  cv::Mat rgb(18,18,CV_8UC3,cv::Scalar(0,0,0));
  cv::Mat mask(18,18,CV_8UC1,cv::Scalar(255));
  mask.at<uint8_t>(1,1)=0;
  auto crop=masked_crop(rgb,mask,box);
  EXPECT_EQ(crop.at<cv::Vec3b>(0,0),cv::Vec3b(124,116,104));
  cv::Mat depth(18,18,CV_16UC1,cv::Scalar(2000));
  depth.at<uint16_t>(3,3)=8000;
  ASSERT_TRUE(median_depth(depth,mask,box));
  EXPECT_DOUBLE_EQ(*median_depth(depth,mask,box),2.);
  depth.setTo(0);
  EXPECT_FALSE(median_depth(depth,mask,box));
  ModularTracker tr;
  EXPECT_FALSE(tr.update(1,{{box,.45f,.99f,{3.,0.}}}));
  EXPECT_TRUE(tr.update(100000001,{{box,.85f,.95f,{3.,0.}}}));
  EXPECT_TRUE(tr.update(200000001,{{box,.45f,.99f,{3.02,0.}}}));
  EXPECT_FALSE(tr.update(300000001,{{box,.45f,.99f,{6.,0.}}}));
  EXPECT_TRUE(tr.predict(400000001,{},1.5).poses[24]>0);
  EXPECT_THROW(tr.predict(3500000000LL,{},1.5),std::runtime_error);
}

TEST(Follow, OdomProjectionSpeedAndStandoff) {
  Prediction p{};
  for (int i = 0; i < 7; ++i) {
    p.poses[4*i] = 1;
    p.poses[4*i+3] = 1;
  }
  const Pose2 base{1., 2., M_PI_2};
  auto prediction = reference(p, base, State::Predicting, 4., 1.5);
  EXPECT_NEAR(prediction[6].x, 1., 1e-6);
  EXPECT_NEAR(prediction[6].y, 2.245, 1e-6);
  EXPECT_NEAR(reference(p, base, State::Stable, 1.7, 1.5)[6].y, 2.2, 1e-6);
  p.poses[0] = std::numeric_limits<float>::quiet_NaN();
  EXPECT_THROW(reference(p, base, State::Stable, 2., 1.5), std::runtime_error);
}

TEST(Follow, MeasuredDepthRejectsSparseAndDispersedPixels) {
  cv::Mat mask(40,40,CV_8U,cv::Scalar(255));
  cv::Mat depth(mask.size(),CV_32F,cv::Scalar(3.5));
  const cv::Rect box(0,0,40,40);
  auto result=person_depth(depth,mask,box);
  ASSERT_TRUE(result && result->foot);
  EXPECT_DOUBLE_EQ(result->body.z,3.5);
  EXPECT_GT(result->foot->y,result->body.y);
  depth.rowRange(20,40).setTo(8.f);
  EXPECT_FALSE(person_depth(depth,mask,box));  // Two competing depths.
  depth.rowRange(4,40).setTo(std::numeric_limits<float>::quiet_NaN());
  EXPECT_FALSE(person_depth(depth,mask,box));
}

TEST(Follow, ExposureVelocityAndSafeMovingReference) {
  TargetMotion track;
  const auto t=1'000'000'000LL;
  for (int i=0;i<3;++i) ASSERT_TRUE(track.observe(t+i*100'000'000LL,{2.+.1*i,0.}));
  EXPECT_NEAR(track.velocity().x,1.,1.e-6);
  EXPECT_FALSE(track.observe(t+200'000'000LL,{6.,0.}));
  EXPECT_FALSE(track.observe(t+300'000'000LL,{NAN,0.}));
  EXPECT_NEAR(track.velocity().x,1.,1.e-6);
  ASSERT_TRUE(track.observe(t+300'000'000LL,{6.,0.}));
  EXPECT_DOUBLE_EQ(track.velocity().x,0.);
  ASSERT_TRUE(track.observe(t+800'000'000LL,{2.,0.}));
  EXPECT_DOUBLE_EQ(track.velocity().x,0.);

  Prediction p{};
  p.target={float(std::log(1.85)),1.f,0.f};
  for (int i=0;i<7;++i) {
    p.poses[4*i]=.05*(i+1);
    p.poses[4*i+3]=1.f;
  }
  const Pose2 base{};
  const auto moving=reference(p,base,State::Stable,1.85,1.5,{true,.8,0.,1.2,.8});
  EXPECT_GT(moving.back().x,.35);
  for (int i=0;i<7;++i) {
    EXPECT_LE(moving[i].x,.08*(i+1)+1e-8);
    EXPECT_GE(1.85+.08*(i+1)-moving[i].x,1.5-1e-8);
  }
  const auto closing=reference(p,base,State::Stable,1.85,1.5,{true,-.8,0.,1.2,.8});
  EXPECT_NEAR(closing.back().x,0.,1.e-6);
  const auto still=reference(p,base,State::Stable,1.85,1.5,{true,0.,0.,1.2,.8});
  EXPECT_NEAR(still.back().x,.35,1.e-6);
  const auto blind=reference(p,base,State::Predicting,1.85,1.5,{true,.8,0.,1.2,.8});
  EXPECT_LE(blind.back().x,.245001);
  const Guidance invalid{true,1.,0.,1.7,.8};
  EXPECT_THROW(reference(p,base,State::Stable,1.85,1.5,invalid),std::invalid_argument);
}

TEST(Follow, WamDepthJumpRebasesWithoutWaitingForWindowExpiry) {
  TargetMotion motion;
  constexpr int64_t t=1'000'000'000LL;
  ASSERT_TRUE(motion.observe(t,{1.5,0.}));  // Foreground median 50 cm too near.
  ASSERT_TRUE(motion.observe(t+100'000'000,{2.12,0.}));
  EXPECT_DOUBLE_EQ(motion.velocity().x,0.);
  ASSERT_TRUE(motion.observe(t+200'000'000,{2.24,0.}));
  EXPECT_DOUBLE_EQ(motion.velocity().x,0.);
  ASSERT_TRUE(motion.observe(t+300'000'000,{2.36,0.}));
  EXPECT_NEAR(motion.velocity().x,1.2,1.e-6);
}

TEST(Follow, ModularDepthGapCoastsWithoutRefreshingMeasurement) {
  ModularTracker tracker;
  constexpr int64_t t=1'000'000'000LL;
  const cv::Rect box(0,0,20,40);
  EXPECT_FALSE(tracker.can_predict_depth_gap(t));
  ASSERT_TRUE(tracker.update(t,{{box,.9f,.9f,{2.5,0.}}}));
  ASSERT_TRUE(tracker.update(t+100'000'000,{{box,.9f,.9f,{2.6,0.}}}));
  const auto last=tracker.last_measurement_ns();
  for (int64_t age : {100'000'000LL, 1'500'000'000LL}) {
    ASSERT_TRUE(tracker.can_predict_depth_gap(last+age));
    const auto p=tracker.predict(last+age,{},1.5,0.);
    const auto path=reference(p,{},State::Predicting,std::exp(p.target[0]),1.5);
    EXPECT_GT(path.back().x,0.);
    EXPECT_LE(path.back().x,.245001);
    EXPECT_EQ(tracker.last_measurement_ns(),last);
  }
  EXPECT_FALSE(tracker.can_predict_depth_gap(last+1'500'000'001));
  // A missing-depth prediction did not consume the timestamp for correction.
  ASSERT_TRUE(tracker.update(last+1'500'000'000,{{box,.9f,.9f,{2.7,0.}}}));
  EXPECT_EQ(tracker.last_measurement_ns(),last+1'500'000'000);
}

TEST(Follow, ModularDepthMayArriveAfterIdentity) {
  ModularTracker tracker;
  IdentityGate gate;
  for (int i=1;i<=3;++i) gate.update(i,i,{{.9f,true}});
  EXPECT_FALSE(tracker.initialized());
  EXPECT_EQ(gate.update(4,4,{{.9f,true}}),State::Stable);
  EXPECT_TRUE(tracker.update(4,{{{0,0,20,40},.9f,.9f,{2.,0.}}}));
  EXPECT_TRUE(tracker.initialized());
  EXPECT_EQ(tracker.last_measurement_ns(),4);
  EXPECT_EQ(gate.update(5,5,{{.88f,true}}),State::Stable);
}

TEST(TrackWam, CompareOfficialPyTorchRgbAndUwb) {
  const auto* engine = std::getenv("RELNAV_TRACKWAM_ENGINE");
  const auto* prefix = std::getenv("RELNAV_TRACKWAM_FIXTURES");
  if (!engine || !prefix) GTEST_SKIP() << "Set RELNAV_TRACKWAM_ENGINE and RELNAV_TRACKWAM_FIXTURES";
  TrackWamTrtEngine runtime(engine);
  for (const char* mode : {".rgb.bin", ".uwb.bin"}) {
    std::ifstream file(std::string(prefix) + mode, std::ios::binary);
    std::vector<float> input(5 * kTokens);
    Window window;
    PolarInput uwb;
    Prediction ref;
    ASSERT_TRUE(file.read(reinterpret_cast<char*>(input.data()), input.size()*sizeof(float)));
    for (int i = 0; i < 4; ++i) window.data[i] = input.data() + i * kTokens;
    ASSERT_TRUE(file.read(reinterpret_cast<char*>(&window.times), sizeof(window.times)));
    ASSERT_TRUE(file.read(reinterpret_cast<char*>(&uwb), sizeof(uwb)));
    ASSERT_TRUE(file.read(reinterpret_cast<char*>(&ref), sizeof(ref)));
    const auto start = std::chrono::steady_clock::now();
    Prediction out;
    for (int i = 0; i < 10; ++i) out = runtime.infer(window, input.data()+4*kTokens, uwb);
    std::cout << mode << " policy ms "
              << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count()/10
              << std::endl;
    for (int i = 0; i < 28; ++i) EXPECT_NEAR(out.poses[i], ref.poses[i], .02);
    for (int i = 0; i < 3; ++i) EXPECT_NEAR(out.target[i], ref.target[i], .02);
  }
}
}  // namespace relnav_trackwam
