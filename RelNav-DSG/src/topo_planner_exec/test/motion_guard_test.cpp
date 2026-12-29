#include "motion_guard.hpp"
#include <gtest/gtest.h>

using topo_planner_exec::MotionGuard;
constexpr int64_t start = 1000000000;

TEST(MotionGuard, BrakingRangeAndOcclusion) {
  MotionGuard guard;
  EXPECT_THROW(guard.configure(.35, 0.), std::invalid_argument);
  guard.configure(.8, .30);
  EXPECT_EQ(guard.speed(start, false), 0.);
  guard.observe(start, 5., false);
  EXPECT_NEAR(guard.speed(start, false), .8, 1.e-6);
  EXPECT_DOUBLE_EQ(guard.speed(start, true), .35);
  guard.observe(start + 1, 1.8, false);
  EXPECT_DOUBLE_EQ(guard.speed(start + 1, true), .35);
  EXPECT_DOUBLE_EQ(guard.speed(start + 1, false), .8);
  guard.observe(start + 2, 1.0, false);
  EXPECT_NEAR(guard.speed(start + 2, false), std::sqrt(.33), 1.e-6);
  guard.observe(start + 2, 5., true);
  EXPECT_EQ(guard.speed(start + 2, false), 0.);
}

TEST(MotionGuard, LowCoverageStaleAndRecovery) {
  MotionGuard guard;
  guard.observe(start, .8, false);
  guard.observe(start + 200000000, .7, false);
  EXPECT_GT(guard.speed(start + 299999999, false), 0.);
  EXPECT_EQ(guard.speed(start + 300000000, false), 0.);
  guard.observe(start + 301000000, .85, false);
  EXPECT_GT(guard.speed(start + 301000000, false), 0.);
  EXPECT_GT(guard.speed(start + 801000000, false), 0.);
  EXPECT_EQ(guard.speed(start + 801000001, false), 0.);
  EXPECT_EQ(guard.speed(start, false), 0.);
}
