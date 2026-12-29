#include "pct_tomogram_planner.hpp"
#include "topo_planner_exec/places_astar.hpp"

#include <gtest/gtest.h>
#include <algorithm>

namespace {
using topo_planner_exec::PctTomogramPlanner;
using Mesh = spark_dsg::Mesh;

// Two upward-facing triangles sharing a diagonal. The rasterizer must
// deduplicate centre hits and preserve separate floors at the same XY.
void floor_mesh(Mesh& m, float x0, float x1, float z, float y0 = -0.64, float y1 = 0.64) {
  const size_t i = m.numVertices();
  m.resizeVertices(i+4);
  m.setPos(i,{x0,y0,z});
  m.setPos(i+1,{x1,y0,z});
  m.setPos(i+2,{x1,y1,z});
  m.setPos(i+3,{x0,y1,z});
  m.faces.push_back({i,i+1,i+2});
  m.faces.push_back({i,i+2,i+3});
}

TEST(PctTomogram, ContinuousStaircaseBothDirections) {
  Mesh m;
  floor_mesh(m,-1,0,0);
  for (int i = 0; i < 18; ++i) floor_mesh(m, i*0.28f, (i+1)*0.28f, (i+1)*0.15f);
  floor_mesh(m,5.04f,6.1f,2.7f);
  PctTomogramPlanner planner;
  planner.rebuild(m, 0.36);
  Eigen::Vector3d first(-0.52,0,0.319), second(5.56,0,3.019);
  for (int k = 0; k < 2; ++k) {
    const auto path = planner.plan(first, second, 0.319);
    ASSERT_FALSE(path.empty());
    EXPECT_NEAR(path.back().base.z(),second.z(),0.001);
    EXPECT_TRUE(std::any_of(path.begin(),path.end(),[](const auto& wp){return wp.stair;}));
    for (size_t i = 1; i < path.size(); ++i)
      EXPECT_LE(std::abs(path[i].base.z()-path[i-1].base.z()),0.17001);
    std::swap(first,second);
  }
  EXPECT_TRUE(planner.plan(first, second, 0.319, [](const auto& a, const auto& b){
    return a.x() < 2.0 && b.x() >= 2.0;
  }).empty());
  const auto rows=topo_planner_exec::pack_tomogram(m,.36);
  EXPECT_EQ(rows.size(), planner.slices().size()*7);
  planner.load_packed(rows,.36);
  EXPECT_FALSE(planner.plan(first,second,.319).empty());
  EXPECT_FALSE(planner.plan(second,first,.319).empty());
}

TEST(PctTomogram, PackedSeamAndInvalidData) {
  Mesh a,b;
  floor_mesh(a,-1,0,0);
  floor_mesh(b,0,1,0);
  auto rows=topo_planner_exec::pack_tomogram(a,.36);
  const auto next=topo_planner_exec::pack_tomogram(b,.36);
  rows.insert(rows.end(),next.begin(),next.end());
  PctTomogramPlanner planner;
  planner.load_packed(rows);
  EXPECT_FALSE(planner.plan({-.5,0,.32},{.5,0,.32},.32).empty());
  rows.pop_back();
  EXPECT_THROW(planner.load_packed(rows),std::invalid_argument);
}

TEST(PctTomogram, NoAtriumShortcutOrFloorJump) {
  Mesh m;
  floor_mesh(m,-1,0,0);
  floor_mesh(m,0.16,1,0);
  floor_mesh(m,-1,1,3);
  PctTomogramPlanner planner;
  planner.rebuild(m, 0.18);
  EXPECT_TRUE(planner.plan({-0.5,0,0.32},{0.5,0,0.32},0.32).empty());
  EXPECT_TRUE(planner.plan({-0.5,0,0.32},{-0.5,0,3.32},0.32).empty());
  const auto path = planner.plan({-0.5,0,3.32},{0.5,0,3.32},0.32);
  ASSERT_FALSE(path.empty());
  EXPECT_FALSE(path.back().stair);
  EXPECT_LT(path.size(), 5u);
}

TEST(PctTomogram, RejectLowCeilingBoxAndOutOfSpecRisers) {
  for (float height : {0.15f, 0.18f, 0.60f}) {
    Mesh m;
    floor_mesh(m,-1,0,0);
    floor_mesh(m,0,0.4,height);
    floor_mesh(m,0.4,1,0);
    PctTomogramPlanner planner;
    planner.rebuild(m, 0.16);
    EXPECT_TRUE(planner.plan({-0.5,0,0.32},{0.7,0,0.32},0.32).empty());
  }
  Mesh m;
  floor_mesh(m,-1,1,0);
  floor_mesh(m,-0.2,0.2,0.69);
  PctTomogramPlanner planner;
  planner.rebuild(m, 0.16);
  EXPECT_TRUE(planner.plan({-0.5,0,0.32},{0.5,0,0.32},0.32).empty());
}
}  // namespace
