#include "../src/submap_manager.hpp"
#include "../src/semantic_handover.hpp"
#include <set>
#include "../src/visual_feature_store.hpp"
#include "../src/localization_vision.hpp"
#include "../src/sparse_stereo.hpp"
#include <opencv2/imgproc.hpp>
#include "dsg_reasoner_bridge/global_tsdf_dsg_rebuilder.hpp"
#include "dsg_reasoner_bridge/map_localizer.hpp"
#include <gtest/gtest.h>
#include <opencv2/aruco.hpp>
#include <opencv2/imgcodecs.hpp>
#include <spark_dsg/node_attributes.h>
#include <spark_dsg/mesh.h>
#include <fstream>
#include <unistd.h>

namespace dsg_reasoner_bridge {
namespace {
namespace fs = std::filesystem;
using Pose = Eigen::Isometry3d;

std::map<fs::path, std::string> hashes(const fs::path& root) {
  std::map<fs::path, std::string> result;
  for (const auto& entry : fs::recursive_directory_iterator(root)) if (entry.is_regular_file()) {
    std::ifstream in(entry.path(), std::ios::binary);
    const std::string bytes{std::istreambuf_iterator<char>(in), {}};
    result.emplace(entry.path(), sha256_hex(bytes.data(), bytes.size()));
  }
  return result;
}

MapPackageData fixture(int floors, bool outdoors) {
  MapPackageData pkg;
  pkg.map_version = "atlas_v1";
  pkg.floor_id = "F1";
  pkg.calibration.width = 848;
  pkg.calibration.K = {446, 0, 424, 0, 446, 240, 0, 0, 1};
  pkg.dsg = std::make_shared<Graph>();
  pkg.dsg->setMesh(std::make_shared<spark_dsg::Mesh>());
  for (int i = 0; i < floors; ++i) {
    MapKeyframeRecord rec;
    rec.keyframe_id = i;
    rec.stamp_ns = i + 1;
    rec.T_map_base.translation() = outdoors ? Eigen::Vector3d(i * 34.0 + 5, 4, 0)
                                            : Eigen::Vector3d(0, 0, 3 * i);
    rec.depth_lowres_m = cv::Mat(480, 848, CV_32F, cv::Scalar(2));
    rec.global_descriptor = {1.f, 0.f};
    rec.orb_descriptors = cv::Mat::ones(1, 257, CV_32F);
    rec.camera_points = {{0.f, 0.f, 2.f}};
    pkg.keyframes.push_back(rec);
    auto attrs = std::make_unique<spark_dsg::PlaceNodeAttributes>(.9, 1);
    attrs->position = rec.T_map_base.translation();
    pkg.dsg->emplaceNode(spark_dsg::DsgLayers::PLACES, 10000 + i, std::move(attrs));
  }
  return pkg;
}

struct AtlasTest : testing::Test {
  fs::path root = fs::temp_directory_path() / ("relnav_atlas_test_" + std::to_string(getpid()));
  void TearDown() override { fs::remove_all(root); }
};

TEST_F(AtlasTest, ParallelFlightsAndSemanticMerge) {
  auto pkg=fixture(2,false);
  auto other=pkg.keyframes[1];
  other.T_map_base.translation().x()=6.;
  other.stamp_ns=3;
  other.keyframe_id=2;
  pkg.keyframes.push_back(other);
  other.T_map_base.translation().z()=0.;
  other.stamp_ns=4;
  other.keyframe_id=3;
  pkg.keyframes.push_back(other);
  SubmapManager::publish(root,pkg,{},false,3.);
  auto atlas=nlohmann::json::parse(std::ifstream(root/"atlas_manifest.json"));
  EXPECT_EQ(atlas.at("edges").size(),2u);
  SubmapManager m(root);
  auto both=m.load("F1");
  EXPECT_EQ(m.resident_count(),2u);
  EXPECT_EQ(both.dsg->getLayer(spark_dsg::DsgLayers::PLACES).numNodes(),2u);
  EXPECT_EQ(both.dsg->metadata.get().at("resident_submaps").size(),2u);
  auto pose=Pose::Identity();
  pose.translation().x()=6.;
  m.select({}, {}, pose, Pose::Identity(), Pose::Identity());
  pose.translation().z()=3.;
  EXPECT_EQ(m.select({}, {}, pose, Pose::Identity(), Pose::Identity()).id,"F2");
}

TEST_F(AtlasTest, OutdoorAdjacencyIsSpatial) {
  auto pkg=fixture(3,true);
  // A diagonal neighbour observed before a cardinal neighbour.
  pkg.keyframes[1].T_map_base.translation().y()+=34.;
  pkg.keyframes[2].T_map_base.translation().x()-=34.;
  for (int i=1;i<3;++i) pkg.dsg->getNode(10000+i).attributes().position=
      pkg.keyframes[i].T_map_base.translation();
  SubmapManager::publish(root,pkg,{},true,3.);
  auto atlas=nlohmann::json::parse(std::ifstream(root/"atlas_manifest.json"));
  EXPECT_EQ(atlas.at("edges").size(),3u);
}

TEST_F(AtlasTest, LocksTagRejectsSymmetricStartupAndSwitchesFloor) {
  const auto pkg = fixture(2, false);
  cv::Mat gray(480, 848, CV_8U, cv::Scalar(255));
  const auto dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11);
  SubmapManager::TagsByKey tags;
  for (int i = 0; i < 2; ++i) {
    const int id = i ? 201 : 101;
    cv::aruco::drawMarker(dictionary, id, 140, gray(cv::Rect(360, 162, 140, 140)));
    auto detected = detect_station_tags(gray, cv::Matx33d(pkg.calibration.K.data()), .16);
    ASSERT_EQ(detected.size(), 1u);
    ASSERT_EQ(detected[0].id, id);
    EXPECT_NEAR(detected[0].T_cam_tag.translation().z(), .51, .01);
    tags[i] = detected;
  }
  SubmapManager::publish(root, pkg, tags, false, 3.);
  const auto before = hashes(root);
  SubmapManager manager(root);
  auto id = Pose::Identity();
  EXPECT_TRUE(manager.select({}, {1, 0}, id, id, {}).ambiguous);
  EXPECT_TRUE(manager.select({tags[0][0], tags[1][0]}, {}, id, id, {}).ambiguous);
  const auto selected = manager.select(tags[1], {}, id, id, {});
  ASSERT_TRUE(selected.registered_station);
  ASSERT_EQ(selected.id, "F2");
  ASSERT_TRUE(selected.seed);
  EXPECT_NEAR(selected.seed->translation().z(), 3., 1e-6);
  auto second = manager.load(selected.id);
  EXPECT_EQ(second.keyframes.front().depth_lowres_m.size(), cv::Size(212, 120));
  EXPECT_EQ(second.keyframes.front().orb_descriptors.type(), CV_32F);
  EXPECT_EQ(second.keyframes.front().orb_descriptors.cols, 257);
  MapLocalizer loc(std::move(second));
  LocalizerQueryFrame frame;
  frame.stamp_ns = 1234;
  frame.session_id = 1;
  frame.atlas_seed = selected.seed;
  frame.depth_full_or_lowres_m = pkg.keyframes.back().depth_lowres_m;
  // A single flat wall cannot certify an odometry-only region handover.
  EXPECT_FALSE(loc.observe(frame).valid);
  frame.registered_station = selected.registered_station;
  const auto decision = loc.observe(frame);
  EXPECT_EQ(decision.floor_id, "F2");
  EXPECT_TRUE(decision.valid) << decision.reason;
  EXPECT_TRUE(loc.can_propagate(frame));
  auto expired = frame;
  expired.stamp_ns += 5000000001LL;
  EXPECT_TRUE(loc.can_propagate(expired));  // Stationary dwell preserves a verified floor.
  auto detour = frame;
  detour.intermediate_odom_positions.push_back({4.1, 0., 0.});
  EXPECT_FALSE(loc.can_propagate(detour));
  frame.atlas_ambiguous = true;
  EXPECT_EQ(loc.observe(frame).state, RelocState::AMBIGUOUS);
  frame.atlas_ambiguous = false;
  frame.depth_full_or_lowres_m = cv::Mat::zeros(480, 848, CV_32F);
  EXPECT_FALSE(loc.observe(frame).valid);
  manager.load("F1");
  Pose p = id;
  manager.select({}, {}, p, id, id);
  p.translation().z() = 2.5;
  EXPECT_EQ(manager.select({}, {}, p, id, id).id, "F1");
  p.translation().z() = 2.8;
  EXPECT_EQ(manager.select({}, {}, p, id, id).id, "F2");
  EXPECT_EQ(before, hashes(root));
}

TEST_F(AtlasTest, RepeatedForeignTagCannotBypassFloorLock) {
  auto map = fixture(2, false);
  map.keyframes[1].global_descriptor = {0, 1};
  const Pose id = Pose::Identity();
  SubmapManager::TagsByKey tags{{0, {{101, .16, id, 0}}}, {1, {{201, .16, id, 0}}}};
  SubmapManager::publish(root, map, tags, false, 3.);
  SubmapManager manager(root);
  manager.load("F1");
  manager.confirm_tracking();
  EXPECT_TRUE(manager.select(tags[1], {}, id, id, id).ambiguous);
  // A conflicting frame revokes tracking. The next frame has no valid
  // transform, but must not be interpreted as a fresh deployment on F2.
  for (int i = 0; i < 3; ++i) {
    EXPECT_TRUE(manager.select(tags[1], {}, id, id, {}).ambiguous);
    EXPECT_TRUE(manager.select({}, {0, 1}, id, id, {}).ambiguous);
  }
  EXPECT_FALSE(manager.select(tags[0], {}, id, id, {}).ambiguous);
  manager.select({}, {}, id, id, id);
  Pose landing = id;
  landing.translation().z() = 3.;
  const auto next = manager.select(tags[1], {}, landing, id, id);
  EXPECT_EQ(next.id, "F2");
  EXPECT_FALSE(next.ambiguous);
  manager.load("F2");
  EXPECT_TRUE(manager.select(tags[1], {}, landing, id, {}).ambiguous);
  manager.confirm_tracking();
  EXPECT_FALSE(manager.select(tags[1], {}, landing, id, {}).ambiguous);
  EXPECT_TRUE(manager.select(tags[0], {}, landing, id, {}).ambiguous);
}

TEST_F(AtlasTest, ChecksVersionedAtlasAndRejectsFallback) {
  const auto map = fixture(2, false);
  const auto dir = SubmapManager::publish(root, map, {}, false, 3.);
  // Versioned copy is authoritative, even if an external tool edits the mirror.
  std::ofstream(root / "atlas_manifest.json") << "{}";
  EXPECT_NO_THROW((void)SubmapManager(root));
  EXPECT_THROW((void)SubmapManager(root / "submaps/F2/versions/atlas_v1"), std::runtime_error);
  const auto file = dir / "atlas_manifest.json";
  std::ofstream(file, std::ios::app) << " ";
  EXPECT_THROW((void)SubmapManager(root), std::runtime_error);
  EXPECT_THROW((void)load_active_map_package(root), std::runtime_error);
  fs::remove(file);
  EXPECT_THROW((void)SubmapManager(root), std::runtime_error);
}

TEST_F(AtlasTest, RollbackRestoresMirrorAndRejectsDamagedIndex) {
  auto map = fixture(2, false);
  const auto dir = SubmapManager::publish(root, map, {}, false, 3.);
  map.map_version = "atlas_v2";
  SubmapManager::publish(root, map, {}, false, 3.);
  EXPECT_EQ(rollback_map_package(root).map_version, "atlas_v1");
  const auto after = hashes(root);
  EXPECT_EQ(after.at(root / "atlas_manifest.json"), after.at(dir / "atlas_manifest.json"));
  std::ofstream(root / "versions/atlas_v2/atlas_manifest.json", std::ios::app) << " ";
  EXPECT_THROW((void)rollback_map_package(root), std::runtime_error);
  EXPECT_EQ(load_active_map_package(root).map_version, "atlas_v1");
  std::ofstream(dir / "retrieval.cbor", std::ios::app) << " ";
  EXPECT_THROW((void)load_active_map_package(root), std::runtime_error);
}

TEST_F(AtlasTest, DamagedNeighbourCannotBeActivatedOrRolledBack) {
  auto map = fixture(2, false);
  SubmapManager::publish(root, map, {}, false, 3.);
  map.map_version = "atlas_v2";
  SubmapManager::publish(root, map, {}, false, 3.);
  fs::remove(root / "submaps/F2/versions/atlas_v1/visual_index.cbor");
  const auto before = hashes(root);
  EXPECT_THROW(activate_map_package(root, "atlas_v1"), std::runtime_error);
  EXPECT_THROW((void)rollback_map_package(root), std::runtime_error);
  EXPECT_EQ(before, hashes(root));
}

TEST_F(AtlasTest, BoundedFeatureCacheAndRegionalExport) {
  VisualFeatureStore store(root);
  auto map = fixture(12, true);
  for (auto& k : map.keyframes) {
    const auto id = k.keyframe_id;
    cv::Mat d = id % 2 ? cv::Mat(1, 257, CV_32F, cv::Scalar(double(id)))
                       : cv::Mat(1, 32, CV_8U, cv::Scalar(double(id)));
    store.append(id, k.stamp_ns, d, k.camera_points, {float(id), 1.f});
    k.orb_descriptors.release();
    k.global_descriptor.clear();
    k.camera_points.clear();
    EXPECT_LE(store.cached(), VisualFeatureStore::capacity);
  }
  EXPECT_THROW((void)store.read(0, 999), std::runtime_error);
  EXPECT_EQ(store.read(0, 1)->global.front(), 0.f);
  EXPECT_EQ(store.read(1, 2)->descriptors.at<float>(0), 1.f);
  EXPECT_EQ(store.read(11, 12)->points.front().z, 2.f);
  EXPECT_TRUE(fs::is_empty(root));
  size_t loaded = 0;
  SubmapManager::publish(root, map, {}, true, 3., {}, [&](auto& rec) {
    const auto data = store.read(rec.keyframe_id, rec.stamp_ns);
    rec.orb_descriptors = data->descriptors;
    rec.camera_points = data->points;
    rec.global_descriptor = data->global;
    ++loaded;
  });
  EXPECT_EQ(loaded, 12u);
  EXPECT_EQ(store.cached(), VisualFeatureStore::capacity);
  auto pkg = SubmapManager(root).load("outdoor_tile_9_0");
  EXPECT_EQ(pkg.keyframes.front().orb_descriptors.at<float>(0), 9.f);
  EXPECT_EQ(pkg.keyframes.front().global_descriptor.front(), 9.f);
}

TEST_F(AtlasTest, LoadsExactlyOneHopInAllEightDirections) {
  // Centre, eight edge/corner neighbours and a second-hop tile. No feature
  // overlap here: every keyframe and Place lies at its own tile centre.
  const std::vector<std::pair<int, int>> tiles = {
      {0,0}, {2,0}, {1,1}, {1,-1}, {-1,1}, {-1,-1}, {0,1}, {0,-1}, {-1,0}, {1,0}};
  auto pkg = fixture(tiles.size(), true);
  for (size_t i = 0; i < tiles.size(); ++i) {
    const auto [x, y] = tiles[i];
    const Eigen::Vector3d position(34*x + 17, 34*y + 17, 0);
    pkg.keyframes[i].T_map_base.translation() = position;
    pkg.dsg->getNode(10000+i).attributes().position = position;
    // One independent triangle in each shard exercises mesh append and
    // the packed tomogram directory entries consumed by the planner.
    auto mesh = pkg.dsg->mesh();
    const size_t n = mesh->numVertices();
    mesh->resizeVertices(n+3);
    const auto x0 = float(position.x()), y0 = float(position.y());
    mesh->setPos(n, {x0-1, y0-1, 0});
    mesh->setPos(n+1, {x0+1, y0-1, 0});
    mesh->setPos(n+2, {x0, y0+1, 0});
    mesh->faces.push_back({n,n+1,n+2});
  }
  SubmapManager::publish(root, pkg, {}, true, 3.);
  SubmapManager manager(root);
  for (const auto& [x,y] : tiles) {
    const auto from = SubmapManager::outdoor_tile({34.*x + 17, 34.*y + 17, 0});
    std::set<std::string> expected;
    for (const auto& [u,v] : tiles) {
      if (std::abs(u-x)<=1 && std::abs(v-y)<=1)
        expected.insert(SubmapManager::outdoor_tile({34.*u + 17, 34.*v + 17, 0}));
    }
    const auto part = manager.load(from);
    const auto& residents = part.dsg->metadata.get().at("resident_submaps");
    std::set<std::string> actual;
    for (const auto& entry : residents) {
      actual.insert(entry.at("id").get<std::string>());
      EXPECT_TRUE(entry.contains("tomogram_sha256"));
    }
    EXPECT_EQ(part.dsg->mesh()->numFaces(), expected.size());
    EXPECT_EQ(actual, expected) << from;
    EXPECT_EQ(manager.resident_count(), expected.size());
    EXPECT_EQ(residents.size(), expected.size());
    EXPECT_EQ(part.keyframes.size(), expected.size());
    EXPECT_EQ(part.dsg->getLayer(spark_dsg::DsgLayers::PLACES).numNodes(), expected.size());
  }
}

TEST_F(AtlasTest, LinearAtlasExcludesSecondHop) {
  EXPECT_EQ(SubmapManager::outdoor_tile(Eigen::Vector3d(-.01, 34., 0)), "outdoor_tile_-1_1");
  const auto pkg = fixture(6, true);
  SubmapManager::publish(root, pkg, {}, true, 3.);
  SubmapManager manager(root);
  for (const auto& kf : pkg.keyframes) {
    const auto part = manager.load(SubmapManager::outdoor_tile(kf.T_map_base.translation()));
    const size_t degree = kf.keyframe_id == 0 || kf.keyframe_id == 5 ? 1 : 2;
    EXPECT_EQ(manager.resident_count(), degree + 1);
    EXPECT_EQ(part.keyframes.size(), degree + 1);
  }
}

TEST(SemanticHandover, KeepsTheMissionOnlyAcrossValidRegionChanges) {
  using detail::InstructionUpdate;
  using detail::instruction_update;
  relnav_msgs::msg::LocalizationStatus current;
  current.session_id = 7;
  current.map_version = "atlas_v1";
  current.floor_id = "F1";
  current.submap_id = "outdoor_tile_0_0";
  current.valid = true;
  current.state = current.STATE_TRACKING;
  auto next = current;
  EXPECT_EQ(instruction_update(current, next), InstructionUpdate::Continue);
  next.submap_id = "outdoor_tile_1_1";
  EXPECT_EQ(instruction_update(current, next), InstructionUpdate::Handover);
  next.submap_id = next.floor_id = "F2";
  EXPECT_EQ(instruction_update(current, next), InstructionUpdate::Handover);
  next.valid = false;
  EXPECT_EQ(instruction_update(current, next), InstructionUpdate::Revoke);
  next.valid = true;
  next.map_version = "atlas_v2";
  EXPECT_EQ(instruction_update(current, next), InstructionUpdate::Revoke);
  next.map_version = current.map_version;
  next.session_id = 8;
  EXPECT_EQ(instruction_update(current, next), InstructionUpdate::Revoke);
  next.session_id = 6;
  EXPECT_EQ(instruction_update(current, next), InstructionUpdate::Ignore);
}

TEST(StaticDepth, ExcludesPersonBeforeCompression) {
  cv::Mat depth(8, 8, CV_32F, cv::Scalar(2));
  cv::Mat mask = cv::Mat::zeros(depth.size(), CV_8U);
  mask.at<uint8_t>(1, 3) = 255;
  depth.at<float>(2, 3) = NAN;
  const auto filtered = static_depth_for_fusion(depth, mask);
  KeyframeStore store;
  store.insert(1, Pose::Identity(), cv::Mat::zeros(depth.size(), CV_8UC3), filtered,
               cv::Mat::zeros(depth.size(), CV_16U));
  EXPECT_FLOAT_EQ(depth.at<float>(1, 3), 2);
  EXPECT_FLOAT_EQ(store.frames().front()->depth_m().at<float>(1, 3), 0);
  EXPECT_FLOAT_EQ(store.frames().front()->depth_m().at<float>(2, 3), 0);
  EXPECT_THROW(static_depth_for_fusion(depth, {}), std::invalid_argument);
}

TEST(Stereo, SparsePointsOnlyAtFarUnmaskedLocations) {
  cv::Mat left(120, 180, CV_8U), right = cv::Mat::zeros(left.size(), CV_8U);
  cv::randu(left, 0, 255);
  left.colRange(3, 180).copyTo(right.colRange(0, 177));
  cv::Mat mask = cv::Mat::zeros(left.size(), CV_8U);
  mask.at<uint8_t>(60, 100) = 255;
  std::vector<cv::KeyPoint> keys{{70, 60, 1}, {100, 60, 1}, {120, 60, 1}};
  std::vector<cv::Point3f> points{{0, 0, NAN}, {0, 0, NAN}, {0, 0, 2}};
  triangulate_far_points(left, left, right, mask, {450, 0, 90, 0, 450, 60, 0, 0, 1},
                         .05, 0., keys, points);
  EXPECT_NEAR(points[0].z, 7.5, .05);
  EXPECT_TRUE(std::isnan(points[1].z));
  EXPECT_FLOAT_EQ(points[2].z, 2);
}

TEST(Salad, TrainedPlan) {
  const auto* dino = std::getenv("RELNAV_TEST_DINO");
  const auto* head = std::getenv("RELNAV_TEST_SALAD");
  const auto* image = std::getenv("RELNAV_TEST_IMAGE");
  if (!dino || !head || !image) GTEST_SKIP() << "Set RELNAV_TEST_DINO, RELNAV_TEST_SALAD, RELNAV_TEST_IMAGE";
  SaladTrtExtractor extractor(dino, head);
  cv::Mat rgb;
  cv::cvtColor(cv::imread(image), rgb, cv::COLOR_BGR2RGB);
  const auto first = extractor.extract(rgb, 1);
  EXPECT_NEAR(cv::norm(first), 1., 1e-5);
  EXPECT_NEAR(cv::norm(first, extractor.extract(rgb, 1)), 0., 1e-6);
  EXPECT_GT(cv::norm(first, extractor.extract(rgb * .5, 2)), .001);
}

TEST(Plnet, OfficialPlan) {
  const auto* engine = std::getenv("RELNAV_TEST_PLNET");
  const auto* image = std::getenv("RELNAV_TEST_IMAGE");
  if (!engine || !image) GTEST_SKIP() << "Set RELNAV_TEST_PLNET and RELNAV_TEST_IMAGE for TRT verification";
  AirslamPlnetTrt plan(engine);
  const auto gray = cv::imread(image, cv::IMREAD_GRAYSCALE);
  std::vector<cv::KeyPoint> points;
  cv::Mat d;
  plan.detect(gray, points, d);
  EXPECT_GT(points.size(), 20u);
  ASSERT_EQ(d.cols, 257);
  EXPECT_GT(cv::countNonZero(d.col(256)), 0);
  EXPECT_GT(local_matches(d, d).size(), 20u);
}

TEST(Plnet, RejectsDifferentFeatureKinds) {
  cv::Mat a = cv::Mat::zeros(1, 257, CV_32F);
  a.at<float>(0) = 1;
  cv::Mat b = a.clone();
  EXPECT_EQ(local_matches(a, b).size(), 1u);
  b.at<float>(256) = 4;
  EXPECT_TRUE(local_matches(a, b).empty());
}
}  // namespace
}  // namespace dsg_reasoner_bridge
