// Isolated ROS smoke test map. No writes to any deployment package.
#include "../src/submap_manager.hpp"
#include <opencv2/aruco.hpp>
#include <opencv2/core.hpp>
#include <spark_dsg/node_attributes.h>
#include <spark_dsg/edge_attributes.h>
#include <spark_dsg/node_symbol.h>
#include <spark_dsg/mesh.h>

int main(int argc, char** argv) {
  using namespace dsg_reasoner_bridge;
  using namespace spark_dsg;
  if ((argc != 2 && argc != 3) || std::filesystem::exists(argv[1])) return 2;
  const bool upper=argc==3 && std::string(argv[2])=="--upper";
  MapPackageData pkg;
  pkg.map_version = "semantic_smoke";
  pkg.floor_id = "F1";
  pkg.calibration.width = 848;
  pkg.calibration.K = {446, 0, 424, 0, 446, 240, 0, 0, 1};
  pkg.dsg = std::make_shared<DynamicSceneGraph>();
  auto mesh = std::make_shared<Mesh>();
  mesh->resizeVertices(4);
  mesh->resizeFaces(2);
  mesh->setPos(0, {-1, -1, -.319f});
  mesh->setPos(1, {3, -1, -.319f});
  mesh->setPos(2, {3, 1, -.319f});
  mesh->setPos(3, {-1, 1, -.319f});
  mesh->face(0) = {0, 1, 2};
  mesh->face(1) = {0, 2, 3};
  if (upper) {
    // Landing levels use the same body-height convention as the bridge.
    for (int step=0;step<19;++step) {
      const float x=3.f+.28f*step, end=step==18 ? 11.f : x+.28f;
      const float z=.15f*std::min(step+1,18)-.319f;
      const auto i=mesh->numVertices();
      mesh->resizeVertices(i+4);
      mesh->setPos(i,{x,-1,z}); mesh->setPos(i+1,{end,-1,z});
      mesh->setPos(i+2,{end,1,z}); mesh->setPos(i+3,{x,1,z});
      mesh->faces.push_back({i,i+1,i+2});
      mesh->faces.push_back({i,i+2,i+3});
    }
    auto upstairs=std::make_unique<PlaceNodeAttributes>(.8,1);
    upstairs->position=Eigen::Vector3d(9.,0.,2.7);
    pkg.dsg->emplaceNode(DsgLayers::PLACES, NodeSymbol('p',3), std::move(upstairs));
  }
  pkg.dsg->setMesh(mesh);
  for (int i = 0; i < 3; ++i) {
    auto attrs = std::make_unique<PlaceNodeAttributes>(.8, 1);
    attrs->position = Eigen::Vector3d(.6 * i, 0, 0);
    pkg.dsg->emplaceNode(DsgLayers::PLACES, NodeSymbol('p', i), std::move(attrs));
    if (i) pkg.dsg->insertEdge(NodeSymbol('p', i - 1), NodeSymbol('p', i));
  }
  auto chair = std::make_unique<ObjectNodeAttributes>();
  chair->semantic_label = 1;
  chair->position = upper ? Eigen::Vector3d(9.4,0.,3.2) : Eigen::Vector3d(1.8, 0, .5);
  pkg.dsg->emplaceNode(DsgLayers::OBJECTS, NodeSymbol('O', 7), std::move(chair));
  pkg.dsg->insertEdge(NodeSymbol('p', upper ? 3 : 2), NodeSymbol('O', 7));
  cv::Mat gray(480, 848, CV_8U, cv::Scalar(255));
  cv::aruco::drawMarker(cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11),
                        101, 140, gray(cv::Rect(360, 162, 140, 140)));
  MapKeyframeRecord rec;
  rec.depth_lowres_m = cv::Mat(480, 848, CV_32F, cv::Scalar(2));
  rec.stamp_ns = 1;
  pkg.keyframes.push_back(rec);
  if (upper) {
    rec.keyframe_id=1; rec.stamp_ns=2;
    rec.T_map_base.translation()=Eigen::Vector3d(9.,0.,2.7);
    pkg.keyframes.push_back(rec);
  }
  const auto tags = detect_station_tags(gray, cv::Matx33d(pkg.calibration.K.data()), .16);
  if (tags.size() != 1) return 1;
  SubmapManager::publish(argv[1], pkg, {{0, tags}}, false, upper ? 2.7 : 3.);
}
