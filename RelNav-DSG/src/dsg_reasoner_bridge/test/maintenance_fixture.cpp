// Offline fixture for map maintenance. Only a fresh temporary directory is accepted.
#include "../src/submap_manager.hpp"
#include <spark_dsg/node_attributes.h>
#include <spark_dsg/edge_attributes.h>
#include <spark_dsg/mesh.h>

int main(int argc, char** argv) {
  namespace fs = std::filesystem;
  using namespace spark_dsg;
  using namespace dsg_reasoner_bridge;
  if (argc != 2 || fs::exists(argv[1])) return 2;
  const fs::path root(argv[1]);
  MapPackageData pkg;
  pkg.map_version = "v1";
  pkg.floor_id = "F1";
  pkg.dsg = std::make_shared<DynamicSceneGraph>();
  auto mesh = std::make_shared<Mesh>();
  auto tread = [&](float x0, float x1, float z) {
    const auto i = mesh->numVertices();
    mesh->resizeVertices(i + 4);
    mesh->setPos(i, {x0, -1, z});
    mesh->setPos(i+1, {x1, -1, z});
    mesh->setPos(i+2, {x1, 1, z});
    mesh->setPos(i+3, {x0, 1, z});
    mesh->faces.push_back({i, i+1, i+2});
    mesh->faces.push_back({i, i+2, i+3});
  };
  tread(-1.6f, 0, -.319f);
  for (int i=0; i<18; ++i) tread(.40f*i, .40f*(i+1), .15f*(i+1)-.319f);
  tread(7.2f, 9.0f, 2.7f-.319f);
  pkg.dsg->setMesh(mesh);
  for (int i=0; i<2; ++i) {
    MapKeyframeRecord rec;
    rec.keyframe_id=i;
    rec.stamp_ns=i+1;
    rec.T_map_base.translation() = Eigen::Vector3d(i ? 8.0 : -.8, 0., 2.7*i);
    rec.depth_lowres_m=cv::Mat(120,160,CV_32F,cv::Scalar(2.));
    rec.global_descriptor={float(i),float(1-i)};
    pkg.keyframes.push_back(rec);
    auto place=std::make_unique<PlaceNodeAttributes>(1.,1);
    place->position=rec.T_map_base.translation();
    pkg.dsg->emplaceNode(DsgLayers::PLACES, 100+i, std::move(place));
  }
  SubmapManager::publish(root,pkg,{},false,2.7);
  auto member=load_map_package_dir(root/"submaps/F2/versions/v1");
  member.map_version="v2";
  member.parent_version="v1";
  member.keyframes.front().global_descriptor={.8f,.6f};
  stage_map_package(root/"review",member);
}
