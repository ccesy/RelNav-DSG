// 诊断对照。保持归档深度、掩膜、筛帧与体素参数不变，只替换每个曝光的位姿。
#include <dsg_reasoner_bridge/global_tsdf_dsg_rebuilder.hpp>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
using namespace dsg_reasoner_bridge;
namespace fs = std::filesystem;
using Pose = Eigen::Isometry3d;
int main(int argc, char** argv) {
  if(argc!=6) throw std::invalid_argument("archive gt extrinsics config output");
  const fs::path archive(argv[1]), config(argv[4]), output(argv[5]);
  std::ifstream input(argv[2]), rig(argv[3]);
  double t,x,y,z,qx,qy,qz,qw;
  std::map<int64_t,Pose> truth;
  Pose start=Pose::Identity(),ext=Pose::Identity();
  for(int i=0;i<4;i++) for(int j=0;j<4;j++) rig >> ext.matrix()(i,j);
  if(!rig) throw std::runtime_error("Missing rig");
  while(input>>t>>x>>y>>z>>qx>>qy>>qz>>qw) {
    Pose pose(Eigen::Translation3d(x,y,z)*Eigen::Quaterniond(qw,qx,qy,qz).normalized());
    if(truth.empty()) start=pose;
    truth.emplace(std::llround(t*1e9),start.inverse()*pose);
  }
  cv::setNumThreads(1);
  sensor_msgs::msg::CameraInfo info;
  info.width=848;
  info.height=480;
  info.k={446.802773119128,0.,424.,0.,446.802773119128,240.,0.,0.,1.};
  KeyframeStore::Snapshot frames;
  Trajectory poses;
  size_t inter=0;
  for(size_t i=0;fs::exists(archive/(std::to_string(i)+".cbor"));++i) {
    auto f=CompressedKeyframe::read(archive/(std::to_string(i)+".cbor"));
    f->odom_T_base=truth.at(f->stamp_ns);
    for(auto& child:f->mapping_before){
      auto c=std::make_shared<CompressedKeyframe>(*child);
      c->odom_T_base=truth.at(c->stamp_ns);
      child=c;
      ++inter;
    }
    frames.push_back(f);
    poses.push_back(f->odom_T_base);
  }
  if(frames.empty()) throw std::runtime_error("No keyframes");
  std::cout<<"poses "<<poses.size()<<" intermediate "<<inter<<std::endl;
  GlobalTsdfDsgRebuilder builder(config/"hydra_orin_indoor.yaml",config/"hydra_label_space.yaml",info,ext);
  builder.reset();
  builder.integrate(frames,poses);
  auto graph=builder.extract(frames);
  GlobalTsdfDsgRebuilder::save(*graph,output);
}
