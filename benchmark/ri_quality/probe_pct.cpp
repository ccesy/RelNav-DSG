#include "topo_planner_exec/pct_tomogram_planner.hpp"
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <filesystem>

int main(int argc,char** argv){
  if(argc!=2) return 2;
  const auto bytes=std::filesystem::file_size(argv[1]);
  if(!bytes || bytes%(7*sizeof(float))) throw std::runtime_error("Invalid tomogram size");
  std::vector<float> rows(bytes/sizeof(float));
  std::ifstream f(argv[1],std::ios::binary);
  if(!f.read(reinterpret_cast<char*>(rows.data()),bytes)) return 3;
  topo_planner_exec::PctTomogramPlanner planner;
  planner.load_packed(rows,.36);
  // 仅定位拒绝发生在哪个阶段，不用中心点的连通性代替正式的足迹要求。
  topo_planner_exec::PctTomogramPlanner center;
  center.load_packed(rows,.001);
  // 同一地图内按原始真值坐标查询，禁止吸附到附近其他单元或补齐未知区域。
  Eigen::Vector3d a,b;
  while(std::cin>>a.x()>>a.y()>>a.z()>>b.x()>>b.y()>>b.z()){
    const auto path=planner.plan(a,b,.25);
    std::cout<<(!planner.plan(a,a,.25).empty())<<' '<<(!planner.plan(b,b,.25).empty())<<' '
             <<(!path.empty() && std::abs(path.back().base.z()-b.z())<=.35)<<' '<<path.size()<<' '<<(!center.plan(a,a,.25).empty())<<'\n';
  }
}
