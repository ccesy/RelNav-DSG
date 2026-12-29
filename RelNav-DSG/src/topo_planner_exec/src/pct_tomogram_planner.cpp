#include "pct_tomogram_planner.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>

namespace topo_planner_exec {
namespace {
constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double max_grade = 0.2679491924;  // tan(15 degrees)
constexpr double max_rise = 0.170001;
constexpr double min_rise = 0.099999;

uint64_t key(int x, int y) {
  return (uint64_t(uint32_t(x)) << 32) | uint32_t(y);
}

int bin(double x) { return int(std::floor(x / PctTomogramPlanner::resolution)); }

struct Hit {
  double z, grade, yaw;
};
}  // namespace

int PctTomogramPlanner::nearest(int x, int y, double z, double tolerance) const {
  const auto it = columns_.find(key(x,y));
  if (it == columns_.end()) return -1;
  int result = -1;
  for (int id : it->second) {
    const double d = std::abs(slices_[id].ground_z - z);
    if (d > tolerance) continue;
    tolerance = d;
    result = id;
  }
  return result;
}

void PctTomogramPlanner::rebuild(const spark_dsg::Mesh& mesh, double radius) {
  if (!(radius > 0 && radius <= 2)) throw std::invalid_argument("Invalid PCT footprint");
  columns_.clear();
  slices_.clear();
  std::unordered_map<uint64_t, std::vector<Hit>> hits;
  // Rasterize triangles at cell centres. A vertex-only projection would invent
  // bridges across holes when adjacent surfaces lie on different floors.
  for (size_t i = 0; i < mesh.numFaces(); ++i) {
    const auto& tri = mesh.face(i);
    for (auto index : tri)
      if (index >= mesh.numVertices()) throw std::invalid_argument("Invalid triangle index");
    const Eigen::Vector3d a = mesh.pos(tri[0]).cast<double>();
    const Eigen::Vector3d b = mesh.pos(tri[1]).cast<double>();
    const Eigen::Vector3d c = mesh.pos(tri[2]).cast<double>();
    const auto lo = a.cwiseMin(b).cwiseMin(c).eval(), hi = a.cwiseMax(b).cwiseMax(c).eval();
    if (!a.allFinite() || !b.allFinite() || !c.allFinite() ||
        lo.minCoeff() < -1e5 || hi.maxCoeff() > 1e5)
      throw std::invalid_argument("Non-metric mesh coordinates");
    const Eigen::Vector3d u = b - a, v = c - a, n = u.cross(v);
    if (n.squaredNorm() < 1e-20) continue;
    if (std::abs(n.z()) < 1e-10) {
      // Vertical walls have zero projected area. Sample their edges so they
      // still limit clearance, but never create support. Short risers are
      // validated by the neighboring horizontal treads instead.
      if (hi.z() - lo.z() <= max_rise) continue;
      for (const auto& segment : {std::make_pair(a,b), std::make_pair(b,c), std::make_pair(c,a)}) {
        const int steps = std::max(1, int(std::ceil((segment.second-segment.first).norm() / 0.04)));
        for (int j = 0; j <= steps; ++j) {
          const Eigen::Vector3d p = segment.first + double(j)/steps*(segment.second-segment.first);
          hits[key(bin(p.x()),bin(p.y()))].push_back({p.z(), inf, 0});
        }
      }
      continue;
    }
    const double grade = n.z() > 0 ? std::hypot(n.x(), n.y()) / n.z() : inf;
    const double yaw = std::atan2(-n.y(), -n.x());
    for (int y = bin(lo.y()); y <= bin(hi.y()); ++y) {
      for (int x = bin(lo.x()); x <= bin(hi.x()); ++x) {
        const double dx = (x+0.5)*resolution-a.x(), dy = (y+0.5)*resolution-a.y();
        const double s = (dx*v.y() - dy*v.x())/n.z(), t = (dy*u.x() - dx*u.y())/n.z();
        if (s < -1e-6 || t < -1e-6 || s+t > 1+1e-6) continue;
        hits[key(x,y)].push_back({a.z()+s*u.z()+t*v.z(), grade, yaw});
      }
    }
  }
  for (auto& [k, col] : hits) {
    std::sort(col.begin(), col.end(), [](const Hit& a, const Hit& b){return a.z < b.z;});
    int slice_idx = 0;
    for (size_t i = 0; i < col.size(); ++i) {
      const auto& h = col[i];
      if (h.grade > max_grade + 1e-6) continue;
      size_t j = i + 1;
      while (j < col.size() && col[j].z - h.z < 0.015) ++j;
      const double ceiling = j == col.size() ? inf : col[j].z;
      if (ceiling - h.z < 0.70 - 1e-6) continue;
      auto& ids = columns_[k];
      if (!ids.empty() && h.z - slices_[ids.back()].ground_z < 0.015) continue;
      const double slope = std::atan(h.grade)*180.0/M_PI;
      ids.push_back(int(slices_.size()));
      slices_.push_back({int(int32_t(k >> 32)), int(int32_t(k)), slice_idx++, h.z, ceiling,
                         slope <= 5 ? 0.10 : 0.10 + 0.25*slope/15, h.yaw});
    }
  }
  erode(radius);
}

void PctTomogramPlanner::load_packed(const std::vector<float>& rows, double radius) {
  if (rows.empty() || rows.size()%7 || !(radius>0 && radius<=2))
    throw std::invalid_argument("Invalid packed PCT layout");
  slices_.clear();
  columns_.clear();
  for (size_t i=0;i<rows.size();i+=7) {
    const auto* v=rows.data()+i;
    if (!(std::abs(v[0])<1e5 && std::abs(v[1])<1e5 && v[2]>=0 && v[2]<1e5 &&
          v[2]==std::floor(v[2]) && std::isfinite(v[3]) && v[4]-v[3]>=.69999 &&
          v[5]>=0 && v[5]<=1 && std::isfinite(v[6]))) throw std::invalid_argument("Corrupt PCT cell");
    const int x=bin(v[0]), y=bin(v[1]);
    const int prev=nearest(x,y,v[3],.015);
    if (prev>=0) {
      auto& old=slices_[prev];
      old.ceiling_z=std::min<double>(old.ceiling_z,v[4]);
      old.trav_cost=std::max<double>(old.trav_cost,v[5]);
      continue;
    }
    columns_[key(x,y)].push_back(int(slices_.size()));
    slices_.push_back({x,y,int(v[2]),v[3],v[4],v[5],v[6]});
  }
  // Old rows with lethal cost remain conservative. New packages store
  // un-eroded costs and therefore support the actual runtime footprint.
  erode(radius);
}

void PctTomogramPlanner::erode(double radius) {
  // Require a supported footprint, including both sides at the edge of an
  // atrium. Check raw slices so erosion is exactly one robot radius.
  const int r = int(std::ceil(radius / resolution));
  for (auto& a : slices_) {
    for (int dy = -r; dy <= r && a.trav_cost < 1; ++dy) {
      for (int dx = -r; dx <= r; ++dx) {
        if (std::hypot(dx,dy)*resolution > radius) continue;
        int j = nearest(a.x+dx, a.y+dy, a.ground_z, max_rise);
        // A 36 cm footprint spans more than one 28 cm tread. A second
        // height change is valid only through a chain of adjacent supports,
        // never across an unsupported cell or a single over-height riser.
        if (j < 0 && std::hypot(dx,dy)*resolution >= .24) {
          const int steps=std::max(std::abs(dx),std::abs(dy));
          double z=a.ground_z;
          int direction=0;
          for (int k=1;k<=steps;++k) {
            j=nearest(a.x+std::lround(double(dx)*k/steps),
                      a.y+std::lround(double(dy)*k/steps),z,max_rise);
            if (j<0) break;
            const auto& next=slices_[j];
            const double dz=next.ground_z-z;
            if (std::abs(dz)>.035) {
              if (std::abs(dz)<min_rise || direction*dz<0) { j=-1; break; }
              direction=dz>0 ? 1 : -1;
            }
            if (next.ceiling_z-std::max(z,next.ground_z)<.70-1e-6) { j=-1; break; }
            z=next.ground_z;
          }
        }
        if (j < 0 || slices_[j].ceiling_z - a.ground_z < 0.70 - 1e-6) {
          a.trav_cost = 1;
          break;
        }
      }
    }
  }
}

// To cross a discontinuity there must be another rise of the same sign,
// separated by a continuous tread >= 24 cm. An isolated box cannot qualify.
bool PctTomogramPlanner::stair_edge(const Slice& a, const Slice& b) const {
  const int dx = b.x-a.x, dy = b.y-a.y;
  const double dh = b.ground_z - a.ground_z;
  if (std::abs(dh) < min_rise || std::abs(dh) > max_rise) return false;
  for (int dir : {-1,1}) {
    const auto& from = dir == 1 ? b : a;
    for (int k = 1; k <= 8; ++k) {
      const int j = nearest(from.x + k*dir*dx, from.y + k*dir*dy, from.ground_z, max_rise);
      if (j < 0 || slices_[j].trav_cost >= 1) break;
      const double delta = slices_[j].ground_z - from.ground_z;
      if (std::abs(delta) <= 0.02) continue;
      if (std::abs(delta) >= min_rise && dir*dh*delta > 0 &&
          k*resolution*std::hypot(dx,dy) >= 0.24 - 1e-6) return true;
      break;
    }
  }
  return false;
}

std::vector<PctTomogramPlanner::Waypoint> PctTomogramPlanner::plan(
    const Eigen::Vector3d& start, const Eigen::Vector3d& goal,
    double base_height, const Blocked& blocked) const {
  if (!start.allFinite() || !goal.allFinite() || !(base_height > 0 && base_height < 0.70))
    return {};
  const auto anchor = [&](const Eigen::Vector3d& p) {
    if (p.cwiseAbs().maxCoeff() > 1e5) return -1;
    // Landmarks can refer to either the support surface or the robot centre.
    const int id = nearest(bin(p.x()), bin(p.y()), p.z()-base_height, 0.42);
    return id < 0 || slices_[id].trav_cost >= 1 ? -1 : id;
  };
  const int src = anchor(start), dst = anchor(goal);
  if (src < 0 || dst < 0) return {};
  const auto base = [&](int id) -> Eigen::Vector3d {
    return slices_[id].point() + Eigen::Vector3d(0,0,base_height);
  };
  if (blocked && (blocked(start,base(src)) || blocked(base(dst),base(dst)))) return {};
  std::vector<double> cost(slices_.size(), inf);
  std::vector<int> parent(slices_.size(), -1);
  std::vector<bool> closed(slices_.size()), stairs(slices_.size());
  using Entry = std::pair<double,int>;
  std::priority_queue<Entry,std::vector<Entry>,std::greater<Entry>> open;
  open.emplace(0,src);
  cost[src] = 0;
  while (!open.empty()) {
    const int id = open.top().second;
    open.pop();
    if (id == dst) break;
    if (closed[id]) continue;
    closed[id] = true;
    const auto& a = slices_[id];
    for (int dx = -1; dx <= 1; ++dx) for (int dy = -1; dy <= 1; ++dy) {
      if (!dx && !dy) continue;
      const int j = nearest(a.x+dx,a.y+dy,a.ground_z,max_rise);
      if (j < 0 || closed[j] || slices_[j].trav_cost >= 1) continue;
      const auto& b = slices_[j];
      const double dz = std::abs(b.ground_z-a.ground_z);
      const bool stair = dz >= min_rise;
      if (stair ? !stair_edge(a,b) : dz > std::hypot(dx,dy)*resolution*max_grade + 1e-6) continue;
      if (dx && dy) {
        // No corner cutting through a missing or lethal orthogonal cell.
        const int x = nearest(a.x+dx,a.y,a.ground_z,max_rise);
        const int y = nearest(a.x,a.y+dy,a.ground_z,max_rise);
        if (x < 0 || y < 0 || slices_[x].trav_cost >= 1 || slices_[y].trav_cost >= 1) continue;
      }
      if (blocked && blocked(base(id), base(j))) continue;
      const double next = cost[id] + (a.point()-b.point()).norm()*(1+(stair ? 0.35 : b.trav_cost));
      if (next >= cost[j]) continue;
      cost[j] = next;
      parent[j] = id;
      stairs[j] = stair;
      open.emplace(next + (base(j)-base(dst)).norm(), j);
    }
  }
  if (!std::isfinite(cost[dst])) return {};
  std::vector<Waypoint> path;
  for (int j = dst; j >= 0; j = parent[j]) {
    path.push_back({base(j), stairs[j] || (!path.empty() && std::abs(path.back().base.z()-base(j).z()) >= min_rise)});
  }
  std::reverse(path.begin(),path.end());
  // Prune only collinear, already verified runs. Never cut across a stair
  // lip, turn or a void under a shortcut, even if the XY endpoints are close.
  std::vector<Waypoint> pruned;
  for (const auto& wp : path) {
    if (pruned.size() >= 2 && !wp.stair && !pruned.back().stair) {
      const auto& a = pruned[pruned.size()-2];
      const auto& b = pruned.back();
      if ((wp.base-a.base).norm() <= 1.6 &&
          (wp.base-b.base).normalized().dot((b.base-a.base).normalized()) > 0.999999)
        pruned.pop_back();
    }
    pruned.push_back(wp);
  }
  return pruned;
}

// Offline package representation. Each row is x,y,slice_idx,ground_z,
// ceiling_z,trav_cost,grad_yaw in map coordinates (IEEE-754 metres/radians).
std::vector<float> pack_tomogram(const spark_dsg::Mesh& mesh, double radius) {
  PctTomogramPlanner planner;
  // Serialize pre-erosion rows. A sub-cell radius checks only the cell itself.
  if (!(radius>0 && radius<=2)) throw std::invalid_argument("Invalid PCT radius");
  planner.rebuild(mesh, .001);
  std::vector<float> out;
  out.reserve(planner.slices().size()*7);
  for (const auto& s : planner.slices()) {
    const auto p = s.point();
    out.insert(out.end(), {float(p.x()),float(p.y()),float(s.slice_idx),float(s.ground_z),
                           float(s.ceiling_z),float(s.trav_cost),float(s.grad_yaw)});
  }
  return out;
}
}  // namespace topo_planner_exec
