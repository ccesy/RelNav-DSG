#include "trt_semseg_ros/cuda_elevation_core.hpp"

#include <algorithm>
#include <climits>
#include <cfloat>
#include <math_constants.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace trt_semseg_ros {
namespace {

constexpr int side = ElevationScan::side, cells = side * side, rays = 4 * side, threads = 128;
constexpr float cell_m = ElevationScan::resolution_m;
constexpr float ramp_deg = 15.0f;
constexpr float degrees = 180.0f / 3.14159265f;

void check(cudaError_t code) {
  if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

enum FloorRay { Unobserved, Supported, Penetrated };

struct Cell {
  int x, y, count, floor_ray;
  int low, high;
  float sum, square_sum, sum_x, sum_y;
  float ground, variance, weight;
  bool obstacle, previously_marked, projected_drop;
  int dynamic;
  float cost, yaw, aniso, drop_distance;
  bool stair, guard, contradictory;
  float stair_rise, tread_length;
};

struct Grid {
  Cell map[cells];
  unsigned long long free_ray[rays];
  int marked;
  float stair_begin, stair_end, last_tread_z, tread_length;
  bool new_flight;
  int visible[51];  // A bit per lateral bin, in 10 cm forward bands.
  bool anchored;
  float last_x, last_y;
  int grade_mm, grade_samples;
  ElevationScan scan;
};

struct Frame {
  DepthProjection p;
  int x0, y0;
  float c, s;
  __device__ int index(int x, int y) const {
    if (x < x0 || y < y0 || x >= x0 + side || y >= y0 + side) return -1;
    return ((y - y0 + (y0 % side + side)) % side) * side + (x - x0 + (x0 % side + side)) % side;
  }
  __device__ float2 body(int x, int y) const {
    const float dx = (x + 0.5f) * cell_m - p.base_x, dy = (y + 0.5f) * cell_m - p.base_y;
    return make_float2(c * dx + s * dy, -s * dx + c * dy);
  }
};

__global__ void prepare(Grid* grid, Frame f) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= cells) return;
  if (i < 51) grid->visible[i] = 0;
  if (i < rays) grid->free_ray[i] = 0;
  if (!i) {
    grid->marked = 0;
    grid->new_flight = false;
    grid->stair_end = -1.f;
    grid->grade_mm = grid->grade_samples = 0;
    auto& out = grid->scan;
    out.origin_x_odom = f.x0 * cell_m;
    out.origin_y_odom = f.y0 * cell_m;
    out.valid_forward_range_m = 0;
    out.count = out.clearing_count = out.emergency_stop_cliff = out.cliff_detected = 0;
    out.rising = out.level = out.falling = 0;
    out.nearest_hazard_m = CUDART_INF_F;
    out.max_slope_deg = out.stair_rise_m = out.stair_yaw_rad = 0;
  }
  const int x = f.x0 + i % side, y = f.y0 + i / side;
  Cell& a = grid->map[f.index(x, y)];
  if (a.x != x || a.y != y || (!a.weight && !a.obstacle)) {
    a = {};
    a.cost = -1;
    a.x = x;
    a.y = y;
  }
  a.previously_marked |= a.obstacle;
  a.low = INT_MAX;
  a.high = INT_MIN;
  a.count = 0;
  a.floor_ray = Unobserved;
  a.dynamic = 0;
  a.contradictory = false;
  a.drop_distance = CUDART_INF_F;
  a.sum = a.square_sum = a.sum_x = a.sum_y = 0;
}

// Estimate the median of observed, non-lethal support under the body. A
// centimetre histogram avoids a host readback and an unstable single-cell fit.
__global__ void estimate_support(Grid* grid, Frame f) {
  __shared__ int hist[201], samples, center;
  const int t = threadIdx.x;
  if (t < 201) hist[t] = 0;
  if (t == 0) samples = center = 0;
  __syncthreads();
  for (int i = t; i < 25 * 25; i += blockDim.x) {
    const int x = f.x0 + side / 2 + i % 25 - 12;
    const int y = f.y0 + side / 2 + i / 25 - 12;
    const Cell& a = grid->map[f.index(x,y)];
    const float2 b = f.body(x,y);
    if (b.x*b.x + b.y*b.y > 0.45f*0.45f || !a.weight || a.obstacle) continue;
    const int bin = 100 + __float2int_rn((a.ground - f.p.ground_z) * 100.f);
    if (bin < 0 || bin > 200) continue;
    if (b.x*b.x + b.y*b.y < 0.20f*0.20f) atomicAdd(&center, 1);
    atomicAdd(hist + bin, 1);
    atomicAdd(&samples, 1);
  }
  __syncthreads();
  if (t) return;
  if (!grid->anchored || hypotf(f.p.base_x - grid->last_x, f.p.base_y - grid->last_y) > 3.f)
    grid->scan.support_z = f.p.ground_z;
  // A crescent of returns at the edge of the blind zone biases a slope estimate.
  if (samples >= 5 && center >= 3) {
    int n = 0;
    for (int k = 0; k <= 200; ++k) {
      n += hist[k];
      if (2*n >= samples) {
        grid->scan.support_z = f.p.ground_z + 0.01f*(k - 100);
        grid->anchored = true;
        grid->last_x = f.p.base_x;
        grid->last_y = f.p.base_y;
        break;
      }
    }
  }
}

// Use the current image only. Old ground memory must not certify visibility
// when infrared depth drops out. A single far return cannot bridge a gap.
__device__ void observe_support(Grid* grid, float x, float y) {
  if (x < 0 || x >= 5.1f || fabsf(y) >= 0.32f) return;
  const int bit = min(15, max(0, int((y + 0.32f) / 0.04f)));
  atomicOr(&grid->visible[int(x * 10.f)], 1 << bit);
}

__global__ void visibility(Grid* grid) {
  int near = 0;
  for (int k = 4; k < 10; ++k) near += __popc(grid->visible[k]);
  if (near < 24) return;  // Less than 25% supported coverage at 0.4-1.0 m.
  // Looking down a staircase can hide an entire 24–30 cm tread. Do not
  // relax either the near coverage test or the gap limit for flat ground.
  const int gap_limit = grid->scan.stair_rise_m < 0.f ? 4 : 2;
  int last = 0;
  for (int k = 4; k <= 50; ++k) {
    if (__popc(grid->visible[k]) >= 5) last = k;
    else if ((last && k >= last + gap_limit) || (!last && k >= 8)) break;
  }
  grid->scan.valid_forward_range_m = 0.1f * last;
}

__device__ void record_edge(Grid* grid, float d, bool cliff, float brake) {
  atomicMin(reinterpret_cast<int*>(&grid->scan.nearest_hazard_m), __float_as_int(d));
  if (cliff) {
    atomicExch(&grid->scan.cliff_detected, 1);
    if (d <= brake) atomicExch(&grid->scan.emergency_stop_cliff, 1);
  }
}

template<class Depth>
__device__ bool connected_surface(const DepthProjection& p, const Depth* depth, float scale,
                                  int i, float u, float d, float x, float y, float z) {
  const float* t = p.odom_from_camera;
  // Follow the measured surface toward the robot. A landing need not have
  // the same tangent as the slope that connects it to the support plane.
  int row = i / p.width;
  const int col = i % p.width;
  float distance = d, px = x, py = y, pz = z;
  while (true) {
    // Estimate the tangent over a grid cell to resolve millimeter depths.
    const int span = max(1, __float2int_rn(p.fy * cell_m * (t[11] - p.ground_z) /
                                           (distance * distance)));
    const int next = row + span < p.height ? row + span : max(0, row - span);
    const float other = depth[next * p.width + col] * scale;
    if (!(other > 0) || !isfinite(other)) return false;
    const float next_v = (next - p.cy) / p.fy;
    const float nx = t[3] + other * (u*t[0] + next_v*t[1] + t[2]);
    const float ny = t[7] + other * (u*t[4] + next_v*t[5] + t[6]);
    const float nz = t[11] + other * (u*t[8] + next_v*t[9] + t[10]);
    const float dx = nx - px, dy = ny - py, dz = nz - pz;
    const float run2 = dx*dx + dy*dy;
    const float projected = dz * ((px - p.base_x)*dx + (py - p.base_y)*dy);
    if (run2 > 0 && fabsf(dz) <= tanf(ramp_deg / degrees) * sqrtf(run2) &&
        fabsf((pz - p.ground_z) - projected / run2) <= 0.12f) {
      return true;
    }
    if (next <= row || fabsf(dz) > 0.12f) return false;
    if (fabsf(nz - p.ground_z) <= 0.12f) {
      return true;
    }
    row = next;
    distance = other;
    px = nx;
    py = ny;
    pz = nz;
  }
}

// Keep projection and no-return handling identical for integration, cliff
// evidence and visibility. No kernel may fabricate a ray from zero or NaN.
struct Ray { float u, v, d, x, y, z; };

template<class Depth>
__device__ bool unproject(const DepthProjection& p, const Depth* depth, float scale, int i, Ray& ray) {
  const float d = depth[i] * scale;
  if (!(d > 0) || !isfinite(d)) return false;
  const float u = (i % p.width - p.cx) / p.fx, v = (i / p.width - p.cy) / p.fy;
  const float* t = p.odom_from_camera;
  const float x = t[3] + d * (u * t[0] + v * t[1] + t[2]);
  const float y = t[7] + d * (u * t[4] + v * t[5] + t[6]);
  const float z = t[11] + d * (u * t[8] + v * t[9] + t[10]);
  ray = {u,v,d,x,y,z};
  return true;
}

template<class Depth>
__global__ void project(Grid* grid, Frame f, const Depth* depth, float scale, const uint8_t* mask) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  auto p = f.p;
  p.ground_z = grid->scan.support_z;
  if (i >= p.width * p.height) return;
  Ray ray;
  if (!unproject(p, depth, scale, i, ray)) return;
  const float x = ray.x, y = ray.y, z = ray.z;
  int j = f.index(__float2int_rd(x / cell_m), __float2int_rd(y / cell_m));
  if (j < 0) return;
  if (z > p.ground_z + 1.6f) return;
  if (mask && mask[i]) {
    atomicExch(&grid->map[j].dynamic, 1);
    return;  // Dynamic masks (people, vehicles, dogs) never provide support.
  }
  Cell& a = grid->map[j];
  const int mm = __float2int_rn(z * 1000);
  atomicMin(&a.low, mm);
  atomicMax(&a.high, mm);
  atomicAdd(&a.count, 1);
  atomicAdd(&a.sum, z);
  atomicAdd(&a.square_sum, z * z);
  atomicAdd(&a.sum_x, x - p.base_x);
  atomicAdd(&a.sum_y, y - p.base_y);
}

__global__ void fuse(Grid* grid) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= cells) return;
  Cell& a = grid->map[i];
  // Exponential history of the support, independent of the instantaneous
  // high return. Re-observing a tread above a new drop replaces its support.
  if (!a.count || a.dynamic) return;  // Freeze history in the near blind zone.
  a.weight *= 0.5f;
  const float mean = a.sum / a.count;
  const float variance = fmaxf(0.f, a.square_sum / a.count - mean * mean);
  // Compare the lip to the previous support before changing the mean.
  // A new obstruction or loss of the original tread invalidates its label.
  const float lip = a.high - a.low >= 30 ? .001f*a.high : mean;
  a.contradictory = a.high - a.low > 170 ||
                    (a.stair && fabsf(lip - a.ground) > .06f);
  if (fabsf(mean - a.ground) > 0.12f) a.weight = 0;
  const float precision = a.count / (1.f + variance / 0.0004f);
  const float alpha = precision / (precision + a.weight);
  const float delta = mean - a.ground;
  a.variance = (1 - alpha) * (a.variance + alpha * delta * delta) + alpha * variance;
  a.ground += alpha * delta;
  a.weight += precision;
  a.sum_x /= a.count;
  a.sum_y /= a.count;
  a.sum = mean;
}

__device__ void add_clearing_endpoint(ElevationScan& scan, float2 pos) {
  const int index = atomicAdd(&scan.clearing_count, 1);
  if (index < ElevationScan::capacity) scan.clearing[index] = {pos.x, pos.y, 0};
}

__global__ void classify(Grid* grid, Frame f) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= cells) return;
  Cell& a = grid->map[i];
  f.p.ground_z = grid->scan.support_z;
  const float2 pos = f.body(a.x, a.y);
  const bool forward = pos.x > 0 && fabsf(pos.y) <= f.p.half_width_m;
  if (a.floor_ray == Penetrated) {
    a.stair = false;
    a.aniso = 0.f;
  }
  if (a.dynamic || a.guard || a.contradictory) {
    if (a.floor_ray == Penetrated && isfinite(a.drop_distance))
      record_edge(grid, a.drop_distance, true, f.p.braking_distance_m);
    a.obstacle = true;
    a.cost = 1.f;
    a.aniso = 0;
    atomicAdd(&grid->marked, 1);
    if (forward) record_edge(grid, pos.x, false, f.p.braking_distance_m);
    return;
  }
  if (a.stair) {
    a.obstacle = a.projected_drop = false;
    if (a.count && a.high - a.low >= 30) a.ground = 0.001f*a.high;
    a.cost = 0.35f;
    a.aniso = 1.f;
    if (a.count && a.previously_marked) add_clearing_endpoint(grid->scan, pos);
    return;
  }
  // A cell straddling the lip can contain valid floor returns and penetrating rays.
  if (a.floor_ray == Penetrated || !a.count) {
    if (a.floor_ray == Penetrated) {
      a.projected_drop = a.obstacle = true;
      a.cost = 1.f;
      if (isfinite(a.drop_distance))
        record_edge(grid, a.drop_distance, true, f.p.braking_distance_m);
    } else if (a.projected_drop && a.floor_ray == Supported) {
      // The observed support can lie in a different cell on sloping ground.
      a.obstacle = false;
      a.cost = a.weight ? 0.1f : -1.f;
      add_clearing_endpoint(grid->scan, pos);
    }
    if (a.obstacle) atomicAdd(&grid->marked, 1);
    return;
  }
  a.projected_drop = false;
  // Fit dz = gx*dx + gy*dy at the actual observed centroids, avoiding grid quantization on ramps.
  float xx = 0, xy = 0, yy = 0, xz = 0, yz = 0;
  int neighbors = 0;
  int low = a.low, high = a.high;
  bool step = a.high - a.low > 120, drop = false;
  for (int dy = -1; dy <= 1; ++dy) {
    for (int dx = -1; dx <= 1; ++dx) {
      const int j = f.index(a.x + dx, a.y + dy);
      if (j < 0 || j == i) continue;
      const Cell& b = grid->map[j];
      if (!b.count || b.dynamic) continue;
      low = min(low, b.low);
      high = max(high, b.high);
      const float x = b.sum_x - a.sum_x, y = b.sum_y - a.sum_y, z = b.sum - a.sum;
      if (fabsf(z) > 0.12f) {
        step = true;
        drop |= z < 0 && b.sum < f.p.ground_z - 0.12f && x * f.c + y * f.s > 0;
        continue;
      }
      ++neighbors;
      xx += x*x; xy += x*y; yy += y*y; xz += x*z; yz += y*z;
    }
  }
  // A single displacement is rank one even when rounding makes its determinant positive.
  const float det = neighbors >= 2 ? xx*yy - xy*xy : 0.f;
  float slope = 0, rise = 0;
  a.yaw = 0;
  if (det > 0 && high != low && !step) {
    const float gx = (xz*yy - yz*xy) / det, gy = (yz*xx - xz*xy) / det;
    a.yaw = atan2f(gy, gx);
    slope = atanf(hypotf(gx, gy)) * degrees;
    rise = cell_m * (gx * f.c + gy * f.s);
    if (forward) atomicMax(reinterpret_cast<int*>(&grid->scan.max_slope_deg), __float_as_int(slope));
  }
  a.obstacle = step || slope > ramp_deg + 0.001f;
  a.cost = a.obstacle ? 1.f : (slope <= 5.001f ? 0.10f : 0.10f + 0.25f * slope / 15.f);
  a.aniso = (!a.obstacle && slope > 5.001f) ? 0.3f : 0.f;
  if (forward && !a.obstacle && det > 0) {
    // Estimate the current grade in the forward corridor. Only observed
    // support near the far half of the grid contributes to extrapolation.
    if (pos.x >= 1.f && fabsf(pos.y) < .32f) {
      atomicAdd(&grid->grade_samples, 1);
      atomicAdd(&grid->grade_mm, __float2int_rn(1000.f*rise/cell_m));
    }
    // A single mesh seam can set the peak slope without making the corridor a ramp.
    const int mm = __float2int_rn(1000 * rise);
    auto& out = grid->scan;
    atomicAdd(mm > 0 ? &out.rising : (mm < 0 ? &out.falling : &out.level), 1);
  }
  if (a.obstacle) atomicAdd(&grid->marked, 1);
  if (forward && a.obstacle) record_edge(grid, pos.x, drop, f.p.braking_distance_m);
  if (!a.obstacle) {
    // A binned ray can miss a previously marked costmap cell at the FOV boundary.
    // Repeat its exact endpoint while observed free, since Nav2 samples clouds at a lower rate.
    if (a.previously_marked) add_clearing_endpoint(grid->scan, pos);
    const int bin = min(rays - 1, max(0, int((atan2f(pos.y, pos.x)*degrees + 180) * (rays / 360.f))));
    const float range2 = pos.x * pos.x + pos.y * pos.y;
    atomicMax(&grid->free_ray[bin], (static_cast<unsigned long long>(__float_as_uint(range2)) << 32) | i);
  }
}

// Sample fused treads on the centerline and both sides of the body envelope.
__device__ bool tread(const Grid* grid, Frame f, float x, float y, float& height) {
  const int id = f.index(__float2int_rd((f.p.base_x + f.c * x - f.s * y) / cell_m),
                   __float2int_rd((f.p.base_y + f.s * x + f.c * y) / cell_m));
  if (id < 0 || !(grid->map[id].weight > 0) || grid->map[id].dynamic ||
      (!grid->map[id].count && grid->map[id].obstacle))
    return false;
  const auto& a = grid->map[id];
  // Farther than the near blind zone, unconfirmed old returns between
  // sparse new treads must not create spurious intermediate lips.
  if (x > .75f && !a.count && !a.stair) return false;
  // Measure the upper lip of vertical risers only when new returns exist.
  height = a.count && a.high - a.low >= 30 ? 0.001f*a.high : a.ground;
  return true;
}

__global__ void stairs(Grid* grid, Frame f) {
  const int lane = threadIdx.x;
  __shared__ float edges[3][side], rises[3][side];
  __shared__ int lengths[3];
  const float y = (lane - 1) * f.p.half_width_m;
  float last = grid->scan.support_z, h;
  int n = 0;
  for (int k = 0; k < side; ++k) {
    const float x = (k + 0.5f) * cell_m;
    if (!tread(grid, f, x, y, h)) continue;
    const float dh = h - last;
    if (fabsf(dh) > 0.17001f) break;
    if (fabsf(dh) >= 0.09999f) {
      edges[lane][n] = x;
      rises[lane][n++] = dh;
    }
    last = h;
  }
  lengths[lane] = n;
  __syncthreads();
  if (lane) return;
  // The border of the blind area can contain a stale isolated jump
  // (notably when the body settles after spawn). Match runs in all three
  // lanes, rather than pairing unrelated edges by their ordinal numbers.
  int first = 0, count = 0;
  float yaw = 0.f;
  for (int center = 0; center+1 < lengths[1] && count < 2; ++center) {
    const float ref = rises[1][center];
    if (rises[1][center+1]*ref <= 0.f) continue;
    int offset[3] = {0, center, 0};
    for (int lane_id = 0; lane_id <= 2; lane_id += 2) {
      float nearest = CUDART_INF_F;
      for (int k = 0; k+1 < lengths[lane_id]; ++k) {
        const float delta = fabsf(edges[lane_id][k] - edges[1][center]);
        if (rises[lane_id][k] * ref > 0 && rises[lane_id][k+1] * ref > 0 && delta < nearest) {
          nearest = delta;
          offset[lane_id] = k;
        }
      }
    }
    const int available = min(lengths[0]-offset[0],
                              min(lengths[1]-center,lengths[2]-offset[2]));
    if (available < 2) continue;
    yaw = atan2f(edges[0][offset[0]] - edges[2][offset[2]], 2 * f.p.half_width_m);
    first = center;
    count = 0;
    for (int k = 0; k < available; ++k) {
      bool consistent = true;
      for (int l = 0; l < 3; ++l) {
        const int j = k + offset[l];
        if (rises[l][j] * ref <= 0 ||
            (k && (edges[l][j] - edges[l][j-1]) * cosf(yaw) < .24f - FLT_EPSILON) ||
            fabsf(edges[l][j] - edges[1][center+k] + (l-1)*f.p.half_width_m*tanf(yaw)) >
                cell_m + FLT_EPSILON)
          consistent = false;
      }
      if (!consistent) break;
      ++count;
    }
  }
  if (count < 2) {
    // At the last lip there may be just one step in front of the camera.
    // Reuse only a previously certified band. Do not start a new one.
    for (int k = 0; k < side/2; ++k) {
      const float x = (k + .5f) * cell_m;
      const int j = f.index(__float2int_rd((f.p.base_x + f.c*x)/cell_m),
                            __float2int_rd((f.p.base_y + f.s*x)/cell_m));
      if (j < 0) break;
      const auto& a = grid->map[j];
      if (!a.stair || !a.count || a.dynamic || a.contradictory) continue;
      const float rel = a.yaw - f.p.yaw;
      if (fabsf(cosf(rel)) < .7f) continue;
      grid->scan.stair_rise_m = copysignf(fabsf(a.stair_rise), cosf(rel));
      grid->scan.stair_yaw_rad = atan2f(sinf(rel)*copysignf(1.f,cosf(rel)), fabsf(cosf(rel)));
      if (grid->stair_end < 0.f) {
        grid->stair_begin = x;
        grid->tread_length = a.tread_length;
      }
      grid->stair_end = x;
      grid->last_tread_z = a.ground;
    }
    if (grid->scan.stair_rise_m < 0.f) grid->stair_begin -= grid->tread_length;
    return;
  }
  const float sign = rises[1][first];
  for (int k = 0; k < count; ++k) {
    rises[1][k] = rises[1][first+k];
    edges[1][k] = edges[1][first+k];
  }
  // Use the last actually measured support, independent of skipped edges.
  float last_measured;
  if (!tread(grid, f, edges[1][count-1], 0.f, last_measured)) return;
  grid->new_flight = true;
  grid->tread_length = edges[1][1] - edges[1][0];
  grid->last_tread_z = last_measured;
  for (int k = 1; k < count; ++k) {
    for (int j = k; j > 0 && rises[1][j] < rises[1][j-1]; --j) {
      const float a = rises[1][j]; rises[1][j] = rises[1][j-1]; rises[1][j-1] = a;
    }
  }
  grid->scan.stair_rise_m = (rises[1][count/2] + rises[1][(count - 1)/2]) * 0.5f;
  grid->scan.stair_yaw_rad = yaw;
  // The first visible descending return can be at the *back* of its
  // tread due to self-occlusion. Bound the near lip by one measured tread.
  grid->stair_begin = edges[1][0] - (sign < 0.f ? edges[1][1] - edges[1][0] : 1.5f*cell_m);
  grid->stair_end = edges[1][count-1];
  if (sign > 0) grid->stair_end += edges[1][1] - edges[1][0] - .5f*cell_m;
}

// Extend only through contiguous, height-consistent tread cells. This prevents
// a stair observation in one lane from authorizing a box or hole beside it.
__global__ void stair_band(Grid* grid, Frame f) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= cells) return;
  Cell& a = grid->map[i];
  if (a.dynamic || a.contradictory) {
    a.stair = a.guard = false;
    return;
  }
  if (!a.count) return;
  a.guard = false;
  // A single re-observed lip at the exit cannot bootstrap a new flight.
  // The matching part of an already certified flight remains traversable.
  if (!grid->new_flight) return;
  const float2 pos = f.body(a.x, a.y);
  const float yaw = grid->scan.stair_yaw_rad;
  const float x = pos.x + pos.y * tanf(yaw);
  if (x < grid->stair_begin || x > grid->stair_end + .5f*cell_m) return;
  const int steps = max(1, __float2int_ru(fabsf(pos.y) / cell_m));
  const float height = a.high - a.low >= 30 ? 0.001f*a.high : a.ground;
  for (int k = 0; k < steps; ++k) {
    float z;
    const float y = k * pos.y / steps;
    if (!tread(grid, f, x - y * tanf(yaw), y, z) || fabsf(z - height) > 0.06f) return;
  }
  a.stair = true;
  a.stair_rise = grid->scan.stair_rise_m;
  a.tread_length = grid->tread_length;
  a.yaw = f.p.yaw + yaw + (grid->scan.stair_rise_m < 0 ? CUDART_PI_F : 0.f);
}

// Read stair labels only after the complete band has been written.
__global__ void guard_rails(Grid* grid, Frame f) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= cells || !grid->scan.stair_rise_m) return;
  Cell& a = grid->map[i];
  if (a.stair) return;
  const float yaw = f.p.yaw + grid->scan.stair_yaw_rad;
  const int dx = __float2int_rn(-sinf(yaw)), dy = __float2int_rn(cosf(yaw));
  for (int s = -1; s <= 1; s += 2) {
    const int j = f.index(a.x + s*dx, a.y + s*dy);
    if (j >= 0 && grid->map[j].stair) a.guard = true;
  }
}

// A race-free second pass uses the current frame's tread labels. Retaining
// only a minimum hit height at a flat-plane crossing cannot distinguish a
// measured stair several steps ahead from an unsupported drop.
template<class Depth>
__global__ void check_rays(Grid* grid, Frame f, const Depth* depth, float scale) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  auto p = f.p;
  p.ground_z = grid->scan.support_z;
  if (i >= p.width * p.height) return;
  Ray ray;
  if (!unproject(p, depth, scale, i, ray)) return;
  const float x = ray.x, y = ray.y, z = ray.z;
  const float* t = p.odom_from_camera;
  const float u = ray.u, v = ray.v, d = ray.d;
  const int endpoint = f.index(__float2int_rd(x / cell_m), __float2int_rd(y / cell_m));
  const float down = -(u*t[8] + v*t[9] + t[10]);
  if (down > 0 && t[11] > p.ground_z) {
    // Use the same expected floor crossing to mark and later clear a virtual drop.
    const float range = (t[11] - p.ground_z) / down;
    const float hit_x = range * (u*t[0] + v*t[1] + t[2]);
    const float hit_y = range * (u*t[4] + v*t[5] + t[6]);
    const int hit = f.index(__float2int_rd((t[3] + hit_x) / cell_m),
                            __float2int_rd((t[7] + hit_y) / cell_m));
    // A real obstacle occludes the ground rays. Credit only those rays
    // that returned early, without creating any free-space endpoints.
    if (endpoint >= 0 && range > d && z > p.ground_z + .025f) {
      const auto& a = grid->map[endpoint];
      if (a.dynamic || (!a.stair && a.count && a.high - a.low > 100)) {
        observe_support(grid, f.c*hit_x + f.s*hit_y, -f.s*hit_x + f.c*hit_y);
        const float dx = x-t[3], dy = y-t[7];
        observe_support(grid, f.c*dx + f.s*dy, -f.s*dx + f.c*dy);
      }
    }
    if (hit >= 0) {
      Cell& cell = grid->map[hit];
      const bool below = z < p.ground_z - 0.12f;
      if (below || cell.projected_drop) {
        // The old flat-plane intersection lies in front of a descending
        // tread. Only an observed endpoint on a confirmed descending band
        // may suppress this false cliff. A deeper endpoint still penetrates.
        const bool landed_on_stair = endpoint >= 0 && grid->map[endpoint].stair &&
            grid->map[endpoint].stair_rise < 0 && !grid->map[endpoint].dynamic &&
            fabsf(z-grid->map[endpoint].ground) < .035f;
        // A ray to the far landing can cross the old support plane much
        // earlier than its endpoint. Exempt only the confirmed flight
        // envelope and heights at or above its last measured tread.
        const float2 crossing = f.body(cell.x, cell.y);
        const float along = crossing.x + crossing.y*tanf(grid->scan.stair_yaw_rad);
        // A ray to a more distant, lower landing may pass *above* all
        // certified treads. Compare it at the last measured tread only.
        // Never excuse a ray that actually goes through that tread.
        const float tx = t[3]-p.base_x, ty = t[7]-p.base_y;
        const float origin = f.c*tx + f.s*ty + (f.c*ty-f.s*tx)*tanf(grid->scan.stair_yaw_rad);
        const float hit_along = f.c*hit_x + f.s*hit_y +
                                (f.c*hit_y-f.s*hit_x)*tanf(grid->scan.stair_yaw_rad);
        const float at_last = hit_along > 0 ? range * (grid->stair_end - origin)/hit_along : -1.f;
        const bool above_flight = at_last > 0 && at_last < d &&
            t[11] - down*at_last >= grid->last_tread_z - .02f;
        const bool flight_crossing = grid->scan.stair_rise_m < 0.f &&
            along >= grid->stair_begin - .5f*cell_m && along <= grid->stair_end + .5f*cell_m &&
            (cell.stair || fabsf(crossing.y) <= p.half_width_m) &&
            (z >= grid->last_tread_z - .02f || above_flight);
        // A re-observed lip can lie behind the chassis after it has moved
        // up a step. Re-evaluate that cell against its own measured surface.
        const bool on_cached_step = cell.stair && cell.count && z >= cell.ground - .02f;
        const bool support = on_cached_step || flight_crossing || landed_on_stair ||
            fabsf(z - p.ground_z) <= 0.12f ||
            connected_surface(p, depth, scale, i, u, d, x, y, z);
        if (support) {
          atomicMax(&cell.floor_ray, int(Supported));
        } else if (below) {
          atomicMax(&cell.floor_ray, int(Penetrated));
          const float bx = (t[3] - p.base_x) + hit_x, by = (t[7] - p.base_y) + hit_y;
          const float forward = f.c * bx + f.s * by;
          if (forward > 0 && fabsf(f.c * by - f.s * bx) <= p.half_width_m) {
            // Delay emergency classification until confirmed stairs have
            // been separated from unrelated penetrating rays.
            atomicMin(reinterpret_cast<int*>(&cell.drop_distance), __float_as_int(forward));
          }
        }
      }
    }
  }
}

// Extrapolate the observed longitudinal slope beyond the 6 m rolling map.
// This affects only visibility, never classification or costmap clearing.
template<class Depth>
__global__ void distant_visibility(Grid* grid, Frame f, const Depth* depth, float scale, const uint8_t* mask) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  auto p = f.p;
  p.ground_z = grid->scan.support_z;
  if (i >= p.width * p.height) return;
  Ray ray;
  if (!unproject(p, depth, scale, i, ray)) return;
  const float x = ray.x, y = ray.y, z = ray.z;
  if ((mask && mask[i]) || f.index(__float2int_rd(x / cell_m), __float2int_rd(y / cell_m)) >= 0)
    return;
  const float dx = x - p.odom_from_camera[3], dy = y - p.odom_from_camera[7];
  const float forward = f.c*dx + f.s*dy, lateral = -f.s*dx + f.c*dy;
  if (forward >= 5.1f || fabsf(lateral) >= .32f) return;
  const float grade = grid->grade_samples >= 10 ? .001f * grid->grade_mm / grid->grade_samples : 0.f;
  const float body_x = f.c*(x-p.base_x) + f.s*(y-p.base_y);
  if (fabsf(z - p.ground_z - grade*body_x) < .12f) observe_support(grid, forward, lateral);
}

__global__ void publish_grid(Grid* grid, Frame f) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= cells) return;
  const Cell& a = grid->map[f.index(f.x0 + i % side, f.y0 + i / side)];
  auto& out = grid->scan;
  out.elevation_m[i] = a.weight ? a.ground : CUDART_NAN_F;
  out.cost[i] = a.cost;
  out.gradient_yaw_rad[i] = a.yaw;
  out.anisotropy[i] = a.aniso;
  // Visibility counts real returns, including measured risers or a real
  // wall. Collision, map clearing and cliff flags stay independent.
  if (!a.count || a.dynamic) return;
  const float dx = a.sum_x + f.p.base_x - f.p.odom_from_camera[3];
  const float dy = a.sum_y + f.p.base_y - f.p.odom_from_camera[7];
  observe_support(grid, f.c*dx + f.s*dy, -f.s*dx + f.c*dy);
}

__global__ void compact(Grid* grid, Frame f) {
  __shared__ int ids[threads], count, offset;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (threadIdx.x == 0) count = 0;
  __syncthreads();
  // When the cloud would overflow, retain the closest obstacle in every
  // occupied 2x2 block. An arbitrary atomic prefix could omit a whole sector.
  if (grid->marked > ElevationScan::capacity) {
    if (i < ElevationScan::capacity) {
      const int x = f.x0 + 2 * (i % (side / 2)), y = f.y0 + 2 * (i / (side / 2));
      int nearest = -1;
      float best = CUDART_INF_F;
      for (int k = 0; k < 4; ++k) {
        const int j = f.index(x + k % 2, y + k / 2);
        const auto p = f.body(x + k % 2, y + k / 2);
        const float r2 = p.x*p.x + p.y*p.y;
        if (grid->map[j].obstacle && r2 < best) {
          best = r2;
          nearest = j;
        }
      }
      if (nearest >= 0) ids[atomicAdd(&count, 1)] = nearest;
    }
  } else if (i < cells && grid->map[i].obstacle) {
    ids[atomicAdd(&count, 1)] = i;
  }
  __syncthreads();
  if (threadIdx.x == 0) offset = atomicAdd(&grid->scan.count, count);
  __syncthreads();
  const int dest = offset + threadIdx.x;
  if (threadIdx.x < count && dest < ElevationScan::capacity) {
    const Cell& a = grid->map[ids[threadIdx.x]];
    const auto p = f.body(a.x, a.y);
    grid->scan.points[dest] = {p.x, p.y, 0.35f};
  }
  if (i < rays && grid->free_ray[i]) {
    const auto& a = grid->map[static_cast<unsigned>(grid->free_ray[i])];
    if (!a.previously_marked) add_clearing_endpoint(grid->scan, f.body(a.x, a.y));
  }
}
}  // namespace

struct CudaElevationCore::Storage {
  cudaStream_t stream{};
  void *pinned{}, *depth{};
  uint8_t* mask{};
  Grid* grid{};
  ElevationScan* output{};
  size_t bytes{};
  ~Storage() {
    cudaFree(grid);
    cudaFree(mask);
    cudaFree(depth);
    cudaFreeHost(pinned);
    cudaFreeHost(output);
    cudaStreamDestroy(stream);
  }
};

CudaElevationCore::CudaElevationCore() : storage_(std::make_unique<Storage>()) {
  auto& s = *storage_;
  check(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking));
  check(cudaMalloc(&s.grid, sizeof(Grid)));
  check(cudaMemsetAsync(s.grid, 0, sizeof(Grid), s.stream));
  check(cudaMallocHost(&s.output, sizeof(ElevationScan)));
}

CudaElevationCore::~CudaElevationCore() = default;

const ElevationScan& CudaElevationCore::update(const DepthProjection& p, const void* depth,
                                               size_t stride, bool millimeters,
                                               const uint8_t* mask, size_t mask_stride) {
  if (p.width <= 0 || p.height <= 0 || !depth ||
      stride < size_t(p.width) * (millimeters ? 2 : 4) || (mask && mask_stride < size_t(p.width)))
    throw std::invalid_argument("Invalid depth or mask dimensions");
  auto& s = *storage_;
  const size_t row = p.width * (millimeters ? sizeof(unsigned short) : sizeof(float));
  const size_t bytes = row * p.height;
  if (s.bytes != bytes) {
    check(cudaFreeHost(s.pinned));
    s.pinned = nullptr;
    check(cudaFree(s.depth));
    s.depth = nullptr;
    check(cudaMallocHost(&s.pinned, bytes));
    check(cudaMalloc(&s.depth, bytes));
    check(cudaFree(s.mask));
    s.mask = nullptr;
    check(cudaMalloc(&s.mask, bytes / 2));
    s.bytes = bytes;
  }
  if (stride == row) std::memcpy(s.pinned, depth, bytes);
  else for (int y = 0; y < p.height; ++y) {
    std::memcpy(static_cast<char*>(s.pinned) + y*row, static_cast<const char*>(depth) + y*stride, row);
  }
  check(cudaMemcpyAsync(s.depth, s.pinned, bytes, cudaMemcpyHostToDevice, s.stream));
  if (mask) check(cudaMemcpy2DAsync(s.mask, p.width, mask, mask_stride, p.width,
                                    p.height, cudaMemcpyHostToDevice, s.stream));
  Frame f{p, int(floorf(p.base_x / cell_m)) - side/2, int(floorf(p.base_y / cell_m)) - side/2,
          cosf(p.yaw), sinf(p.yaw)};
  constexpr int blocks = (cells + threads - 1) / threads;
  const int pixel_blocks = (p.width * p.height + threads - 1) / threads;
  prepare<<<blocks, threads, 0, s.stream>>>(s.grid, f);
  estimate_support<<<1, 256, 0, s.stream>>>(s.grid, f);
  if (millimeters) {
    project<<<pixel_blocks, threads, 0, s.stream>>>(s.grid, f, static_cast<unsigned short*>(s.depth), 0.001f, mask ? s.mask : nullptr);
  } else {
    project<<<pixel_blocks, threads, 0, s.stream>>>(s.grid, f, static_cast<float*>(s.depth), 1.f, mask ? s.mask : nullptr);
  }
  fuse<<<blocks, threads, 0, s.stream>>>(s.grid);
  stairs<<<1, 3, 0, s.stream>>>(s.grid, f);
  stair_band<<<blocks, threads, 0, s.stream>>>(s.grid, f);
  guard_rails<<<blocks, threads, 0, s.stream>>>(s.grid, f);
  if (millimeters)
    check_rays<<<pixel_blocks, threads, 0, s.stream>>>(s.grid, f, static_cast<unsigned short*>(s.depth), .001f);
  else
    check_rays<<<pixel_blocks, threads, 0, s.stream>>>(s.grid, f, static_cast<float*>(s.depth), 1.f);
  classify<<<blocks, threads, 0, s.stream>>>(s.grid, f);
  if (millimeters)
    distant_visibility<<<pixel_blocks, threads, 0, s.stream>>>(s.grid, f, static_cast<unsigned short*>(s.depth), .001f, mask ? s.mask : nullptr);
  else
    distant_visibility<<<pixel_blocks, threads, 0, s.stream>>>(s.grid, f, static_cast<float*>(s.depth), 1.f, mask ? s.mask : nullptr);
  publish_grid<<<blocks, threads, 0, s.stream>>>(s.grid, f);
  visibility<<<1, 1, 0, s.stream>>>(s.grid);
  compact<<<blocks, threads, 0, s.stream>>>(s.grid, f);
  check(cudaGetLastError());
  check(cudaMemcpyAsync(s.output, &s.grid->scan, sizeof(ElevationScan), cudaMemcpyDeviceToHost, s.stream));
  check(cudaStreamSynchronize(s.stream));
  s.output->clearing_count = std::min(s.output->clearing_count, ElevationScan::capacity - s.output->count);
  return *s.output;
}

}  // namespace trt_semseg_ros
