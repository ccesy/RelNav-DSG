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

constexpr int side = 100, cells = side * side, rays = 4 * side, threads = 128;
constexpr float cell_m = 0.04f;
constexpr float ramp_deg = 12.0f;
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
};

struct Grid {
  Cell map[cells];
  unsigned long long free_ray[rays];
  int marked;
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
  if (i < rays) grid->free_ray[i] = 0;
  if (!i) {
    grid->marked = 0;
    auto& out = grid->scan;
    out.count = out.clearing_count = out.emergency_stop_cliff = out.cliff_detected = 0;
    out.rising = out.level = out.falling = 0;
    out.nearest_hazard_m = CUDART_INF_F;
    out.max_slope_deg = out.stair_rise_m = out.stair_yaw_rad = 0;
  }
  const int x = f.x0 + i % side, y = f.y0 + i / side;
  Cell& a = grid->map[f.index(x, y)];
  if (a.x != x || a.y != y) {
    a = {};
    a.x = x;
    a.y = y;
  }
  a.previously_marked |= a.obstacle;
  a.low = INT_MAX;
  a.high = INT_MIN;
  a.count = 0;
  a.floor_ray = Unobserved;
  a.sum = a.square_sum = a.sum_x = a.sum_y = 0;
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

template<class Depth>
__global__ void project(Grid* grid, Frame f, const Depth* depth, float scale) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const auto& p = f.p;
  if (i >= p.width * p.height) return;
  const float d = depth[i] * scale;
  if (!(d > 0) || !isfinite(d)) return;
  const float u = (i % p.width - p.cx) / p.fx, v = (i / p.width - p.cy) / p.fy;
  const float* t = p.odom_from_camera;
  const float x = t[3] + d * (u * t[0] + v * t[1] + t[2]);
  const float y = t[7] + d * (u * t[4] + v * t[5] + t[6]);
  const float z = t[11] + d * (u * t[8] + v * t[9] + t[10]);
  const float down = -(u*t[8] + v*t[9] + t[10]);
  if (down > 0 && t[11] > p.ground_z) {
    // Use the same expected floor crossing to mark and later clear a virtual drop.
    const float range = (t[11] - p.ground_z) / down;
    const float hit_x = range * (u*t[0] + v*t[1] + t[2]);
    const float hit_y = range * (u*t[4] + v*t[5] + t[6]);
    const int hit = f.index(__float2int_rd((t[3] + hit_x) / cell_m),
                            __float2int_rd((t[7] + hit_y) / cell_m));
    if (hit >= 0) {
      Cell& cell = grid->map[hit];
      const bool below = z < p.ground_z - 0.12f;
      if (below || cell.projected_drop) {
        const bool support = fabsf(z - p.ground_z) <= 0.12f ||
            connected_surface(p, depth, scale, i, u, d, x, y, z);
        if (support) {
          atomicMax(&cell.floor_ray, int(Supported));
        } else if (below) {
          atomicMax(&cell.floor_ray, int(Penetrated));
          const float bx = (t[3] - p.base_x) + hit_x, by = (t[7] - p.base_y) + hit_y;
          const float forward = f.c * bx + f.s * by;
          if (forward > 0 && fabsf(f.c * by - f.s * bx) <= p.half_width_m) {
            record_edge(grid, forward, true, p.braking_distance_m);
          }
        }
      }
    }
  }
  int j = f.index(__float2int_rd(x / cell_m), __float2int_rd(y / cell_m));
  if (j < 0 || z > p.ground_z + 1.6f) return;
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
  a.weight *= 0.5f;
  if (!a.count) return;
  const float mean = a.sum / a.count;
  const float variance = fmaxf(0.f, a.square_sum / a.count - mean * mean);
  if (fabsf(mean - a.ground) > 0.12f) a.weight = 0;
  const float alpha = a.count / (a.count + a.weight);
  const float delta = mean - a.ground;
  a.variance = (1 - alpha) * (a.variance + alpha * delta * delta) + alpha * variance;
  a.ground += alpha * delta;
  a.weight += a.count;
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
  const float2 pos = f.body(a.x, a.y);
  const bool forward = pos.x > 0 && fabsf(pos.y) <= f.p.half_width_m;
  // A cell straddling the lip can contain valid floor returns and penetrating rays.
  if (a.floor_ray == Penetrated || !a.count) {
    if (a.floor_ray == Penetrated) {
      a.projected_drop = a.obstacle = true;
    } else if (a.projected_drop && a.floor_ray == Supported) {
      // The observed support can lie in a different cell on sloping ground.
      a.obstacle = false;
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
      if (!b.count) continue;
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
  if (det > 0 && high != low && !step) {
    const float gx = (xz*yy - yz*xy) / det, gy = (yz*xx - xz*xy) / det;
    slope = atanf(hypotf(gx, gy)) * degrees;
    rise = cell_m * (gx * f.c + gy * f.s);
    if (forward) atomicMax(reinterpret_cast<int*>(&grid->scan.max_slope_deg), __float_as_int(slope));
  }
  a.obstacle = step || slope > ramp_deg;
  if (forward && !a.obstacle && det > 0) {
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

// Use observed treads on the centerline and at both sides of the body envelope.
__device__ bool tread(const Grid* grid, Frame f, float x, float y, float& height) {
  int id = f.index(__float2int_rd((f.p.base_x + f.c * x - f.s * y) / cell_m),
                   __float2int_rd((f.p.base_y + f.s * x + f.c * y) / cell_m));
  if (id < 0 || !grid->map[id].count) return false;
  height = grid->map[id].ground;
  return true;
}

__global__ void stairs(Grid* grid, Frame f) {
  const int lane = threadIdx.x;
  __shared__ float edges[3][side], rises[3][side];
  __shared__ int lengths[3];
  const float y = (lane - 1) * f.p.half_width_m;
  float last = f.p.ground_z, h;
  int n = 0;
  for (int k = 0; k < side; ++k) {
    const float x = (k + 0.5f) * cell_m;
    if (!tread(grid, f, x, y, h)) continue;
    const float dh = h - last;
    if (fabsf(dh) >= 0.10f && fabsf(dh) <= 0.17f) {
      edges[lane][n] = x;
      rises[lane][n++] = dh;
    }
    last = h;
  }
  lengths[lane] = n;
  __syncthreads();
  if (lane || min(lengths[0], min(lengths[1], lengths[2])) < 2) return;
  const float yaw = atan2f(edges[0][0] - edges[2][0], 2 * f.p.half_width_m);
  const float sign = rises[1][0];
  int count = 0;
  for (int k = 0; k < min(lengths[0], min(lengths[1], lengths[2])); ++k) {
    bool consistent = true;
    for (int l = 0; l < 3; ++l) {
      if (rises[l][k] * sign <= 0 ||
          (k && (edges[l][k] - edges[l][k-1]) * cosf(yaw) < 0.24f - FLT_EPSILON) ||
          fabsf(edges[l][k] - edges[1][k] + (l - 1) * f.p.half_width_m * tanf(yaw)) > cell_m) {
        consistent = false;
      }
    }
    if (!consistent) break;
    ++count;
  }
  if (count < 2) return;
  for (int k = 1; k < count; ++k) {
    for (int j = k; j > 0 && rises[1][j] < rises[1][j-1]; --j) {
      const float a = rises[1][j]; rises[1][j] = rises[1][j-1]; rises[1][j-1] = a;
    }
  }
  grid->scan.stair_rise_m = (rises[1][count/2] + rises[1][(count - 1)/2]) * 0.5f;
  grid->scan.stair_yaw_rad = yaw;
  record_edge(grid, edges[1][0], sign < 0, f.p.braking_distance_m);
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
  Grid* grid{};
  ElevationScan* output{};
  size_t bytes{};
  ~Storage() {
    cudaFree(grid);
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
                                               size_t stride, bool millimeters) {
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
    s.bytes = bytes;
  }
  if (stride == row) std::memcpy(s.pinned, depth, bytes);
  else for (int y = 0; y < p.height; ++y) {
    std::memcpy(static_cast<char*>(s.pinned) + y*row, static_cast<const char*>(depth) + y*stride, row);
  }
  check(cudaMemcpyAsync(s.depth, s.pinned, bytes, cudaMemcpyHostToDevice, s.stream));
  Frame f{p, int(floorf(p.base_x / cell_m)) - side/2, int(floorf(p.base_y / cell_m)) - side/2,
          cosf(p.yaw), sinf(p.yaw)};
  constexpr int blocks = (cells + threads - 1) / threads;
  const int pixel_blocks = (p.width * p.height + threads - 1) / threads;
  prepare<<<blocks, threads, 0, s.stream>>>(s.grid, f);
  if (millimeters) {
    project<<<pixel_blocks, threads, 0, s.stream>>>(s.grid, f, static_cast<unsigned short*>(s.depth), 0.001f);
  } else {
    project<<<pixel_blocks, threads, 0, s.stream>>>(s.grid, f, static_cast<float*>(s.depth), 1.f);
  }
  fuse<<<blocks, threads, 0, s.stream>>>(s.grid);
  classify<<<blocks, threads, 0, s.stream>>>(s.grid, f);
  stairs<<<1, 3, 0, s.stream>>>(s.grid, f);
  compact<<<blocks, threads, 0, s.stream>>>(s.grid, f);
  check(cudaGetLastError());
  check(cudaMemcpyAsync(s.output, &s.grid->scan, sizeof(ElevationScan), cudaMemcpyDeviceToHost, s.stream));
  check(cudaStreamSynchronize(s.stream));
  s.output->clearing_count = std::min(s.output->clearing_count, ElevationScan::capacity - s.output->count);
  return *s.output;
}

}  // namespace trt_semseg_ros
