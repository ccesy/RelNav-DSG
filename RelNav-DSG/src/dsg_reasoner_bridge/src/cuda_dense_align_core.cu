#include "dsg_reasoner_bridge/cuda_dense_align_core.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <list>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>
#include <unordered_map>

namespace dsg_reasoner_bridge {
namespace {

constexpr int kHeight = 120;
// Reuse buffers at maximum capacity. Never read padding as a depth sample.
constexpr int kCapacityPixels = 212 * kHeight;
int checked_pixels(int width) {
  if (width != 160 && width != 212) throw std::invalid_argument("Expected depth width 160 or 212");
  return width * kHeight;
}
constexpr double kMinDepthM = 0.25;
constexpr double kMaxDepthM = 5.50;
constexpr double kOcclusionMarginM = SharedAlignOptions::occlusion_margin_m;
constexpr double kSurfaceBandM = 0.12;
constexpr double kDepthNoiseFloorM = 0.01;
constexpr double kVisualNoisePx = 1.0;  // Existing reprojection Huber scale.
constexpr double kTrackingTranslationM = 0.10;
constexpr double kTrackingRotationRad = 2.0 * M_PI / 180.0;

void check_cuda(cudaError_t code) {
  if (code != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA dense align error: ") + cudaGetErrorString(code));
  }
}

__host__ __device__ inline bool valid_surface_d(double z) {
  return isfinite(z) && z > kMinDepthM && z < kMaxDepthM;
}

__host__ __device__ inline bool open_far_ray_d(double z) {
  return (!isnan(z)) && z >= kMaxDepthM;
}

__host__ __device__ inline int round_nearest(double v) {
  return static_cast<int>(floor(v + 0.5));
}

struct DevicePose {
  double m[12];  // row-major 3x4 [R | t]
};

DevicePose pack_pose(const Eigen::Isometry3d& T) {
  DevicePose out{};
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 4; ++c) out.m[4 * r + c] = T.matrix()(r, c);
  }
  return out;
}

__host__ __device__ inline void transform_point(const DevicePose& T, double px, double py, double pz,
                                                double& qx, double& qy, double& qz) {
  qx = T.m[0] * px + T.m[1] * py + T.m[2] * pz + T.m[3];
  qy = T.m[4] * px + T.m[5] * py + T.m[6] * pz + T.m[7];
  qz = T.m[8] * px + T.m[9] * py + T.m[10] * pz + T.m[11];
}

__host__ __device__ inline void rotate_vector(const DevicePose& T, double vx, double vy, double vz,
                                              double& ox, double& oy, double& oz) {
  ox = T.m[0] * vx + T.m[1] * vy + T.m[2] * vz;
  oy = T.m[4] * vx + T.m[5] * vy + T.m[6] * vz;
  oz = T.m[8] * vx + T.m[9] * vy + T.m[10] * vz;
}

__host__ __device__ inline void transpose_rotate(const DevicePose& T, double vx, double vy, double vz,
                                                 double& ox, double& oy, double& oz) {
  ox = T.m[0] * vx + T.m[4] * vy + T.m[8] * vz;
  oy = T.m[1] * vx + T.m[5] * vy + T.m[9] * vz;
  oz = T.m[2] * vx + T.m[6] * vy + T.m[10] * vz;
}

struct DeviceAdjoint {
  double a[36];  // row-major 6x6 Ad_Mt^[t,r]
};

DeviceAdjoint pack_adjoint(const Eigen::Matrix<double, 6, 6>& Ad) {
  DeviceAdjoint out{};
  for (int r = 0; r < 6; ++r) {
    for (int c = 0; c < 6; ++c) out.a[6 * r + c] = Ad(r, c);
  }
  return out;
}

struct RefNormal {
  double nx, ny, nz;
  int valid;
};

__global__ void precompute_normals_kernel(const float* __restrict__ depth,
                                          LowresCameraIntrinsics K,
                                          RefNormal* __restrict__ normals) {
  const int kPixels = K.width * kHeight;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= kPixels) return;
  const int u = idx % K.width;
  const int v = idx / K.width;
  RefNormal out{0.0, 0.0, 0.0, 0};
  if (u + 1 < K.width && v + 1 < kHeight) {
    const double z0 = depth[idx];
    const double zr = depth[idx + 1];
    const double zd = depth[idx + K.width];
    if (valid_surface_d(z0) && valid_surface_d(zr) && valid_surface_d(zd) &&
        fabs(zr - z0) < kSurfaceBandM && fabs(zd - z0) < kSurfaceBandM) {
      const double x0 = (u - K.cx) * z0 / K.fx, y0 = (v - K.cy) * z0 / K.fy;
      const double xr = (u + 1 - K.cx) * zr / K.fx, yr = (v - K.cy) * zr / K.fy;
      const double xd = (u - K.cx) * zd / K.fx, yd = (v + 1 - K.cy) * zd / K.fy;
      const double rx = xr - x0, ry = yr - y0, rz = zr - z0;
      const double dx = xd - x0, dy = yd - y0, dz = zd - z0;
      const double cx = ry * dz - rz * dy;
      const double cy = rz * dx - rx * dz;
      const double cz = rx * dy - ry * dx;
      const double norm = sqrt(cx * cx + cy * cy + cz * cz);
      if (norm > 1e-12) {
        out = {cx / norm, cy / norm, cz / norm, 1};
      }
    }
  }
  normals[idx] = out;
}

__global__ void query_validity_kernel(const float* __restrict__ q_depth,
                                      int* __restrict__ valid_count_out, int kPixels) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int v = 0;
  if (idx < kPixels && valid_surface_d(q_depth[idx])) v = 1;
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffff, v, offset);
  }
  if ((threadIdx.x & 31) == 0 && v > 0) atomicAdd(valid_count_out, v);
}

// Mark both sides of a depth discontinuity. A far ray is evidence of free
// space, whereas missing depth carries no such evidence.
__host__ __device__ inline bool depth_edge(const float* depth, int idx, int width) {
  const double z = depth[idx];
  if (!(z > kMinDepthM)) return false;
  const int u = idx % width, v = idx / width;
  for (int y = -1; y <= 1; ++y) {
    if (v + y < 0 || v + y >= kHeight) continue;
    for (int x = -1; x <= 1; ++x) {
      if (u + x < 0 || u + x >= width) continue;
      const double near_z = depth[idx + y * width + x];
      if (near_z > kMinDepthM && fabs(near_z - z) > 0.20) return true;
    }
  }
  return false;
}

__global__ void mark_edges_kernel(const float* depth, uint8_t* edges, int width) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < width * kHeight) edges[i] = depth_edge(depth, i, width);
}

struct PixelMatch {
  int target;
  bool supported, visible, conflict;
};

__host__ __device__ inline PixelMatch compare_pixel(
    const float* src, const float* dst, const uint8_t* src_edges, const uint8_t* dst_edges,
    int idx, const LowresCameraIntrinsics& K, const DevicePose& T) {
  const double z = src[idx];
  if (!valid_surface_d(z)) return {};
  double xq, yq, zq;
  transform_point(T, (idx % K.width - K.cx) * z / K.fx, (idx / K.width - K.cy) * z / K.fy,
                  z, xq, yq, zq);
  if (zq <= 0.0) return {};
  const int u = round_nearest(K.fx * xq / zq + K.cx);
  const int v = round_nearest(K.fy * yq / zq + K.cy);
  if (u < 0 || u >= K.width || v < 0 || v >= kHeight) return {};
  const int j = v * K.width + u;
  const double obs = dst[j];
  const bool surface = valid_surface_d(obs);
  const bool open = open_far_ray_d(obs) && zq < kMaxDepthM - kOcclusionMarginM;
  const bool visible = (open || surface) && !src_edges[idx] && !dst_edges[j];
  return {j, surface && fabs(zq - obs) < kSurfaceBandM, visible,
          visible && (open || zq < obs - kOcclusionMarginM)};
}

constexpr int kPairCounters = 7;
constexpr int kMinReverseVisible = 300;

__global__ void pair_support_kernel(const float* ref, const float* query,
                                    const uint8_t* ref_edges, const uint8_t* query_edges,
                                    LowresCameraIntrinsics K, DevicePose forward, DevicePose reverse,
                                    const RefNormal* normals, int* hits,
                                    uint8_t* conflicts, int* counts) {
  const int kPixels = K.width * kHeight;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int values[kPairCounters] = {};
  if (idx < kPixels) {
    const auto f = compare_pixel(query, ref, query_edges, ref_edges, idx, K, forward);
    const auto r = compare_pixel(ref, query, ref_edges, query_edges, idx, K, reverse);
    hits[idx] += f.supported;
    conflicts[idx] = f.conflict;
    values[0] = f.supported;
    values[1] = f.visible;
    values[2] = f.conflict;
    values[3] = r.visible;
    values[4] = r.conflict;
    values[6] = f.supported && normals[f.target].valid;
  }
  for (int j = 0; j < kPairCounters; ++j) {
    for (int offset = 16; offset > 0; offset >>= 1) {
      values[j] += __shfl_down_sync(0xffffffff, values[j], offset);
    }
    if ((threadIdx.x & 31) == 0 && values[j]) atomicAdd(counts + j, values[j]);
  }
}

// A surface explained by any reference can hide background in another.
// Reverse tests protect observed query free space against intruding surfaces.
__global__ void unexplained_kernel(const uint8_t* conflicts, const int* hits, int* counts, int kPixels) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int value = idx < kPixels && !hits[idx] && conflicts[blockIdx.y * kPixels + idx];
  for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_down_sync(0xffffffff, value, offset);
  if ((threadIdx.x & 31) == 0 && value) atomicAdd(counts + blockIdx.y * kPairCounters + 5, value);
}

__global__ void count_covered_kernel(const int* __restrict__ hit_counts,
                                     int* __restrict__ covered_out, int kPixels) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int c = (idx < kPixels && hit_counts[idx] > 0) ? 1 : 0;
  for (int offset = 16; offset > 0; offset >>= 1) {
    c += __shfl_down_sync(0xffffffff, c, offset);
  }
  if ((threadIdx.x & 31) == 0 && c > 0) atomicAdd(covered_out, c);
}

// 21 H, 6 g, 6 normal scatter, weight, squared error, cost, squared yaw lever arm.
constexpr int kReduceDim = 37;

__global__ void reduce_irls_pair_kernel(const float* __restrict__ ref_depth,
                                        const RefNormal* __restrict__ ref_normals,
                                        const float* __restrict__ qry_depth,
                                        const int* __restrict__ hit_counts,
                                        LowresCameraIntrinsics K,
                                        DevicePose T_ref_qry,
                                        DevicePose T_map_ref,
                                        DeviceAdjoint Ad_Mt,
                                        double huber_delta,
                                        double* __restrict__ block_partials) {
  const int kPixels = K.width * kHeight;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  double local[kReduceDim];
  for (int d = 0; d < kReduceDim; ++d) local[d] = 0.0;

  if (idx < kPixels) {
    const int hits = hit_counts[idx];
    const double pz = qry_depth[idx];
    if (hits > 0 && valid_surface_d(pz)) {
      const int x = idx % K.width, y = idx / K.width;
      const double px = (x - K.cx) * pz / K.fx;
      const double py = (y - K.cy) * pz / K.fy;
      double qx, qy, qz;
      transform_point(T_ref_qry, px, py, pz, qx, qy, qz);
      if (qz > 0.0) {
        const int u = round_nearest(K.fx * qx / qz + K.cx);
        const int v = round_nearest(K.fy * qy / qz + K.cy);
        if (u >= 0 && u < K.width && v >= 0 && v < kHeight) {
          const int ridx = v * K.width + u;
          const double obs_z = ref_depth[ridx];
          const RefNormal rn = ref_normals[ridx];
          if (valid_surface_d(obs_z) && fabs(qz - obs_z) < kSurfaceBandM && rn.valid) {
            const double ox = (u - K.cx) * obs_z / K.fx;
            const double oy = (v - K.cy) * obs_z / K.fy;
            const double res = rn.nx * (qx - ox) + rn.ny * (qy - oy) + rn.nz * (qz - obs_z);
            const double alpha = 1.0 / static_cast<double>(hits);
            const double abs_r = fabs(res);
            const double w = (abs_r <= huber_delta) ? alpha : (alpha * huber_delta / abs_r);
            const double huber =
                (abs_r <= huber_delta) ? (0.5 * res * res) : (huber_delta * (abs_r - 0.5 * huber_delta));

            double ncx, ncy, ncz;
            transpose_rotate(T_ref_qry, rn.nx, rn.ny, rn.nz, ncx, ncy, ncz);
            double Jc[6] = {
                ncx,
                ncy,
                ncz,
                py * ncz - pz * ncy,
                pz * ncx - px * ncz,
                px * ncy - py * ncx,
            };
            double JX[6];
            for (int col = 0; col < 6; ++col) {
              double s = 0.0;
              for (int row = 0; row < 6; ++row) s += Jc[row] * Ad_Mt.a[6 * row + col];
              JX[col] = s;
            }
            int pos = 0;
            for (int r = 0; r < 6; ++r) {
              for (int c = r; c < 6; ++c) {
                local[pos++] = w * JX[r] * JX[c];
              }
            }
            for (int r = 0; r < 6; ++r) local[pos++] = w * JX[r] * res;
            double nmx, nmy, nmz;
            rotate_vector(T_map_ref, rn.nx, rn.ny, rn.nz, nmx, nmy, nmz);
            const double nr[3] = {nmx, nmy, nmz};
            for (int r = 0; r < 3; ++r) {
              for (int c = r; c < 3; ++c) local[pos++] = w * nr[r] * nr[c];
            }
            local[pos++] = w;
            local[pos++] = w * res * res;
            local[pos++] = alpha * huber;
            double mx, my, mz;
            transform_point(T_map_ref, qx, qy, qz, mx, my, mz);
            local[pos++] = w * (mx * mx + my * my);
          }
        }
      }
    }
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
    for (int d = 0; d < kReduceDim; ++d) {
      local[d] += __shfl_down_sync(0xffffffff, local[d], offset);
    }
  }
  __shared__ double warp_sums[8][kReduceDim];  // 256 threads = 8 warps
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    for (int d = 0; d < kReduceDim; ++d) warp_sums[warp][d] = local[d];
  }
  __syncthreads();
  if (warp == 0) {
    const int num_warps = blockDim.x >> 5;
    for (int d = lane; d < kReduceDim; d += 32) {
      double s = 0.0;
      for (int w = 0; w < num_warps; ++w) s += warp_sums[w][d];
      block_partials[blockIdx.x * kReduceDim + d] += s;
    }
  }
}

void finalize_observability_and_gates(const Eigen::Matrix<double, 6, 6>& H,
                                      const Eigen::Matrix3d& Cn_weighted,
                                      double weight_sum,
                                      double weighted_sq_err,
                                      double weighted_radius_sq,
                                      double huber_cost,
                                      int valid_pixels,
                                      int covered_pixels,
                                      double max_occlusion,
                                      const Eigen::Isometry3d& X,
                                      const Eigen::Vector3d& center_map,
                                      const SharedAlignOptions& opts,
                                      SharedAlignResult& out) {
  out.T_map_odom = X;
  out.valid_query_pixels = valid_pixels;
  out.joint_coverage = valid_pixels > 0 ? static_cast<double>(covered_pixels) / valid_pixels : 0.0;
  out.max_occlusion = max_occlusion;
  out.huber_cost = weight_sum > 0.0 ? (huber_cost / weight_sum) : 1e9;
  out.robust_rmse_m = weight_sum > 0.0 ? std::sqrt(weighted_sq_err / weight_sum) : 1e9;
  if (valid_pixels == 0 || weight_sum <= 1e-6) {
    out.accepted = false;
    return;
  }

  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> n_eig(Cn_weighted / weight_sum);
  out.min_normal_eigenvalue =
      n_eig.info() == Eigen::Success ? std::max(0.0, n_eig.eigenvalues()(0)) : 0.0;

  // Normalize H by total weight (eliminating 1/sqrt(N) pixel inflation) and shift
  // the [t, r] tangent basis from the arbitrary odom origin to the gravity-aligned
  // map frame centered at the current query camera centroid (strictly odom-origin invariant).
  const Eigen::Matrix<double, 6, 6> H_bar = H / weight_sum;
  Eigen::Isometry3d C_map = Eigen::Isometry3d::Identity();
  C_map.translation() = center_map;
  const Eigen::Matrix<double, 6, 6> Ad_Xinv_C = se3_adjoint_tr(X.inverse() * C_map);
  const Eigen::Matrix<double, 6, 6> H_local_map = Ad_Xinv_C.transpose() * H_bar * Ad_Xinv_C;

  // The ground robot is constrained to x, y and yaw. Marginalizing a
  // singular roll/pitch/height block would change the physical question.
  constexpr int axes[] = {0, 1, 5};
  Eigen::Matrix3d planar;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) planar(r, c) = H_local_map(axes[r], axes[c]);
  }
  out.geometry_consistent = out.joint_coverage >= opts.min_joint_coverage &&
                            out.max_occlusion < opts.max_occlusion_ratio &&
                            out.robust_rmse_m < opts.max_rmse_m;
  const double depth_sigma_m = std::max(kDepthNoiseFloorM, out.robust_rmse_m);
  const bool visual_tracking = opts.use_vio_prior && out.visual_inliers > 0 &&
                               out.visual_inliers >= opts.min_visual_inliers;
  if (visual_tracking) {
    // Test observer precision in units of the tracking drift tolerances.
    // D * I_obs * D >= Identity bounds every coupled XY/yaw direction.
    // The VIO prior itself is never included in I_obs.
    const Eigen::Vector3d scales(kTrackingTranslationM, kTrackingTranslationM, kTrackingRotationRad);
    planar = scales.asDiagonal() * planar * scales.asDiagonal() / (depth_sigma_m * depth_sigma_m);
  } else {
    // Depth-only spectrum in metres (dx, dy, L * dyaw).
    const double radius = std::sqrt(weighted_radius_sq / weight_sum);
    if (radius > 0.0) {
      planar.row(2) /= radius;
      planar.col(2) /= radius;
    }
  }
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(planar);
  const Eigen::LLT<Eigen::Matrix3d> chol(planar);
  if (eig.info() != Eigen::Success || chol.info() != Eigen::Success || eig.eigenvalues()[0] <= 0) {
    out.degenerate_corridor = true;
    out.planar_condition = std::numeric_limits<double>::infinity();
    return;
  }
  out.min_planar_eigenvalue = eig.eigenvalues()[0];
  out.planar_condition = eig.eigenvalues()[2] / out.min_planar_eigenvalue;
  const Eigen::Matrix3d cov = chol.solve(Eigen::Matrix3d::Identity());
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> xy(cov.topLeftCorner<2, 2>());
  out.xy_uncertainty_m = (visual_tracking ? kTrackingTranslationM : depth_sigma_m) *
                         std::sqrt(xy.eigenvalues()[1]);
  if (visual_tracking) {
    // A large ratio between two well-constrained directions is harmless.
    // Surface normals alone cannot measure the parallax along a corridor.
    out.degenerate_corridor = out.min_planar_eigenvalue < 1.0;
  } else {
    out.degenerate_corridor = out.min_normal_eigenvalue < opts.min_normal_eigenvalue ||
                              out.min_planar_eigenvalue < opts.min_planar_eigenvalue ||
                              out.planar_condition > opts.max_planar_condition;
  }
  out.accepted = out.geometry_consistent && !out.degenerate_corridor;
}

Eigen::Vector3d compute_query_centroid_map(const std::vector<QueryViewInput>& queries,
                                           const Eigen::Isometry3d& X) {
  if (queries.empty()) return X.translation();
  Eigen::Vector3d sum = Eigen::Vector3d::Zero();
  for (const auto& q : queries) sum += (X * q.T_odom_cam).translation();
  return sum / static_cast<double>(queries.size());
}

// CPU double-precision single pass over all (refs, queries) at pose X.
struct CpuStepStats {
  Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
  Eigen::Matrix<double, 6, 1> g = Eigen::Matrix<double, 6, 1>::Zero();
  Eigen::Matrix3d Cn = Eigen::Matrix3d::Zero();
  double weight_sum = 0.0;
  double weighted_sq_err = 0.0;
  double weighted_radius_sq = 0.0;
  double huber_cost = 0.0;
  int valid_pixels = 0;
  int covered_pixels = 0;
  double max_occlusion = 0.0;
  std::vector<ViewPairSupport> pairs;

  double depth_variance_sum() const {
    return std::max(weighted_sq_err, weight_sum * kDepthNoiseFloorM * kDepthNoiseFloorM);
  }

  void add_pair(size_t t, uint64_t id, const int* c) {
    pairs.push_back({t, id, c[0], c[1], c[2], c[3], c[4], c[5], c[6]});
    if (c[1]) max_occlusion = std::max(max_occlusion, double(c[5]) / c[1]);
    if (c[3] >= kMinReverseVisible) max_occlusion = std::max(max_occlusion, double(c[4]) / c[3]);
  }
};

// Integrate mutually matched ORB points in the same right [t,r] tangent
// as the dense pass. This small reduction is shared by CPU and CUDA solves.
// Holdout evaluation and cold-start never call it with tracking enabled.
int add_tracking_observations(CpuStepStats& st, const std::vector<ReferenceViewInput>& refs,
                              const std::vector<QueryViewInput>& queries, const Eigen::Isometry3d& X,
                              const SharedAlignOptions& opts, bool evaluate) {
  if (!opts.use_vio_prior || st.weight_sum == 0) return 0;
  Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
  Eigen::Matrix<double, 6, 1> g = Eigen::Matrix<double, 6, 1>::Zero();
  int count = 0;
  // Linearize in full-resolution pixels. The z derivative matters for
  // axial motion. A feature at twice the depth has half the parallax.
  auto accumulate = [&](const Eigen::Vector3d& p, const Eigen::Vector2d& error,
                        const Eigen::Vector3d& lever, const Eigen::Matrix3d& rotation) {
    const Eigen::Vector2d pixels = opts.focal_px.cwiseProduct(error);
    const double weight = kVisualNoisePx / std::max(kVisualNoisePx, pixels.norm());
    for (int axis = 0; axis < 2; ++axis) {
      const Eigen::Vector3d n = (opts.focal_px[axis] / p.z()) *
          (rotation.row(axis) - (p[axis] / p.z()) * rotation.row(2));
      Eigen::Matrix<double, 6, 1> J;
      J << n, lever.cross(n);
      H.noalias() += weight * J * J.transpose();
      g.noalias() += weight * J * pixels[axis];
    }
  };
  const auto odom_T_map = X.inverse();
  for (const auto& q : queries) {
    const auto cam_T_odom = q.T_odom_cam.inverse();
    std::set<std::array<double, 3>> observed;
    for (const auto& m : q.matches) {
      const auto& ref = refs[m.reference_index];
      const Eigen::Vector3d from_query = q.T_odom_cam * m.query_point;
      const Eigen::Vector3d from_ref = odom_T_map * (ref.T_map_cam * m.reference_point);
      const Eigen::Vector3d forward = ref.T_map_cam.inverse() * (X * from_query);
      const Eigen::Vector3d reverse = cam_T_odom * from_ref;
      if (!(forward.z() > 0 && reverse.z() > 0)) continue;
      const Eigen::Vector2d ef = forward.hnormalized() - m.reference_point.hnormalized();
      const Eigen::Vector2d er = reverse.hnormalized() - m.query_point.hnormalized();
      constexpr double limit = SharedAlignOptions::max_reprojection_px;
      constexpr double limit_sq = limit * limit;
      if (opts.focal_px.cwiseProduct(ef).squaredNorm() >= limit_sq ||
          opts.focal_px.cwiseProduct(er).squaredNorm() >= limit_sq) continue;
      ++count;
      // One query keypoint may match several co-visible references.
      // Keep the raw inlier count, but count its measurement noise once.
      const auto& p = m.query_point;
      if (evaluate && !observed.insert({p.x(), p.y(), p.z()}).second) continue;
      accumulate(forward, ef, from_query, ref.T_map_cam.linear().transpose() * X.linear());
      // X^-1 is left-perturbed by Exp(-delta).
      accumulate(reverse, er, from_ref, -cam_T_odom.linear());
    }
  }
  if (count < opts.min_visual_inliers || count == 0) return count;
  if (evaluate) {
    // finalize_observability_and_gates divides by sum(w_depth) * sigma_depth^2.
    // Average the two projections of one match, then sum independent
    // reprojection information. Dense pixels retain their spatial normalization.
    const double variance_sum = st.depth_variance_sum();
    st.H += (variance_sum / (2.0 * kVisualNoisePx * kVisualNoisePx)) * H;
  } else {
    // Preserve the original IRLS step and its balance with the VIO prior.
    const double scale = st.weight_sum / H.topLeftCorner<3, 3>().trace();
    st.H = 0.5 * (st.H + scale * H);
    st.g = 0.5 * (st.g + scale * g);
  }
  return count;
}

bool update_pose(const CpuStepStats& st, const std::vector<QueryViewInput>& queries,
                 const Eigen::Isometry3d& seed, const SharedAlignOptions& opts,
                 Eigen::Isometry3d& X) {
  if (st.weight_sum <= 1e-6) return false;
  using Matrix6 = Eigen::Matrix<double, 6, 6>;
  using Vector6 = Eigen::Matrix<double, 6, 1>;
  Matrix6 H = st.H;
  Vector6 g = st.g;
  Matrix6 B = Matrix6::Identity();
  if (opts.use_vio_prior) {
    // A correction rotates about the current window, not the distant odom origin.
    Eigen::Isometry3d center = Eigen::Isometry3d::Identity();
    center.translation() = compute_query_centroid_map(queries, Eigen::Isometry3d::Identity());
    B = se3_adjoint_tr(center);
    H = B.transpose() * st.H * B;
    g = B.transpose() * st.g;
    Vector6 residual;
    residual.head<3>() = X.linear().transpose() * (X * center.translation() - seed * center.translation());
    const Eigen::AngleAxisd rotation(seed.linear().transpose() * X.linear());
    residual.tail<3>() = rotation.angle() * rotation.axis();
    // Match H/weight_sum and the measured point-to-plane variance. The
    // prior never enters the observation-only matrix used to renew alignment.
    const double variance_sum = st.depth_variance_sum();
    Vector6 information;
    information.head<3>().setConstant(variance_sum / (kTrackingTranslationM * kTrackingTranslationM));
    information.tail<3>().setConstant(variance_sum / (kTrackingRotationRad * kTrackingRotationRad));
    H.diagonal() += information;
    g += information.cwiseProduct(residual);
  }
  H.diagonal().array() += opts.damping;
  const Eigen::LLT<Matrix6> llt(H);
  if (llt.info() != Eigen::Success) return false;
  const Vector6 step = B * llt.solve(-g);
  if (step.norm() < 1e-7) return false;
  X = X * se3_exp_tr(step);
  return true;
}

std::vector<uint8_t> edge_mask(const float* depth, int width) {
  const int kPixels = checked_pixels(width);
  std::vector<uint8_t> edges(kPixels);
  for (int idx = 0; idx < kPixels; ++idx) edges[idx] = depth_edge(depth, idx, width);
  return edges;
}

CpuStepStats run_cpu_pass(const LowresCameraIntrinsics& K,
                          const std::vector<ReferenceViewInput>& refs,
                          const std::vector<QueryViewInput>& queries,
                          const Eigen::Isometry3d& X,
                          double huber_delta,
                          bool compute_linear_system) {
  const int kPixels = checked_pixels(K.width);
  CpuStepStats st;
  if (refs.empty() || queries.empty()) return st;

  std::vector<std::vector<RefNormal>> normals(refs.size(), std::vector<RefNormal>(kPixels, {0, 0, 0, 0}));
  if (compute_linear_system) {
    for (size_t i = 0; i < refs.size(); ++i) {
      const float* d = refs[i].depth_160x120;
      for (int v = 0; v + 1 < kHeight; ++v) {
        for (int u = 0; u + 1 < K.width; ++u) {
          const int idx = v * K.width + u;
          const double z0 = d[idx], zr = d[idx + 1], zd = d[idx + K.width];
          if (valid_surface_d(z0) && valid_surface_d(zr) && valid_surface_d(zd) &&
              std::abs(zr - z0) < kSurfaceBandM && std::abs(zd - z0) < kSurfaceBandM) {
            const Eigen::Vector3d p0((u - K.cx) * z0 / K.fx, (v - K.cy) * z0 / K.fy, z0);
            const Eigen::Vector3d pr((u + 1 - K.cx) * zr / K.fx, (v - K.cy) * zr / K.fy, zr);
            const Eigen::Vector3d pd((u - K.cx) * zd / K.fx, (v + 1 - K.cy) * zd / K.fy, zd);
            const Eigen::Vector3d c = (pr - p0).cross(pd - p0);
            const double norm = c.norm();
            if (norm > 1e-12) {
              const Eigen::Vector3d n = c / norm;
              normals[i][idx] = {n.x(), n.y(), n.z(), 1};
            }
          }
        }
      }
    }
  }

  const auto center_map = compute_query_centroid_map(queries, X);
  std::vector<size_t> all_refs(refs.size());
  std::iota(all_refs.begin(), all_refs.end(), 0);
  std::vector<std::vector<uint8_t>> ref_edges;
  for (const auto& ref : refs) ref_edges.push_back(edge_mask(ref.depth_160x120, K.width));
  for (size_t t = 0; t < queries.size(); ++t) {
    const auto& selected = queries[t].reference_indices;
    const auto& indices = selected.empty() ? all_refs : selected;
    const float* qd = queries[t].depth_160x120;
    const auto qe = edge_mask(qd, K.width);
    for (int idx = 0; idx < kPixels; ++idx) st.valid_pixels += valid_surface_d(qd[idx]);
    std::vector<int> hits(kPixels, 0);
    std::vector<int> counts(kPairCounters * refs.size(), 0);
    std::vector<uint8_t> conflicts(kPixels * refs.size());
    for (size_t i : indices) {
      const Eigen::Isometry3d T = refs[i].T_map_cam.inverse() * X * queries[t].T_odom_cam;
      const auto forward = pack_pose(T), reverse = pack_pose(T.inverse());
      const float* rd = refs[i].depth_160x120;
      const auto* re = ref_edges[i].data();
      int* c = counts.data() + kPairCounters * i;
      for (int idx = 0; idx < kPixels; ++idx) {
        const auto f = compare_pixel(qd, rd, qe.data(), re, idx, K, forward);
        const auto r = compare_pixel(rd, qd, re, qe.data(), idx, K, reverse);
        hits[idx] += f.supported;
        conflicts[i * kPixels + idx] = f.conflict;
        c[0] += f.supported;
        c[1] += f.visible;
        c[2] += f.conflict;
        c[3] += r.visible;
        c[4] += r.conflict;
        c[6] += f.supported && normals[i][f.target].valid;
      }
    }
    for (size_t i : indices) {
      int* c = counts.data() + kPairCounters * i;
      for (int idx = 0; idx < kPixels; ++idx) c[5] += !hits[idx] && conflicts[i * kPixels + idx];
      st.add_pair(t, refs[i].keyframe_id, c);
    }

    for (int c : hits) {
      if (c > 0) ++st.covered_pixels;
    }
    if (!compute_linear_system) continue;

    const Eigen::Matrix<double, 6, 6> Ad_Mt = se3_adjoint_tr(queries[t].T_odom_cam.inverse());
    for (size_t i : indices) {
      const Eigen::Isometry3d T_i_t = refs[i].T_map_cam.inverse() * X * queries[t].T_odom_cam;
      const float* rd = refs[i].depth_160x120;
      for (int idx = 0; idx < kPixels; ++idx) {
        const int h = hits[idx];
        const double pz = qd[idx];
        if (h <= 0 || !valid_surface_d(pz)) continue;
        const int x = idx % K.width, y = idx / K.width;
        const Eigen::Vector3d pt((x - K.cx) * pz / K.fx, (y - K.cy) * pz / K.fy, pz);
        const Eigen::Vector3d q = T_i_t * pt;
        if (q.z() <= 0.0) continue;
        const int u = round_nearest(K.fx * q.x() / q.z() + K.cx);
        const int v = round_nearest(K.fy * q.y() / q.z() + K.cy);
        if (u < 0 || u >= K.width || v < 0 || v >= kHeight) continue;
        const int ridx = v * K.width + u;
        const double obs_z = rd[ridx];
        const RefNormal& rn = normals[i][ridx];
        if (!valid_surface_d(obs_z) || std::abs(q.z() - obs_z) >= kSurfaceBandM || !rn.valid) {
          continue;
        }
        const Eigen::Vector3d pi((u - K.cx) * obs_z / K.fx, (v - K.cy) * obs_z / K.fy, obs_z);
        const Eigen::Vector3d ni(rn.nx, rn.ny, rn.nz);
        const double res = ni.dot(q - pi);
        const double alpha = 1.0 / static_cast<double>(h);
        const double abs_r = std::abs(res);
        const double w = (abs_r <= huber_delta) ? alpha : (alpha * huber_delta / abs_r);
        const double huber =
            (abs_r <= huber_delta) ? (0.5 * res * res) : (huber_delta * (abs_r - 0.5 * huber_delta));
        const Eigen::Vector3d nc = T_i_t.linear().transpose() * ni;
        Eigen::Matrix<double, 1, 6> Jc;
        Jc << nc.transpose(), pt.cross(nc).transpose();
        const Eigen::Matrix<double, 1, 6> JX = Jc * Ad_Mt;
        st.H.noalias() += w * JX.transpose() * JX;
        st.g.noalias() += w * JX.transpose() * res;
        const Eigen::Vector3d n_map = refs[i].T_map_cam.linear() * ni;
        st.Cn.noalias() += w * n_map * n_map.transpose();
        const Eigen::Vector3d lever = refs[i].T_map_cam * q - center_map;
        st.weighted_radius_sq += w * lever.head<2>().squaredNorm();
        st.weight_sum += w;
        st.weighted_sq_err += w * res * res;
        st.huber_cost += alpha * huber;
      }
    }
  }
  return st;
}

}  // namespace

Eigen::Isometry3d se3_exp_tr(const Eigen::Matrix<double, 6, 1>& xi) {
  const Eigen::Vector3d rho = xi.head<3>();
  const Eigen::Vector3d phi = xi.tail<3>();
  const double theta = phi.norm();
  Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
  Eigen::Matrix3d V = Eigen::Matrix3d::Identity();
  Eigen::Matrix3d W;
  W << 0.0, -phi.z(), phi.y(), phi.z(), 0.0, -phi.x(), -phi.y(), phi.x(), 0.0;
  if (theta < 1e-8) {
    R += W + 0.5 * W * W;
    V += 0.5 * W + (1.0 / 6.0) * W * W;
  } else {
    const double s = std::sin(theta) / theta;
    const double c = (1.0 - std::cos(theta)) / (theta * theta);
    const double d = (1.0 - s) / (theta * theta);
    R += s * W + c * (W * W);
    V += c * W + d * (W * W);
  }
  Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
  T.linear() = R;
  T.translation() = V * rho;
  return T;
}

Eigen::Matrix<double, 6, 6> se3_adjoint_tr(const Eigen::Isometry3d& T) {
  const Eigen::Matrix3d R = T.linear();
  const Eigen::Vector3d t = T.translation();
  Eigen::Matrix3d skew;
  skew << 0.0, -t.z(), t.y(), t.z(), 0.0, -t.x(), -t.y(), t.x(), 0.0;
  Eigen::Matrix<double, 6, 6> Ad = Eigen::Matrix<double, 6, 6>::Zero();
  Ad.topLeftCorner<3, 3>() = R;
  Ad.bottomRightCorner<3, 3>() = R;
  Ad.topRightCorner<3, 3>() = skew * R;
  return Ad;
}

double compute_shared_point_plane_jacobian(const Eigen::Isometry3d& A_i_E_i,
                                           const Eigen::Isometry3d& O_t_E_t,
                                           const Eigen::Isometry3d& X_map_odom,
                                           const Eigen::Vector3d& p_i,
                                           const Eigen::Vector3d& n_i,
                                           const Eigen::Vector3d& p_t,
                                           Eigen::Matrix<double, 1, 6>& J_X_out) {
  const Eigen::Isometry3d T_cam_i_cam_t = A_i_E_i.inverse() * X_map_odom * O_t_E_t;
  const Eigen::Vector3d q = T_cam_i_cam_t * p_t;
  const double r = n_i.dot(q - p_i);
  const Eigen::Vector3d n_c = T_cam_i_cam_t.linear().transpose() * n_i;
  Eigen::Matrix<double, 1, 6> J_c;
  J_c << n_c.transpose(), p_t.cross(n_c).transpose();
  J_X_out = J_c * se3_adjoint_tr(O_t_E_t.inverse());
  return r;
}

SharedAlignResult evaluate_shared_alignment_cpu(
    const LowresCameraIntrinsics& K,
    const std::vector<ReferenceViewInput>& refs,
    const std::vector<QueryViewInput>& holdouts,
    const Eigen::Isometry3d& X_map_odom,
    const SharedAlignOptions& opts) {
  SharedAlignResult res;
  const auto st = run_cpu_pass(K, refs, holdouts, X_map_odom, opts.huber_delta_m, true);
  finalize_observability_and_gates(st.H, st.Cn, st.weight_sum, st.weighted_sq_err, st.weighted_radius_sq,
                                   st.huber_cost, st.valid_pixels, st.covered_pixels,
                                   st.max_occlusion, X_map_odom,
                                   compute_query_centroid_map(holdouts, X_map_odom),
                                   opts, res);
  res.pairs = st.pairs;
  return res;
}

SharedAlignResult solve_shared_alignment_cpu(
    const LowresCameraIntrinsics& K,
    const std::vector<ReferenceViewInput>& refs,
    const std::vector<QueryViewInput>& queries,
    const Eigen::Isometry3d& X_init,
    const SharedAlignOptions& opts) {
  Eigen::Isometry3d X = opts.use_vio_prior && opts.tracking_seed ? *opts.tracking_seed : X_init;
  CpuStepStats st;
  for (int iter = 0; iter < opts.max_iterations; ++iter) {
    st = run_cpu_pass(K, refs, queries, X, opts.huber_delta_m, true);
    add_tracking_observations(st, refs, queries, X, opts, false);
    if (!update_pose(st, queries, X_init, opts, X)) break;
  }
  st = run_cpu_pass(K, refs, queries, X, opts.huber_delta_m, true);
  SharedAlignResult res;
  res.visual_inliers = add_tracking_observations(st, refs, queries, X, opts, true);
  finalize_observability_and_gates(st.H, st.Cn, st.weight_sum, st.weighted_sq_err, st.weighted_radius_sq,
                                   st.huber_cost, st.valid_pixels, st.covered_pixels,
                                   st.max_occlusion, X,
                                   compute_query_centroid_map(queries, X),
                                   opts, res);
  res.pairs = st.pairs;
  return res;
}

std::vector<uint8_t> depth_edge_mask_160x120(const float* depth) {
  return edge_mask(depth, 160);
}

std::vector<uint8_t> depth_edge_mask(const float* depth, int width) {
  return edge_mask(depth, width);
}

std::vector<size_t> select_complementary_views(
    const LowresCameraIntrinsics& K,
    const std::vector<ReferenceViewInput>& candidate_refs,
    const QueryViewInput& latest_query,
    const Eigen::Isometry3d& X_seed,
    size_t max_views, double max_baseline_m, double max_conflict, bool* fully_occluded) {
  const int kPixels = checked_pixels(K.width);
  if (fully_occluded) *fully_occluded = false;
  int visible = 0, foreground = 0;
  std::vector<size_t> chosen;
  if (candidate_refs.empty() || max_views == 0) return chosen;
  const auto* qd = latest_query.depth_160x120;
  const auto query_edges = latest_query.edges ? std::vector<uint8_t>{} : edge_mask(qd, K.width);
  const auto* qe = latest_query.edges ? latest_query.edges : query_edges.data();
  // 粗筛在每个 2×2 区块取左上角，cell 是紧凑掩膜下标，ray(cell) 才是深度图下标。
  // 投影目标、内参和法向差分仍使用原网格，不能把内参再缩小一半。
  // 最终求解和留出帧验证会重新使用完整网格。
  const int samples = kPixels / 4;
  const auto ray = [&K](int i) { return 2 * (i % (K.width / 2)) + 2 * K.width * (i / (K.width / 2)); };
  int valid = 0;
  for (int i = 0; i < samples; ++i) valid += valid_surface_d(qd[ray(i)]);
  const Eigen::Isometry3d query = X_seed * latest_query.T_odom_cam;
  struct Candidate {
    size_t index;
    std::vector<uint8_t> mask;
    std::vector<int> forward_conflicts;
    int visible = 0;
    double support = 0.0;
    Eigen::Matrix3d normals = Eigen::Matrix3d::Zero();
  };
  // 全图只比较相机位置和光轴。超过基线或光轴夹角大于 45° 的视图先排除，
  // 再让排序最靠前的 12 帧进入双向像素投影。这里的上限控制计算量，max_views 控制最终返回的帧数。
  constexpr size_t limit = 12;
  std::vector<std::pair<double, size_t>> nearby;
  for (size_t i = 0; i < candidate_refs.size(); ++i) {
    const auto& pose = candidate_refs[i].T_map_cam;
    const double d2 = (pose.translation() - query.translation()).squaredNorm();
    const double cosine = pose.linear().col(2).dot(query.linear().col(2));
    if (d2 > max_baseline_m * max_baseline_m || cosine < std::cos(M_PI / 4)) continue;
    // 两条单位光轴的差向量长度平方为 2(1−cos θ)。按 2 m 前视距离折算后，
    // 方向项为 8(1−cos θ)，可与平移距离平方相加，优先选择光轴更接近的相机。
    nearby.emplace_back(d2 + 8.0 * (1.0 - cosine), i);
  }
  const size_t count = std::min(limit, nearby.size());
  std::partial_sort(nearby.begin(), nearby.begin() + count, nearby.end());
  std::vector<Candidate> candidates;
  candidates.reserve(count);
  for (size_t rank = 0; rank < count; ++rank) {
    const size_t i = nearby[rank].second;
    const auto& ref = candidate_refs[i];
    const Eigen::Isometry3d T = ref.T_map_cam.inverse() * query;
    const double baseline_m = T.translation().norm();
    const auto forward = pack_pose(T), reverse = pack_pose(T.inverse());
    const float* rd = ref.depth_160x120;
    const auto ref_edges = ref.edges ? std::vector<uint8_t>{} : edge_mask(rd, K.width);
    const auto* re = ref.edges ? ref.edges : ref_edges.data();
    Candidate cand{i, std::vector<uint8_t>(samples), {}};
    int rv = 0, rc = 0;
    for (int cell = 0; cell < samples; ++cell) {
      const int idx = ray(cell);
      // 正向将查询表面投到历史图，检查是否出现未被解释的前景。
      // 反向将历史表面投到查询图，检查当前观测是否穿过历史障碍物。两次投影分别统计可见样本。
      const auto f = compare_pixel(qd, rd, qe, re, idx, K, forward);
      const auto r = compare_pixel(rd, qd, re, qe, idx, K, reverse);
      cand.visible += f.visible;
      if (f.conflict) cand.forward_conflicts.push_back(cell);
      rv += r.visible;
      rc += r.conflict;
      if (!f.supported) continue;
      cand.mask[cell] = 1;
      // 按 z/(z+b) 累积首帧得分。两个视图覆盖相同墙面时，较短基线 b 能减小近处物体的视差。
      cand.support += qd[idx] / (qd[idx] + baseline_m);
      const int j = f.target;
      if (re[j] || j % K.width == K.width - 1 || j + K.width >= kPixels) continue;
      const double z = rd[j], zr = rd[j + 1], zd = rd[j + K.width];
      if (!valid_surface_d(zr) || !valid_surface_d(zd) ||
          std::abs(zr - z) >= kSurfaceBandM || std::abs(zd - z) >= kSurfaceBandM) continue;
      const double u = j % K.width - K.cx, v = j / K.width - K.cy;
      Eigen::Vector3d n(K.fx * (z - zr) * zd, K.fy * (z - zd) * zr,
                        zr * zd + u * (zr - z) * zd + v * (zd - z) * zr);
      n = ref.T_map_cam.linear() * n.normalized();
      cand.normals.noalias() += n * n.transpose();
    }
    visible += cand.visible;
    foreground += static_cast<int>(cand.forward_conflicts.size());
    // 每个样本代表 4 个像素，只对最低可见数量换算尺度。冲突比例的分子和分母已经同步抽样。
    if (4 * rv >= kMinReverseVisible && rc >= rv * max_conflict) continue;
    candidates.push_back(std::move(cand));
  }

  if (fully_occluded) *fully_occluded = visible > 0 && foreground == visible;

  // 某个参考视图看不到的前景可能在另一视图中有对应表面。允许多视图时先合并支持掩膜，
  // 只统计仍无法解释的正向冲突。最终求解会在实际选中的子集上重新检查。
  std::vector<uint8_t> explained(samples, 0);
  if (max_views > 1) {
    for (const auto& cand : candidates) {
      for (int i = 0; i < samples; ++i) explained[i] |= cand.mask[i];
    }
  }
  candidates.erase(std::remove_if(candidates.begin(), candidates.end(), [&](const Candidate& cand) {
    const auto& hits = cand.forward_conflicts;
    const auto unexplained = std::count_if(hits.begin(), hits.end(), [&](int i) { return !explained[i]; });
    return cand.visible && unexplained >= cand.visible * max_conflict;
  }), candidates.end());

  std::vector<uint8_t> covered(samples, 0);
  Eigen::Matrix3d accumulated = Eigen::Matrix3d::Zero();
  while (chosen.size() < max_views && !candidates.empty()) {
    // 已选视图的法向外积之和在最小特征值方向上约束最弱。后续视图需额外覆盖
    // 超过 2% 的有效采样，再按新增覆盖数和该方向上的法向贡献打分，减少重复选择同一平面。
    Eigen::Vector3d weak = Eigen::Vector3d::Zero();
    if (!chosen.empty()) {
      weak = Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(accumulated).eigenvectors().col(0);
    }
    auto best = candidates.end();
    double best_score = 0.0;
    for (auto it = candidates.begin(); it != candidates.end(); ++it) {
      int gain = 0;
      for (int idx = 0; idx < samples; ++idx) gain += it->mask[idx] && !covered[idx];
      if (!chosen.empty() && gain <= 0.02 * valid) continue;
      const double score = chosen.empty() ? it->support : gain + weak.dot(it->normals * weak);
      if (score > best_score) {
        best_score = score;
        best = it;
      }
    }
    if (best == candidates.end()) break;
    chosen.push_back(best->index);
    accumulated += best->normals;
    for (int idx = 0; idx < samples; ++idx) covered[idx] |= best->mask[idx];
    candidates.erase(best);
  }
  return chosen;
}

struct CudaDenseAlignCore::Impl {
  static constexpr int kThreads = 256;
  static constexpr int kBlocks = (kCapacityPixels + kThreads - 1) / kThreads;
  static constexpr size_t kMaxQueries = 8;

  struct Slot {
    float* d_depth{nullptr};
    RefNormal* d_normals{nullptr};
    uint8_t* d_edges{nullptr};
    uint64_t keyframe_id{UINT64_MAX};
    bool occupied{false};
  };

  int cached_width{0};
  size_t capacity;
  size_t counter_cap;
  cudaStream_t stream{};
  std::vector<Slot> pool;
  std::list<size_t> lru;  // front = most recent, back = least recent
  std::unordered_map<uint64_t, std::pair<size_t, std::list<size_t>::iterator>> table;

  float* d_query_depths{nullptr};
  uint8_t* d_query_edges{nullptr};
  uint8_t* d_conflicts{nullptr};
  int* d_hit_counts{nullptr};
  int* d_counters{nullptr};       // [valid_q, covered_q, vis_0, conf_0, ...]
  double* d_partials{nullptr};    // kBlocks * kReduceDim
  float* h_pinned_refs{nullptr};
  float* h_pinned_depth{nullptr};
  int* h_counters{nullptr};
  double* h_partials{nullptr};

  explicit Impl(size_t max_refs)
      : capacity(std::max<size_t>(4, max_refs)),
        counter_cap(2 + kPairCounters * kMaxQueries * capacity),
        pool(capacity) {
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (auto& slot : pool) {
      check_cuda(cudaMalloc(&slot.d_depth, kCapacityPixels * sizeof(float)));
      check_cuda(cudaMalloc(&slot.d_edges, kCapacityPixels));
      check_cuda(cudaMalloc(&slot.d_normals, kCapacityPixels * sizeof(RefNormal)));
    }
    check_cuda(cudaMalloc(&d_query_depths, kMaxQueries * kCapacityPixels * sizeof(float)));
    check_cuda(cudaMalloc(&d_conflicts, capacity * kCapacityPixels));
    check_cuda(cudaMalloc(&d_query_edges, kMaxQueries * kCapacityPixels));
    check_cuda(cudaMalloc(&d_hit_counts, kMaxQueries * kCapacityPixels * sizeof(int)));
    check_cuda(cudaMalloc(&d_counters, counter_cap * sizeof(int)));
    check_cuda(cudaMalloc(&d_partials, kBlocks * kReduceDim * sizeof(double)));
    check_cuda(cudaMallocHost(&h_pinned_refs, capacity * kCapacityPixels * sizeof(float)));
    check_cuda(cudaMallocHost(&h_pinned_depth, kMaxQueries * kCapacityPixels * sizeof(float)));
    check_cuda(cudaMallocHost(&h_counters, counter_cap * sizeof(int)));
    check_cuda(cudaMallocHost(&h_partials, kBlocks * kReduceDim * sizeof(double)));
  }

  ~Impl() {
    for (auto& slot : pool) {
      cudaFree(slot.d_depth);
      cudaFree(slot.d_normals);
      cudaFree(slot.d_edges);
    }
    cudaFree(d_query_depths);
    cudaFree(d_query_edges);
    cudaFree(d_conflicts);
    cudaFree(d_hit_counts);
    cudaFree(d_counters);
    cudaFree(d_partials);
    cudaFreeHost(h_pinned_refs);
    cudaFreeHost(h_pinned_depth);
    cudaFreeHost(h_counters);
    cudaFreeHost(h_partials);
    cudaStreamDestroy(stream);
  }

  size_t ensure_cached(const ReferenceViewInput& ref, const LowresCameraIntrinsics& K) {
    const int kPixels = checked_pixels(K.width);
    auto it = table.find(ref.keyframe_id);
    if (it != table.end()) {
      lru.erase(it->second.second);
      lru.push_front(it->second.first);
      it->second.second = lru.begin();
      return it->second.first;
    }
    size_t slot_idx = 0;
    if (table.size() < capacity) {
      for (size_t i = 0; i < capacity; ++i) {
        if (!pool[i].occupied) {
          slot_idx = i;
          break;
        }
      }
    } else {
      slot_idx = lru.back();
      lru.pop_back();
      table.erase(pool[slot_idx].keyframe_id);
    }
    auto& slot = pool[slot_idx];
    float* slot_host = h_pinned_refs + slot_idx * kPixels;
    std::memcpy(slot_host, ref.depth_160x120, kPixels * sizeof(float));
    check_cuda(cudaMemcpyAsync(slot.d_depth, slot_host, kPixels * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    mark_edges_kernel<<<kBlocks, kThreads, 0, stream>>>(slot.d_depth, slot.d_edges, K.width);
    precompute_normals_kernel<<<kBlocks, kThreads, 0, stream>>>(slot.d_depth, K, slot.d_normals);
    slot.keyframe_id = ref.keyframe_id;
    slot.occupied = true;
    lru.push_front(slot_idx);
    table[ref.keyframe_id] = {slot_idx, lru.begin()};
    return slot_idx;
  }

  CpuStepStats run_gpu_pass(const LowresCameraIntrinsics& K,
                            const std::vector<size_t>& ref_slots,
                            const std::vector<ReferenceViewInput>& refs,
                            const std::vector<QueryViewInput>& queries,
                            const Eigen::Isometry3d& X,
                            double huber_delta,
                            bool compute_linear_system) {
    const int kPixels = checked_pixels(K.width);
    CpuStepStats st;
    const size_t Q = queries.size();
    const size_t R = refs.size();
    if (Q == 0 || R == 0) return st;

    const size_t needed_counters = 2 + kPairCounters * Q * R;
    if (needed_counters > counter_cap) {
      return run_cpu_pass(K, refs, queries, X, huber_delta, compute_linear_system);
    }
    check_cuda(cudaMemsetAsync(d_counters, 0, needed_counters * sizeof(int), stream));
    check_cuda(cudaMemsetAsync(d_hit_counts, 0, Q * kPixels * sizeof(int), stream));
    if (compute_linear_system) {
      check_cuda(cudaMemsetAsync(d_partials, 0, kBlocks * kReduceDim * sizeof(double), stream));
    }

    // Two global counters followed by query-major per-pair support statistics.
    const auto center_map = compute_query_centroid_map(queries, X);
    std::vector<size_t> all_refs(R);
    std::iota(all_refs.begin(), all_refs.end(), 0);
    size_t pair_idx = 0;
    for (size_t t = 0; t < Q; ++t) {
      const auto& selected = queries[t].reference_indices;
      const auto& indices = selected.empty() ? all_refs : selected;
      const size_t first_pair = pair_idx;
      float* d_q = d_query_depths + t * kPixels;
      int* d_hits = d_hit_counts + t * kPixels;
      query_validity_kernel<<<kBlocks, kThreads, 0, stream>>>(d_q, &d_counters[0], kPixels);

      for (size_t i : indices) {
        const auto& slot = pool[ref_slots[i]];
        const Eigen::Isometry3d T_i_t = refs[i].T_map_cam.inverse() * X * queries[t].T_odom_cam;
        pair_support_kernel<<<kBlocks, kThreads, 0, stream>>>(
            slot.d_depth, d_q, slot.d_edges, d_query_edges + t * kPixels,
            K, pack_pose(T_i_t), pack_pose(T_i_t.inverse()), slot.d_normals, d_hits,
            d_conflicts + (pair_idx - first_pair) * kPixels, d_counters + 2 + kPairCounters * pair_idx);
        ++pair_idx;
      }
      unexplained_kernel<<<dim3(kBlocks, indices.size()), kThreads, 0, stream>>>(
          d_conflicts, d_hits, d_counters + 2 + kPairCounters * first_pair, kPixels);
      count_covered_kernel<<<kBlocks, kThreads, 0, stream>>>(d_hits, &d_counters[1], kPixels);

      if (compute_linear_system) {
        const DeviceAdjoint Ad_Mt = pack_adjoint(se3_adjoint_tr(queries[t].T_odom_cam.inverse()));
        for (size_t i : indices) {
          const auto& slot = pool[ref_slots[i]];
          const Eigen::Isometry3d T_i_t = refs[i].T_map_cam.inverse() * X * queries[t].T_odom_cam;
          Eigen::Isometry3d centered_ref = refs[i].T_map_cam;
          centered_ref.translation() -= center_map;
          reduce_irls_pair_kernel<<<kBlocks, kThreads, 0, stream>>>(
              slot.d_depth, slot.d_normals, d_q, d_hits, K, pack_pose(T_i_t),
              pack_pose(centered_ref), Ad_Mt, huber_delta, d_partials);
        }
      }
    }

    check_cuda(cudaGetLastError());
    check_cuda(cudaMemcpyAsync(h_counters, d_counters, needed_counters * sizeof(int),
                               cudaMemcpyDeviceToHost, stream));
    if (compute_linear_system) {
      check_cuda(cudaMemcpyAsync(h_partials, d_partials, kBlocks * kReduceDim * sizeof(double),
                                 cudaMemcpyDeviceToHost, stream));
    }
    check_cuda(cudaStreamSynchronize(stream));

    st.valid_pixels = h_counters[0];
    st.covered_pixels = h_counters[1];
    pair_idx = 0;
    for (size_t t = 0; t < Q; ++t) {
      const auto& selected = queries[t].reference_indices;
      for (size_t i : selected.empty() ? all_refs : selected) {
        st.add_pair(t, refs[i].keyframe_id, h_counters + 2 + kPairCounters * pair_idx++);
      }
    }

    if (compute_linear_system) {
      double total[kReduceDim] = {};
      for (int b = 0; b < kBlocks; ++b) {
        for (int d = 0; d < kReduceDim; ++d) total[d] += h_partials[b * kReduceDim + d];
      }
      int pos = 0;
      for (int r = 0; r < 6; ++r) {
        for (int c = r; c < 6; ++c) {
          st.H(r, c) = st.H(c, r) = total[pos++];
        }
      }
      for (int r = 0; r < 6; ++r) st.g(r) = total[pos++];
      for (int r = 0; r < 3; ++r) {
        for (int c = r; c < 3; ++c) {
          st.Cn(r, c) = st.Cn(c, r) = total[pos++];
        }
      }
      st.weight_sum = total[pos++];
      st.weighted_sq_err = total[pos++];
      st.huber_cost = total[pos++];
      st.weighted_radius_sq = total[pos++];
    }
    return st;
  }
};

CudaDenseAlignCore::CudaDenseAlignCore(size_t max_cached_refs)
    : impl_(std::make_unique<Impl>(max_cached_refs)) {}

CudaDenseAlignCore::~CudaDenseAlignCore() = default;

void CudaDenseAlignCore::clear_cache() {
  impl_->lru.clear();
  impl_->table.clear();
  for (auto& s : impl_->pool) {
    s.occupied = false;
    s.keyframe_id = UINT64_MAX;
  }
}

size_t CudaDenseAlignCore::cached_reference_count() const { return impl_->table.size(); }

SharedAlignResult CudaDenseAlignCore::evaluate(
    const LowresCameraIntrinsics& K,
    const std::vector<ReferenceViewInput>& refs,
    const std::vector<QueryViewInput>& holdouts,
    const Eigen::Isometry3d& X_map_odom,
    const SharedAlignOptions& opts) {
  const int kPixels = checked_pixels(K.width);
  if (holdouts.size() > Impl::kMaxQueries || refs.size() > impl_->capacity) {
    return evaluate_shared_alignment_cpu(K, refs, holdouts, X_map_odom, opts);
  }
  if (impl_->cached_width != K.width) {
    clear_cache();
    impl_->cached_width = K.width;
  }
  std::vector<size_t> slots;
  slots.reserve(refs.size());
  for (const auto& r : refs) slots.push_back(impl_->ensure_cached(r, K));
  for (size_t t = 0; t < holdouts.size(); ++t) {
    std::memcpy(impl_->h_pinned_depth + t * kPixels, holdouts[t].depth_160x120,
                kPixels * sizeof(float));
  }
  if (!holdouts.empty()) {
    check_cuda(cudaMemcpyAsync(impl_->d_query_depths, impl_->h_pinned_depth,
                               holdouts.size() * kPixels * sizeof(float),
                               cudaMemcpyHostToDevice, impl_->stream));
    for (size_t t = 0; t < holdouts.size(); ++t) {
      mark_edges_kernel<<<Impl::kBlocks, Impl::kThreads, 0, impl_->stream>>>(
          impl_->d_query_depths + t * kPixels, impl_->d_query_edges + t * kPixels, K.width);
    }
  }
  const auto st = impl_->run_gpu_pass(K, slots, refs, holdouts, X_map_odom,
                                      opts.huber_delta_m, true);
  SharedAlignResult res;
  finalize_observability_and_gates(st.H, st.Cn, st.weight_sum, st.weighted_sq_err, st.weighted_radius_sq,
                                   st.huber_cost, st.valid_pixels, st.covered_pixels,
                                   st.max_occlusion, X_map_odom,
                                   compute_query_centroid_map(holdouts, X_map_odom),
                                   opts, res);
  res.pairs = st.pairs;
  return res;
}

SharedAlignResult CudaDenseAlignCore::solve(
    const LowresCameraIntrinsics& K,
    const std::vector<ReferenceViewInput>& refs,
    const std::vector<QueryViewInput>& queries,
    const Eigen::Isometry3d& X_init,
    const SharedAlignOptions& opts) {
  const int kPixels = checked_pixels(K.width);
  if (queries.size() > Impl::kMaxQueries || refs.size() > impl_->capacity) {
    return solve_shared_alignment_cpu(K, refs, queries, X_init, opts);
  }
  if (impl_->cached_width != K.width) {
    clear_cache();
    impl_->cached_width = K.width;
  }
  std::vector<size_t> slots;
  slots.reserve(refs.size());
  for (const auto& r : refs) slots.push_back(impl_->ensure_cached(r, K));
  for (size_t t = 0; t < queries.size(); ++t) {
    std::memcpy(impl_->h_pinned_depth + t * kPixels, queries[t].depth_160x120,
                kPixels * sizeof(float));
  }
  if (!queries.empty()) {
    check_cuda(cudaMemcpyAsync(impl_->d_query_depths, impl_->h_pinned_depth,
                               queries.size() * kPixels * sizeof(float),
                               cudaMemcpyHostToDevice, impl_->stream));
    for (size_t t = 0; t < queries.size(); ++t) {
      mark_edges_kernel<<<Impl::kBlocks, Impl::kThreads, 0, impl_->stream>>>(
          impl_->d_query_depths + t * kPixels, impl_->d_query_edges + t * kPixels, K.width);
    }
  }

  Eigen::Isometry3d X = opts.use_vio_prior && opts.tracking_seed ? *opts.tracking_seed : X_init;
  CpuStepStats st;
  for (int iter = 0; iter < opts.max_iterations; ++iter) {
    st = impl_->run_gpu_pass(K, slots, refs, queries, X, opts.huber_delta_m, true);
    add_tracking_observations(st, refs, queries, X, opts, false);
    if (!update_pose(st, queries, X_init, opts, X)) break;
  }
  st = impl_->run_gpu_pass(K, slots, refs, queries, X, opts.huber_delta_m, true);
  SharedAlignResult res;
  res.visual_inliers = add_tracking_observations(st, refs, queries, X, opts, true);
  finalize_observability_and_gates(st.H, st.Cn, st.weight_sum, st.weighted_sq_err, st.weighted_radius_sq,
                                   st.huber_cost, st.valid_pixels, st.covered_pixels,
                                   st.max_occlusion, X,
                                   compute_query_centroid_map(queries, X),
                                   opts, res);
  res.pairs = st.pairs;
  return res;
}

}  // namespace dsg_reasoner_bridge
