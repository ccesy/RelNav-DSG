#include "trt_semseg_ros/cuda_preprocess.cuh"

namespace trt_semseg_ros {
namespace {

constexpr float kLetterboxPadGrayNormalized = 114.0f / 255.0f;
constexpr float kByteToUnitScale = 1.0f / 255.0f;

__global__ void preprocess_letterbox_fp16_kernel(const uint8_t* __restrict__ src_bgr,
                                                 const PreprocessParams* __restrict__ params,
                                                 __half* __restrict__ dst_rgb_chw,
                                                 int dst_width_px,
                                                 int dst_height_px) {
  const int dx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int dy = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (dx >= dst_width_px || dy >= dst_height_px) {
    return;
  }

  const PreprocessParams p = *params;
  const int plane_area = dst_width_px * dst_height_px;
  const int dst_idx = dy * dst_width_px + dx;

  const float sx_f = (static_cast<float>(dx - p.pad_x_px) + 0.5f) * p.inv_scale - 0.5f;
  const float sy_f = (static_cast<float>(dy - p.pad_y_px) + 0.5f) * p.inv_scale - 0.5f;

  if (sx_f < -0.5f || sy_f < -0.5f ||
      sx_f >= static_cast<float>(p.src_width_px) - 0.5f ||
      sy_f >= static_cast<float>(p.src_height_px) - 0.5f) {
    const __half pad_val = __float2half(kLetterboxPadGrayNormalized);
    dst_rgb_chw[dst_idx] = pad_val;
    dst_rgb_chw[plane_area + dst_idx] = pad_val;
    dst_rgb_chw[2 * plane_area + dst_idx] = pad_val;
    return;
  }

  const float sx_clamped = fminf(fmaxf(sx_f, 0.0f), static_cast<float>(p.src_width_px - 1));
  const float sy_clamped = fminf(fmaxf(sy_f, 0.0f), static_cast<float>(p.src_height_px - 1));

  const int x0 = static_cast<int>(floorf(sx_clamped));
  const int y0 = static_cast<int>(floorf(sy_clamped));
  const int x1 = min(x0 + 1, p.src_width_px - 1);
  const int y1 = min(y0 + 1, p.src_height_px - 1);

  const float wx = sx_clamped - static_cast<float>(x0);
  const float wy = sy_clamped - static_cast<float>(y0);
  const float w00 = (1.0f - wx) * (1.0f - wy);
  const float w01 = wx * (1.0f - wy);
  const float w10 = (1.0f - wx) * wy;
  const float w11 = wx * wy;

  const uint8_t* p00 = src_bgr + y0 * p.src_step_bytes + x0 * 3;
  const uint8_t* p01 = src_bgr + y0 * p.src_step_bytes + x1 * 3;
  const uint8_t* p10 = src_bgr + y1 * p.src_step_bytes + x0 * 3;
  const uint8_t* p11 = src_bgr + y1 * p.src_step_bytes + x1 * 3;

  const float c0 = (w00 * p00[0] + w01 * p01[0] + w10 * p10[0] + w11 * p11[0]) * kByteToUnitScale;
  const float g = (w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1]) * kByteToUnitScale;
  const float c2 = (w00 * p00[2] + w01 * p01[2] + w10 * p10[2] + w11 * p11[2]) * kByteToUnitScale;

  const float r = (p.is_rgb_order != 0) ? c0 : c2;
  const float b = (p.is_rgb_order != 0) ? c2 : c0;

  dst_rgb_chw[dst_idx] = __float2half(r);
  dst_rgb_chw[plane_area + dst_idx] = __float2half(g);
  dst_rgb_chw[2 * plane_area + dst_idx] = __float2half(b);
}

}  // namespace

void launch_preprocess_letterbox_fp16(const uint8_t* src_bgr_dev,
                                      const PreprocessParams* params_dev,
                                      __half* dst_rgb_chw_fp16_dev,
                                      int dst_width_px,
                                      int dst_height_px,
                                      cudaStream_t stream) {
  const dim3 block(16, 16);
  const dim3 grid((dst_width_px + block.x - 1) / block.x,
                  (dst_height_px + block.y - 1) / block.y);
  preprocess_letterbox_fp16_kernel<<<grid, block, 0, stream>>>(
      src_bgr_dev, params_dev, dst_rgb_chw_fp16_dev, dst_width_px, dst_height_px);
}

}  // namespace trt_semseg_ros

namespace relnav_vision {
// Resize the entire frame (including non-contiguous ROIs copied via cudaMemcpy2D)
// to the patch grid used by TrackWAM, with DINOv2's RGB ImageNet normalization.
template<class T>
__global__ void dino_rgb(const uint8_t* rgb, int w, int h, T* dst) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  const float u = fmaxf(0.f, (x + .5f) * w / 224.f - .5f);
  const float v = fmaxf(0.f, (y + .5f) * h / 224.f - .5f);
  const int i = static_cast<int>(u), j = static_cast<int>(v);
  const int ii = min(i+1, w-1), jj = min(j+1, h-1);
  const float a = u-i, b = v-j;
  const float mean[] = {.485f, .456f, .406f}, sigma[] = {.229f, .224f, .225f};
  #pragma unroll
  for (int c = 0; c < 3; ++c) {
    const float top = (1-a)*rgb[3*(j*w+i)+c] + a*rgb[3*(j*w+ii)+c];
    const float bot = (1-a)*rgb[3*(jj*w+i)+c] + a*rgb[3*(jj*w+ii)+c];
    dst[(c*224+y)*224+x] = (((1-b)*top+b*bot)/255.f-mean[c])/sigma[c];
  }
}

void preprocess_dino(const uint8_t* rgb, int w, int h, void* dst, bool half, cudaStream_t stream) {
  const dim3 grid(14,14), block(16,16);
  if (half) dino_rgb<<<grid,block,0,stream>>>(rgb,w,h,static_cast<__half*>(dst));
  else dino_rgb<<<grid,block,0,stream>>>(rgb,w,h,static_cast<float*>(dst));
}
}  // namespace relnav_vision
