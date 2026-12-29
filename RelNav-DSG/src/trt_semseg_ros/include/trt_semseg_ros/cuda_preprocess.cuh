#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace trt_semseg_ros {

struct PreprocessParams {
  int src_width_px;
  int src_height_px;
  int src_step_bytes;
  float inv_scale;
  int pad_x_px;
  int pad_y_px;
  int is_rgb_order;
};

// Single-kernel BGR8 -> planar RGB FP16 letterbox resize + [0, 1] normalization.
// Reads dynamic source geometry from fixed-address mapped PreprocessParams so that
// CUDA Graph node bindings remain constant across frames.
void launch_preprocess_letterbox_fp16(const uint8_t* src_bgr_dev,
                                      const PreprocessParams* params_dev,
                                      __half* dst_rgb_chw_fp16_dev,
                                      int dst_width_px,
                                      int dst_height_px,
                                      cudaStream_t stream);

}  // namespace trt_semseg_ros

namespace relnav_vision {
void preprocess_dino(const uint8_t* rgb, int w, int h, void* dst, bool half, cudaStream_t stream);
}
