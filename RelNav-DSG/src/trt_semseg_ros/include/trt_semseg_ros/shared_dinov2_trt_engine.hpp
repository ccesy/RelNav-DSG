#pragma once

#include <cuda_runtime_api.h>
#include <opencv2/core/mat.hpp>
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace relnav_vision {
struct DinoFeatures {
  std::array<float, 384> cls_token{};
  std::vector<float> patch_tokens;  // Row-major 16 x 16 patches, 384 channels.
};

class SharedDinoV2TrtEngine {
 public:
  explicit SharedDinoV2TrtEngine(const std::string& engine_path, cudaStream_t stream = nullptr);
  ~SharedDinoV2TrtEngine();
  // Device producers must complete their writes or record a wait on the
  // supplied stream before entering encode_rgb / encode_frame.
  DinoFeatures encode_rgb(const uint8_t* rgb_ptr, int width, int height, int stride, bool is_device_ptr);
  std::vector<DinoFeatures> encode_batch(const std::vector<cv::Mat>& crops_rgb);
  // Only use for the same synced_rgb stream. Template crops bypass the timestamp cache.
  DinoFeatures encode_frame(int64_t stamp_ns, const uint8_t* rgb_ptr, int width, int height,
                            int stride, bool is_device_ptr);
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Components must share a process and CUDA device to share an execution context.
std::shared_ptr<SharedDinoV2TrtEngine> shared_dino_engine(const std::string& path);
}  // namespace relnav_vision
