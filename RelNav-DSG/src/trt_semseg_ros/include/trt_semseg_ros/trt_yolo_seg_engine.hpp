#pragma once

#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <memory>
#include <opencv2/core.hpp>
#include <string>
#include <unordered_map>
#include <vector>

#include "trt_semseg_ros/cuda_preprocess.cuh"

namespace trt_semseg_ros {

// Keep dynamic COCO classes outside the 19-class Hydra label space.
inline bool dynamic_class(int c) {
  return c == 0 || c == 1 || c == 2 || c == 3 || c == 5 || c == 7 || c == 16;
}

struct DetectionMask {
  int class_index{0};
  uint16_t semantic_label_id{0};
  float score{0.0f};
  cv::Rect bbox_px;
  cv::Mat binary_mask;  // CV_8UC1 cropped to bbox_px
};

// Pure Algorithm Core Layer: YOLOv8-Seg TensorRT FP16 inference engine with
// Ping-Pong mapped unified memory slots and pre-captured CUDA Graphs.
// Strictly decoupled from rclcpp::Node.
class TrtYoloSegEngine {
 public:
  static constexpr int kNumBufferSlots = 2;
  static constexpr int kNumMaskCoeffs = 32;
  static constexpr int kMaxSourceWidthPx = 1920;
  static constexpr int kMaxSourceHeightPx = 1080;

  TrtYoloSegEngine(const std::string& engine_path,
                   float score_thresh,
                   float nms_iou_thresh,
                   const std::unordered_map<int, uint16_t>& class_to_semantic_id);
  ~TrtYoloSegEngine();

  TrtYoloSegEngine(const TrtYoloSegEngine&) = delete;
  TrtYoloSegEngine& operator=(const TrtYoloSegEngine&) = delete;

  // Execute preprocess + TensorRT inference via pre-captured CUDA Graph on high-priority stream.
  // If is_device_ptr is true (e.g., NITROS GPU memory), copies D2D into the slot's fixed graph input buffer.
  std::vector<DetectionMask> infer_masks(const uint8_t* image_ptr,
                                         int src_width_px,
                                         int src_height_px,
                                         int src_step_bytes,
                                         bool is_rgb_order,
                                         bool is_device_ptr);

  int input_width_px() const { return input_width_px_; }
  int input_height_px() const { return input_height_px_; }

 private:
  struct BufferSlot {
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    uint8_t* src_bgr_host{nullptr};
    uint8_t* src_bgr_dev{nullptr};
    PreprocessParams* params_host{nullptr};
    PreprocessParams* params_dev{nullptr};
    __half* input_fp16_dev{nullptr};

    void* det_out_host{nullptr};
    void* det_out_dev{nullptr};
    void* proto_out_host{nullptr};
    void* proto_out_dev{nullptr};

    cudaEvent_t ready_event{nullptr};
    cudaGraph_t graph{nullptr};
    cudaGraphExec_t graph_exec{nullptr};
  };

  void allocate_and_capture_slots();
  void release_resources() noexcept;
  std::vector<DetectionMask> decode_slot_outputs(const BufferSlot& slot,
                                                 const PreprocessParams& params) const;

  float score_thresh_{0.40f};
  float nms_iou_thresh_{0.45f};
  std::unordered_map<int, uint16_t> class_to_semantic_id_;

  int input_width_px_{640};
  int input_height_px_{480};
  int num_classes_{80};
  int num_anchors_{6300};
  int proto_height_px_{120};
  int proto_width_px_{160};
  nvinfer1::DataType det_dtype_{nvinfer1::DataType::kFLOAT};
  nvinfer1::DataType proto_dtype_{nvinfer1::DataType::kFLOAT};

  std::string input_tensor_name_;
  std::string det_tensor_name_;
  std::string proto_tensor_name_;

  cudaStream_t high_prio_stream_{nullptr};
  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;

  std::array<BufferSlot, kNumBufferSlots> slots_{};
  int active_slot_{0};
};

}  // namespace trt_semseg_ros
