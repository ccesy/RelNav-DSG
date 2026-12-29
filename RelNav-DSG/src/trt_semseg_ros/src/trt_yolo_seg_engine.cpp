#include "trt_semseg_ros/trt_yolo_seg_engine.hpp"

#include "trt_semseg_ros/trt_logger.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace trt_semseg_ros {
namespace {

void check_cuda(cudaError_t err, const char* context_msg) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(context_msg) + ": " + cudaGetErrorString(err));
  }
}

size_t dtype_element_bytes(nvinfer1::DataType dt) {
  switch (dt) {
    case nvinfer1::DataType::kFLOAT:
      return 4;
    case nvinfer1::DataType::kHALF:
      return 2;
    case nvinfer1::DataType::kINT32:
      return 4;
    case nvinfer1::DataType::kINT8:
    case nvinfer1::DataType::kUINT8:
      return 1;
    default:
      throw std::runtime_error("Unsupported TensorRT output tensor DataType.");
  }
}

float read_elem_as_float(const void* buf, nvinfer1::DataType dt, size_t idx) {
  if (dt == nvinfer1::DataType::kFLOAT) {
    return static_cast<const float*>(buf)[idx];
  }
  if (dt == nvinfer1::DataType::kHALF) {
    return __half2float(static_cast<const __half*>(buf)[idx]);
  }
  throw std::runtime_error("Unsupported output DataType in read_elem_as_float.");
}

}  // namespace

TrtYoloSegEngine::TrtYoloSegEngine(
    const std::string& engine_path,
    float score_thresh,
    float nms_iou_thresh,
    const std::unordered_map<int, uint16_t>& class_to_semantic_id)
    : score_thresh_(score_thresh),
      nms_iou_thresh_(nms_iou_thresh),
      class_to_semantic_id_(class_to_semantic_id) {
  std::ifstream engine_file(engine_path, std::ios::binary | std::ios::ate);
  if (!engine_file.is_open()) {
    throw std::runtime_error("Failed to open TensorRT engine file: " + engine_path);
  }
  const std::streamsize engine_size = engine_file.tellg();
  if (engine_size <= 0) {
    throw std::runtime_error("TensorRT engine file is empty: " + engine_path);
  }
  engine_file.seekg(0, std::ios::beg);
  std::vector<char> engine_bytes(static_cast<size_t>(engine_size));
  if (!engine_file.read(engine_bytes.data(), engine_size)) {
    throw std::runtime_error("Failed reading TensorRT engine bytes: " + engine_path);
  }

  try {
    int least_prio = 0;
    int greatest_prio = 0;
    check_cuda(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio),
               "cudaDeviceGetStreamPriorityRange");
    check_cuda(cudaStreamCreateWithPriority(&high_prio_stream_, cudaStreamNonBlocking, greatest_prio),
               "cudaStreamCreateWithPriority");

    runtime_.reset(nvinfer1::createInferRuntime(relnav_vision::trt_logger()));
    if (!runtime_) {
      throw std::runtime_error("createInferRuntime returned nullptr.");
    }
    engine_.reset(runtime_->deserializeCudaEngine(engine_bytes.data(), engine_bytes.size()));
    if (!engine_) {
      throw std::runtime_error("deserializeCudaEngine failed for: " + engine_path);
    }

    const int num_io = engine_->getNbIOTensors();
    for (int i = 0; i < num_io; ++i) {
      const char* name = engine_->getIOTensorName(i);
      const auto mode = engine_->getTensorIOMode(name);
      const auto dims = engine_->getTensorShape(name);
      const auto dtype = engine_->getTensorDataType(name);

      if (mode == nvinfer1::TensorIOMode::kINPUT) {
        if (dims.nbDims != 4 || dims.d[1] != 3 || dtype != nvinfer1::DataType::kHALF) {
          throw std::runtime_error(
              "YOLOv8-Seg input tensor must have static shape [1,3,H,W] and FP16 DataType.");
        }
        input_tensor_name_ = name;
        input_height_px_ = static_cast<int>(dims.d[2]);
        input_width_px_ = static_cast<int>(dims.d[3]);
      } else {
        if (dims.nbDims == 4 && dims.d[1] == kNumMaskCoeffs) {
          proto_tensor_name_ = name;
          proto_dtype_ = dtype;
          proto_height_px_ = static_cast<int>(dims.d[2]);
          proto_width_px_ = static_cast<int>(dims.d[3]);
        } else if (dims.nbDims == 3) {
          det_tensor_name_ = name;
          det_dtype_ = dtype;
          const int channels = static_cast<int>(dims.d[1]);
          num_anchors_ = static_cast<int>(dims.d[2]);
          num_classes_ = channels - 4 - kNumMaskCoeffs;
        }
      }
    }

    if (input_tensor_name_.empty() || det_tensor_name_.empty() || proto_tensor_name_.empty() ||
        num_classes_ <= 0) {
      throw std::runtime_error("Engine I/O tensors do not match YOLOv8-Seg contract.");
    }

    allocate_and_capture_slots();
  } catch (...) {
    release_resources();
    throw;
  }
}

TrtYoloSegEngine::~TrtYoloSegEngine() {
  release_resources();
}

void TrtYoloSegEngine::allocate_and_capture_slots() {
  const size_t max_src_bytes =
      static_cast<size_t>(kMaxSourceWidthPx) * static_cast<size_t>(kMaxSourceHeightPx) * 3U;
  const size_t input_fp16_bytes =
      3U * static_cast<size_t>(input_height_px_) * static_cast<size_t>(input_width_px_) * sizeof(__half);
  const size_t det_elems =
      static_cast<size_t>(4 + num_classes_ + kNumMaskCoeffs) * static_cast<size_t>(num_anchors_);
  const size_t det_bytes = det_elems * dtype_element_bytes(det_dtype_);
  const size_t proto_elems = static_cast<size_t>(kNumMaskCoeffs) *
                             static_cast<size_t>(proto_height_px_) *
                             static_cast<size_t>(proto_width_px_);
  const size_t proto_bytes = proto_elems * dtype_element_bytes(proto_dtype_);

  for (int s = 0; s < kNumBufferSlots; ++s) {
    auto& slot = slots_[s];
    slot.context.reset(engine_->createExecutionContext());
    if (!slot.context) {
      throw std::runtime_error("createExecutionContext returned nullptr for Ping-Pong slot.");
    }
    check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&slot.src_bgr_host),
                             max_src_bytes,
                             cudaHostAllocMapped),
               "cudaHostAlloc src_bgr_host");
    check_cuda(cudaHostGetDevicePointer(reinterpret_cast<void**>(&slot.src_bgr_dev),
                                        slot.src_bgr_host,
                                        0),
               "cudaHostGetDevicePointer src_bgr_dev");

    check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&slot.params_host),
                             sizeof(PreprocessParams),
                             cudaHostAllocMapped),
               "cudaHostAlloc params_host");
    check_cuda(cudaHostGetDevicePointer(reinterpret_cast<void**>(&slot.params_dev),
                                        slot.params_host,
                                        0),
               "cudaHostGetDevicePointer params_dev");

    check_cuda(cudaMalloc(reinterpret_cast<void**>(&slot.input_fp16_dev), input_fp16_bytes),
               "cudaMalloc input_fp16_dev");

    check_cuda(cudaHostAlloc(&slot.det_out_host, det_bytes, cudaHostAllocMapped),
               "cudaHostAlloc det_out_host");
    check_cuda(cudaHostGetDevicePointer(&slot.det_out_dev, slot.det_out_host, 0),
               "cudaHostGetDevicePointer det_out_dev");

    check_cuda(cudaHostAlloc(&slot.proto_out_host, proto_bytes, cudaHostAllocMapped),
               "cudaHostAlloc proto_out_host");
    check_cuda(cudaHostGetDevicePointer(&slot.proto_out_dev, slot.proto_out_host, 0),
               "cudaHostGetDevicePointer proto_out_dev");

    check_cuda(cudaEventCreateWithFlags(&slot.ready_event, cudaEventDisableTiming),
               "cudaEventCreateWithFlags");

    // Initialize default params for warmup & capture
    slot.params_host->src_width_px = input_width_px_;
    slot.params_host->src_height_px = input_height_px_;
    slot.params_host->src_step_bytes = input_width_px_ * 3;
    slot.params_host->inv_scale = 1.0f;
    slot.params_host->pad_x_px = 0;
    slot.params_host->pad_y_px = 0;
    slot.params_host->is_rgb_order = 0;

    // Bind fixed device addresses to this slot's dedicated execution context
    if (!slot.context->setTensorAddress(input_tensor_name_.c_str(), slot.input_fp16_dev) ||
        !slot.context->setTensorAddress(det_tensor_name_.c_str(), slot.det_out_dev) ||
        !slot.context->setTensorAddress(proto_tensor_name_.c_str(), slot.proto_out_dev)) {
      throw std::runtime_error("TensorRT setTensorAddress failed during slot setup.");
    }

    // Warmup once prior to CUDA Graph capture so internal TensorRT lazy allocations settle
    launch_preprocess_letterbox_fp16(slot.src_bgr_dev,
                                     slot.params_dev,
                                     slot.input_fp16_dev,
                                     input_width_px_,
                                     input_height_px_,
                                     high_prio_stream_);
    if (!slot.context->enqueueV3(high_prio_stream_)) {
      throw std::runtime_error("TensorRT warmup enqueueV3 failed.");
    }
    check_cuda(cudaStreamSynchronize(high_prio_stream_), "warmup cudaStreamSynchronize");

    // Capture Preprocess Kernel + TensorRT enqueueV3 into static CUDA Graph for slot s
    check_cuda(cudaStreamBeginCapture(high_prio_stream_, cudaStreamCaptureModeThreadLocal),
               "cudaStreamBeginCapture");
    launch_preprocess_letterbox_fp16(slot.src_bgr_dev,
                                     slot.params_dev,
                                     slot.input_fp16_dev,
                                     input_width_px_,
                                     input_height_px_,
                                     high_prio_stream_);
    if (!slot.context->enqueueV3(high_prio_stream_)) {
      cudaGraph_t abandoned_graph = nullptr;
      cudaStreamEndCapture(high_prio_stream_, &abandoned_graph);
      if (abandoned_graph != nullptr) {
        cudaGraphDestroy(abandoned_graph);
      }
      throw std::runtime_error("TensorRT enqueueV3 failed during CUDA Graph capture.");
    }
    check_cuda(cudaStreamEndCapture(high_prio_stream_, &slot.graph), "cudaStreamEndCapture");
    check_cuda(cudaGraphInstantiate(&slot.graph_exec, slot.graph, 0), "cudaGraphInstantiate");

    // Mark slot ready_event as signaled so first runtime write succeeds immediately
    check_cuda(cudaEventRecord(slot.ready_event, high_prio_stream_), "initial cudaEventRecord");
  }
  check_cuda(cudaStreamSynchronize(high_prio_stream_), "post-capture cudaStreamSynchronize");
}

void TrtYoloSegEngine::release_resources() noexcept {
  if (high_prio_stream_ != nullptr) {
    cudaStreamSynchronize(high_prio_stream_);
  }
  for (auto& slot : slots_) {
    if (slot.graph_exec != nullptr) {
      cudaGraphExecDestroy(slot.graph_exec);
      slot.graph_exec = nullptr;
    }
    if (slot.graph != nullptr) {
      cudaGraphDestroy(slot.graph);
      slot.graph = nullptr;
    }
    if (slot.ready_event != nullptr) {
      cudaEventDestroy(slot.ready_event);
      slot.ready_event = nullptr;
    }
    if (slot.input_fp16_dev != nullptr) {
      cudaFree(slot.input_fp16_dev);
      slot.input_fp16_dev = nullptr;
    }
    if (slot.src_bgr_host != nullptr) {
      cudaFreeHost(slot.src_bgr_host);
      slot.src_bgr_host = nullptr;
      slot.src_bgr_dev = nullptr;
    }
    if (slot.params_host != nullptr) {
      cudaFreeHost(slot.params_host);
      slot.params_host = nullptr;
      slot.params_dev = nullptr;
    }
    if (slot.det_out_host != nullptr) {
      cudaFreeHost(slot.det_out_host);
      slot.det_out_host = nullptr;
      slot.det_out_dev = nullptr;
    }
    if (slot.proto_out_host != nullptr) {
      cudaFreeHost(slot.proto_out_host);
      slot.proto_out_host = nullptr;
      slot.proto_out_dev = nullptr;
    }
    slot.context.reset();
  }
  engine_.reset();
  runtime_.reset();
  if (high_prio_stream_ != nullptr) {
    cudaStreamDestroy(high_prio_stream_);
    high_prio_stream_ = nullptr;
  }
}

std::vector<DetectionMask> TrtYoloSegEngine::infer_masks(const uint8_t* image_ptr,
                                                         int src_width_px,
                                                         int src_height_px,
                                                         int src_step_bytes,
                                                         bool is_rgb_order,
                                                         bool is_device_ptr) {
  if (image_ptr == nullptr || src_width_px <= 0 || src_height_px <= 0 ||
      src_width_px > kMaxSourceWidthPx || src_height_px > kMaxSourceHeightPx ||
      src_step_bytes < src_width_px * 3) {
    throw std::invalid_argument("Invalid source image dimensions or stride in infer_masks.");
  }

  const int slot_idx = active_slot_;
  active_slot_ = (active_slot_ + 1) % kNumBufferSlots;
  auto& slot = slots_[slot_idx];

  // Wait for any previous GPU execution bound to this Ping-Pong slot to finish before overwriting
  check_cuda(cudaEventSynchronize(slot.ready_event), "slot ready_event synchronize before write");

  const float scale = std::min(static_cast<float>(input_width_px_) / static_cast<float>(src_width_px),
                               static_cast<float>(input_height_px_) / static_cast<float>(src_height_px));
  const int new_w = static_cast<int>(std::round(static_cast<float>(src_width_px) * scale));
  const int new_h = static_cast<int>(std::round(static_cast<float>(src_height_px) * scale));

  PreprocessParams params{};
  params.src_width_px = src_width_px;
  params.src_height_px = src_height_px;
  params.src_step_bytes = src_width_px * 3;
  params.inv_scale = 1.0f / scale;
  params.pad_x_px = (input_width_px_ - new_w) / 2;
  params.pad_y_px = (input_height_px_ - new_h) / 2;
  params.is_rgb_order = is_rgb_order ? 1 : 0;
  *slot.params_host = params;

  const size_t dst_row_bytes = static_cast<size_t>(src_width_px) * 3U;
  if (is_device_ptr) {
    check_cuda(cudaMemcpy2DAsync(slot.src_bgr_dev,
                                 dst_row_bytes,
                                 image_ptr,
                                 static_cast<size_t>(src_step_bytes),
                                 dst_row_bytes,
                                 static_cast<size_t>(src_height_px),
                                 cudaMemcpyDeviceToDevice,
                                 high_prio_stream_),
               "cudaMemcpy2DAsync NITROS D2D");
  } else if (src_step_bytes == static_cast<int>(dst_row_bytes)) {
    std::memcpy(slot.src_bgr_host, image_ptr, dst_row_bytes * static_cast<size_t>(src_height_px));
  } else {
    for (int r = 0; r < src_height_px; ++r) {
      std::memcpy(slot.src_bgr_host + static_cast<size_t>(r) * dst_row_bytes,
                  image_ptr + static_cast<size_t>(r) * static_cast<size_t>(src_step_bytes),
                  dst_row_bytes);
    }
  }

  // Single-call CUDA Graph launch on high-priority CUDA stream
  check_cuda(cudaGraphLaunch(slot.graph_exec, high_prio_stream_), "cudaGraphLaunch");
  check_cuda(cudaEventRecord(slot.ready_event, high_prio_stream_), "cudaEventRecord after graph");
  check_cuda(cudaEventSynchronize(slot.ready_event), "cudaEventSynchronize for output decode");

  return decode_slot_outputs(slot, params);
}

std::vector<DetectionMask> TrtYoloSegEngine::decode_slot_outputs(
    const BufferSlot& slot,
    const PreprocessParams& params) const {
  std::vector<cv::Rect> raw_boxes;
  std::vector<float> raw_scores;
  std::vector<int> raw_classes;
  std::vector<std::array<float, kNumMaskCoeffs>> raw_coeffs;

  for (int a = 0; a < num_anchors_; ++a) {
    int best_cls = -1;
    float best_score = score_thresh_;
    for (int c = 0; c < num_classes_; ++c) {
      const size_t idx = static_cast<size_t>(4 + c) * static_cast<size_t>(num_anchors_) +
                         static_cast<size_t>(a);
      const float s = read_elem_as_float(slot.det_out_host, det_dtype_, idx);
      if (s > best_score) {
        best_score = s;
        best_cls = c;
      }
    }
    if (best_cls < 0) {
      continue;
    }

    const auto label_it = class_to_semantic_id_.find(best_cls);
    // COCO person is dynamic even when the static class map excludes it.
    if (!dynamic_class(best_cls) && (label_it == class_to_semantic_id_.end() || label_it->second == 0U)) {
      continue;
    }

    const float cx = read_elem_as_float(slot.det_out_host, det_dtype_, static_cast<size_t>(a));
    const float cy = read_elem_as_float(
        slot.det_out_host, det_dtype_, static_cast<size_t>(num_anchors_) + static_cast<size_t>(a));
    const float bw = read_elem_as_float(
        slot.det_out_host, det_dtype_, 2U * static_cast<size_t>(num_anchors_) + static_cast<size_t>(a));
    const float bh = read_elem_as_float(
        slot.det_out_host, det_dtype_, 3U * static_cast<size_t>(num_anchors_) + static_cast<size_t>(a));

    const float x0_src = ((cx - 0.5f * bw) - static_cast<float>(params.pad_x_px)) * params.inv_scale;
    const float y0_src = ((cy - 0.5f * bh) - static_cast<float>(params.pad_y_px)) * params.inv_scale;
    const float x1_src = ((cx + 0.5f * bw) - static_cast<float>(params.pad_x_px)) * params.inv_scale;
    const float y1_src = ((cy + 0.5f * bh) - static_cast<float>(params.pad_y_px)) * params.inv_scale;

    const int ix0 = std::clamp(static_cast<int>(std::floor(x0_src)), 0, params.src_width_px - 1);
    const int iy0 = std::clamp(static_cast<int>(std::floor(y0_src)), 0, params.src_height_px - 1);
    const int ix1 = std::clamp(static_cast<int>(std::ceil(x1_src)), 0, params.src_width_px);
    const int iy1 = std::clamp(static_cast<int>(std::ceil(y1_src)), 0, params.src_height_px);
    if (ix1 <= ix0 || iy1 <= iy0) {
      continue;
    }

    std::array<float, kNumMaskCoeffs> coeffs{};
    for (int m = 0; m < kNumMaskCoeffs; ++m) {
      const size_t c_idx = static_cast<size_t>(4 + num_classes_ + m) *
                               static_cast<size_t>(num_anchors_) +
                           static_cast<size_t>(a);
      coeffs[m] = read_elem_as_float(slot.det_out_host, det_dtype_, c_idx);
    }

    raw_boxes.emplace_back(ix0, iy0, ix1 - ix0, iy1 - iy0);
    raw_scores.push_back(best_score);
    raw_classes.push_back(best_cls);
    raw_coeffs.push_back(coeffs);
  }

  std::vector<int> keep_indices;
  // Separate class bands during NMS so furniture cannot suppress an overlapping person.
  auto bands = raw_boxes;
  for (size_t i = 0; i < bands.size(); ++i)
    bands[i].x += raw_classes[i] * kMaxSourceWidthPx;
  cv::dnn::NMSBoxes(bands, raw_scores, score_thresh_, nms_iou_thresh_, keep_indices);
  if (keep_indices.empty()) {
    return {};
  }

  // Unpack prototype feature map [32, H_proto, W_proto] once for kept instances
  const int proto_area = proto_height_px_ * proto_width_px_;
  cv::Mat proto_mat(kNumMaskCoeffs, proto_area, CV_32FC1);
  if (proto_dtype_ == nvinfer1::DataType::kFLOAT) {
    std::memcpy(proto_mat.data, slot.proto_out_host,
                static_cast<size_t>(kNumMaskCoeffs * proto_area) * sizeof(float));
  } else {
    float* dst = proto_mat.ptr<float>();
    for (int i = 0; i < kNumMaskCoeffs * proto_area; ++i) {
      dst[i] = read_elem_as_float(slot.proto_out_host, proto_dtype_, static_cast<size_t>(i));
    }
  }

  const float proto_scale_x =
      static_cast<float>(proto_width_px_) / static_cast<float>(input_width_px_);
  const float proto_scale_y =
      static_cast<float>(proto_height_px_) / static_cast<float>(input_height_px_);
  const float net_scale = 1.0f / params.inv_scale;

  std::vector<DetectionMask> results;
  results.reserve(keep_indices.size());

  for (int idx : keep_indices) {
    const cv::Rect& box = raw_boxes[idx];
    const float px0_f = (static_cast<float>(box.x) * net_scale + static_cast<float>(params.pad_x_px)) * proto_scale_x;
    const float py0_f = (static_cast<float>(box.y) * net_scale + static_cast<float>(params.pad_y_px)) * proto_scale_y;
    const float px1_f = (static_cast<float>(box.x + box.width) * net_scale + static_cast<float>(params.pad_x_px)) * proto_scale_x;
    const float py1_f = (static_cast<float>(box.y + box.height) * net_scale + static_cast<float>(params.pad_y_px)) * proto_scale_y;

    const int px0 = std::clamp(static_cast<int>(std::floor(px0_f)), 0, proto_width_px_ - 1);
    const int py0 = std::clamp(static_cast<int>(std::floor(py0_f)), 0, proto_height_px_ - 1);
    const int px1 = std::clamp(static_cast<int>(std::ceil(px1_f)), px0 + 1, proto_width_px_);
    const int py1 = std::clamp(static_cast<int>(std::ceil(py1_f)), py0 + 1, proto_height_px_);

    const int roi_pw = px1 - px0;
    const int roi_ph = py1 - py0;
    cv::Mat logits_lowres(roi_ph, roi_pw, CV_32FC1, cv::Scalar(0.0f));
    const auto& coeff = raw_coeffs[idx];

    for (int m = 0; m < kNumMaskCoeffs; ++m) {
      const float c_val = coeff[m];
      const float* proto_plane = proto_mat.ptr<float>(m);
      for (int r = 0; r < roi_ph; ++r) {
        const float* src_row = proto_plane + (py0 + r) * proto_width_px_ + px0;
        float* dst_row = logits_lowres.ptr<float>(r);
        for (int col = 0; col < roi_pw; ++col) {
          dst_row[col] += c_val * src_row[col];
        }
      }
    }

    cv::Mat logits_upsampled;
    cv::resize(logits_lowres, logits_upsampled, box.size(), 0.0, 0.0, cv::INTER_LINEAR);

    // Sigmoid > 0.5 is mathematically equivalent to logit > 0.0
    cv::Mat bin_mask;
    cv::compare(logits_upsampled, 0.0f, bin_mask, cv::CMP_GT);

    DetectionMask det;
    det.class_index = raw_classes[idx];
    det.semantic_label_id = dynamic_class(det.class_index) ? 0 : class_to_semantic_id_.at(det.class_index);
    det.score = raw_scores[idx];
    det.bbox_px = box;
    det.binary_mask = std::move(bin_mask);
    results.push_back(std::move(det));
  }

  return results;
}

}  // namespace trt_semseg_ros
