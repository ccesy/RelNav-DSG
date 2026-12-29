#pragma once

#include "trt_semseg_ros/trt_logger.hpp"
#include <NvInferPlugin.h>
#include <cuda_runtime_api.h>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <vector>

namespace dsg_reasoner_bridge {
// FP16 computation is internal to the exported plans. Require linear float I/O and
// fixed sizes so mismatched models fail configuration before any device copies.
class StaticTrtPlan {
  static void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
  }
  struct Tensor {
    bool input{false};
    std::vector<float> host;
    void* gpu{nullptr};
    ~Tensor() { if (gpu) cudaFree(gpu); }
  };
  nvinfer1::ILogger& logger_ = relnav_vision::trt_logger();
  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_;
  std::map<std::string, Tensor> tensors_;
  cudaStream_t stream_{nullptr};

 public:
  StaticTrtPlan(const std::string& path, const std::map<std::string, size_t>& inputs,
                const std::vector<std::string>& outputs) {
    std::ifstream in(path, std::ios::binary);
    const std::vector<char> bytes{std::istreambuf_iterator<char>(in), {}};
    if (!initLibNvInferPlugins(&logger_, "")) throw std::runtime_error("TensorRT plugin initialization failed");
    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    if (!runtime_ || bytes.empty()) throw std::runtime_error("Cannot open plan " + path);
    engine_.reset(runtime_->deserializeCudaEngine(bytes.data(), bytes.size()));
    if (!engine_ || int(inputs.size() + outputs.size()) != engine_->getNbIOTensors())
      throw std::runtime_error("Unexpected engine I/O " + path);
    context_.reset(engine_->createExecutionContext());
    if (!context_) throw std::runtime_error("Cannot create TensorRT context");
    auto bind = [&](const std::string& name, bool input, size_t expected) {
      const auto* n = name.c_str();
      if (engine_->getTensorIOMode(n) != (input ? nvinfer1::TensorIOMode::kINPUT : nvinfer1::TensorIOMode::kOUTPUT) ||
          engine_->getTensorDataType(n) != nvinfer1::DataType::kFLOAT ||
          engine_->getTensorFormat(n) != nvinfer1::TensorFormat::kLINEAR)
        throw std::runtime_error("Unexpected localization binding " + name);
      const auto dims = engine_->getTensorShape(n);
      size_t count = 1;
      for (int i = 0; i < dims.nbDims; ++i) {
        if (dims.d[i] < 1 || size_t(dims.d[i]) > (1u << 25) / count)
          throw std::runtime_error("Invalid static tensor size " + name);
        count *= dims.d[i];
      }
      if (expected && count != expected) throw std::runtime_error("Tensor size mismatch " + name);
      auto& t = tensors_[name];
      t.input = input;
      t.host.resize(count);
      check(cudaMalloc(&t.gpu, count * sizeof(float)));
      if (!context_->setTensorAddress(n, t.gpu)) throw std::runtime_error("Cannot bind " + name);
    };
    for (const auto& [name, size] : inputs) bind(name, true, size);
    for (const auto& name : outputs) bind(name, false, 0);
    check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
  }
  ~StaticTrtPlan() { if (stream_) cudaStreamDestroy(stream_); }
  std::vector<float>& tensor(const std::string& key) { return tensors_.at(key).host; }
  void run() {
    for (auto& [key, t] : tensors_) if (t.input)
      check(cudaMemcpyAsync(t.gpu, t.host.data(), t.host.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    if (!context_->enqueueV3(stream_)) throw std::runtime_error("Localization TensorRT inference failed");
    for (auto& [key, t] : tensors_) if (!t.input)
      check(cudaMemcpyAsync(t.host.data(), t.gpu, t.host.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    check(cudaStreamSynchronize(stream_));
  }
};
}  // namespace dsg_reasoner_bridge
