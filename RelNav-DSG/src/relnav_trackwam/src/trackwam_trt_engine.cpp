#include "trackwam_trt_engine.hpp"

#include "trt_semseg_ros/trt_logger.hpp"
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace relnav_trackwam {
namespace {
void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

// Keep host and device addresses stable throughout the lifetime of the captured graph.
struct Buffer {
  float* host = nullptr;
  float* gpu = nullptr;
  size_t bytes = 0;
  ~Buffer() {
    if (gpu) cudaFree(gpu);
    if (host) cudaFreeHost(host);
  }
  void bind(nvinfer1::ICudaEngine& engine, nvinfer1::IExecutionContext& context,
            const char* name, std::initializer_list<int> dims, bool input = true) {
    const auto shape = engine.getTensorShape(name);
    const auto expected = input ? nvinfer1::TensorIOMode::kINPUT : nvinfer1::TensorIOMode::kOUTPUT;
    if (engine.getTensorIOMode(name) != expected || shape.nbDims != int(dims.size()) ||
        !std::equal(dims.begin(), dims.end(), shape.d) ||
        engine.getTensorDataType(name) != nvinfer1::DataType::kFLOAT ||
        engine.getTensorFormat(name) != nvinfer1::TensorFormat::kLINEAR)
      throw std::runtime_error(std::string("Invalid TrackWAM tensor: ") + name);
    bytes = sizeof(float);
    for (const int dim : dims) bytes *= dim;
    check(cudaMallocHost(reinterpret_cast<void**>(&host), bytes));
    std::memset(host, 0, bytes);
    check(cudaMalloc(reinterpret_cast<void**>(&gpu), bytes));
    if (!context.setTensorAddress(name, gpu))
      throw std::runtime_error(std::string("Failed to bind ") + name);
  }
};
}  // namespace

struct TrackWamTrtEngine::Impl {
  nvinfer1::ILogger& logger = relnav_vision::trt_logger();
  std::unique_ptr<nvinfer1::IRuntime> runtime;
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  std::unique_ptr<nvinfer1::IExecutionContext> context;
  Buffer visual, tmpl, times, uwb, poses, target;
  cudaStream_t stream = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;

  ~Impl() {
    if (stream) cudaStreamSynchronize(stream);
    if (executable) cudaGraphExecDestroy(executable);
    if (graph) cudaGraphDestroy(graph);
    if (stream) cudaStreamDestroy(stream);
  }

  void load(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() <= 0) throw std::runtime_error("Cannot open WAM plan: " + path);
    std::vector<char> contents(static_cast<size_t>(file.tellg()));
    if (!file.seekg(0).read(contents.data(), contents.size()))
      throw std::runtime_error("Incomplete WAM plan");
    runtime.reset(nvinfer1::createInferRuntime(logger));
    if (runtime) engine.reset(runtime->deserializeCudaEngine(contents.data(), contents.size()));
    if (!engine || engine->getNbIOTensors() != 6) throw std::runtime_error("Invalid WAM plan");
    context.reset(engine->createExecutionContext());
    if (!context) throw std::runtime_error("Cannot create TrackWAM execution context");
    visual.bind(*engine, *context, "visual", {1, 4, 256, 384});
    tmpl.bind(*engine, *context, "tmpl_feat", {1, 256, 384});
    times.bind(*engine, *context, "times", {1, 4});
    uwb.bind(*engine, *context, "uwb", {1, 4});
    poses.bind(*engine, *context, "poses", {1, 7, 4}, false);
    target.bind(*engine, *context, "target", {1, 3}, false);
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    enqueue();  // Allow TensorRT to finish lazy initialization before capture.
    check(cudaStreamSynchronize(stream));
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    try {
      enqueue();
    } catch (...) {
      cudaStreamEndCapture(stream, &graph);
      throw;
    }
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiateWithFlags(&executable, graph, 0));
  }

  void enqueue() {
    for (auto* input : {&visual, &tmpl, &times, &uwb})
      check(cudaMemcpyAsync(input->gpu, input->host, input->bytes, cudaMemcpyHostToDevice, stream));
    if (!context->enqueueV3(stream)) throw std::runtime_error("TrackWAM inference failed");
    for (auto* output : {&poses, &target})
      check(cudaMemcpyAsync(output->host, output->gpu, output->bytes, cudaMemcpyDeviceToHost, stream));
  }
};

TrackWamTrtEngine::TrackWamTrtEngine(const std::string& path) : impl_(std::make_unique<Impl>()) {
  impl_->load(path);
}
TrackWamTrtEngine::~TrackWamTrtEngine() = default;

Prediction TrackWamTrtEngine::infer(const Window& window, const float* tmpl, const PolarInput& uwb) {
  auto& impl = *impl_;
  for (int i = 0; i < 4; ++i)
    std::copy_n(window.data[i], kTokens, impl.visual.host + i * kTokens);
  std::copy_n(tmpl, kTokens, impl.tmpl.host);
  std::copy(window.times.begin(), window.times.end(), impl.times.host);
  std::copy(uwb.begin(), uwb.end(), impl.uwb.host);
  check(cudaGraphLaunch(impl.executable, impl.stream));
  check(cudaStreamSynchronize(impl.stream));
  Prediction out;
  std::copy_n(impl.poses.host, out.poses.size(), out.poses.begin());
  std::copy_n(impl.target.host, out.target.size(), out.target.begin());
  return out;
}
}  // namespace relnav_trackwam
