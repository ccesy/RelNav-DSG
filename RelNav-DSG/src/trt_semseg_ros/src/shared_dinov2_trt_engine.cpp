#include "trt_semseg_ros/shared_dinov2_trt_engine.hpp"
#include "trt_semseg_ros/cuda_preprocess.cuh"
#include "trt_semseg_ros/trt_logger.hpp"
#include <algorithm>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>

namespace relnav_vision {
namespace {
void check(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
struct Logger final : nvinfer1::ILogger {
  void log(Severity level, const char* text) noexcept override {
    if (level <= Severity::kWARNING) std::fprintf(stderr, "ReLNav TensorRT: %s\n", text);
  }
};
struct Tensor {
  void* data{};
  bool half{};
  size_t n{};
  ~Tensor() { if (data) cudaFree(data); }
  void bind(nvinfer1::ICudaEngine& engine, nvinfer1::IExecutionContext& ctx,
            const char* name, size_t size) {
    using D = nvinfer1::DataType;
    const auto type = engine.getTensorDataType(name);
    if (data || (type != D::kHALF && type != D::kFLOAT) ||
        engine.getTensorFormat(name) != nvinfer1::TensorFormat::kLINEAR)
      throw std::runtime_error("Expected unique linear FP16/FP32 DINOv2 tensors");
    half = type == D::kHALF;
    n = size;
    check(cudaMalloc(&data, n * (half ? sizeof(__half) : sizeof(float))));
    if (!ctx.setTensorAddress(name, data)) throw std::runtime_error("Cannot bind DINOv2 tensor");
  }
  void read(float* host) const {
    if (!half) {
      check(cudaMemcpy(host, data, n*sizeof(float), cudaMemcpyDeviceToHost));
    } else {
      std::vector<__half> temp(n);
      check(cudaMemcpy(temp.data(), data, n*sizeof(__half), cudaMemcpyDeviceToHost));
      std::transform(temp.begin(), temp.end(), host, [](__half v){return __half2float(v);});
    }
  }
};
}  // namespace

nvinfer1::ILogger& trt_logger() {
  static Logger logger;
  return logger;
}

struct SharedDinoV2TrtEngine::Impl {
  std::unique_ptr<nvinfer1::IRuntime> runtime;
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  std::unique_ptr<nvinfer1::IExecutionContext> context;
  Tensor input, cls, patches;
  cudaStream_t stream{};
  bool owns{};
  cudaGraphExec_t exec{};
  uint8_t* rgb{};
  size_t capacity{};
  std::mutex mutex;
  std::deque<std::pair<int64_t,DinoFeatures>> frames;

  ~Impl() {
    if (stream) cudaStreamSynchronize(stream);
    if (exec) cudaGraphExecDestroy(exec);
    if (rgb) cudaFree(rgb);
    context.reset();
    if (owns && stream) cudaStreamDestroy(stream);
  }

  void init(const std::string& path, cudaStream_t s) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f || f.tellg() <= 0) throw std::runtime_error("Missing DINOv2 engine: " + path);
    std::vector<char> bytes(f.tellg());
    if (!f.seekg(0).read(bytes.data(), bytes.size())) throw std::runtime_error("Short DINOv2 read");
    runtime.reset(nvinfer1::createInferRuntime(trt_logger()));
    if (runtime) engine.reset(runtime->deserializeCudaEngine(bytes.data(), bytes.size()));
    if (engine) context.reset(engine->createExecutionContext());
    if (!context) throw std::runtime_error("Invalid DINOv2 engine: " + path);
    for (int i=0; i<engine->getNbIOTensors(); ++i) {
      const auto* name = engine->getIOTensorName(i);
      const auto d = engine->getTensorShape(name);
      if (engine->getTensorIOMode(name)==nvinfer1::TensorIOMode::kINPUT &&
          d.nbDims==4 && d.d[0]==1 && d.d[1]==3 && d.d[2]==224 && d.d[3]==224)
        input.bind(*engine,*context,name,3*224*224);
      else if (engine->getTensorIOMode(name)==nvinfer1::TensorIOMode::kOUTPUT &&
               d.nbDims==2 && d.d[0]==1 && d.d[1]==384)
        cls.bind(*engine,*context,name,384);
      else if (engine->getTensorIOMode(name)==nvinfer1::TensorIOMode::kOUTPUT &&
               d.nbDims==3 && d.d[0]==1 && d.d[1]==256 && d.d[2]==384)
        patches.bind(*engine,*context,name,256*384);
      else throw std::runtime_error(std::string("Unexpected DINOv2 shape: ")+name);
    }
    if (!input.data || !cls.data || !patches.data) throw std::runtime_error("Incomplete DINOv2 engine");
    stream = s;
    owns = !s;
    if (owns) check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    // Keep variable ROI geometry outside capture. Only TensorRT touches the fixed bindings.
    check(cudaMemsetAsync(input.data, 0, input.n*(input.half ? 2 : 4), stream));
    if (!context->enqueueV3(stream)) throw std::runtime_error("DINOv2 warmup failed");
    check(cudaStreamSynchronize(stream));
    check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    bool ok = context->enqueueV3(stream);
    cudaGraph_t graph{};
    check(cudaStreamEndCapture(stream,&graph));
    const auto result = cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0);
    cudaGraphDestroy(graph);
    check(result);
    if (!ok) throw std::runtime_error("DINOv2 graph capture failed");
  }

  DinoFeatures run(const uint8_t* ptr, int w, int h, int stride, bool device) {
    if (!ptr || w<=0 || h<=0 || w>16384 || h>16384 || stride<w*3)
      throw std::invalid_argument("Invalid DINOv2 RGB8 image");
    const size_t bytes = size_t(w)*h*3;
    if (capacity<bytes) {
      uint8_t* next{};
      check(cudaMalloc(&next,bytes));
      if (rgb) cudaFree(rgb);
      rgb = next;
      capacity = bytes;
    }
    check(cudaMemcpy2DAsync(rgb,3*w,ptr,stride,3*w,h,
                            device ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice,stream));
    preprocess_dino(rgb,w,h,input.data,input.half,stream);
    check(cudaGetLastError());
    check(cudaGraphLaunch(exec,stream));
    check(cudaStreamSynchronize(stream));
    DinoFeatures out;
    out.patch_tokens.resize(patches.n);
    cls.read(out.cls_token.data());
    patches.read(out.patch_tokens.data());
    return out;
  }
};

SharedDinoV2TrtEngine::SharedDinoV2TrtEngine(const std::string& path, cudaStream_t stream)
    : impl_(std::make_unique<Impl>()) { impl_->init(path,stream); }
SharedDinoV2TrtEngine::~SharedDinoV2TrtEngine() = default;

DinoFeatures SharedDinoV2TrtEngine::encode_rgb(const uint8_t* p,int w,int h,int step,bool device) {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->run(p,w,h,step,device);
}
DinoFeatures SharedDinoV2TrtEngine::encode_frame(int64_t stamp,const uint8_t* p,int w,int h,
                                                 int step,bool device) {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  if (stamp<=0) return impl_->run(p,w,h,step,device);
  for (const auto& it : impl_->frames) if (it.first==stamp) return it.second;
  impl_->frames.emplace_back(stamp,impl_->run(p,w,h,step,device));
  if (impl_->frames.size()>8) impl_->frames.pop_front();
  return impl_->frames.back().second;
}
std::vector<DinoFeatures> SharedDinoV2TrtEngine::encode_batch(const std::vector<cv::Mat>& crops) {
  std::vector<DinoFeatures> out;
  out.reserve(crops.size());
  for (const auto& crop : crops) {
    if (crop.type()!=CV_8UC3) throw std::invalid_argument("Expected RGB8 crop");
    out.push_back(encode_rgb(crop.data,crop.cols,crop.rows,crop.step,false));
  }
  return out;
}
std::shared_ptr<SharedDinoV2TrtEngine> shared_dino_engine(const std::string& path) {
  static std::mutex mutex;
  static std::map<std::pair<int,std::string>,std::weak_ptr<SharedDinoV2TrtEngine>> engines;
  int device;
  check(cudaGetDevice(&device));
  std::lock_guard<std::mutex> lock(mutex);
  auto& slot = engines[{device,std::filesystem::canonical(path).string()}];
  if (auto live = slot.lock()) return live;
  auto live = std::make_shared<SharedDinoV2TrtEngine>(path);
  slot = live;
  return live;
}
}  // namespace relnav_vision
