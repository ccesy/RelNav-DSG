// Offline conversion only. Ship the resulting plan to the matching GPU/TRT runtime.
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <NvOnnxParser.h>
#include <fstream>
#include <iostream>
#include <memory>
#include <string_view>

class Logger final : public nvinfer1::ILogger {
 public:
  void log(Severity s, const char* msg) noexcept override {
    if (s <= Severity::kWARNING) std::cerr << msg << '\n';
  }
};

int main(int argc, char** argv) {
  const bool half_input = argc == 4 && std::string_view(argv[3]) == "--fp16-input";
  if (argc != 3 && !half_input) {
    std::cerr << "Usage: build_fp16_engine model.onnx model.engine [--fp16-input]\n";
    return 2;
  }
  Logger logger;
  if (!initLibNvInferPlugins(&logger, "")) return 1;
  std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(logger));
  if (!builder) return 1;
  std::unique_ptr<nvinfer1::INetworkDefinition> net(builder->createNetworkV2(0));
  std::unique_ptr<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig());
  if (!net || !config) return 1;
  std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*net, logger));
  if (!parser || !parser->parseFromFile(argv[1], int(Logger::Severity::kWARNING))) return 1;
  // YOLO consumes a CHW FP16 letterbox. The policy, DINO and localization
  // plans keep their exported I/O types unless this option is requested.
  if (half_input) {
    if (net->getNbInputs() != 1) return 2;
    net->getInput(0)->setType(nvinfer1::DataType::kHALF);
    net->getInput(0)->setAllowedFormats(1U << unsigned(nvinfer1::TensorFormat::kLINEAR));
  }
  config->setFlag(nvinfer1::BuilderFlag::kFP16);
  config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 1ULL << 30);
  std::unique_ptr<nvinfer1::IHostMemory> plan(builder->buildSerializedNetwork(*net, *config));
  if (!plan) return 1;
  std::ofstream out(argv[2], std::ios::binary);
  out.write(static_cast<const char*>(plan->data()), plan->size());
  out.close();
  return out ? 0 : 1;
}
