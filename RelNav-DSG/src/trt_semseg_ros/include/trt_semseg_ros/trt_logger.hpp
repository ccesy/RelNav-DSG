#pragma once
#include <NvInfer.h>
namespace relnav_vision {
// TensorRT remembers the first logger globally. Keep it alive across component
// unloads and share it across all runtime contexts in the perception container.
nvinfer1::ILogger& trt_logger();
}
