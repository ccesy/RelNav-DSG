// Optional integration test with real TensorRT engines. No random feature fallback.
#include "trt_semseg_ros/shared_dinov2_trt_engine.hpp"
#include "trt_semseg_ros/trt_yolo_seg_engine.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <iostream>
#include <cstdlib>

int main(int argc, char** argv) {
  if (argc!=1 && argc!=4) return 2;
  const auto* dino_path = argc==4 ? argv[1] : std::getenv("RELNAV_TEST_DINO");
  const auto* yolo_path = argc==4 ? argv[2] : std::getenv("RELNAV_TEST_YOLO");
  const auto* input = argc==4 ? argv[3] : std::getenv("RELNAV_TEST_IMAGE");
  if (!dino_path || !yolo_path || !input) return 77;
  cv::Mat bgr, rgb;
  cv::resize(cv::imread(input), bgr, {848,480});
  cv::cvtColor(bgr,rgb,cv::COLOR_BGR2RGB);
  auto dino = relnav_vision::shared_dino_engine(dino_path);
  if (relnav_vision::shared_dino_engine(dino_path) != dino) return 3;
  auto full = dino->encode_frame(1,rgb.data,rgb.cols,rgb.rows,rgb.step,false);
  uint8_t* device{};
  if (cudaMalloc(&device,rgb.total()*3)!=cudaSuccess ||
      cudaMemcpy(device,rgb.data,rgb.total()*3,cudaMemcpyHostToDevice)!=cudaSuccess) return 4;
  // The device upload uses the default stream. The DINO graph deliberately
  // uses a non-blocking stream and cannot infer the producer's completion.
  if (cudaStreamSynchronize(nullptr)!=cudaSuccess) return 4;
  const auto gpu = dino->encode_rgb(device,rgb.cols,rgb.rows,rgb.step,true);
  cudaFree(device);
  std::cout << "CLS L-inf=" << cv::norm(cv::Mat(full.cls_token),cv::Mat(gpu.cls_token),cv::NORM_INF)
            << " patch L-inf=" << cv::norm(full.patch_tokens,gpu.patch_tokens,cv::NORM_INF)
            << " relative L2=" << cv::norm(full.patch_tokens,gpu.patch_tokens,cv::NORM_L2|cv::NORM_RELATIVE) << std::endl;
  if (gpu.cls_token!=full.cls_token || full.patch_tokens.size()!=256*384 ||
      gpu.patch_tokens!=full.patch_tokens || cv::norm(full.patch_tokens)<1.) return 5;
  auto crops = dino->encode_batch({rgb(cv::Rect(14,20,100,220)),rgb});
  if (crops.size()!=2 || crops.front().cls_token==full.cls_token ||
      crops.back().cls_token!=full.cls_token) return 6;
  std::cout << "Shared DINOv2 host/device and crop checks passed" << std::endl;
  trt_semseg_ros::TrtYoloSegEngine yolo(yolo_path,0.4,0.45,{});
  int people = 0;
  for (const auto& d : yolo.infer_masks(rgb.data,848,480,rgb.step,true,false)) {
    if (d.semantic_label_id || !trt_semseg_ros::dynamic_class(d.class_index) || !cv::countNonZero(d.binary_mask)) return 7;
    if (d.class_index==0) ++people;
  }
  std::cout << "Dynamic person detections: " << people << std::endl;
  return people>0 ? 0 : 8;
}
