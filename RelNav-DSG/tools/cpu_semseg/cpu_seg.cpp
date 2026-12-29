#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include <opencv2/dnn.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <yaml-cpp/yaml.h>

namespace {
class Segmenter {
  cv::dnn::Net net_;
  std::array<uint16_t, 80> labels_{};
  float score_, iou_;

 public:
  Segmenter(const std::string& path, const std::string& yaml, float score, float iou)
      : net_(cv::dnn::readNetFromONNX(path)), score_(score), iou_(iou) {
    net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    auto entries = YAML::LoadFile(yaml)["labels"];
    if (!entries.IsSequence() || !entries.size())
      throw std::invalid_argument("Empty semantic label map");
    for (const auto& entry : entries)
      labels_.at(entry["class_index"].as<int>()) = entry["semantic_label_id"].as<uint16_t>();
  }

  cv::Mat infer(const cv::Mat& image, bool rgb, cv::Mat* dynamic_out=nullptr, cv::Mat* people=nullptr) {
    constexpr int w = 640, h = 480;
    const float scale = std::min(float(w) / image.cols, float(h) / image.rows);
    const int x = (w - std::lround(image.cols * scale)) / 2;
    const int y = (h - std::lround(image.rows * scale)) / 2;
    // Match the pixel-center convention of the CUDA letterbox kernel.
    cv::Mat canvas;
    const cv::Matx23f affine(scale, 0, x + (scale - 1) / 2, 0, scale, y + (scale - 1) / 2);
    cv::warpAffine(image, canvas, affine, {w, h}, cv::INTER_LINEAR,
                   cv::BORDER_CONSTANT, cv::Scalar::all(114));
    net_.setInput(cv::dnn::blobFromImage(canvas, 1./255., {w, h}, {}, !rgb));
    std::vector<cv::Mat> out;
    net_.forward(out, net_.getUnconnectedOutLayersNames());
    if (out.size() != 2) throw std::runtime_error("Expected two YOLOv8 segmentation outputs");
    if (out[0].dims == 4) std::swap(out[0], out[1]);
    const auto& pred = out[0];
    const auto& proto = out[1];
    if (pred.dims != 3 || pred.size[0] != 1 || pred.size[1] != 116 ||
        pred.size[2] != 6300 || proto.dims != 4 || proto.size[0] != 1 ||
        proto.size[1] != 32 || proto.size[2] != h/4 || proto.size[3] != w/4 ||
        pred.type() != CV_32F || proto.type() != CV_32F ||
        !cv::checkRange(pred) || !cv::checkRange(proto))
      throw std::runtime_error("Invalid YOLOv8-seg 480x640 FP32 outputs");

    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<int> anchors;
    std::vector<uint16_t> ids;
    std::vector<int> classes;
    auto at = [&](int ch, int a) { return pred.ptr<float>(0, ch)[a]; };
    for (int a = 0; a < pred.size[2]; ++a) {
      int cls = 0;
      for (int c = 1; c < 80; ++c)
        if (at(4+c, a) > at(4+cls, a)) cls = c;
      const auto score = at(4+cls, a);
      const bool moving = cls==0 || cls==1 || cls==2 || cls==3 || cls==5 || cls==7 || cls==16;
      if (score <= score_ || (!moving && !labels_[cls])) continue;
      float cx = at(0,a) - x, cy = at(1,a) - y;
      float dx = at(2,a)/2, dy = at(3,a)/2;
      int left = std::clamp(int(std::floor((cx-dx)/scale)), 0, image.cols-1);
      int top = std::clamp(int(std::floor((cy-dy)/scale)), 0, image.rows-1);
      int right = std::clamp(int(std::ceil((cx+dx)/scale)), 0, image.cols);
      int bottom = std::clamp(int(std::ceil((cy+dy)/scale)), 0, image.rows);
      if (right <= left || bottom <= top) continue;
      boxes.emplace_back(left, top, right-left, bottom-top);
      scores.push_back(score);
      anchors.push_back(a);
      classes.push_back(cls);
      ids.push_back(moving ? 0 : labels_[cls]);
    }
    std::vector<int> keep;
    auto bands = boxes;
    for (size_t i = 0; i < bands.size(); ++i) bands[i].x += classes[i] * image.cols;
    cv::dnn::NMSBoxes(bands, scores, score_, iou_, keep);
    std::sort(keep.begin(), keep.end(),
              [&](int a, int b) { return boxes[a].area() > boxes[b].area(); });
    cv::Mat result(image.size(), CV_16UC1, cv::Scalar::all(0));
    cv::Mat dynamic = cv::Mat::zeros(image.size(), CV_8UC1);
    if (people) *people = cv::Mat::zeros(image.size(),CV_8UC1);
    for (int idx : keep) {
      const auto& b = boxes[idx];
      int x0 = std::clamp(int(std::floor((scale*b.x+x)/4)), 0, w/4-1);
      int y0 = std::clamp(int(std::floor((scale*b.y+y)/4)), 0, h/4-1);
      int x1 = std::clamp(int(std::ceil((scale*b.br().x+x)/4)), x0+1, w/4);
      int y1 = std::clamp(int(std::ceil((scale*b.br().y+y)/4)), y0+1, h/4);
      cv::Rect region(x0, y0, x1-x0, y1-y0);
      cv::Mat logits(region.size(), CV_32F, cv::Scalar::all(0));
      for (int k = 0; k < 32; ++k) {
        cv::Mat plane(h/4, w/4, CV_32F, out[1].ptr<float>(0,k));
        logits += plane(region) * at(84+k, anchors[idx]);
      }
      cv::Mat full;
      cv::resize(logits, full, b.size());
      if (people && !classes[idx]) (*people)(b).setTo(255,full>0);
      if (!ids[idx]) dynamic(b).setTo(255, full > 0);
      else result(b).setTo(cv::Scalar(ids[idx]), full > 0);
    }
    result.setTo(0, dynamic);
    if (dynamic_out) *dynamic_out = dynamic;
    return result;
  }
};

class SegNode : public rclcpp::Node {
  using Image = sensor_msgs::msg::Image;
  using Policy = message_filters::sync_policies::ApproximateTime<Image, Image>;
  message_filters::Subscriber<Image> rgb_, depth_;
  std::unique_ptr<message_filters::Synchronizer<Policy>> sync_;
  rclcpp::Publisher<Image>::SharedPtr labels_, masks_, people_;
  Segmenter engine_;
  int64_t last_ = -1, interval_;

  void process(const Image::ConstSharedPtr& rgb, const Image::ConstSharedPtr& depth) {
    const auto t = rclcpp::Time(rgb->header.stamp).nanoseconds();
    if (last_ >= 0 && t >= last_ && t - last_ < interval_) return;
    if ((rgb->encoding != "rgb8" && rgb->encoding != "bgr8") ||
        !rgb->width || !rgb->height || rgb->step < 3ULL*rgb->width ||
        rgb->data.size() < size_t(rgb->height)*rgb->step ||
        rgb->width != depth->width || rgb->height != depth->height) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "Invalid or unaligned RGB-D frame");
      return;
    }
    cv::Mat input(rgb->height, rgb->width, CV_8UC3,
                  const_cast<uint8_t*>(rgb->data.data()), rgb->step);
    // Keep person pixels out of TSDF even with the CPU fallback.
    cv::Mat dynamic, people;
    const auto map = engine_.infer(input, rgb->encoding == "rgb8", &dynamic, &people);
    Image mask;
    mask.header = rgb->header;
    mask.width = mask.step = rgb->width;
    mask.height = rgb->height;
    mask.encoding = "mono8";
    mask.data.assign(people.datastart, people.dataend);
    people_->publish(mask);
    mask.data.assign(dynamic.datastart, dynamic.dataend);
    masks_->publish(mask);
    Image label;
    label.header = rgb->header;
    label.width = rgb->width;
    label.height = rgb->height;
    label.encoding = "mono16";
    label.step = label.width * 2;
    label.data.assign(map.datastart, map.dataend);
    last_ = t;
    if (labels_) labels_->publish(label);
  }

 public:
  SegNode() : Node("cpu_seg"),
      engine_(declare_parameter<std::string>("onnx_path", ""),
              declare_parameter<std::string>("label_space_yaml", ""),
              declare_parameter<double>("score_thresh", 0.4),
              declare_parameter<double>("nms_iou_thresh", 0.45)) {
    auto rate = declare_parameter<double>("target_rate_hz", 10.);
    auto tolerance = declare_parameter<int64_t>("max_sync_error_ns", 8000000);
    if (!(rate > 0) || tolerance < 0) throw std::invalid_argument("Invalid rate or sync tolerance");
    interval_ = std::llround(1e9 / rate);
    auto input = rclcpp::SensorDataQoS().keep_last(2).get_rmw_qos_profile();
    masks_ = create_publisher<Image>("/perception/dynamic_mask", 5);
    people_ = create_publisher<Image>("/perception/dynamic_person_mask", 5);
    if (declare_parameter("publish_static_labels",true))
      labels_ = create_publisher<Image>("/semantic/label_image", 5);
    rgb_.subscribe(this, declare_parameter<std::string>("rgb_topic", "/go2/camera/color/image_raw"), input);
    depth_.subscribe(this, declare_parameter<std::string>("depth_topic", "/go2/camera/depth/image_rect_raw"), input);
    Policy policy(2);
    policy.setMaxIntervalDuration(rclcpp::Duration::from_nanoseconds(tolerance));
    sync_ = std::make_unique<message_filters::Synchronizer<Policy>>(policy);
    sync_->connectInput(rgb_, depth_);
    sync_->registerCallback(&SegNode::process, this);
  }
};
}  // namespace

int main(int argc, char** argv) try {
  cv::setNumThreads(2);
  if (argc >= 2 && std::string(argv[1]) == "--self-test") {
    if (argc != 4 && argc != 5)
      throw std::invalid_argument("--self-test MODEL.onnx LABELS.yaml [image]");
    Segmenter engine(argv[2], argv[3], 0.4f, 0.45f);
    cv::Mat input = argc == 5 ? cv::imread(argv[4]) : cv::Mat::zeros(240, 424, CV_8UC3);
    if (input.empty()) throw std::runtime_error("Image load failed");
    auto labels = engine.infer(input, false);
    CV_Assert(labels.type() == CV_16UC1 && labels.size() == input.size());
    std::cout << "OpenCV " << CV_VERSION << " mono16 " << labels.size()
              << " foreground pixels " << cv::countNonZero(labels) << '\n';
    return 0;
  }
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<SegNode>());
  rclcpp::shutdown();
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
