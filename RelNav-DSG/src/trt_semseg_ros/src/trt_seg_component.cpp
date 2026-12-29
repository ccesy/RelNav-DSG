#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <message_filters/subscriber.h>
#include <sensor_msgs/msg/point_cloud.hpp>

#include <opencv2/core.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#if RELNAV_HAS_NITROS
#include <cuda_runtime.h>
#include <isaac_ros_nitros/types/nitros_type_base.hpp>
#include <isaac_ros_nitros_image_type/nitros_image.hpp>
#include <isaac_ros_nitros_image_type/nitros_image_view.hpp>
#include <isaac_ros_managed_nitros/managed_nitros_message_filters_subscriber.hpp>
#endif

#include "trt_semseg_ros/trt_yolo_seg_engine.hpp"

namespace trt_semseg_ros {

class TrtSegComponent final : public rclcpp::Node {
  using Image = sensor_msgs::msg::Image;
#if RELNAV_HAS_NITROS
  using RgbImage = nvidia::isaac_ros::nitros::NitrosImage;
  using RgbSubscriber = nvidia::isaac_ros::nitros::message_filters::Subscriber<
      nvidia::isaac_ros::nitros::NitrosImageView>;
#else
  using RgbImage = Image;
  using RgbSubscriber = message_filters::Subscriber<Image>;
#endif
 public:
  explicit TrtSegComponent(const rclcpp::NodeOptions& options)
      : rclcpp::Node("trt_seg_node",
                     // NITROS negotiation uses transient-local endpoints, unsupported by Humble IPC.
                     rclcpp::NodeOptions(options).use_intra_process_comms(RELNAV_HAS_NITROS == 0)) {
    const std::string engine_path =
        this->declare_parameter<std::string>("engine_path", "");
    const std::string label_space_yaml =
        this->declare_parameter<std::string>("label_space_yaml", "");
    const double score_thresh =
        this->declare_parameter<double>("score_thresh", 0.40);
    const double nms_iou_thresh =
        this->declare_parameter<double>("nms_iou_thresh", 0.45);
    target_rate_hz_ =
        this->declare_parameter<double>("target_rate_hz", 10.0);
    const auto rgb_topic = declare_parameter("rgb_topic", "/perception/synced_rgb");
    publish_static_ = declare_parameter("publish_static_labels", true);
    if (!std::isfinite(target_rate_hz_) || target_rate_hz_ <= 0.0 || target_rate_hz_ > 1000.0) {
      throw std::invalid_argument("target_rate_hz must be positive.");
    }
    min_frame_interval_ns_ =
        static_cast<int64_t>(std::llround(1.0e9 / target_rate_hz_));

    if (engine_path.empty()) {
      RCLCPP_WARN(get_logger(), "Segmentation disabled: engine_path is empty");
      return;
    }
    try {
      engine_ = std::make_unique<TrtYoloSegEngine>(engine_path, score_thresh, nms_iou_thresh,
                                                   load_label_space(label_space_yaml));
    } catch (const std::exception& e) {
      RCLCPP_ERROR(get_logger(), "Segmentation unavailable: %s", e.what());
      return;
    }
    if (publish_static_) pub_label_image_ = create_publisher<Image>("/semantic/label_image", 5);
    dynamic_ = create_publisher<Image>("/perception/dynamic_mask", 5);
    person_ = create_publisher<Image>("/perception/dynamic_person_mask", 5);
    boxes_ = create_publisher<sensor_msgs::msg::PointCloud>("/perception/person_boxes", 5);
    const auto qos = rclcpp::SensorDataQoS().keep_last(2).get_rmw_qos_profile();
#if RELNAV_HAS_NITROS
    sub_rgb_.subscribe(this, rgb_topic, qos, rclcpp::SubscriptionOptions(),
                       nvidia::isaac_ros::nitros::nitros_image_rgb8_t::supported_type_name);
#else
    sub_rgb_.subscribe(this, rgb_topic, qos);
#endif
    sub_rgb_.registerCallback(&TrtSegComponent::on_image, this);
  }

 private:
  void on_image(const RgbImage::ConstSharedPtr& rgb) {
    try {
#if RELNAV_HAS_NITROS
      const nvidia::isaac_ros::nitros::NitrosImageView view(*rgb);
      std_msgs::msg::Header header;
      header.stamp.sec = view.GetTimestampSeconds();
      header.stamp.nanosec = view.GetTimestampNanoseconds();
      header.frame_id = view.GetFrameId();
      infer(header, view.GetEncoding(), view.GetWidth(), view.GetHeight(), view.GetStride(),
            view.GetGpuData(), true);
#else
      if (rgb->data.size() < size_t(rgb->height) * rgb->step) return;
      infer(rgb->header, rgb->encoding, rgb->width, rgb->height, rgb->step, rgb->data.data(), false);
#endif
    } catch (const std::exception& e) {
      // Failed inference is unknown occupancy. Never publish a synthetic clear mask.
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "Segmentation failed: %s", e.what());
    }
  }

  void infer(const std_msgs::msg::Header& header, const std::string& encoding, int w, int h,
             int stride, const uint8_t* data, bool device) {
    const int64_t stamp = rclcpp::Time(header.stamp).nanoseconds();
    // Keep the sampling phase across 32/34 ms simulation steps. Measuring from
    // the last sampled frame would routinely skip every fourth frame at 30 Hz.
    if (last_processed_ns_ < 0 || stamp < last_processed_ns_) next_sample_ns_ = stamp;
    if (stamp + 2000000 < next_sample_ns_) return;
    next_sample_ns_ += (1 + std::max<int64_t>(0, stamp-next_sample_ns_)/min_frame_interval_ns_)
                       * min_frame_interval_ns_;
    if (encoding != "rgb8" && encoding != "bgr8") throw std::invalid_argument("Expected RGB8/BGR8");
    last_processed_ns_ = stamp;
    auto detections = engine_->infer_masks(data, w, h, stride, encoding=="rgb8", device);
    auto mask = std::make_unique<Image>();
    mask->header = header;
    mask->height = h;
    mask->width = mask->step = w;
    mask->encoding = "mono8";
    mask->data.assign(size_t(w)*h, 0);
    auto dynamic = std::make_unique<Image>(*mask);
    cv::Mat excluded(h,w,CV_8UC1,dynamic->data.data());
    cv::Mat people(h,w,CV_8UC1,mask->data.data());
    sensor_msgs::msg::PointCloud boxes;
    boxes.header = header;
    boxes.channels.resize(3);
    boxes.channels[2].name = "score";
    boxes.channels[0].name = "width";
    boxes.channels[1].name = "height";
    for (const auto& d : detections) {
      if (d.binary_mask.empty() || !dynamic_class(d.class_index)) continue;
      excluded(d.bbox_px).setTo(255, d.binary_mask);
      if (d.class_index != 0) continue;
      boxes.channels[2].values.push_back(d.score);
      people(d.bbox_px).setTo(255, d.binary_mask);
      auto& p = boxes.points.emplace_back();
      p.x = d.bbox_px.x;
      p.y = d.bbox_px.y;
      boxes.channels[0].values.push_back(d.bbox_px.width);
      boxes.channels[1].values.push_back(d.bbox_px.height);
    }
    if (publish_static_) {
      auto labels = rasterize_label_image(header,w,h,detections);
      cv::Mat(h,w,CV_16UC1,labels->data.data()).setTo(0,excluded);
      pub_label_image_->publish(std::move(labels));
    }
    dynamic_->publish(std::move(dynamic));
    boxes_->publish(boxes);
    person_->publish(std::move(mask));
  }

  static std::unordered_map<int, uint16_t> load_label_space(const std::string& yaml_path) {
    std::unordered_map<int, uint16_t> mapping;
    if (yaml_path.empty()) {
      return mapping;
    }
    const YAML::Node root = YAML::LoadFile(yaml_path);
    if (!root["labels"] || !root["labels"].IsSequence()) {
      throw std::runtime_error("label_space_yaml missing 'labels' sequence: " + yaml_path);
    }
    for (const auto& item : root["labels"]) {
      const int cls_idx = item["class_index"].as<int>();
      const uint16_t sem_id = item["semantic_label_id"].as<uint16_t>();
      mapping[cls_idx] = sem_id;
    }
    return mapping;
  }

  sensor_msgs::msg::Image::UniquePtr rasterize_label_image(
      const std_msgs::msg::Header& exact_sensor_header,
      int width_px,
      int height_px,
      std::vector<DetectionMask>& detections) const {
    // Sort masks by descending bbox area so foreground small objects overwrite background furniture
    std::sort(detections.begin(), detections.end(),
              [](const DetectionMask& a, const DetectionMask& b) {
                return a.bbox_px.area() > b.bbox_px.area();
              });

    auto label_msg = std::make_unique<sensor_msgs::msg::Image>();
    label_msg->header = exact_sensor_header;  // Strictly preserve original sensor timestamp
    label_msg->height = static_cast<uint32_t>(height_px);
    label_msg->width = static_cast<uint32_t>(width_px);
    label_msg->encoding = sensor_msgs::image_encodings::MONO16;
    label_msg->is_bigendian = 0U;
    label_msg->step = static_cast<uint32_t>(width_px * sizeof(uint16_t));
    label_msg->data.assign(static_cast<size_t>(height_px) * label_msg->step, 0U);

    cv::Mat label_mat(height_px, width_px, CV_16UC1, label_msg->data.data());
    for (const auto& det : detections) {
      if (det.binary_mask.empty() || det.semantic_label_id == 0U) {
        continue;
      }
      cv::Mat roi = label_mat(det.bbox_px);
      roi.setTo(cv::Scalar(det.semantic_label_id), det.binary_mask);
    }
    return label_msg;
  }

  double target_rate_hz_{10.0};
  int64_t min_frame_interval_ns_{100000000LL};
  int64_t last_processed_ns_{-1}, next_sample_ns_{};

  std::unique_ptr<TrtYoloSegEngine> engine_;

  bool publish_static_{true};
  RgbSubscriber sub_rgb_;
  rclcpp::Publisher<Image>::SharedPtr person_, dynamic_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud>::SharedPtr boxes_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_label_image_;
};

}  // namespace trt_semseg_ros

RCLCPP_COMPONENTS_REGISTER_NODE(trt_semseg_ros::TrtSegComponent)
