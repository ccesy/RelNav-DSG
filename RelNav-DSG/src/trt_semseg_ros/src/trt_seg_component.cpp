#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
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
  using SyncPolicy = message_filters::sync_policies::ApproximateTime<RgbImage, Image>;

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
    const int64_t max_sync_error_ns =
        this->declare_parameter<int64_t>("max_sync_error_ns", 8000000LL);
    if (max_sync_error_ns < 0) {
      throw std::invalid_argument("max_sync_error_ns must be nonnegative.");
    }

    const std::string rgb_topic =
        this->declare_parameter<std::string>("rgb_topic", "/camera/color/image_raw");
    const std::string depth_topic =
        this->declare_parameter<std::string>("depth_topic", "/camera/aligned_depth_to_color");

    if (target_rate_hz_ <= 0.0) {
      throw std::invalid_argument("target_rate_hz must be positive.");
    }
    min_frame_interval_ns_ =
        static_cast<int64_t>(std::llround(1.0e9 / target_rate_hz_));

    const auto class_map = load_label_space(label_space_yaml);
    if (!engine_path.empty()) {
      engine_ = std::make_unique<TrtYoloSegEngine>(
          engine_path,
          static_cast<float>(score_thresh),
          static_cast<float>(nms_iou_thresh),
          class_map);
    } else {
      RCLCPP_WARN(this->get_logger(),
                  "engine_path is empty; TrtSegComponent started in standby (Fail-Fast on incoming frames until engine_path is configured).");
    }

    pub_synced_rgb_ = this->create_publisher<sensor_msgs::msg::Image>(
        "/semantic/synced_rgb", rclcpp::QoS(5).reliable());
    pub_synced_depth_ = this->create_publisher<sensor_msgs::msg::Image>(
        "/semantic/synced_depth", rclcpp::QoS(5).reliable());
    pub_label_image_ = this->create_publisher<sensor_msgs::msg::Image>(
        "/semantic/label_image", rclcpp::QoS(5).reliable());

    const auto image_qos = rclcpp::SensorDataQoS().keep_last(2).get_rmw_qos_profile();
    sub_depth_.subscribe(this, depth_topic, image_qos);
#if RELNAV_HAS_NITROS
    sub_rgb_.subscribe(this, rgb_topic, image_qos, rclcpp::SubscriptionOptions(),
                       nvidia::isaac_ros::nitros::nitros_image_rgb8_t::supported_type_name);
#else
    sub_rgb_.subscribe(this, rgb_topic, image_qos);
#endif
    SyncPolicy policy(2);
    policy.setMaxIntervalDuration(rclcpp::Duration::from_nanoseconds(max_sync_error_ns));
    sync_ = std::make_unique<message_filters::Synchronizer<SyncPolicy>>(policy);
    sync_->connectInput(sub_rgb_, sub_depth_);
    sync_->registerCallback(&TrtSegComponent::on_image_pair, this);
  }

 private:
  void on_image_pair(const RgbImage::ConstSharedPtr& rgb,
                     const Image::ConstSharedPtr& depth) {
#if RELNAV_HAS_NITROS
    const nvidia::isaac_ros::nitros::NitrosImageView view(*rgb);
    on_nitros_rgb_view(view, depth);
#else
    on_rgb_pair(rgb, depth);
#endif
  }

  void publish_synced_depth(const Image& depth, const builtin_interfaces::msg::Time& rgb_stamp) {
    // Only the synchronized output uses the RGB exposure as the tuple stamp.
    auto paired = std::make_unique<Image>(depth);
    paired->header.stamp = rgb_stamp;
    pub_synced_depth_->publish(std::move(paired));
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

  static int64_t stamp_to_ns(const builtin_interfaces::msg::Time& stamp) {
    return static_cast<int64_t>(stamp.sec) * 1000000000LL +
           static_cast<int64_t>(stamp.nanosec);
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

#if RELNAV_HAS_NITROS
  void on_nitros_rgb_view(const nvidia::isaac_ros::nitros::NitrosImageView& view,
                          const Image::ConstSharedPtr& matched_depth) {
    if (!engine_) {
      RCLCPP_ERROR_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                            "TrtSegComponent received image without loaded TensorRT engine (Fail-Fast).");
      return;
    }
    builtin_interfaces::msg::Time stamp;
    stamp.sec = view.GetTimestampSeconds();
    stamp.nanosec = view.GetTimestampNanoseconds();
    const int64_t timestamp_ns = stamp_to_ns(stamp);
    if (last_processed_ns_ > 0 && (timestamp_ns - last_processed_ns_) < min_frame_interval_ns_) {
      return;
    }

    last_processed_ns_ = timestamp_ns;

    const bool is_rgb = (view.GetEncoding() == sensor_msgs::image_encodings::RGB8);
    const int w = static_cast<int>(view.GetWidth());
    const int h = static_cast<int>(view.GetHeight());
    const int stride = static_cast<int>(view.GetStride());

    auto detections = engine_->infer_masks(
        view.GetGpuData(), w, h, stride, is_rgb, true);

    std_msgs::msg::Header sensor_header;
    sensor_header.stamp = stamp;
    sensor_header.frame_id = view.GetFrameId();

    auto label_msg = rasterize_label_image(sensor_header, w, h, detections);
    if (pub_synced_rgb_->get_subscription_count() > 0) {
      auto rgb_out = std::make_unique<sensor_msgs::msg::Image>();
      rgb_out->header = sensor_header;
      rgb_out->height = static_cast<uint32_t>(h);
      rgb_out->width = static_cast<uint32_t>(w);
      rgb_out->encoding = view.GetEncoding();
      rgb_out->is_bigendian = 0U;
      rgb_out->step = static_cast<uint32_t>(w * 3);
      rgb_out->data.resize(static_cast<size_t>(h) * rgb_out->step);
      const cudaError_t copy_status = cudaMemcpy2D(rgb_out->data.data(),
                       rgb_out->step,
                       view.GetGpuData(),
                       static_cast<size_t>(stride),
                       rgb_out->step,
                       static_cast<size_t>(h),
                       cudaMemcpyDeviceToHost);
      if (copy_status != cudaSuccess) {
        throw std::runtime_error(std::string("NITROS RGB download failed: ") +
                                 cudaGetErrorString(copy_status));
      }
      pub_synced_rgb_->publish(std::move(rgb_out));
    }
    publish_synced_depth(*matched_depth, sensor_header.stamp);
    pub_label_image_->publish(std::move(label_msg));
  }
#else
  void on_rgb_pair(const Image::ConstSharedPtr& rgb_msg,
                    const Image::ConstSharedPtr& matched_depth) {
    if (!engine_) {
      RCLCPP_ERROR_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                            "TrtSegComponent received image without loaded TensorRT engine (Fail-Fast).");
      return;
    }

    const int64_t timestamp_ns = stamp_to_ns(rgb_msg->header.stamp);
    if (last_processed_ns_ > 0 && (timestamp_ns - last_processed_ns_) < min_frame_interval_ns_) {
      return;
    }

    const bool is_rgb = (rgb_msg->encoding == sensor_msgs::image_encodings::RGB8);
    const bool is_bgr = (rgb_msg->encoding == sensor_msgs::image_encodings::BGR8);
    if (!is_rgb && !is_bgr) {
      RCLCPP_ERROR_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                            "Unsupported RGB image encoding '%s'; expected rgb8 or bgr8.",
                            rgb_msg->encoding.c_str());
      return;
    }

    last_processed_ns_ = timestamp_ns;

    const int w = static_cast<int>(rgb_msg->width);
    const int h = static_cast<int>(rgb_msg->height);
    const int step = static_cast<int>(rgb_msg->step);

    auto detections = engine_->infer_masks(
        rgb_msg->data.data(), w, h, step, is_rgb, false);

    const std_msgs::msg::Header exact_header = rgb_msg->header;
    auto label_msg = rasterize_label_image(exact_header, w, h, detections);

    pub_synced_rgb_->publish(*rgb_msg);
    publish_synced_depth(*matched_depth, exact_header.stamp);
    pub_label_image_->publish(std::move(label_msg));
  }
#endif

  double target_rate_hz_{10.0};
  int64_t min_frame_interval_ns_{100000000LL};
  int64_t last_processed_ns_{0};

  std::unique_ptr<TrtYoloSegEngine> engine_;

  message_filters::Subscriber<Image> sub_depth_;
  RgbSubscriber sub_rgb_;
  std::unique_ptr<message_filters::Synchronizer<SyncPolicy>> sync_;

  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_synced_rgb_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_synced_depth_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_label_image_;
};

}  // namespace trt_semseg_ros

RCLCPP_COMPONENTS_REGISTER_NODE(trt_semseg_ros::TrtSegComponent)
