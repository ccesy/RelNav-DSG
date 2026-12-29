#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/msg/image.hpp>

namespace trt_semseg_ros {
// This component links neither TensorRT nor the segmenter. Launch in its own process
// so a slow or unavailable model cannot hold the input queues of the terrain mapper.
class RgbdSyncRelayComponent final : public rclcpp::Node {
  using Image = sensor_msgs::msg::Image;
  using Policy = message_filters::sync_policies::ApproximateTime<Image, Image>;
 public:
  explicit RgbdSyncRelayComponent(const rclcpp::NodeOptions& options)
      : Node("rgbd_sync_relay", options) {
    const auto tolerance = declare_parameter<int64_t>("max_sync_error_ns", 8000000);
    if (tolerance < 0) throw std::invalid_argument("Negative RGB-D sync tolerance");
    rgb_out_ = create_publisher<Image>("/perception/synced_rgb", 5);
    depth_out_ = create_publisher<Image>("/perception/synced_depth", 5);
    const auto qos = rclcpp::SensorDataQoS().get_rmw_qos_profile();
    rgb_.subscribe(this, declare_parameter("rgb_topic", "/camera/color/image_raw"), qos);
    depth_.subscribe(this, declare_parameter("depth_topic", "/camera/aligned_depth_to_color/image_raw"), qos);
    Policy policy(6);
    policy.setMaxIntervalDuration(rclcpp::Duration::from_nanoseconds(tolerance));
    sync_ = std::make_unique<message_filters::Synchronizer<Policy>>(policy);
    sync_->connectInput(rgb_, depth_);
    sync_->registerCallback(&RgbdSyncRelayComponent::publish_pair, this);
  }
 private:
  void publish_pair(const Image::ConstSharedPtr& rgb, const Image::ConstSharedPtr& depth) {
    if (rgb->width != depth->width || rgb->height != depth->height) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "RGB-D dimensions disagree");
      return;
    }
    // Preserve input buffers. Match by exposure stamp downstream, independent of arrival order.
    auto paired = std::make_unique<Image>(*depth);
    paired->header.stamp = rgb->header.stamp;
    depth_out_->publish(std::move(paired));
    rgb_out_->publish(*rgb);
  }
  message_filters::Subscriber<Image> rgb_, depth_;
  std::unique_ptr<message_filters::Synchronizer<Policy>> sync_;
  rclcpp::Publisher<Image>::SharedPtr rgb_out_, depth_out_;
};
}  // namespace trt_semseg_ros

RCLCPP_COMPONENTS_REGISTER_NODE(trt_semseg_ros::RgbdSyncRelayComponent)
