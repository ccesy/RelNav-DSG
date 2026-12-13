#include <memory>
#include <utility>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

int main(int argc, char **argv) {
  using Cloud = sensor_msgs::msg::PointCloud2;
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("go2_cloud_frame");
  auto output = node->create_publisher<Cloud>("/go2/camera/depth/points", 2);
  auto input = node->create_subscription<Cloud>(
      "/go2_cloud_bridge/raw", rclcpp::SensorDataQoS().keep_last(2),
      [output](Cloud::UniquePtr cloud) {
        // Fortress publishes forward/left/up XYZ with the RGB image's optical
        // frame label. Preserve all point bytes, fields and acquisition time.
        cloud->header.frame_id = "camera_color_frame";
        output->publish(std::move(cloud));
      });
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
