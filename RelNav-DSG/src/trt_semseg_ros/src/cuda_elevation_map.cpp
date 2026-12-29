#include "trt_semseg_ros/cuda_elevation_core.hpp"

#include <geometry_msgs/msg/transform_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <relnav_msgs/msg/terrain_status.hpp>
#include <relnav_msgs/msg/traversability_grid.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <tf2_eigen/tf2_eigen.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_ros/transform_listener.h>

namespace trt_semseg_ros {

class CudaElevationMap final : public rclcpp::Node {
  using Image = sensor_msgs::msg::Image;
  using Imu = sensor_msgs::msg::Imu;
  using Camera = sensor_msgs::msg::CameraInfo;
  using Cloud = sensor_msgs::msg::PointCloud2;
  using Grid = relnav_msgs::msg::TraversabilityGrid;
  using Terrain = relnav_msgs::msg::TerrainStatus;

 public:
  explicit CudaElevationMap(const rclcpp::NodeOptions& options)
      : Node("cuda_elevation_map", options), buffer_(get_clock()), listener_(buffer_), broadcaster_(*this) {
    base_height_ = declare_parameter<double>("base_height_m", 0.319);
    projection_.half_width_m = declare_parameter<double>("half_width_m", 0.36);
    projection_.braking_distance_m = declare_parameter<double>("braking_distance_m", 0.95);
    grid_ = create_publisher<Grid>("/relnav/traversability_grid", rclcpp::QoS(1).reliable());
    mask_ = create_subscription<Image>("/perception/dynamic_mask", rclcpp::SensorDataQoS(),
        [this](Image::ConstSharedPtr msg) { dynamic_mask_ = msg; });
    obstacles_ = create_publisher<Cloud>("/relnav/local_obstacle_points", rclcpp::SensorDataQoS());
    terrain_ = create_publisher<Terrain>("/relnav/terrain_status", rclcpp::QoS(1).reliable());
    info_ = create_subscription<Camera>("camera_info", rclcpp::SensorDataQoS(),
        [this](Camera::ConstSharedPtr msg) { camera_ = msg; });
    imu_ = create_subscription<Imu>("imu", rclcpp::SensorDataQoS(),
        [this](Imu::ConstSharedPtr msg) { on_imu(*msg); });
    depth_ = create_subscription<Image>("depth", rclcpp::SensorDataQoS(),
        [this](Image::ConstSharedPtr msg) { observe(*msg); });
  }

 private:
  void on_imu(const Imu& msg) {
    Eigen::Vector3d accel(msg.linear_acceleration.x, msg.linear_acceleration.y,
                          msg.linear_acceleration.z);
    if (!accel.allFinite()) return;
    const double norm = accel.norm();
    if (norm < 6.0 || norm > 14.0) return;
    if (!msg.header.frame_id.empty() && msg.header.frame_id != "base_link") {
      try {
        const auto tf = buffer_.lookupTransform("base_link", msg.header.frame_id, tf2::TimePointZero);
        accel = tf2::transformToEigen(tf).linear() * accel;
      } catch (const tf2::TransformException&) {
        return;
      }
    }
    const Eigen::Vector3d g = accel / norm;
    if (!has_imu_) {
      gravity_base_ = g;
      has_imu_ = true;
    } else {
      constexpr double kAlpha = 0.05;
      gravity_base_ = ((1.0 - kAlpha) * gravity_base_ + kAlpha * g).normalized();
    }
    imu_stamp_ = rclcpp::Time(msg.header.stamp);
  }

  void observe(const Image& image) {
    if (!camera_) return;
    const bool mm = image.encoding == "16UC1";
    if ((!mm && image.encoding != "32FC1") || image.is_bigendian ||
        image.width != camera_->width || image.height != camera_->height ||
        camera_->k[0] <= 0 || camera_->k[4] <= 0 || image.step < image.width * (mm ? 2 : 4) ||
        image.data.size() != image.step * image.height) {
      RCLCPP_ERROR(get_logger(), "Depth format or registration does not match CameraInfo");
      return;
    }
    const rclcpp::Time stamp(image.header.stamp);
    Eigen::Isometry3d base, base_from_camera;
    try {
      base = tf2::transformToEigen(buffer_.lookupTransform(
          "odom", "base_link", stamp, rclcpp::Duration::from_seconds(0.03)));
      base_from_camera = tf2::transformToEigen(buffer_.lookupTransform(
          "base_link", image.header.frame_id, stamp));
    } catch (const tf2::TransformException& e) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000, "Depth TF: %s", e.what());
      return;
    }
    const double yaw = std::atan2(base.linear()(1, 0), base.linear()(0, 0));
    Eigen::Isometry3d gravity_base = base;
    // Prefer IMU gravity vector for roll/pitch so pure-stereo odom tilt drift
    // does not introduce false slopes on flat floors.
    if (has_imu_ && std::abs((stamp - imu_stamp_).seconds()) <= 0.5) {
      const double roll = std::atan2(gravity_base_.y(), gravity_base_.z());
      const double pitch = std::atan2(-gravity_base_.x(),
                                      std::hypot(gravity_base_.y(), gravity_base_.z()));
      gravity_base.linear() = (Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) *
                               Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()) *
                               Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX())).toRotationMatrix();
    }
    const Eigen::Isometry3d camera = gravity_base * base_from_camera;
    auto& p = projection_;
    p.width = image.width;
    p.height = image.height;
    p.fx = camera_->k[0];
    p.fy = camera_->k[4];
    p.cx = camera_->k[2];
    p.cy = camera_->k[5];
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 4; ++c) p.odom_from_camera[4*r + c] = camera.matrix()(r, c);
    }
    p.base_x = base.translation().x();
    p.base_y = base.translation().y();
    // Bootstrap only. Once the rolling window has footprint coverage, the
    // CUDA median follows the measured support through changes of floor.
    p.ground_z = base.translation().z() - base_height_;
    p.yaw = yaw;
    // The 5 Hz localization mask includes people, cars and dogs. Never reuse masks
    // indefinitely or mix frames across a simulator clock reset.
    const double mask_age = dynamic_mask_ ? (stamp - dynamic_mask_->header.stamp).seconds() : -1.;
    const bool use_dynamic_mask = dynamic_mask_ && dynamic_mask_->encoding == "mono8" &&
        dynamic_mask_->width == image.width && dynamic_mask_->height == image.height &&
        dynamic_mask_->step >= image.width && dynamic_mask_->data.size() == size_t(dynamic_mask_->step) * image.height &&
        mask_age >= 0. && mask_age <= 0.30;
    const auto& scan = core_.update(p, image.data.data(), image.step, mm,
        use_dynamic_mask ? dynamic_mask_->data.data() : nullptr, use_dynamic_mask ? dynamic_mask_->step : 0);

    auto grid = std::make_unique<Grid>();
    grid->header.stamp = stamp;
    grid->header.frame_id = "odom";
    grid->resolution_m = ElevationScan::resolution_m;
    grid->width_cells = grid->height_cells = ElevationScan::side;
    grid->origin_x_odom = scan.origin_x_odom;
    grid->origin_y_odom = scan.origin_y_odom;
    grid->valid_forward_range_m = scan.valid_forward_range_m;
    grid->emergency_stop_cliff = scan.emergency_stop_cliff;
    grid->elevation_m.assign(scan.elevation_m, scan.elevation_m + ElevationScan::cells);
    grid->cost.assign(scan.cost, scan.cost + ElevationScan::cells);
    grid->anisotropy.assign(scan.anisotropy, scan.anisotropy + ElevationScan::cells);
    grid->gradient_yaw_rad.assign(scan.gradient_yaw_rad, scan.gradient_yaw_rad + ElevationScan::cells);
    grid_->publish(std::move(grid));

    // Project onto the odom XY plane only after classifying metric heights.
    // Nav2 filters transformed points in odom, so its marking heights must not
    // move with the estimated floor or accumulated vertical odometry drift.
    const Eigen::Isometry3d footprint = Eigen::Translation3d(p.base_x, p.base_y, 0.0) *
        Eigen::AngleAxisd(p.yaw, Eigen::Vector3d::UnitZ());
    auto tf = tf2::eigenToTransform(footprint);
    tf.header.frame_id = "odom";
    tf.header.stamp = stamp;
    tf.child_frame_id = "base_footprint";
    broadcaster_.sendTransform(tf);

    Terrain state;
    state.header.stamp = stamp;
    state.header.frame_id = tf.child_frame_id;
    state.emergency_stop_cliff = scan.emergency_stop_cliff;
    state.max_slope_deg = scan.max_slope_deg;
    state.nearest_hazard_dist_m = scan.nearest_hazard_m;
    state.stair_step_height_m = std::abs(scan.stair_rise_m);
    state.stair_axis_yaw_rad = scan.stair_yaw_rad;
    if (scan.stair_rise_m != 0) {
      state.terrain_mode = scan.stair_rise_m > 0 ? Terrain::TERRAIN_STAIR_UP : Terrain::TERRAIN_STAIR_DOWN;
    } else if (scan.cliff_detected) {
      state.terrain_mode = Terrain::TERRAIN_CLIFF_HAZARD;
    } else {
      state.terrain_mode = scan.ramp() ? Terrain::TERRAIN_RAMP : Terrain::TERRAIN_FLAT;
    }
    terrain_->publish(state);

    // Nav2 filters height before raytracing. Keep free endpoints in the same stamped cloud
    // for its clearing-only source, below the marking source's minimum height.
    Cloud cloud;
    cloud.header = state.header;
    cloud.height = 1;
    cloud.is_dense = true;
    sensor_msgs::PointCloud2Modifier fields(cloud);
    fields.setPointCloud2Fields(3, "x", 1, sensor_msgs::msg::PointField::FLOAT32,
                              "y", 1, sensor_msgs::msg::PointField::FLOAT32,
                              "z", 1, sensor_msgs::msg::PointField::FLOAT32);
    fields.resize(scan.count + scan.clearing_count);
    static_assert(sizeof(ElevationScan::Point) == 3 * sizeof(float));
    if (scan.count) std::memcpy(cloud.data.data(), scan.points, scan.count * cloud.point_step);
    if (scan.clearing_count) {
      std::memcpy(cloud.data.data() + scan.count * cloud.point_step, scan.clearing,
                  scan.clearing_count * cloud.point_step);
    }
    obstacles_->publish(std::move(cloud));
  }

  double base_height_;
  DepthProjection projection_{};
  CudaElevationCore core_;
  tf2_ros::Buffer buffer_;
  tf2_ros::TransformListener listener_;
  tf2_ros::TransformBroadcaster broadcaster_;
  Camera::ConstSharedPtr camera_;
  bool has_imu_ = false;
  Eigen::Vector3d gravity_base_{0.0, 0.0, 1.0};
  rclcpp::Time imu_stamp_{0, 0, RCL_ROS_TIME};
  rclcpp::Subscription<Camera>::SharedPtr info_;
  rclcpp::Subscription<Imu>::SharedPtr imu_;
  Image::ConstSharedPtr dynamic_mask_;
  rclcpp::Subscription<Image>::SharedPtr mask_, depth_;
  rclcpp::Publisher<Grid>::SharedPtr grid_;
  rclcpp::Publisher<Cloud>::SharedPtr obstacles_;
  rclcpp::Publisher<Terrain>::SharedPtr terrain_;
};
}  // namespace trt_semseg_ros

RCLCPP_COMPONENTS_REGISTER_NODE(trt_semseg_ros::CudaElevationMap)
