#include "dsg_reasoner_bridge/dense_loop_verifier.hpp"
#include "dsg_reasoner_bridge/keyframe_store.hpp"
#include "dsg_reasoner_bridge/map_corrector.hpp"
#include "dsg_reasoner_bridge/odom_covariance_adapter.hpp"
#include <relnav_msgs/msg/keyframe_info.hpp>
#include <cv_bridge/cv_bridge.h>
#include <yaml-cpp/yaml.h>
#include <tf2/exceptions.h>
#include <tf2_eigen/tf2_eigen.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include <Eigen/Geometry>
#include <DBoW2/DBoW2.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <limits>
#include <opencv2/core.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>
#include <geometry_msgs/msg/pose.hpp>
#include <pose_graph_tools_msgs/msg/bow_queries.hpp>
#include <pose_graph_tools_msgs/msg/pose_graph.hpp>
#include <pose_graph_tools_msgs/msg/bow_query.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <message_filters/subscriber.h>
#include <message_filters/synchronizer.h>
#include <message_filters/sync_policies/exact_time.h>
#include <string>
#include <stdexcept>
#include <vector>

#if RELNAV_HAS_NITROS
#include <cuda_runtime.h>
#include <isaac_ros_managed_nitros/managed_nitros_subscriber.hpp>
#include <isaac_ros_nitros_image_type/nitros_image_view.hpp>
#endif

namespace dsg_reasoner_bridge {

class KeyframeBowComponent final : public rclcpp::Node {
 public:
  explicit KeyframeBowComponent(const rclcpp::NodeOptions& options)
      : rclcpp::Node("keyframe_bow_node",
                     // NITROS negotiation uses transient-local endpoints, unsupported by Humble IPC.
                     rclcpp::NodeOptions(options).use_intra_process_comms(RELNAV_HAS_NITROS == 0)),
        tf_buffer_(this->get_clock()),
        tf_listener_(tf_buffer_) {
    odom_frame_id_ = this->declare_parameter<std::string>("odom_frame_id", "odom");
    base_frame_id_ = this->declare_parameter<std::string>("base_frame_id", "base_link");
    const std::string image_topic = this->declare_parameter<std::string>(
        "image_topic", "/camera/infra1/image_rect_raw");

    robot_id_ = static_cast<uint32_t>(this->declare_parameter<int>("robot_id", 0));
    min_keyframe_translation_m_ =
        this->declare_parameter<double>("min_keyframe_translation_m", 0.35);
    min_keyframe_yaw_rad_ =
        this->declare_parameter<double>("min_keyframe_yaw_rad", 0.261799);  // 15 deg
    const int num_orb_features =
        this->declare_parameter<int>("num_orb_features", 500);
    tf_lookup_timeout_s_ =
        this->declare_parameter<double>("tf_lookup_timeout_s", 0.03);

    const auto vocabulary_path =
        this->declare_parameter<std::string>("vocabulary_path", "");
    if (vocabulary_path.empty()) {
      throw std::invalid_argument("vocabulary_path must name a trained DBoW2 ORB vocabulary (.yml or .yml.gz)");
    }
    vocabulary_.load(vocabulary_path);
    if (vocabulary_.empty() || vocabulary_.getScoringType() != DBoW2::L1_NORM) {
      throw std::invalid_argument("Hydra requires a nonempty DBoW2 vocabulary with L1 scoring");
    }
    RCLCPP_INFO(this->get_logger(), "Loaded %u trained ORB visual words", vocabulary_.size());

    orb_ = cv::ORB::create(std::max(50, num_orb_features));

    max_speed_mps_ = declare_parameter("max_valid_speed_mps", 1.8);
    odometry_ = create_subscription<nav_msgs::msg::Odometry>(
        "/ov_msckf/odom_base", rclcpp::SensorDataQoS().keep_last(256),
        [this](nav_msgs::msg::Odometry::ConstSharedPtr msg) { if (!degraded_) covariance_.push(*msg); });
    pub_info_ = create_publisher<relnav_msgs::msg::KeyframeInfo>("/relnav/pgo/keyframe_info", 100);
    const std::string bow_topic =
        this->declare_parameter<std::string>("bow_topic", "/hydra/bow_vectors");
    const std::string pose_graph_topic =
        this->declare_parameter<std::string>("pose_graph_topic", "/relnav/pgo/pose_graph_raw");
    pub_bow_ = this->create_publisher<pose_graph_tools_msgs::msg::BowQueries>(
        bow_topic, rclcpp::QoS(100).reliable());
    pub_pose_graph_ = this->create_publisher<pose_graph_tools_msgs::msg::PoseGraph>(
        pose_graph_topic, rclcpp::QoS(1000).reliable());

    // RGB-D verification consumes the aligned, timestamp-preserving pair already
    // published for Hydra. The mono/NITROS BoW input remains available without depth.
    const auto depth_topic = this->declare_parameter<std::string>("depth_topic", "");
    if (!depth_topic.empty()) {
      const auto info_topic = this->declare_parameter<std::string>("camera_info_topic", "");
      if (info_topic.empty()) throw std::invalid_argument("RGB-D loop closure requires camera_info_topic");
      camchain_path_ = declare_parameter("camchain_path", "");
      base_imu_xyz_ = declare_parameter("T_base_imu_xyz_m", std::vector<double>{});
      color_offset_ = declare_parameter("color_offset_from_left_m", 0.0);
      loop_min_time_s_ = declare_parameter("loop_min_time_s", 4.0);
      loop_min_separation_m_ = declare_parameter("loop_min_separation_m", 1.5);
      loop_min_yaw_rad_ = declare_parameter("loop_min_yaw_rad", 1.5707963267948966);
      loop_min_score_ = declare_parameter("loop_min_score", 0.015);
      loop_min_inliers_ = this->declare_parameter<int>("loop_min_inliers", 15);
      loop_reprojection_px_ = this->declare_parameter<double>("loop_reprojection_px", 3.0);
      sub_info_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
          info_topic, rclcpp::SensorDataQoS(),
          [this](sensor_msgs::msg::CameraInfo::ConstSharedPtr info) { camera_info_ = *info; });
      map_corrector_ = std::make_unique<MapCorrector>(*this, store_, camera_info_, base_T_camera_, degraded_);
      online_labels_ = create_publisher<Image>("/relnav/online/label_image", 5);
      rgb_filter_.subscribe(this, image_topic, rmw_qos_profile_sensor_data);
      depth_filter_.subscribe(this, depth_topic, rmw_qos_profile_sensor_data);
      label_filter_.subscribe(this, "/semantic/label_image", rmw_qos_profile_sensor_data);
      rgbd_sync_ = std::make_shared<message_filters::Synchronizer<RgbdSync>>(
          RgbdSync(5), rgb_filter_, depth_filter_, label_filter_);
      rgbd_sync_->registerCallback(std::bind(&KeyframeBowComponent::on_rgbd, this,
                                            std::placeholders::_1, std::placeholders::_2,
                                            std::placeholders::_3));
      return;
    }

#if RELNAV_HAS_NITROS
    nitros_sub_ = std::make_shared<
        nvidia::isaac_ros::nitros::ManagedNitrosSubscriber<
            nvidia::isaac_ros::nitros::NitrosImageView>>(
        this,
        image_topic,
        nvidia::isaac_ros::nitros::nitros_image_mono8_t::supported_type_name,
        [this](const nvidia::isaac_ros::nitros::NitrosImageView& view) {
          builtin_interfaces::msg::Time stamp;
          stamp.sec = view.GetTimestampSeconds();
          stamp.nanosec = view.GetTimestampNanoseconds();
          const int h = static_cast<int>(view.GetHeight());
          const int w = static_cast<int>(view.GetWidth());
          cv::Mat gray_host(h, w, CV_8UC1);
          const auto status = cudaMemcpy2D(gray_host.data,
                           static_cast<size_t>(w),
                           view.GetGpuData(),
                           view.GetStride(),
                           static_cast<size_t>(w),
                           static_cast<size_t>(h),
                           cudaMemcpyDeviceToHost);
          if (status != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(status));
          }
          this->process_frame(gray_host, stamp, view.GetFrameId());
        },
        nvidia::isaac_ros::nitros::NitrosDiagnosticsConfig{},
        rclcpp::SensorDataQoS().keep_last(2));
#else
    sub_img_ = this->create_subscription<sensor_msgs::msg::Image>(
        image_topic,
        rclcpp::SensorDataQoS().keep_last(2),
        [this](sensor_msgs::msg::Image::UniquePtr msg) {
          this->on_image_msg(std::move(msg));
        });
#endif
  }

 private:
  using Image = sensor_msgs::msg::Image;
  using RgbdSync = message_filters::sync_policies::ExactTime<Image, Image, Image>;

  struct VisualKeyframe {
    uint64_t key;
    double time_s;
    double cumulative_dist_m;
    double cumulative_yaw_rad;
    DBoW2::BowVector words;
    cv::Mat descriptors;
    std::vector<cv::Point3f> points;
  };

  void check_extrinsics() {
    if (camchain_path_.empty()) return;
    const auto calibration = YAML::LoadFile(camchain_path_)["cam0"]["T_imu_cam"];
    Eigen::Isometry3d expected = Eigen::Isometry3d::Identity();
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 4; ++c) expected.matrix()(r, c) = calibration[r][c].as<double>();
      expected.translation()[r] += base_imu_xyz_.at(r);
    }
    expected.translation().y() += color_offset_;
    if (!expected.matrix().isApprox(base_T_camera_.matrix(), 1e-6)) {
      const auto delta = expected.inverse() * base_T_camera_;
      RCLCPP_WARN(get_logger(), "Optical TF differs from OpenVINS cam0 plus RGB baseline by %.6f m, %.6f rad",
                  delta.translation().norm(), Eigen::AngleAxisd(delta.linear()).angle());
    }
  }

  void on_rgbd(const Image::ConstSharedPtr& rgb, const Image::ConstSharedPtr& depth,
               const Image::ConstSharedPtr& labels) {
    if (degraded_ || camera_info_.k[0] == 0.0) return;
    if (rgb->width != depth->width || rgb->height != depth->height ||
        rgb->width != labels->width || rgb->height != labels->height ||
        rgb->width != camera_info_.width || rgb->height != camera_info_.height ||
        rgb->header.frame_id != camera_info_.header.frame_id ||
        labels->encoding != "mono16" ||
        (rgb->encoding != "rgb8" && rgb->encoding != "bgr8")) {
      throw std::invalid_argument("Expected registered RGB-D, MONO16 labels and matching optical CameraInfo");
    }
    const auto color = cv_bridge::toCvShare(rgb, "rgb8");
    const auto mask = cv_bridge::toCvShare(labels);
    const auto raw_depth = cv_bridge::toCvShare(depth);
    cv::Mat gray, meters;
    cv::cvtColor(color->image, gray, cv::COLOR_RGB2GRAY);
    if (depth->encoding == "32FC1") meters = raw_depth->image;
    else if (depth->encoding == "16UC1") raw_depth->image.convertTo(meters, CV_32F, 0.001);
    else throw std::invalid_argument("Expected 32FC1 or 16UC1 depth");
    // Only forward a label when this frame has a valid pose and passes motion checks.
    if (process_frame(gray, rgb->header.stamp, rgb->header.frame_id, meters, color->image, mask->image)) {
      online_labels_->publish(*labels);
    }
  }

  static double extract_yaw_rad(const Eigen::Matrix3d& rot) {
    return std::atan2(rot(1, 0), rot(0, 0));
  }

  void on_image_msg(sensor_msgs::msg::Image::UniquePtr msg) {
    if (!msg || msg->data.empty()) {
      return;
    }

    cv::Mat gray;
    if (msg->encoding == sensor_msgs::image_encodings::MONO8 ||
        msg->encoding == "8UC1") {
      gray = cv::Mat(static_cast<int>(msg->height),
                     static_cast<int>(msg->width),
                     CV_8UC1,
                     msg->data.data(),
                     msg->step);
    } else if (msg->encoding == sensor_msgs::image_encodings::BGR8) {
      const cv::Mat bgr(static_cast<int>(msg->height),
                        static_cast<int>(msg->width),
                        CV_8UC3,
                        msg->data.data(),
                        msg->step);
      cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    } else if (msg->encoding == sensor_msgs::image_encodings::RGB8) {
      const cv::Mat rgb(static_cast<int>(msg->height),
                        static_cast<int>(msg->width),
                        CV_8UC3,
                        msg->data.data(),
                        msg->step);
      cv::cvtColor(rgb, gray, cv::COLOR_RGB2GRAY);
    } else {
      RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                           "Unsupported keyframe image encoding '%s'.",
                           msg->encoding.c_str());
      return;
    }

    process_frame(gray, msg->header.stamp, msg->header.frame_id);
  }

  bool process_frame(const cv::Mat& gray_img,
                     const builtin_interfaces::msg::Time& exact_stamp,
                     const std::string& frame_id,
                     const cv::Mat& depth = {}, const cv::Mat& rgb = {}, const cv::Mat& labels = {}) {
    if (degraded_) return false;
    const int64_t time_ns = rclcpp::Time(exact_stamp).nanoseconds();
    covariance_.discardBefore(time_ns);
    // Query TF at the exact historical camera acquisition timestamp (never TimePointZero)
    Eigen::Isometry3d T_odom_base = Eigen::Isometry3d::Identity();
    try {
      const rclcpp::Time query_time(exact_stamp);
      const auto tf_msg = tf_buffer_.lookupTransform(
          odom_frame_id_,
          base_frame_id_,
          query_time,
          rclcpp::Duration::from_seconds(tf_lookup_timeout_s_));
      T_odom_base = tf2::transformToEigen(tf_msg);
      if (!has_last_keyframe_) {
        base_T_camera_ = tf2::transformToEigen(tf_buffer_.lookupTransform(
            base_frame_id_, frame_id, tf2::TimePointZero));
        check_extrinsics();
      }
    } catch (const tf2::TransformException&) {
      return false;
    }

    double step_yaw_rad = 0.0;
    if (has_last_keyframe_) {
      const double trans_m =
          (T_odom_base.translation() - last_keyframe_T_odom_base_.translation()).norm();
      const Eigen::Matrix3d dR =
          last_keyframe_T_odom_base_.linear().transpose() * T_odom_base.linear();
      step_yaw_rad = std::abs(extract_yaw_rad(dR));
      if (trans_m < min_keyframe_translation_m_ && step_yaw_rad < min_keyframe_yaw_rad_) {
        if (!depth.empty()) store_.insertMappingFrame(time_ns, T_odom_base, rgb, depth, labels);
        return true;
      }
    }

    const uint64_t keyframe_key = next_pose_id_++;
    std::vector<cv::KeyPoint> keypoints;
    cv::Mat descriptors;
    orb_->detectAndCompute(gray_img, cv::noArray(), keypoints, descriptors);
    std::vector<cv::Mat> features;
    features.reserve(descriptors.rows);
    for (int r = 0; r < descriptors.rows; ++r) {
      features.push_back(descriptors.row(r));
    }
    DBoW2::BowVector words;
    vocabulary_.transform(features, words);

    relnav_msgs::msg::KeyframeInfo info;
    info.header.stamp = exact_stamp;
    info.header.frame_id = frame_id;
    const auto cov = covariance_.advance(time_ns, T_odom_base, descriptors.rows, max_speed_mps_, info.velocity_jump);
    const double step_m = has_last_keyframe_
        ? (T_odom_base.translation() - last_keyframe_T_odom_base_.translation()).norm()
        : 0.0;
    if (!info.velocity_jump) {
      cumulative_dist_m_ += step_m;
      cumulative_yaw_rad_ += step_yaw_rad;
    }
    if (info.velocity_jump) {
      ++consecutive_jumps_;
      if (!has_last_keyframe_ || step_m >= 2.5 || consecutive_jumps_ >= 3) {
        degraded_ = true;
      }
    } else {
      consecutive_jumps_ = 0;
    }

    std::vector<pose_graph_tools_msgs::msg::PoseGraphEdge> loops;
    if (!depth.empty() && !degraded_) {
      if (!info.velocity_jump) {
        loops = find_loop_closures(keyframe_key, exact_stamp, keypoints, descriptors, words, depth, info);
      } else {
        RCLCPP_WARN(get_logger(),
                    "Transient velocity jump (%.2f m) at key %lu: soft-disconnecting odom covariance and skipping TSDF frame",
                    step_m, keyframe_key);
      }
      store_.insert(time_ns, T_odom_base, rgb, depth, labels, info.velocity_jump);
      if (info.velocity_jump) {
        std::vector<cv::Point3f> points;
        points.reserve(keypoints.size());
        const cv::Matx33d K(camera_info_.k.data());
        for (const auto& kp : keypoints) {
          float z = depth.at<float>(cvRound(kp.pt.y), cvRound(kp.pt.x));
          if (!(z > 0.0f) || !std::isfinite(z)) z = std::numeric_limits<float>::quiet_NaN();
          points.emplace_back((kp.pt.x - K(0, 2)) * z / K(0, 0), (kp.pt.y - K(1, 2)) * z / K(1, 1), z);
        }
        visual_keyframes_.push_back({keyframe_key, rclcpp::Time(exact_stamp).seconds(),
                                     cumulative_dist_m_, cumulative_yaw_rad_,
                                     words, descriptors.clone(), std::move(points)});
      }
    }
    pub_info_->publish(info);
    publish_pose_graph_increment(keyframe_key, T_odom_base, exact_stamp, loops, cov);
    if (degraded_) {
      RCLCPP_ERROR(get_logger(), "Sustained/catastrophic velocity jump (%.2f m, streak=%zu) at key %lu, suspending map input",
                   step_m, consecutive_jumps_, keyframe_key);
      return false;
    }
    last_keyframe_T_odom_base_ = T_odom_base;
    last_keyframe_stamp_ = exact_stamp;
    has_last_keyframe_ = true;

    pose_graph_tools_msgs::msg::BowQuery query;
    query.robot_id = robot_id_;
    query.pose_id = static_cast<uint32_t>(keyframe_key);
    query.bow_vector.word_ids.reserve(words.size());
    query.bow_vector.word_values.reserve(words.size());

    for (const auto& [wid, weight] : words) {
      query.bow_vector.word_ids.push_back(wid);
      query.bow_vector.word_values.push_back(static_cast<float>(weight));
    }

    pose_graph_tools_msgs::msg::BowQueries out_msg;
    out_msg.header.stamp = exact_stamp;  // Strictly preserve original sensor timestamp
    out_msg.header.frame_id = frame_id;
    out_msg.destination_robot_id = robot_id_;
    out_msg.queries.push_back(std::move(query));
    pub_bow_->publish(out_msg);
    return !info.velocity_jump;
  }

  Eigen::Vector3d keyframe_map_position(size_t index) const {
    const auto& frame = *store_.frames()[index];
    if (map_corrector_) {
      return map_corrector_->keyframePositionMap(index, frame.odom_T_base);
    }
    return frame.odom_T_base.translation();
  }

  std::vector<pose_graph_tools_msgs::msg::PoseGraphEdge> find_loop_closures(
      uint64_t key, const builtin_interfaces::msg::Time& stamp,
      const std::vector<cv::KeyPoint>& keypoints, const cv::Mat& descriptors,
      const DBoW2::BowVector& words, const cv::Mat& depth, relnav_msgs::msg::KeyframeInfo& info) {
    const double time_s = rclcpp::Time(stamp).seconds();
    const cv::Matx33d K(camera_info_.k.data());
    std::vector<std::pair<double, size_t>> candidates;
    const double self = visual_keyframes_.empty() ? 0.0 : vocabulary_.score(words, visual_keyframes_.back().words);
    for (size_t i = 0; i < visual_keyframes_.size(); ++i) {
      const auto& previous = visual_keyframes_[i];
      if (key < previous.key + 8 || time_s - previous.time_s < loop_min_time_s_) continue;
      if (cumulative_dist_m_ - previous.cumulative_dist_m < loop_min_separation_m_ &&
          cumulative_yaw_rad_ - previous.cumulative_yaw_rad < loop_min_yaw_rad_) {
        continue;
      }
      candidates.emplace_back(vocabulary_.score(words, previous.words), i);
    }
    std::sort(candidates.rbegin(), candidates.rend());
    if (!candidates.empty()) {
      // Score-ordered islands in corrected map coordinates so multi-lap revisits share one island.
      const Eigen::Vector3d centre = keyframe_map_position(candidates.front().second);
      const double best = candidates.front().first;
      double second = 0;
      for (const auto& [score, i] : candidates) {
        if ((keyframe_map_position(i) - centre).norm() > 3.5) {
          second = score;
          break;
        }
      }
      candidates.erase(std::remove_if(candidates.begin(), candidates.end(), [&](const auto& item) {
        return best < 1.30 * second || item.first < loop_min_score_ ||
               item.first < 0.25 * self ||
               (keyframe_map_position(item.second) - centre).norm() > 2.5;
      }), candidates.end());
      if (candidates.size() > 2) candidates.resize(2);
      RCLCPP_INFO(get_logger(), "RGB-D key=%lu best=%.4f second=%.4f self=%.4f candidates=%zu",
                  key, best, second, self, candidates.size());
    }
    std::vector<pose_graph_tools_msgs::msg::PoseGraphEdge> loops;
    for (const auto& candidate : candidates) {
      const auto& previous = visual_keyframes_[candidate.second];
      std::vector<cv::DMatch> matches;
      cv::BFMatcher(cv::NORM_HAMMING, true).match(previous.descriptors, descriptors, matches);
      std::vector<cv::Point3f> points;
      std::vector<Eigen::Vector3d> current_points;
      std::vector<cv::Point2f> pixels;
      for (const auto& match : matches) {
        const auto& point = previous.points[match.queryIdx];
        if (match.distance > 50 || !std::isfinite(point.z)) continue;
        const auto& pixel = keypoints[match.trainIdx].pt;
        const float z = depth.at<float>(cvRound(pixel.y), cvRound(pixel.x));
        if (!(z > 0.0f) || !std::isfinite(z)) continue;
        points.push_back(point);
        current_points.emplace_back((pixel.x - K(0, 2)) * z / K(0, 0),
                                    (pixel.y - K(1, 2)) * z / K(1, 1), z);
        pixels.push_back(pixel);
      }
      if (points.size() < static_cast<size_t>(loop_min_inliers_)) {
        RCLCPP_INFO(get_logger(), "RGB-D rejected %lu -> %lu: depth matches=%zu, required=%d",
                    previous.key, key, points.size(), loop_min_inliers_);
        continue;
      }
      cv::Mat rvec, tvec, inliers;
      const bool solved = cv::solvePnPRansac(points, pixels, K, cv::noArray(), rvec, tvec,
                                           false, 100, loop_reprojection_px_, 0.99, inliers, cv::SOLVEPNP_EPNP);
      if (!solved || inliers.rows < loop_min_inliers_ || inliers.rows * 2 < static_cast<int>(points.size())) {
        RCLCPP_INFO(get_logger(), "RGB-D rejected %lu -> %lu: PnP solved=%d inliers=%d/%zu",
                    previous.key, key, solved, inliers.rows, points.size());
        continue;
      }
      std::vector<cv::Point3f> inlier_points;
      std::vector<cv::Point2f> inlier_pixels;
      for (int i = 0; i < inliers.rows; ++i) {
        inlier_points.push_back(points[inliers.at<int>(i)]);
        inlier_pixels.push_back(pixels[inliers.at<int>(i)]);
      }
      cv::solvePnPRefineLM(inlier_points, inlier_pixels, K, cv::noArray(), rvec, tvec);
      cv::Mat rotation;
      cv::Rodrigues(rvec, rotation);
      Eigen::Isometry3d T_current_previous = Eigen::Isometry3d::Identity();
      for (int r = 0; r < 3; ++r) {
        T_current_previous.translation()[r] = tvec.at<double>(r);
        for (int c = 0; c < 3; ++c) T_current_previous.linear()(r, c) = rotation.at<double>(r, c);
      }
      // One-way PnP admitted large pose errors on repeated wall/floor features.
      // The independent current depth must also reproject to the previous view
      // within the same pixel tolerance; no odometry or truth-pose gate is used.
      const Eigen::Isometry3d T_previous_current = T_current_previous.inverse();
      int reverse_inliers = 0;
      for (int row = 0; row < inliers.rows; ++row) {
        const int index = inliers.at<int>(row);
        const Eigen::Vector3d projected = T_previous_current * current_points[index];
        if (projected.z() <= 0.0) continue;
        const auto& observed = points[index];
        const double du = K(0, 0) * (projected.x() / projected.z() - observed.x / observed.z);
        const double dv = K(1, 1) * (projected.y() / projected.z() - observed.y / observed.z);
        if (du * du + dv * dv <= loop_reprojection_px_ * loop_reprojection_px_) ++reverse_inliers;
      }
      if (reverse_inliers < loop_min_inliers_ || reverse_inliers * 2 < static_cast<int>(points.size())) {
        RCLCPP_INFO(get_logger(), "RGB-D rejected %lu -> %lu: reverse depth inliers=%d/%zu",
                    previous.key, key, reverse_inliers, points.size());
        continue;
      }
      const auto dense = verify_dense_loop(store_.frames()[previous.key]->depth_m(), depth, K,
                                          T_previous_current, base_T_camera_);
      RCLCPP_INFO(get_logger(), "Dense %lu -> %lu overlap=%.3f conflict=%.3f rmse=%.4f accepted=%d",
                  previous.key, key, dense.overlap, dense.occlusion, dense.rmse_m, dense.accepted);
      if (!dense.accepted) continue;
      info.loop_overlaps.push_back(dense.overlap);
      const auto& relative = dense.previous_T_current;
      pose_graph_tools_msgs::msg::PoseGraphEdge edge;
      edge.header.stamp = stamp;
      edge.key_from = previous.key;
      edge.key_to = key;
      edge.robot_from = edge.robot_to = robot_id_;
      edge.type = pose_graph_tools_msgs::msg::PoseGraphEdge::LOOPCLOSE;
      edge.pose = isometry_to_pose_msg(relative);
      std::copy_n(dense.covariance_ros.data(), 36, edge.covariance.begin());
      loops.push_back(edge);
      RCLCPP_INFO(get_logger(), "RGB-D loop %lu -> %lu: BoW=%.3f, PnP inliers=%d/%zu, reverse=%d, relative_translation=%.3f m",
                  previous.key, key, candidate.first, inliers.rows, points.size(), reverse_inliers, relative.translation().norm());
    }
    std::vector<cv::Point3f> points;
    for (const auto& kp : keypoints) {
      float z = depth.at<float>(cvRound(kp.pt.y), cvRound(kp.pt.x));
      if (!(z > 0.0f) || !std::isfinite(z)) z = std::numeric_limits<float>::quiet_NaN();
      points.emplace_back((kp.pt.x - K(0, 2)) * z / K(0, 0), (kp.pt.y - K(1, 2)) * z / K(1, 1), z);
    }
    visual_keyframes_.push_back({key, time_s, cumulative_dist_m_, cumulative_yaw_rad_,
                                 words, descriptors.clone(), std::move(points)});
    return loops;
  }

  static geometry_msgs::msg::Pose isometry_to_pose_msg(const Eigen::Isometry3d& T) {
    geometry_msgs::msg::Pose pose;
    const Eigen::Quaterniond q(T.linear());
    pose.position.x = T.translation().x();
    pose.position.y = T.translation().y();
    pose.position.z = T.translation().z();
    pose.orientation.x = q.x();
    pose.orientation.y = q.y();
    pose.orientation.z = q.z();
    pose.orientation.w = q.w();
    return pose;
  }

  // Same contract as hydra::PoseGraphFromOdom: nodes [k-1, k] with world_T_body poses and a
  // single ODOM edge carrying prev_T_curr (gtsam from_T_to convention).
  void publish_pose_graph_increment(uint64_t key,
                                    const Eigen::Isometry3d& T_odom_base,
                                    const builtin_interfaces::msg::Time& exact_stamp,
                                    const std::vector<pose_graph_tools_msgs::msg::PoseGraphEdge>& loops,
                                    const OdomCovarianceAdapter::Matrix& cov) {
    pose_graph_tools_msgs::msg::PoseGraph graph;
    graph.header.stamp = exact_stamp;
    graph.header.frame_id = odom_frame_id_;

    pose_graph_tools_msgs::msg::PoseGraphNode node;
    node.header = graph.header;
    node.robot_id = robot_id_;
    node.key = key;
    node.pose = isometry_to_pose_msg(T_odom_base);
    if (has_last_keyframe_) {
      auto prev = node;
      prev.key = key - 1;
      prev.header.stamp = last_keyframe_stamp_;
      prev.pose = isometry_to_pose_msg(last_keyframe_T_odom_base_);
      graph.nodes.push_back(prev);
      auto& edge = graph.edges.emplace_back();
      edge.header.stamp = exact_stamp;
      edge.key_from = key - 1;
      edge.key_to = key;
      edge.robot_from = edge.robot_to = robot_id_;
      edge.type = pose_graph_tools_msgs::msg::PoseGraphEdge::ODOM;
      edge.pose = isometry_to_pose_msg(last_keyframe_T_odom_base_.inverse() * T_odom_base);
      std::copy_n(cov.data(), 36, edge.covariance.begin());
      graph.edges.insert(graph.edges.end(), loops.begin(), loops.end());
    }
    graph.nodes.push_back(node);
    pub_pose_graph_->publish(graph);
  }

  std::string odom_frame_id_;
  std::string base_frame_id_;
  uint32_t robot_id_{0};
  uint64_t next_pose_id_{0};
  builtin_interfaces::msg::Time last_keyframe_stamp_;
  double min_keyframe_translation_m_{0.35};
  double min_keyframe_yaw_rad_{0.261799};
  double tf_lookup_timeout_s_{0.03};

  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;

  cv::Ptr<cv::ORB> orb_;
  OrbVocabulary vocabulary_;
  message_filters::Subscriber<sensor_msgs::msg::Image> rgb_filter_, depth_filter_, label_filter_;
  std::shared_ptr<message_filters::Synchronizer<RgbdSync>> rgbd_sync_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr sub_info_;
  sensor_msgs::msg::CameraInfo camera_info_;
  std::vector<VisualKeyframe> visual_keyframes_;
  KeyframeStore store_;
  OdomCovarianceAdapter covariance_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odometry_;
  rclcpp::Publisher<relnav_msgs::msg::KeyframeInfo>::SharedPtr pub_info_;
  Eigen::Isometry3d base_T_camera_;
  std::string camchain_path_;
  std::vector<double> base_imu_xyz_;
  double color_offset_, max_speed_mps_;
  size_t consecutive_jumps_{0};
  bool degraded_ = false;
  std::unique_ptr<MapCorrector> map_corrector_;
  double loop_min_time_s_{4.0}, loop_min_separation_m_{1.5}, loop_min_yaw_rad_{1.5707963267948966};
  double loop_min_score_{0.025}, loop_reprojection_px_{3.0};
  double cumulative_dist_m_{0.0}, cumulative_yaw_rad_{0.0};
  int loop_min_inliers_{15};
  bool has_last_keyframe_{false};
  Eigen::Isometry3d last_keyframe_T_odom_base_{Eigen::Isometry3d::Identity()};

  rclcpp::Publisher<Image>::SharedPtr online_labels_;
#if RELNAV_HAS_NITROS
  std::shared_ptr<nvidia::isaac_ros::nitros::ManagedNitrosSubscriber<
      nvidia::isaac_ros::nitros::NitrosImageView>>
      nitros_sub_;
#else
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_img_;
#endif
  rclcpp::Publisher<pose_graph_tools_msgs::msg::BowQueries>::SharedPtr pub_bow_;
  rclcpp::Publisher<pose_graph_tools_msgs::msg::PoseGraph>::SharedPtr pub_pose_graph_;
};

}  // namespace dsg_reasoner_bridge

RCLCPP_COMPONENTS_REGISTER_NODE(dsg_reasoner_bridge::KeyframeBowComponent)
