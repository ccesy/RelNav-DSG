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
#include <message_filters/sync_policies/approximate_time.h>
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

    cb_group_ = this->create_callback_group(
        rclcpp::CallbackGroupType::MutuallyExclusive);

    // Keyframe pose graph and BoW share one key sequence so Hydra (RosPoseGraphs tracker)
    // attaches every BoW vector to the agent node NodeSymbol(prefix, pose_id) it was built for.
    const std::string bow_topic =
        this->declare_parameter<std::string>("bow_topic", "/hydra/bow_vectors");
    const std::string pose_graph_topic =
        this->declare_parameter<std::string>("pose_graph_topic", "/hydra/pose_graph");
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
      const int64_t max_sync_error_ns = this->declare_parameter<int64_t>("max_sync_error_ns", 8000000LL);
      if (max_sync_error_ns < 0) throw std::invalid_argument("max_sync_error_ns must be nonnegative.");
      loop_min_time_s_ = this->declare_parameter<double>("loop_min_time_s", 25.0);
      // A fixed score cutoff rejected geometrically valid simulated revisits.
      // Use BoW to rank candidates; registered depth verifies their geometry.
      loop_min_score_ = this->declare_parameter<double>("loop_min_score", 0.0);
      loop_min_inliers_ = this->declare_parameter<int>("loop_min_inliers", 15);
      loop_reprojection_px_ = this->declare_parameter<double>("loop_reprojection_px", 3.0);
      sub_info_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
          info_topic, rclcpp::SensorDataQoS(),
          [this](sensor_msgs::msg::CameraInfo::ConstSharedPtr info) { camera_info_ = *info; });
      rgb_filter_.subscribe(this, image_topic, rmw_qos_profile_sensor_data);
      depth_filter_.subscribe(this, depth_topic, rmw_qos_profile_sensor_data);
      RgbdSync policy(5);
      policy.setMaxIntervalDuration(rclcpp::Duration::from_nanoseconds(max_sync_error_ns));
      rgbd_sync_ = std::make_shared<message_filters::Synchronizer<RgbdSync>>(policy);
      rgbd_sync_->connectInput(rgb_filter_, depth_filter_);
      rgbd_sync_->registerCallback(std::bind(&KeyframeBowComponent::on_rgbd, this,
                                            std::placeholders::_1, std::placeholders::_2));
      RCLCPP_INFO(this->get_logger(), "RGB-D retrieval: RGB=%s depth=%s info=%s sync tolerance=%ld ns",
                  image_topic.c_str(), depth_topic.c_str(), info_topic.c_str(), max_sync_error_ns);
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
    rclcpp::SubscriptionOptions sub_opts;
    sub_opts.callback_group = cb_group_;
    sub_img_ = this->create_subscription<sensor_msgs::msg::Image>(
        image_topic,
        rclcpp::SensorDataQoS().keep_last(2),
        [this](sensor_msgs::msg::Image::UniquePtr msg) {
          this->on_image_msg(std::move(msg));
        },
        sub_opts);
#endif
  }

 private:
  using RgbdSync = message_filters::sync_policies::ApproximateTime<sensor_msgs::msg::Image, sensor_msgs::msg::Image>;

  struct VisualKeyframe {
    uint64_t key;
    double time_s;
    DBoW2::BowVector words;
    cv::Mat descriptors;
    std::vector<cv::Point3f> points;
    Eigen::Isometry3d T_base_camera;
  };

  void on_rgbd(const sensor_msgs::msg::Image::ConstSharedPtr& rgb_message,
               const sensor_msgs::msg::Image::ConstSharedPtr& depth_message) {
    const auto& rgb = *rgb_message;
    const auto& depth = *depth_message;
    if (camera_info_.k[0] == 0.0) return;  // CameraInfo is supplied asynchronously by the sensor.
    if (rgb.width != depth.width || rgb.height != depth.height) {
      throw std::invalid_argument("Loop-closure depth must be registered to the RGB optical frame");
    }
    cv::Mat gray;
    const cv::Mat color(rgb.height, rgb.width, CV_8UC3, const_cast<uint8_t*>(rgb.data.data()), rgb.step);
    if (rgb.encoding == "rgb8") cv::cvtColor(color, gray, cv::COLOR_RGB2GRAY);
    else if (rgb.encoding == "bgr8") cv::cvtColor(color, gray, cv::COLOR_BGR2GRAY);
    else throw std::invalid_argument("RGB-D loop closure expects rgb8 or bgr8");
    cv::Mat meters;
    if (depth.encoding == "32FC1") {
      meters = cv::Mat(depth.height, depth.width, CV_32FC1, const_cast<uint8_t*>(depth.data.data()), depth.step);
    } else if (depth.encoding == "16UC1") {
      cv::Mat(depth.height, depth.width, CV_16UC1, const_cast<uint8_t*>(depth.data.data()), depth.step)
          .convertTo(meters, CV_32FC1, 0.001);
    } else throw std::invalid_argument("Unsupported loop-closure depth encoding");
    process_frame(gray, rgb.header.stamp, rgb.header.frame_id, meters);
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

  void process_frame(const cv::Mat& gray_img,
                     const builtin_interfaces::msg::Time& exact_stamp,
                     const std::string& frame_id,
                     const cv::Mat& depth = cv::Mat()) {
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
    } catch (const tf2::TransformException&) {
      return;
    }

    if (has_last_keyframe_) {
      const double trans_m =
          (T_odom_base.translation() - last_keyframe_T_odom_base_.translation()).norm();
      const Eigen::Matrix3d dR =
          last_keyframe_T_odom_base_.linear().transpose() * T_odom_base.linear();
      const double yaw_rad = std::abs(extract_yaw_rad(dR));
      if (trans_m < min_keyframe_translation_m_ && yaw_rad < min_keyframe_yaw_rad_) {
        return;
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

    std::vector<pose_graph_tools_msgs::msg::PoseGraphEdge> loops;
    if (!depth.empty() && !descriptors.empty()) {
      loops = find_loop_closures(keyframe_key, exact_stamp, frame_id, keypoints, descriptors, words, depth);
    }
    publish_pose_graph_increment(keyframe_key, T_odom_base, exact_stamp, loops);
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
  }

  std::vector<pose_graph_tools_msgs::msg::PoseGraphEdge> find_loop_closures(
      uint64_t key, const builtin_interfaces::msg::Time& stamp, const std::string& frame,
      const std::vector<cv::KeyPoint>& keypoints, const cv::Mat& descriptors,
      const DBoW2::BowVector& words, const cv::Mat& depth) {
    Eigen::Isometry3d T_base_camera;
    try {
      T_base_camera = tf2::transformToEigen(tf_buffer_.lookupTransform(
          base_frame_id_, frame, rclcpp::Time(stamp), rclcpp::Duration::from_seconds(tf_lookup_timeout_s_)));
    } catch (const tf2::TransformException&) { return {}; }
    const double time_s = rclcpp::Time(stamp).seconds();
    const cv::Matx33d K(camera_info_.k.data());
    std::vector<std::pair<double, size_t>> candidates;
    size_t eligible = 0;
    double best_score = 0.0;
    for (size_t i = 0; i < visual_keyframes_.size(); ++i) {
      const auto& previous = visual_keyframes_[i];
      if (time_s - previous.time_s < loop_min_time_s_) continue;
      ++eligible;
      const double score = vocabulary_.score(words, previous.words);
      best_score = std::max(best_score, score);
      if (score >= loop_min_score_) candidates.emplace_back(score, i);
    }
    std::sort(candidates.rbegin(), candidates.rend());
    if (candidates.size() > 2) candidates.resize(2);  // Same candidate budget as Hydra's BoW search.
    RCLCPP_INFO(get_logger(),
                "RGB-D retrieval key=%lu stamp=%.3f features=%d history=%zu eligible=%zu candidates=%zu best_score=%.3f",
                key, time_s, descriptors.rows, visual_keyframes_.size(), eligible, candidates.size(), best_score);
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
      // PnP returns current_camera_T_previous_camera. GTSAM edges need
      // previous_base_T_current_base; both camera extrinsics are measured TF.
      const auto relative = previous.T_base_camera * T_current_previous.inverse() * T_base_camera.inverse();
      pose_graph_tools_msgs::msg::PoseGraphEdge edge;
      edge.header.stamp = stamp;
      edge.key_from = previous.key;
      edge.key_to = key;
      edge.robot_from = edge.robot_to = robot_id_;
      edge.type = pose_graph_tools_msgs::msg::PoseGraphEdge::LOOPCLOSE;
      edge.pose = isometry_to_pose_msg(relative);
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
    visual_keyframes_.push_back({key, time_s, words, descriptors.clone(), std::move(points), T_base_camera});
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
                                    const std::vector<pose_graph_tools_msgs::msg::PoseGraphEdge>& loops) {
    if (!has_last_keyframe_) {
      return;  // first keyframe becomes the prev node of the next increment
    }
    pose_graph_tools_msgs::msg::PoseGraph graph;
    graph.header.stamp = exact_stamp;
    graph.header.frame_id = odom_frame_id_;

    pose_graph_tools_msgs::msg::PoseGraphNode prev_node;
    prev_node.header.stamp = last_keyframe_stamp_;
    prev_node.header.frame_id = odom_frame_id_;
    prev_node.robot_id = static_cast<int32_t>(robot_id_);
    prev_node.key = key - 1;
    prev_node.pose = isometry_to_pose_msg(last_keyframe_T_odom_base_);

    pose_graph_tools_msgs::msg::PoseGraphNode curr_node;
    curr_node.header.stamp = exact_stamp;
    curr_node.header.frame_id = odom_frame_id_;
    curr_node.robot_id = static_cast<int32_t>(robot_id_);
    curr_node.key = key;
    curr_node.pose = isometry_to_pose_msg(T_odom_base);

    pose_graph_tools_msgs::msg::PoseGraphEdge edge;
    edge.header.stamp = exact_stamp;
    edge.key_from = prev_node.key;
    edge.key_to = curr_node.key;
    edge.robot_from = prev_node.robot_id;
    edge.robot_to = curr_node.robot_id;
    edge.type = pose_graph_tools_msgs::msg::PoseGraphEdge::ODOM;
    edge.pose = isometry_to_pose_msg(last_keyframe_T_odom_base_.inverse() * T_odom_base);

    graph.nodes.push_back(prev_node);
    graph.nodes.push_back(curr_node);
    graph.edges.push_back(edge);
    graph.edges.insert(graph.edges.end(), loops.begin(), loops.end());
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
  message_filters::Subscriber<sensor_msgs::msg::Image> rgb_filter_, depth_filter_;
  std::shared_ptr<message_filters::Synchronizer<RgbdSync>> rgbd_sync_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr sub_info_;
  sensor_msgs::msg::CameraInfo camera_info_;
  std::vector<VisualKeyframe> visual_keyframes_;
  double loop_min_time_s_{25.0}, loop_min_score_{0.0}, loop_reprojection_px_{3.0};
  int loop_min_inliers_{15};
  bool has_last_keyframe_{false};
  Eigen::Isometry3d last_keyframe_T_odom_base_{Eigen::Isometry3d::Identity()};

  rclcpp::CallbackGroup::SharedPtr cb_group_;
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
