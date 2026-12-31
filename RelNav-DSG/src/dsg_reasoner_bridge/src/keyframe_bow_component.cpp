#include "observation_day.hpp"
#include "submap_manager.hpp"
#include "visual_feature_store.hpp"
#include "sparse_stereo.hpp"
#include "localization_vision.hpp"
#include "dsg_reasoner_bridge/dense_loop_verifier.hpp"
#include "dsg_reasoner_bridge/keyframe_store.hpp"
#include "dsg_reasoner_bridge/map_corrector.hpp"
#include "dsg_reasoner_bridge/map_localizer.hpp"
#include "dsg_reasoner_bridge/map_package.hpp"
#include "dsg_reasoner_bridge/odom_covariance_adapter.hpp"
#include <relnav_msgs/msg/keyframe_info.hpp>
#include <relnav_msgs/odometry_health.hpp>
#include <relnav_msgs/msg/terrain_status.hpp>
#include <relnav_msgs/msg/localization_status.hpp>
#include <spark_dsg/serialization/graph_binary_serialization.h>
#include <opencv2/dnn.hpp>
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
#include <deque>
#include <map>
#include <limits>
#include <fstream>
#include <nlohmann/json.hpp>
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
    num_orb_features_ = std::max(50, num_orb_features);

    const auto mode = declare_parameter<std::string>("mode", "mapping");
    if (mode != "mapping" && mode != "localization") {
      throw std::invalid_argument("KeyframeBowComponent mode must be 'mapping' or 'localization'");
    }
    localization_mode_ = (mode == "localization");
    session_id_ = static_cast<uint64_t>(
        declare_parameter<int64_t>("session_id", rclcpp::Clock(RCL_SYSTEM_TIME).now().nanoseconds()));
    map_package_root_ = declare_parameter<std::string>("map_package_root", "");
    save_map_version_ = declare_parameter<std::string>("map_version", "F1_v1");
    save_floor_id_ = declare_parameter<std::string>("floor_id", "F1");
    tag_size_m_ = declare_parameter<double>("apriltag_size_m", .16);
    outdoor_ = declare_parameter<bool>("outdoor_tiles", false);
    floor_height_m_ = declare_parameter<double>("floor_height_m", 3.);
    const auto dino = declare_parameter<std::string>("dino_engine_path", "");
    const auto salad = declare_parameter<std::string>("salad_engine_path", "");
    const auto plnet = declare_parameter<std::string>("plnet_engine_path", "");
    if (!salad.empty()) salad_ = std::make_unique<SaladTrtExtractor>(dino, salad);
    if (!plnet.empty()) plnet_ = std::make_unique<AirslamPlnetTrt>(plnet);
    if (!salad_ || !plnet_) RCLCPP_WARN(get_logger(),
        "Legacy feature compatibility enabled for missing SALAD/PLNet plans");
    mapping_intermediate_rate_hz_ =
        std::max(0.5, declare_parameter<double>("mapping_intermediate_rate_hz", 10.0));
    localization_rate_hz_ =
        std::max(0.5, declare_parameter<double>("localization_rate_hz", 2.0));
    const auto global_onnx = declare_parameter<std::string>("global_descriptor_onnx_path", "");
    if (!global_onnx.empty()) {
      global_desc_net_ = cv::dnn::readNetFromONNX(global_onnx);
      has_global_net_ = !global_desc_net_.empty();
    }

    max_speed_mps_ = declare_parameter("max_valid_speed_mps", 1.8);
    config_.alignment_indoor_m=declare_parameter("alignment_indoor_m",8.);
    config_.alignment_stair_m=declare_parameter("alignment_stair_m",12.);
    config_.alignment_outdoor_m=declare_parameter("alignment_outdoor_m",25.);
    for (double v:{config_.alignment_indoor_m,config_.alignment_stair_m,config_.alignment_outdoor_m,max_speed_mps_})
      if (!(std::isfinite(v) && v>0)) throw std::invalid_argument("Invalid alignment budget");
    terrain_=create_subscription<Terrain>("/relnav/terrain_status",1,
        [this](Terrain::ConstSharedPtr status) {
          if (status->terrain_mode==Terrain::TERRAIN_STAIR_UP || status->terrain_mode==Terrain::TERRAIN_STAIR_DOWN)
            stair_stamp_ns_=rclcpp::Time(status->header.stamp).nanoseconds();
        });
    // Both mapping and localization require the same rectified stereo calibration.
    camchain_path_ = declare_parameter("camchain_path", "");
    base_imu_pitch_rad_ = declare_parameter("T_base_imu_pitch_rad", 0.2617993878);
    base_imu_xyz_ = declare_parameter("T_base_imu_xyz_m", std::vector<double>{});
    color_offset_ = declare_parameter("color_offset_from_left_m", 0.0);
    if (!camchain_path_.empty()) {
      // Kalibr files have an OpenCV-specific %YAML:1.0 header.
      std::ifstream file(camchain_path_);
      std::string first;
      std::getline(file, first);
      if (first.rfind("%YAML:", 0) != 0) file.seekg(0);
      chain_ = YAML::Load(file);
      if (outdoor_ && chain_["cam1"]) {
        const auto left = chain_["cam0"], right = chain_["cam1"];
        baseline_m_ = (parse_camchain_transform(left["T_imu_cam"]).inverse() *
                       parse_camchain_transform(right["T_imu_cam"])).translation().x();
        stereo_K_ = left["intrinsics"].as<std::vector<double>>();
        if (stereo_K_ != right["intrinsics"].as<std::vector<double>>() || stereo_K_.size() != 4)
          throw std::invalid_argument("Sparse stereo requires rectified matching intrinsics");
        for (size_t side = 0; side < 2; ++side) {
          stereo_sub_[side] = create_subscription<Image>(chain_[side ? "cam1" : "cam0"]["rostopic"].as<std::string>(),
              rclcpp::SensorDataQoS(), [this, side](Image::ConstSharedPtr msg) {
                auto& cache = stereo_[side];
                cache[rclcpp::Time(msg->header.stamp).nanoseconds()] = msg;
                while (cache.size() > kImageQueue) cache.erase(cache.begin());
                if (!localization_mode_ && rgbd_sync_) drain_rgbd();
              });
        }
      }
    }
    person_masks_ = create_subscription<Image>("/perception/dynamic_mask", rclcpp::SensorDataQoS(),
        [this](Image::ConstSharedPtr mask) {
          const auto stamp = rclcpp::Time(mask->header.stamp).nanoseconds();
          masks_[stamp] = mask;
          while (masks_.size() > kImageQueue) masks_.erase(masks_.begin());
          if (!localization_mode_) drain_rgbd();
        });
    odometry_ = create_subscription<nav_msgs::msg::Odometry>(
        "/relnav/odom_base", rclcpp::QoS(kOdometryQueue).reliability(
            image_qos("/relnav/odom_base").reliability),
        [this](nav_msgs::msg::Odometry::ConstSharedPtr msg) {
          if (msg->header.frame_id!=odom_frame_id_ || msg->child_frame_id!=base_frame_id_) return;
          const auto& p=msg->pose.pose.position;
          const Eigen::Vector3d pos(p.x,p.y,p.z);
          const auto ns=rclcpp::Time(msg->header.stamp).nanoseconds();
          if (ns<=health_.last_stamp_ns()) return;
          const bool healthy=health_.update(ns,p.x,p.y,p.z,msg->pose.pose.orientation,
                                            msg->pose.covariance,max_speed_mps_);
          // Do this at odometry rate even if no new RGB-D pair arrives.
          // Mapping keeps its existing keyframe/PGO discontinuity protocol.
          if (localization_mode_ && health_.degraded()) {
            if (!degraded_) {
              tracking_.reset();
              pending_loc_={};
              if (localizer_) localizer_->reset_session(session_id_);
              relnav_msgs::msg::LocalizationStatus invalid;
              invalid.header=msg->header;
              invalid.header.frame_id="map";
              invalid.last_alignment_stamp=msg->header.stamp;
              invalid.session_id=session_id_;
              invalid.map_version=published_version_;
              invalid.floor_id=published_floor_;
              invalid.submap_id=published_submap_;
              invalid.state=invalid.STATE_VIO_DEGRADED;
              invalid.valid=false;
              invalid.reason="High-rate odometry health check failed";
              pub_alignment_->publish(invalid);
            }
            degraded_=true;
            healthy_count_=0;
            return;
          }
          if (degraded_) {
            // A low-rate TF anomaly can also request recovery without an
            // OdometryHealth latch. In either case require 30 clean samples.
            healthy_count_=healthy ? healthy_count_+1 : 0;
            if (archive_failed_ || (!(localization_mode_ && health_.recovered()) && healthy_count_<30)) return;
            healthy_count_=0;
            degraded_=false;
            consecutive_jumps_=0;
            has_prev_loc_odom_=false;
            covariance_=OdomCovarianceAdapter{};
            exposure_poses_.clear();
            pending_rgbd_.clear();
            pending_loc_={};
            if (localization_mode_) {
              // A queued image from before recovery must not relock the map.
              first_revalidation_ns_=ns;
              last_loc_query_ns_=0;
              stereo_[0].clear();
              stereo_[1].clear();
            }
            arrivals_.clear();
            recent_.clear();
            masks_.clear();
            early_labels_.clear();
            // The first recovered exposure must advance the PGO graph even
            // when the robot has been standing still during recovery.
            force_keyframe_=true;
            tracking_.reset();
            if (localizer_) localizer_->reset_session(session_id_);
            RCLCPP_INFO(get_logger(),"Odometry healthy for 30 frames, awaiting revalidation");
          }
          if (!pos.allFinite()) return;
          covariance_.push(*msg);
          if (localization_mode_ || rgbd_sync_) {
            const auto ns = rclcpp::Time(msg->header.stamp).nanoseconds();
            latest_odometry_ns_ = std::max(latest_odometry_ns_, ns);
            if (msg->header.frame_id == odom_frame_id_ && msg->child_frame_id == base_frame_id_) {
              tf2::fromMsg(msg->pose.pose, exposure_poses_[ns]);
              if (exposure_poses_.size() > kOdometryQueue) exposure_poses_.erase(exposure_poses_.begin());
            }
            if (!localization_mode_) drain_rgbd();
          }
        });

    if (localization_mode_) {
      change_evidence_dir_ = declare_parameter<std::string>("change_evidence_dir", "");
      const auto depth_topic = this->declare_parameter<std::string>("depth_topic", "");
      const auto info_topic = this->declare_parameter<std::string>("camera_info_topic", "");
      if (depth_topic.empty() || info_topic.empty() || map_package_root_.empty()) {
        throw std::invalid_argument(
            "localization mode requires image_topic, depth_topic, camera_info_topic and map_package_root");
      }
      const std::filesystem::path pkg_path(map_package_root_);
      if (!change_evidence_dir_.empty()) {
        // Reject evidence paths inside a map, including symlink aliases.
        const auto relative = std::filesystem::weakly_canonical(std::filesystem::absolute(change_evidence_dir_))
            .lexically_relative(std::filesystem::canonical(pkg_path));
        if (relative.empty() || *relative.begin() != "..")
          throw std::invalid_argument("Change evidence must be outside the read-only map");
      }
      atlas_ = std::make_unique<SubmapManager>(pkg_path);
      rclcpp::PublisherOptions dsg_options;
      dsg_options.use_intra_process_comm = rclcpp::IntraProcessSetting::Disable;
      static_dsg_pub_ = create_publisher<hydra_msgs::msg::DsgUpdate>(
          "/hydra/backend/dsg", rclcpp::QoS(1).reliable().transient_local(), dsg_options);
      load_region(atlas_->active());
      // The launch-bound primary is safe for read-only inspection. Candidate
      // submaps stay private until geometric verification succeeds.
      publish_verified_region();
      pub_alignment_ = create_publisher<relnav_msgs::msg::LocalizationStatus>(
          "/relnav/map_alignment", rclcpp::QoS(1).reliable().durability_volatile());
      sub_info_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
          info_topic, rclcpp::SensorDataQoS(),
          [this](sensor_msgs::msg::CameraInfo::ConstSharedPtr info) { camera_info_ = *info; });
      rgb_filter_.subscribe(this, image_topic, image_qos(image_topic));
      depth_filter_.subscribe(this, depth_topic, image_qos(depth_topic));
      LocRgbdPolicy policy(10);
      policy.setMaxIntervalDuration(rclcpp::Duration::from_seconds(0.008));
      loc_rgbd_sync_ = std::make_shared<message_filters::Synchronizer<LocRgbdPolicy>>(
          std::move(policy), rgb_filter_, depth_filter_);
      loc_rgbd_sync_->registerCallback(std::bind(&KeyframeBowComponent::queue_localization, this,
                                                 std::placeholders::_1, std::placeholders::_2));
      if (outdoor_) stereo_timer_=create_wall_timer(std::chrono::milliseconds(5),[this]{flush_localization();});
      return;
    }

    pub_info_ = create_publisher<relnav_msgs::msg::KeyframeInfo>("/relnav/pgo/keyframe_info", 100);
    const std::string bow_topic =
        this->declare_parameter<std::string>("bow_topic", "/hydra/bow_vectors");
    const std::string pose_graph_topic =
        this->declare_parameter<std::string>("pose_graph_topic", "/relnav/pgo/pose_graph_raw");
    pub_bow_ = this->create_publisher<pose_graph_tools_msgs::msg::BowQueries>(
        bow_topic, rclcpp::QoS(100).reliable());
    pub_pose_graph_ = this->create_publisher<pose_graph_tools_msgs::msg::PoseGraph>(
        pose_graph_topic, rclcpp::QoS(1000).reliable());

    // Raw image geometry is independent of the segmentation worker.
    const auto depth_topic = this->declare_parameter<std::string>("depth_topic", "");
    if (!depth_topic.empty()) {
      const auto info_topic = this->declare_parameter<std::string>("camera_info_topic", "");
      if (info_topic.empty()) throw std::invalid_argument("RGB-D loop closure requires camera_info_topic");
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
      const auto log_dir = get_parameter_or<std::string>("hydra_log_path", "");
      feature_store_ = std::make_unique<VisualFeatureStore>(log_dir.empty()
          ? std::filesystem::temp_directory_path() : std::filesystem::path(log_dir));
      static_depth_ = create_publisher<Image>("/relnav/online/static_depth", 5);
      static_rgb_ = create_publisher<Image>("/relnav/online/static_rgb", 5);
      // A missing model must not hold back the entire mapping pipeline.
      mask_timeout_=create_wall_timer(std::chrono::milliseconds(25),[this]{drain_rgbd();});
      online_labels_ = create_publisher<Image>("/relnav/online/label_image", 5);
      rgb_filter_.subscribe(this, image_topic, image_qos(image_topic));
      depth_filter_.subscribe(this, depth_topic, image_qos(depth_topic));
      LocRgbdPolicy policy(kOdometryQueue);
      policy.setMaxIntervalDuration(rclcpp::Duration::from_seconds(0.008));
      rgbd_sync_ = std::make_shared<message_filters::Synchronizer<LocRgbdPolicy>>(
          std::move(policy), rgb_filter_, depth_filter_);
      rgbd_sync_->registerCallback(std::bind(&KeyframeBowComponent::on_rgbd, this,
                                             std::placeholders::_1, std::placeholders::_2));
      labels_ = create_subscription<Image>("/semantic/label_image", rclcpp::SensorDataQoS(),
          [this](Image::ConstSharedPtr label) {
            if (degraded_) return;
            const int64_t stamp = rclcpp::Time(label->header.stamp).nanoseconds();
            if (stamp <= processed_ns_) {
              apply_label(stamp, label);
            } else {
              early_labels_[stamp] = label;
              if (early_labels_.size() > kImageQueue) early_labels_.erase(early_labels_.begin());
            }
          });
      publish_pkg_srv_ = create_service<std_srvs::srv::Trigger>(
          "/relnav/publish_map_package",
          [this](const std::shared_ptr<std_srvs::srv::Trigger::Request>,
                 std::shared_ptr<std_srvs::srv::Trigger::Response> resp) {
            try {
              const auto dir = export_current_map_package();
              resp->success = true;
              resp->message = dir.string();
            } catch (const std::exception& ex) {
              resp->success = false;
              resp->message = ex.what();
            }
          });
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
  using LocRgbdPolicy = message_filters::sync_policies::ApproximateTime<Image, Image>;

  rmw_qos_profile_t image_qos(const std::string& topic) const {
    auto qos = rmw_qos_profile_sensor_data;
    const auto publishers = get_publishers_info_by_topic(topic);
    // Reliable replay publishers can retransmit missing fragments of a large
    // RGB-D sample. Keep compatibility with best-effort camera drivers.
    if (!publishers.empty() && std::all_of(publishers.begin(), publishers.end(), [](const auto& p) {
          return p.qos_profile().reliability() == rclcpp::ReliabilityPolicy::Reliable;
        })) {
      qos.reliability = RMW_QOS_POLICY_RELIABILITY_RELIABLE;
    }
    qos.depth = localization_mode_ ? kImageQueue : kOdometryQueue;
    RCLCPP_INFO(get_logger(), "RGB-D topic %s reliable=%d", topic.c_str(),
                qos.reliability == RMW_QOS_POLICY_RELIABILITY_RELIABLE);
    return qos;
  }

  struct VisualKeyframe {
    uint64_t key;
    int64_t stamp_ns;
    double time_s;
    double cumulative_dist_m;
    double cumulative_yaw_rad;
    DBoW2::BowVector words;
    // Keep a compact cosine index. Full precision features stay in the disk-backed LRU.
    std::vector<int8_t> global;
  };

  void load_region(const std::string& id) {
    // A verified odometry handover carries the original correction and its
    // distance budget. New reference selections cannot reuse old cache indices.
    auto previous=std::move(localizer_);
    auto pkg = atlas_->load(id);
    if (pkg.calibration.vocabulary_size && pkg.calibration.vocabulary_size != vocabulary_.size())
      throw std::runtime_error("MapPackage vocabulary_size does not match DBoW2");
    localizer_ = std::make_unique<MapLocalizer>(std::move(pkg), config_);
    localizer_->reset_session(session_id_);
    if (previous && tracking_) localizer_->handover_from_tracking(*previous);
  }

  void publish_verified_region() {
    hydra_msgs::msg::DsgUpdate update;
    update.header.stamp = now();
    update.header.frame_id = "map";
    update.full_update = true;
    spark_dsg::io::binary::writeGraph(*localizer_->map_package().dsg, update.layer_contents, true);
    static_dsg_pub_->publish(update);
    published_submap_ = atlas_->active();
    published_floor_ = localizer_->map_package().floor_id;
    published_version_ = localizer_->map_package().map_version;
  }

  std::vector<float> extract_global_descriptor(const cv::Mat& rgb, int64_t stamp) {
    if (salad_) return salad_->extract(rgb, stamp);
    if (!has_global_net_) return spatial_gradient_descriptor(rgb);
    cv::Mat blob = cv::dnn::blobFromImage(rgb, 1.0 / 255.0, cv::Size(320, 240),
                                          cv::Scalar(0.485, 0.456, 0.406), false, false);
    global_desc_net_.setInput(blob);
    cv::Mat out = global_desc_net_.forward();
    cv::Mat flat = out.reshape(1, 1);
    cv::Mat f32;
    flat.convertTo(f32, CV_32F);
    std::vector<float> vec(f32.begin<float>(), f32.end<float>());
    double norm_sq = 0.0;
    for (float v : vec) norm_sq += static_cast<double>(v) * v;
    if (norm_sq > 1e-12) {
      const float inv = static_cast<float>(1.0 / std::sqrt(norm_sq));
      for (float& v : vec) v *= inv;
    }
    return vec;
  }

  std::filesystem::path export_current_map_package() {
    if (!map_corrector_ || map_package_root_.empty()) {
      throw std::runtime_error("map_package_root is empty or MapCorrector unavailable");
    }
    Trajectory poses;
    spark_dsg::DynamicSceneGraph::Ptr dsg;
    RegionGraphs graphs;
    if (!map_corrector_->latestSnapshot(poses, dsg, graphs)) {
      throw std::runtime_error("No reconstructed DSG snapshot available yet");
    }
    const auto& stored = store_.frames();
    if (poses.size() > stored.size() || poses.size() > visual_keyframes_.size()) {
      throw std::runtime_error("Visual keyframe index is out of sync with MapCorrector trajectory");
    }
    MapPackageData pkg;
    pkg.map_version = save_map_version_;
    pkg.floor_id = save_floor_id_;
    pkg.calibration.width = camera_info_.width;
    pkg.calibration.height = camera_info_.height;
    std::copy(camera_info_.k.begin(), camera_info_.k.end(), pkg.calibration.K.begin());
    pkg.calibration.T_base_camera = base_T_camera_;
    pkg.calibration.vocabulary_size = vocabulary_.size();
    pkg.calibration.num_orb_features = num_orb_features_;
    pkg.dsg = std::move(dsg);
    pkg.keyframes.reserve(poses.size());
    for (size_t k = 0; k < poses.size(); ++k) {
      const auto& vkf = visual_keyframes_[k];
      if (vkf.key != k || vkf.stamp_ns != stored[k]->stamp_ns) {
        throw std::runtime_error("Keyframe stamp/ID mismatch during MapPackage export");
      }
      MapKeyframeRecord rec;
      rec.keyframe_id = vkf.key;
      rec.stamp_ns = vkf.stamp_ns;
      rec.T_map_base = poses[k];
      // Only IDs, stamps and corrected poses are needed for region assignment.
      pkg.keyframes.push_back(std::move(rec));
    }
    RCLCPP_INFO(get_logger(), "Mapping exposures=%zu posed=%zu keyframes=%zu",
                mapping_exposures_, posed_exposures_, pkg.keyframes.size());
    auto populate = [&](MapKeyframeRecord& rec) {
      const auto k = rec.keyframe_id;
      const auto data = feature_store_->read(k, rec.stamp_ns);
      // Mat retains its shared storage only through this one region's staging.
      rec.orb_descriptors = data->descriptors;
      rec.camera_points = data->points;
      rec.bow_words = visual_keyframes_.at(k).words;
      rec.global_descriptor = data->global;
      const auto depth = stored.at(k)->depth_m();
      cv::resize(depth, rec.depth_lowres_m, {depth.cols == 848 ? 212 : 160, 120}, 0, 0, cv::INTER_NEAREST);
    };
    return SubmapManager::publish(map_package_root_, pkg, tag_observations_, outdoor_, floor_height_m_,
                                  graphs, populate);
  }

  void queue_localization(const Image::ConstSharedPtr& rgb, const Image::ConstSharedPtr& depth) {
    if (degraded_ || rclcpp::Time(rgb->header.stamp).nanoseconds()<first_revalidation_ns_) return;
    if (!outdoor_) return on_localization_rgbd(rgb,depth);
    const auto ns=rclcpp::Time(rgb->header.stamp).nanoseconds();
    if (last_loc_query_ns_>0 && (ns-last_loc_query_ns_)*1e-9<1./localization_rate_hz_) return;
    if (!pending_loc_.first) {
      pending_loc_={rgb,depth};
      pending_loc_start_=Clock::now();
    }
    flush_localization();
  }

  void flush_localization() {
    if (degraded_ || !pending_loc_.first) return;
    const auto ns=rclcpp::Time(pending_loc_.first->header.stamp).nanoseconds();
    if ((!stereo_[0].count(ns) || !stereo_[1].count(ns)) &&
        Clock::now()-pending_loc_start_<std::chrono::milliseconds(100)) return;
    auto pair=std::move(pending_loc_);
    pending_loc_={};
    on_localization_rgbd(pair.first,pair.second);
  }

  // Never move a triangulated point into the dense depth image or TSDF.
  void metric_points(const cv::Mat& gray,const cv::Mat& depth,const cv::Mat& mask,
                     const cv::Matx33d& K,int64_t ns,const std::vector<cv::KeyPoint>& keys,
                     std::vector<cv::Point3f>& points, std::vector<uint8_t>& triangulated) const {
    sample_metric_depth(depth, mask, K, keys, points);
    triangulated.assign(keys.size(), 0);
    if (!outdoor_ || !stereo_[0].count(ns) || !stereo_[1].count(ns) ||
        std::abs(stereo_K_[0]-K(0,0))>1 || std::abs(stereo_K_[1]-K(1,1))>1 ||
        std::abs(stereo_K_[2]-K(0,2))>1 || std::abs(stereo_K_[3]-K(1,2))>1) return;
    const auto left=cv_bridge::toCvShare(stereo_[0].at(ns),"mono8");
    const auto right=cv_bridge::toCvShare(stereo_[1].at(ns),"mono8");
    triangulate_far_points(gray,left->image,right->image,mask,K,baseline_m_,color_offset_,keys,points,&triangulated);
  }

  void on_localization_rgbd(const Image::ConstSharedPtr& rgb,
                            const Image::ConstSharedPtr& depth) {
    try {
      if (!localizer_) load_region(published_submap_);
      localize_exposure(rgb, depth);
    } catch (const std::exception& ex) {
      // Corrupt or unavailable neighbouring shards must revoke motion on the
      // last verified floor, without killing the shared perception container.
      tracking_.reset();
      if (localizer_) localizer_->reset_session(session_id_);
      relnav_msgs::msg::LocalizationStatus msg;
      msg.header.stamp = msg.last_alignment_stamp = rgb->header.stamp;
      msg.header.frame_id = "map";
      msg.session_id = session_id_;
      msg.map_version = published_version_;
      msg.floor_id = published_floor_;
      msg.submap_id = published_submap_;
      msg.state = relnav_msgs::msg::LocalizationStatus::STATE_LOST;
      msg.reason = ex.what();
      pub_alignment_->publish(msg);
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "Localization failed: %s", ex.what());
    }
  }

  void localize_exposure(const Image::ConstSharedPtr& rgb, const Image::ConstSharedPtr& depth) {
    if (degraded_ || camera_info_.k[0] == 0.0) return;
    if (rgb->width != depth->width || rgb->height != depth->height ||
        (rgb->encoding != "rgb8" && rgb->encoding != "bgr8")) {
      return;
    }
    const rclcpp::Time stamp(rgb->header.stamp);
    const int64_t time_ns = stamp.nanoseconds();
    const double min_period_s = 1.0 / localization_rate_hz_;
    if (last_loc_query_ns_ > 0 && (time_ns - last_loc_query_ns_) * 1e-9 < min_period_s) {
      return;
    }

    // [P1-8b] Verify live camera resolution, intrinsics K, and base->camera extrinsics match MapPackage.
    const auto& cal = localizer_->map_package().calibration;
    bool calib_ok = camera_info_.width == cal.width && camera_info_.height == cal.height &&
                    rgb->width == cal.width && rgb->height == cal.height &&
                    !rgb->header.frame_id.empty() && rgb->header.frame_id == camera_info_.header.frame_id;
    if (calib_ok) {
      for (size_t i = 0; i < 9; ++i) {
        if (std::abs(camera_info_.k[i] - cal.K[i]) > 1.5) {
          calib_ok = false;
          break;
        }
      }
    }
    if (calib_ok && !rgb->header.frame_id.empty()) {
      try {
        const auto ext_tf = tf_buffer_.lookupTransform(
            base_frame_id_, rgb->header.frame_id, tf2::TimePointZero);
        const Eigen::Isometry3d live_ext = tf2::transformToEigen(ext_tf);
        const Eigen::Isometry3d diff = cal.T_base_camera.inverse() * live_ext;
        if (diff.translation().norm() > 0.03 ||
            Eigen::AngleAxisd(diff.linear()).angle() > 0.05) {
          calib_ok = false;
        }
      } catch (const tf2::TransformException&) {
        return;  // Wait for extrinsics before attempting metric alignment.
      }
    }
    if (!calib_ok) {
      last_loc_query_ns_ = time_ns;
      relnav_msgs::msg::LocalizationStatus msg;
      msg.header.stamp = rgb->header.stamp;
      msg.header.frame_id = "map";
      msg.last_alignment_stamp = rgb->header.stamp;
      msg.session_id = session_id_;
      tracking_.reset();
      localizer_->reset_session(session_id_);
      msg.map_version = published_version_;
      msg.floor_id = published_floor_;
      msg.submap_id = published_submap_;
      msg.valid = false;
      msg.state = relnav_msgs::msg::LocalizationStatus::STATE_UNINITIALIZED;
      msg.reason = "Live camera intrinsics/extrinsics mismatch MapPackage calibration";
      pub_alignment_->publish(msg);
      return;
    }

    Eigen::Isometry3d T_odom_base = Eigen::Isometry3d::Identity();
    try {
      const auto tf_msg = tf_buffer_.lookupTransform(
          odom_frame_id_, base_frame_id_, stamp,
          rclcpp::Duration::from_seconds(tf_lookup_timeout_s_));
      T_odom_base = tf2::transformToEigen(tf_msg);
    } catch (const tf2::TransformException&) {
      return;
    }
    const int64_t previous_query_ns = last_loc_query_ns_;
    last_loc_query_ns_ = time_ns;
    const auto color = cv_bridge::toCvShare(rgb, "rgb8");
    const auto raw_depth = cv_bridge::toCvShare(depth);
    cv::Mat gray, meters;
    cv::cvtColor(color->image, gray, cv::COLOR_RGB2GRAY);
    if (depth->encoding == "32FC1") meters = raw_depth->image;
    else if (depth->encoding == "16UC1") raw_depth->image.convertTo(meters, CV_32F, 0.001);
    else return;

    bool jump = false;
    covariance_.discardBefore(time_ns);
    LocalizerQueryFrame q;
    q.stamp_ns = time_ns;
    q.session_id = session_id_;
    q.T_odom_base = T_odom_base;
    for (auto it = exposure_poses_.upper_bound(previous_query_ns);
         it != exposure_poses_.end() && it->first < time_ns; ++it) {
      q.intermediate_odom_positions.push_back(it->second.translation());
    }
    exposure_poses_.erase(exposure_poses_.begin(), exposure_poses_.upper_bound(time_ns));
    orb_->detectAndCompute(gray, cv::noArray(), q.keypoints, q.orb_descriptors);
    std::vector<cv::Mat> feats;
    feats.reserve(q.orb_descriptors.rows);
    for (int r = 0; r < q.orb_descriptors.rows; ++r) feats.push_back(q.orb_descriptors.row(r));
    vocabulary_.transform(feats, q.bow_words);
    // Keep ORB words solely for channel A and Hydra compatibility. Local geometry
    // uses the joint point/line descriptors when a PLNet plan has been selected.
    const auto& index = localizer_->map_package().keyframes;
    if (plnet_ && std::any_of(index.begin(), index.end(), [](const auto& k) {
          return k.orb_descriptors.type() == CV_32F;
        })) plnet_->detect(gray, q.keypoints, q.orb_descriptors);
    // Old visual indices contain a 512-bin gradient histogram, whose dot
    // products cannot be mixed with the learned SALAD space.
    const bool legacy = !index.empty() && index.front().global_descriptor.size() == 512;
    q.global_descriptor = legacy ? spatial_gradient_descriptor(color->image)
                                 : extract_global_descriptor(color->image, time_ns);
    q.outdoor=outdoor_;
    q.on_stairs=stair_stamp_ns_>0 && std::abs(time_ns-stair_stamp_ns_)<1000000000LL;
    cv::Mat mask;
    if (const auto it=masks_.find(time_ns); it!=masks_.end() && it->second->encoding=="mono8" &&
        it->second->header.frame_id==rgb->header.frame_id &&
        it->second->height==rgb->height && it->second->width==rgb->width) {
      mask=cv_bridge::toCvShare(it->second)->image;
      meters=static_depth_for_fusion(meters,mask);
    }
    q.depth_full_or_lowres_m = meters;
    if (outdoor_) metric_points(gray,meters,mask,cv::Matx33d(camera_info_.k.data()),time_ns,q.keypoints,q.camera_points,q.triangulated);
    (void)covariance_.advance(time_ns, T_odom_base, q.orb_descriptors.rows, max_speed_mps_, jump);
    double step_m = 0.0;
    if (has_prev_loc_odom_) {
      step_m = (prev_loc_odom_.inverse() * T_odom_base).translation().norm();
    }
    prev_loc_odom_ = T_odom_base;
    has_prev_loc_odom_ = true;
    const double dt=(time_ns-previous_query_ns)*1e-9;
    consecutive_jumps_=jump ? consecutive_jumps_+1 : 0;
    if ((dt>0 && step_m/dt > 2*max_speed_mps_) || consecutive_jumps_>=3) degraded_=true;
    q.vio_degraded = degraded_;

    const auto tags = detect_station_tags(gray, cv::Matx33d(camera_info_.k.data()), tag_size_m_);
    // Never refresh an expired alignment via an odometry-only handover.
    const auto region = tracking_ && !localizer_->can_propagate(q)
        ? SubmapSelection{atlas_->active(), true, {}, "Tracking expired before submap transition"}
        : atlas_->select(tags, q.global_descriptor, T_odom_base, cal.T_base_camera, tracking_);
    q.atlas_ambiguous = region.ambiguous;
    q.atlas_seed = region.seed;
    q.registered_station = region.registered_station;
    q.atlas_reason = region.reason;
    const bool switching=!q.vio_degraded && !q.atlas_ambiguous && region.id!=atlas_->active();
    const bool warm=switching && tracking_.has_value();
    if (switching) load_region(region.id);
    // Odometry continuity is not fresh independent evidence. On a warm
    // transition retain the previous strong timestamp until true re-alignment.
    if (warm && !q.registered_station) q.atlas_seed.reset();
    auto dec = localizer_->observe(q);
    if (warm && dec.valid) dec.publish_alignment=true;
    if (dec.valid) {
      if (dec.publish_alignment && published_submap_ != atlas_->active()) publish_verified_region();
      atlas_->confirm_tracking();
      tracking_ = dec.T_map_odom;
    } else {
      tracking_.reset();
    }
    if (!dec.publish_alignment) {
      return;
    }
    relnav_msgs::msg::LocalizationStatus msg;
    msg.header.stamp = rgb->header.stamp;
    msg.header.frame_id = "map";
    msg.last_alignment_stamp = rclcpp::Time(dec.last_alignment_stamp_ns);
    msg.session_id = dec.session_id;
    msg.map_version = dec.map_version;
    // PGO ignores foreign-floor invalid observations. Use the last committed
    // identity to revoke its old transform even when a candidate was rejected.
    msg.floor_id = published_floor_;
    msg.submap_id = published_submap_;
    msg.valid = dec.valid;
    msg.state = static_cast<uint8_t>(dec.state);
    msg.joint_coverage = static_cast<float>(dec.joint_coverage);
    msg.xy_uncertainty_m = static_cast<float>(dec.xy_uncertainty_m);
    msg.reason = dec.reason;
    msg.t_map_odom = tf2::eigenToTransform(dec.T_map_odom).transform;
    pub_alignment_->publish(msg);
    if (!change_evidence_dir_.empty() && dec.valid && dec.state == RelocState::TRACKING) {
      save_change_evidence(q, dec, color->image);
    }
  }

  void save_change_evidence(const LocalizerQueryFrame& query, const LocalizerDecision& decision,
                            const cv::Mat& rgb) {
    namespace fs = std::filesystem;
    const auto directory = fs::path(change_evidence_dir_) / std::to_string(session_id_);
    fs::create_directories(directory);
    const auto base = (directory / std::to_string(query.stamp_ns)).string();
    // Localization may have a dynamic mask but no static labels. Zero means unknown.
    KeyframeStore observation;
    observation.insert(query.stamp_ns, query.T_odom_base, rgb, query.depth_full_or_lowres_m,
                       cv::Mat::zeros(rgb.size(), CV_16UC1));
    const Eigen::Isometry3d pose = decision.T_map_odom * query.T_odom_base;
    std::array<double, 12> transform;
    for (int i = 0; i < 12; ++i) transform[i] = pose.matrix()(i / 4, i % 4);
    const nlohmann::json meta = {{"day", observation_day_utc(query.stamp_ns)}, {"session_id", session_id_},
        {"map_version", decision.map_version}, {"floor_id", decision.floor_id},
        {"stamp_ns", query.stamp_ns}, {"T_map_base", transform},
        {"global_descriptor", query.global_descriptor}};
    observation.frames().front()->write(base + ".cbor");
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(base + ".json.partial");
    out << meta;
    out.close();
    fs::rename(base + ".json.partial", base + ".json");
  }

  static Eigen::Isometry3d parse_camchain_transform(const YAML::Node& node) {
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 4; ++c) T.matrix()(r, c) = node[r][c].as<double>();
    }
    return T;
  }

  void check_extrinsics() {
    if (camchain_path_.empty()) return;
    const Eigen::Isometry3d T_imu_cam0 = parse_camchain_transform(chain_["cam0"]["T_imu_cam"]);
    Eigen::Matrix3d mount_rot =
        Eigen::AngleAxisd(base_imu_pitch_rad_, Eigen::Vector3d::UnitY()).toRotationMatrix();
    if (T_imu_cam0.linear().trace() > 2.0) {
      Eigen::Matrix3d R_flu_rdf;
      R_flu_rdf << 0.0, 0.0, 1.0,
                  -1.0, 0.0, 0.0,
                   0.0, -1.0, 0.0;
      mount_rot = mount_rot * R_flu_rdf;
    }
    Eigen::Isometry3d T_base_imu = Eigen::Isometry3d::Identity();
    T_base_imu.linear() = mount_rot;
    T_base_imu.translation() =
        Eigen::Vector3d(base_imu_xyz_.at(0), base_imu_xyz_.at(1), base_imu_xyz_.at(2));
    const Eigen::Isometry3d expected =
        T_base_imu * T_imu_cam0 * Eigen::Translation3d(-color_offset_, 0.0, 0.0);
    if (!expected.matrix().isApprox(base_T_camera_.matrix(), 1e-5)) {
      const auto delta = expected.inverse() * base_T_camera_;
      RCLCPP_WARN(get_logger(), "Optical TF differs from cam0 plus RGB baseline by %.6f m, %.6f rad",
                  delta.translation().norm(), Eigen::AngleAxisd(delta.linear()).angle());
    }
  }

  void on_rgbd(const Image::ConstSharedPtr& rgb, const Image::ConstSharedPtr& depth) {
    if (degraded_) return;
    ++mapping_exposures_;
    pending_rgbd_.emplace_back(rgb, depth);
    arrivals_.emplace(rclcpp::Time(rgb->header.stamp).nanoseconds(),Clock::now());
    drain_rgbd();
    if (pending_rgbd_.size() > kImageQueue) {
      RCLCPP_WARN(get_logger(), "Missing pose or mask for RGB-D exposure %ld",
                  rclcpp::Time(pending_rgbd_.front().first->header.stamp).nanoseconds());
      arrivals_.erase(rclcpp::Time(pending_rgbd_.front().first->header.stamp).nanoseconds());
      pending_rgbd_.pop_front();
    }
  }

  void drain_rgbd() {
    while (!recent_.empty() && !degraded_ &&
           Clock::now()-recent_.begin()->second.arrived>=std::chrono::milliseconds(150)) {
      // A label publisher can stall independently of the mask publisher.
      const auto& sample=recent_.begin()->second;
      apply_label(recent_.begin()->first,cv_bridge::CvImage(sample.color->header,"mono16",
          cv::Mat::zeros(sample.meters.size(),CV_16U)).toImageMsg());
    }
    while (!pending_rgbd_.empty() && !degraded_) {
      auto [rgb, depth] = pending_rgbd_.front();
      const auto ns = rclcpp::Time(rgb->header.stamp).nanoseconds();
      if (ns > latest_odometry_ns_ || camera_info_.k[0] == 0.0) break;
      const auto mask=masks_.find(ns);
      const bool absent=person_masks_->get_publisher_count()==0;
      const auto arrival=arrivals_.at(ns);
      const bool overdue=Clock::now()-arrival>=std::chrono::milliseconds(150);
      // RGB-D, segmentation and IR can arrive on different executor ticks.
      // Share the existing mask wait budget; never pair neighbouring exposures.
      if (outdoor_ && !stereo_K_.empty() && (mask!=masks_.end() || absent) &&
          (!stereo_[0].count(ns) || !stereo_[1].count(ns)) &&
          Clock::now()-arrival<std::chrono::milliseconds(100)) break;
      if (!absent && !overdue && mask==masks_.end() &&
          (masks_.empty() || masks_.rbegin()->first<ns)) break;
      pending_rgbd_.pop_front();
      if (pending_rgbd_.empty() ||
          rclcpp::Time(pending_rgbd_.front().first->header.stamp).nanoseconds()!=ns)
        arrivals_.erase(ns);
      Image::ConstSharedPtr person;
      if (mask!=masks_.end()) {
        person=mask->second;
        masks_.erase(masks_.begin(),std::next(mask));
        if (person->encoding!="mono8" || person->header.frame_id!=rgb->header.frame_id ||
            person->width!=rgb->width || person->height!=rgb->height) continue;
      } else {
        // A later matching mask normally means this exposure was not sampled
        // by the 10 Hz detector. Only degrade when it is absent or stalled.
        if (!absent && !overdue) continue;
        if (ns-last_fallback_ns_<100000000LL && last_fallback_ns_>0) continue;
        last_fallback_ns_=ns;
        RCLCPP_WARN_THROTTLE(get_logger(),*get_clock(),5000,"Mapping without dynamic exclusions");
      }
      if (rgb->width != depth->width || rgb->height != depth->height ||
          rgb->width != camera_info_.width || rgb->height != camera_info_.height ||
          rgb->header.frame_id != camera_info_.header.frame_id ||
          (rgb->encoding != "rgb8" && rgb->encoding != "bgr8")) {
        throw std::invalid_argument("Expected registered RGB-D and matching optical CameraInfo");
      }
      const auto color = cv_bridge::toCvShare(rgb, "rgb8");
      const auto raw_depth = cv_bridge::toCvShare(depth);
      cv::Mat gray, meters;
      cv::cvtColor(color->image, gray, cv::COLOR_RGB2GRAY);
      if (depth->encoding == "32FC1") meters = raw_depth->image;
      else if (depth->encoding == "16UC1") raw_depth->image.convertTo(meters, CV_32F, 0.001);
      else throw std::invalid_argument("Expected 32FC1 or 16UC1 depth");
      current_person_=person ? cv_bridge::toCvShare(person)->image : cv::Mat::zeros(meters.size(),CV_8U);
      meters=static_depth_for_fusion(meters,current_person_);
      processed_ns_ = ns;
      if (process_frame(gray, rgb->header.stamp, rgb->header.frame_id, meters, color->image)) {
        // Keep the source buffers alive only for asynchronous same-stamp labels.
        recent_[ns] = {color, raw_depth, meters, processed_pose_,arrival};
        if (recent_.size() > kImageQueue) recent_.erase(recent_.begin());
        auto it = early_labels_.find(ns);
        if (it != early_labels_.end()) apply_label(ns, it->second);
        else if (!person || labels_->get_publisher_count()==0) {
          // Unknown semantics do not prevent geometric mapping.
          apply_label(ns,cv_bridge::CvImage(rgb->header,"mono16",cv::Mat::zeros(meters.size(),CV_16U)).toImageMsg());
        }
      }
      early_labels_.erase(early_labels_.begin(), early_labels_.upper_bound(ns));
    }
  }

  void apply_label(int64_t stamp, const Image::ConstSharedPtr& label) {
    auto it = recent_.find(stamp);
    if (it == recent_.end()) return;
    const auto& sample = it->second;
    if (label->encoding != "mono16" || label->width != camera_info_.width ||
        label->height != camera_info_.height || label->header.frame_id != camera_info_.header.frame_id) {
      throw std::invalid_argument("Expected aligned MONO16 labels");
    }
    const auto mask = cv_bridge::toCvShare(label);
    bool publish_online = !map_corrector_ || !map_corrector_->enabled();
    if (!store_.frames().empty()) {
      const auto& back = *store_.frames().back();
      const auto last = back.stamp_ns;
      if (stamp == last) {
        store_.attachLabels(stamp, mask->image);
        publish_online = true;
      } else if (stamp > last && !back.skip_tsdf &&
                 store_.pending_size() < kMaxIntermediatePerKeyframe &&
                 (last_intermediate_ns_ <= 0 ||
                  (stamp - last_intermediate_ns_) * 1e-9 >= 1.0 / mapping_intermediate_rate_hz_)) {
        const Eigen::Isometry3d& ref =
            has_last_mapping_pose_ ? last_mapping_T_odom_base_ : back.odom_T_base;
        const Eigen::Isometry3d delta = ref.inverse() * sample.pose;
        if (delta.translation().norm() >= kMinIntermediateTranslationM ||
            Eigen::AngleAxisd(delta.linear()).angle() >= kMinIntermediateAngleRad) {
          store_.insertMappingFrame(stamp, sample.pose, sample.color->image, sample.meters, mask->image);
          last_intermediate_ns_ = stamp;
          last_mapping_T_odom_base_ = sample.pose;
          has_last_mapping_pose_ = true;
          publish_online = true;
        }
      }
    }
    if (map_corrector_ && map_corrector_->isGlobalActive()) {
      publish_online = false;
    }
    // Hydra receives an exact-stamp triplet; delayed segmentation cannot accidentally
    // integrate the following raw depth (which could contain a moving pedestrian).
    if (publish_online) {
      static_rgb_->publish(*sample.color->toImageMsg());
      static_depth_->publish(*cv_bridge::CvImage(label->header, "32FC1", sample.meters).toImageMsg());
      online_labels_->publish(*label);
    }
    recent_.erase(it);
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
                     const cv::Mat& depth = {}, const cv::Mat& rgb = {}) {
    if (degraded_) return false;
    const int64_t time_ns = rclcpp::Time(exact_stamp).nanoseconds();
    covariance_.discardBefore(time_ns);
    // Query TF at the exact historical camera acquisition timestamp (never TimePointZero)
    Eigen::Isometry3d T_odom_base = Eigen::Isometry3d::Identity();
    try {
      // Stereo odometry and RGB-D share the exposure stamp. Do not race the
      // second delivery of the same pose through the TF listener. Asynchronous
      // VIO still requires interpolation at the camera acquisition time.
      const auto exact = exposure_poses_.find(time_ns);
      if (exact != exposure_poses_.end()) {
        T_odom_base = exact->second;
      } else {
        T_odom_base = tf2::transformToEigen(tf_buffer_.lookupTransform(
            odom_frame_id_, base_frame_id_, rclcpp::Time(exact_stamp),
            rclcpp::Duration::from_seconds(tf_lookup_timeout_s_)));
      }
      exposure_poses_.erase(exposure_poses_.begin(), exposure_poses_.upper_bound(time_ns));
      if (!has_last_keyframe_) {
        base_T_camera_ = tf2::transformToEigen(tf_buffer_.lookupTransform(
            base_frame_id_, frame_id, tf2::TimePointZero));
        check_extrinsics();
      }
    } catch (const tf2::TransformException& ex) {
      RCLCPP_WARN(get_logger(), "No transform at RGB-D stamp %ld: %s", time_ns, ex.what());
      return false;
    }

    ++posed_exposures_;
    processed_pose_ = T_odom_base;
    const auto step = last_keyframe_T_odom_base_.inverse() * T_odom_base;
    const double step_m = has_last_keyframe_ ? step.translation().norm() : 0.0;
    const double step_yaw_rad = has_last_keyframe_ ? std::abs(extract_yaw_rad(step.linear())) : 0.0;
    const bool nominal = force_keyframe_ || !has_last_keyframe_ || step_m >= min_keyframe_translation_m_ ||
                         step_yaw_rad >= min_keyframe_yaw_rad_;
    // Probe returns between ordinary keyframes. A second distinct exposure
    // tests the previous loop independently; never duplicate a stationary pose.
    // Split the normal motion interval in two for cross-frame evidence.
    const bool moved = step_m >= 0.5 * min_keyframe_translation_m_ ||
                       step_yaw_rad >= 0.5 * min_keyframe_yaw_rad_;
    const Eigen::Isometry3d probe_step = last_revisit_T_odom_base_.inverse() * T_odom_base;
    const bool distinct_probe = !has_revisit_probe_ ||
        probe_step.translation().norm() >= 0.25 * min_keyframe_translation_m_ ||
        std::abs(extract_yaw_rad(probe_step.linear())) >= 0.25 * min_keyframe_yaw_rad_;
    const bool revisit = !depth.empty() && moved && distinct_probe && next_pose_id_ >= 8 &&
                         consecutive_loop_frames_ < 2;
    if (!nominal && !revisit) return true;
    const uint64_t keyframe_key = next_pose_id_;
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
    if (plnet_) plnet_->detect(gray_img, keypoints, descriptors);

    relnav_msgs::msg::KeyframeInfo info;
    info.header.stamp = exact_stamp;
    info.header.frame_id = frame_id;
    const double dist = cumulative_dist_m_ + step_m;
    const double yaw = cumulative_yaw_rad_ + step_yaw_rad;
    std::vector<pose_graph_tools_msgs::msg::PoseGraphEdge> loops;
    std::vector<float> global;
    std::vector<cv::Point3f> points;
    std::vector<uint8_t> triangulated;
    if (!depth.empty()) {
      // Compute metric evidence once, before querying loops. Keep stereo
      // provenance separate so ground RGB-D alone cannot create a sparse edge.
      metric_points(gray_img,depth,current_person_,cv::Matx33d(camera_info_.k.data()),
                    time_ns,keypoints,points,triangulated);
      global=extract_global_descriptor(rgb,time_ns);
      loops = find_loop_closures(keyframe_key, exact_stamp, keypoints, descriptors, words,
                                 depth, info, dist, yaw, global, points, triangulated);
    }
    if (!nominal) {
      last_revisit_T_odom_base_ = T_odom_base;
      has_revisit_probe_ = true;
    }
    if (!nominal && loops.empty() && consecutive_loop_frames_ != 1) return true;
    ++next_pose_id_;
    force_keyframe_=false;
    const auto cov = covariance_.advance(time_ns, T_odom_base, descriptors.rows, max_speed_mps_, info.velocity_jump);
    if (!info.velocity_jump) {
      cumulative_dist_m_ = dist;
      cumulative_yaw_rad_ = yaw;
    } else {
      loops.clear();
      info.loop_overlaps.clear();
    }
    consecutive_loop_frames_ = loops.empty() ? 0 : consecutive_loop_frames_ + 1;
    if (info.velocity_jump) {
      ++consecutive_jumps_;
      const double dt=(time_ns-rclcpp::Time(last_keyframe_stamp_).nanoseconds())*1e-9;
      if (!has_last_keyframe_ || (dt>0 && step_m/dt>2*max_speed_mps_) || consecutive_jumps_>=3) {
        degraded_ = true;
      }
    } else {
      consecutive_jumps_ = 0;
    }

    if (!depth.empty()) {
      if (info.velocity_jump) {
        RCLCPP_WARN(get_logger(), "Velocity jump (%.2f m) at key %lu, skipping TSDF", step_m, keyframe_key);
      }
      // Hydra label zero means unknown until the segmentation result arrives.
      store_.insert(time_ns, T_odom_base, rgb, depth, cv::Mat::zeros(depth.size(), CV_16U), info.velocity_jump);
      last_mapping_T_odom_base_ = T_odom_base;
      has_last_mapping_pose_ = true;
      const cv::Matx33d K(camera_info_.k.data());
      auto observations = detect_station_tags(gray_img, K, tag_size_m_);
      if (!observations.empty()) tag_observations_[keyframe_key] = std::move(observations);
      try {
        feature_store_->append(keyframe_key, time_ns, descriptors, std::move(points),
                               global);
      } catch (const std::exception& ex) {
        // Do not advance the PGO key stream with a partial feature archive.
        archive_failed_=degraded_=true;
        RCLCPP_ERROR(get_logger(), "Suspending map input: %s", ex.what());
        return false;
      }
      visual_keyframes_.push_back({keyframe_key, time_ns, time_ns * 1e-9,
                                   cumulative_dist_m_, cumulative_yaw_rad_, words, {}});
      if (salad_) {
        auto& index=visual_keyframes_.back().global;
        float peak=0;
        for(float x:global) peak=std::max(peak,std::abs(x));
        if (peak>0) for(float x:global) index.push_back(int8_t(std::lround(127*x/peak)));
      }
    }
    pub_info_->publish(info);
    publish_pose_graph_increment(keyframe_key, T_odom_base, exact_stamp, loops, cov);
    last_keyframe_T_odom_base_ = T_odom_base;
    last_keyframe_stamp_ = exact_stamp;
    has_last_keyframe_ = true;
    has_revisit_probe_ = false;
    if (degraded_) {
      RCLCPP_ERROR(get_logger(), "Sustained/catastrophic velocity jump (%.2f m, streak=%zu) at key %lu, suspending map input",
                   step_m, consecutive_jumps_, keyframe_key);
      return false;
    }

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
      const DBoW2::BowVector& words, const cv::Mat& depth, relnav_msgs::msg::KeyframeInfo& info,
      double dist, double yaw, const std::vector<float>& global,
      const std::vector<cv::Point3f>& live_points, const std::vector<uint8_t>& triangulated) {
    const double time_s = rclcpp::Time(stamp).seconds();
    const cv::Matx33d K(camera_info_.k.data());
    std::vector<std::pair<double, size_t>> candidates, salad_candidates;
    const double self = visual_keyframes_.empty() ? 0.0 : vocabulary_.score(words, visual_keyframes_.back().words);
    for (size_t i = 0; i < visual_keyframes_.size(); ++i) {
      const auto& previous = visual_keyframes_[i];
      if (key < previous.key + 8 || time_s - previous.time_s < loop_min_time_s_) continue;
      if (dist - previous.cumulative_dist_m < loop_min_separation_m_ &&
          yaw - previous.cumulative_yaw_rad < loop_min_yaw_rad_) {
        continue;
      }
      candidates.emplace_back(vocabulary_.score(words, previous.words), i);
      if (salad_ && previous.global.size()==global.size()) {
        double dot=0, aa=0, bb=0;
        for(size_t j=0;j<global.size();++j) {
          const double x=global[j], y=previous.global[j];
          dot+=x*y;
          aa+=x*x;
          bb+=y*y;
        }
        if (aa*bb>0 && dot>.25*std::sqrt(aa*bb))
          salad_candidates.emplace_back(dot/std::sqrt(aa*bb),i);
      }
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
      RCLCPP_DEBUG(get_logger(), "RGB-D key=%lu best=%.4f second=%.4f self=%.4f candidates=%zu",
                  key, best, second, self, candidates.size());
    }
    std::vector<pose_graph_tools_msgs::msg::PoseGraphEdge> loops;
    // Union the strongest candidates, without applying the BoW-only
    // uniqueness test to SALAD. Dense and cycle verification still apply.
    std::sort(salad_candidates.rbegin(),salad_candidates.rend());
    if (salad_candidates.size()>4) salad_candidates.resize(4);
    for(const auto& item:salad_candidates)
      if (std::none_of(candidates.begin(),candidates.end(),[&](const auto& p){return p.second==item.second;}))
        candidates.push_back(item);
    for (const auto& candidate : candidates) {
      const auto& previous = visual_keyframes_[candidate.second];
      const auto reference = feature_store_->read(previous.key, previous.stamp_ns);
      const auto matches = local_matches(reference->descriptors, descriptors);
      std::vector<cv::Point3f> points;
      std::vector<Eigen::Vector3d> current_points;
      std::vector<cv::Point2f> pixels;
      std::vector<int> reference_indices;
      std::vector<uint8_t> from_stereo;
      for (const auto& match : matches) {
        if (size_t(match.queryIdx)>=reference->points.size() ||
            size_t(match.trainIdx)>=keypoints.size() ||
            size_t(match.trainIdx)>=live_points.size() ||
            size_t(match.trainIdx)>=triangulated.size()) continue;
        const auto& point = reference->points[match.queryIdx];
        const auto& live=live_points[match.trainIdx];
        const auto& pixel=keypoints[match.trainIdx].pt;
        if (match.distance>50 || !std::isfinite(point.x) || !std::isfinite(point.y) ||
            !(point.z>.25f && point.z<=30.f) || !std::isfinite(live.x) || !std::isfinite(live.y) ||
            !(live.z>.25f && live.z<=30.f) || !std::isfinite(pixel.x) || !std::isfinite(pixel.y)) continue;
        reference_indices.push_back(match.queryIdx);
        from_stereo.push_back(triangulated[match.trainIdx]);
        points.push_back(point);
        current_points.emplace_back(live.x,live.y,live.z);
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
      if (solved) inliers=verify_line_inliers(reference->descriptors,reference_indices,
          points,pixels,K,rvec,tvec,inliers,loop_reprojection_px_);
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
      if (!T_current_previous.matrix().allFinite()) continue;
      // One-way PnP admitted large pose errors on repeated wall/floor features.
      // The independent current depth must also reproject to the previous view
      // within the same pixel tolerance; no odometry or truth-pose gate is used.
      const Eigen::Isometry3d T_previous_current = T_current_previous.inverse();
      int reverse_inliers = 0;
      std::vector<LoopCorrespondence> correspondences, stereo_matches;
      for (int row = 0; row < inliers.rows; ++row) {
        const int index = inliers.at<int>(row);
        const Eigen::Vector3d projected = T_previous_current * current_points[index];
        if (projected.z() <= 0.0) continue;
        const auto& observed = points[index];
        const double du = K(0, 0) * (projected.x() / projected.z() - observed.x / observed.z);
        const double dv = K(1, 1) * (projected.y() / projected.z() - observed.y / observed.z);
        if (du * du + dv * dv <= loop_reprojection_px_ * loop_reprojection_px_) {
          ++reverse_inliers;
          correspondences.push_back({{observed.x, observed.y, observed.z}, current_points[index]});
          if (from_stereo[index]) stereo_matches.push_back(correspondences.back());
        }
      }
      if (reverse_inliers < loop_min_inliers_ || reverse_inliers * 2 < static_cast<int>(points.size())) {
        RCLCPP_INFO(get_logger(), "RGB-D rejected %lu -> %lu: reverse depth inliers=%d/%zu",
                    previous.key, key, reverse_inliers, points.size());
        continue;
      }
      auto dense = verify_dense_loop(store_.frames()[previous.key]->depth_m(), depth, K,
                                          T_previous_current, base_T_camera_, correspondences, loop_min_inliers_);
      RCLCPP_INFO(get_logger(), "Dense %lu -> %lu overlap=%.3f conflict=%.3f rmse=%.4f accepted=%d normal=%.5f bilateral=%d joint=%d",
                  previous.key, key, dense.overlap, dense.occlusion, dense.rmse_m, dense.accepted,
                  dense.min_normal_eigenvalue, dense.bilateral_inliers, dense.used_visual_information);
      if (!dense.accepted && outdoor_ && dense.occlusion<.025 &&
          (dense.overlap<.55 || dense.min_normal_eigenvalue<.03)) {
        // Never promote a sparse-only edge to the high-overlap single-frame
        // PGO branch. A zero overlap still needs independent cycle confirmation.
        dense=verify_stereo_loop(K,T_previous_current,base_T_camera_,stereo_matches,
                                 loop_min_inliers_);
        const auto available=std::count(from_stereo.begin(),from_stereo.end(),uint8_t{1});
        if (2*dense.bilateral_inliers<available) continue;
        if (dense.accepted) {
          RCLCPP_INFO(get_logger(),
                      "Stereo loop candidate %lu -> %lu: bilateral=%d/%td, 3D RMSE=%.3f m, awaiting PGO",
                      previous.key,key,dense.bilateral_inliers,available,dense.rmse_m);
        }
      }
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
      RCLCPP_INFO(get_logger(), "Visual loop %lu -> %lu: retrieval=%.3f, PnP inliers=%d/%zu, reverse=%d, relative_translation=%.3f m",
                  previous.key, key, candidate.first, inliers.rows, points.size(), reverse_inliers, relative.translation().norm());
    }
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
  // Either side of the exposure/pose join may arrive first. Retain the
  // same history as the odometry subscription until both sides are ready.
  static constexpr size_t kOdometryQueue = 256;
  static constexpr size_t kImageQueue = 10;
  struct PoseSample {
    cv_bridge::CvImageConstPtr color, depth;
    cv::Mat meters;
    Eigen::Isometry3d pose;
    std::chrono::steady_clock::time_point arrived;
  };
  std::deque<std::pair<Image::ConstSharedPtr, Image::ConstSharedPtr>> pending_rgbd_;
  using Clock=std::chrono::steady_clock;
  using Terrain=relnav_msgs::msg::TerrainStatus;
  LocalizerConfig config_;
  rclcpp::Subscription<Terrain>::SharedPtr terrain_;
  rclcpp::TimerBase::SharedPtr mask_timeout_,stereo_timer_;
  std::map<int64_t,Clock::time_point> arrivals_;
  std::pair<Image::ConstSharedPtr,Image::ConstSharedPtr> pending_loc_;
  Clock::time_point pending_loc_start_;
  int64_t last_fallback_ns_{},stair_stamp_ns_{},first_revalidation_ns_{};
  relnav_msgs::OdometryHealth health_;
  int healthy_count_{};
  bool archive_failed_{},force_keyframe_{};
  std::map<int64_t, PoseSample> recent_;
  std::map<int64_t, Image::ConstSharedPtr> early_labels_, masks_;
  rclcpp::Subscription<Image>::SharedPtr person_masks_;
  rclcpp::Publisher<Image>::SharedPtr static_depth_, static_rgb_;
  std::map<int64_t, Eigen::Isometry3d> exposure_poses_;
  int64_t latest_odometry_ns_{0}, processed_ns_{0};
  Eigen::Isometry3d processed_pose_ = Eigen::Isometry3d::Identity();
  size_t mapping_exposures_{0}, posed_exposures_{0};
  int consecutive_loop_frames_{0};
  message_filters::Subscriber<sensor_msgs::msg::Image> rgb_filter_, depth_filter_;
  std::shared_ptr<message_filters::Synchronizer<LocRgbdPolicy>> rgbd_sync_;
  rclcpp::Subscription<Image>::SharedPtr labels_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr sub_info_;
  sensor_msgs::msg::CameraInfo camera_info_;
  std::vector<VisualKeyframe> visual_keyframes_;
  std::unique_ptr<VisualFeatureStore> feature_store_;
  KeyframeStore store_;
  OdomCovarianceAdapter covariance_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odometry_;
  rclcpp::Publisher<relnav_msgs::msg::KeyframeInfo>::SharedPtr pub_info_;
  Eigen::Isometry3d base_T_camera_;
  YAML::Node chain_;
  std::array<rclcpp::Subscription<Image>::SharedPtr, 2> stereo_sub_;
  std::array<std::map<int64_t, Image::ConstSharedPtr>, 2> stereo_;
  std::vector<double> stereo_K_;
  double baseline_m_{0.0};
  cv::Mat current_person_;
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
  static constexpr double kMinIntermediateTranslationM = 0.06;
  static constexpr double kMinIntermediateAngleRad = 0.0436332313;  // 2.5 deg
  static constexpr size_t kMaxIntermediatePerKeyframe = 16;
  bool has_last_keyframe_{false};
  Eigen::Isometry3d last_keyframe_T_odom_base_{Eigen::Isometry3d::Identity()};
  bool has_last_mapping_pose_{false};
  Eigen::Isometry3d last_mapping_T_odom_base_{Eigen::Isometry3d::Identity()};
  bool has_revisit_probe_{false};
  Eigen::Isometry3d last_revisit_T_odom_base_{Eigen::Isometry3d::Identity()};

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
  int num_orb_features_{500};
  bool localization_mode_{false};
  uint64_t session_id_{0};
  std::string map_package_root_;
  std::string change_evidence_dir_;
  std::string save_map_version_;
  std::string save_floor_id_;
  double mapping_intermediate_rate_hz_{10.0};
  double localization_rate_hz_{4.0};
  int64_t last_intermediate_ns_{0};
  int64_t last_loc_query_ns_{0};
  bool has_prev_loc_odom_{false};
  Eigen::Isometry3d prev_loc_odom_{Eigen::Isometry3d::Identity()};
  bool has_global_net_{false};
  cv::dnn::Net global_desc_net_;
  double tag_size_m_, floor_height_m_, base_imu_pitch_rad_{0};
  bool outdoor_{false};
  std::unique_ptr<SaladTrtExtractor> salad_;
  std::unique_ptr<AirslamPlnetTrt> plnet_;
  SubmapManager::TagsByKey tag_observations_;
  std::string published_submap_, published_floor_, published_version_;
  std::optional<Eigen::Isometry3d> tracking_;
  std::unique_ptr<SubmapManager> atlas_;
  std::unique_ptr<MapLocalizer> localizer_;
  std::shared_ptr<message_filters::Synchronizer<LocRgbdPolicy>> loc_rgbd_sync_;
  rclcpp::Publisher<relnav_msgs::msg::LocalizationStatus>::SharedPtr pub_alignment_;
  rclcpp::Publisher<hydra_msgs::msg::DsgUpdate>::SharedPtr static_dsg_pub_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr publish_pkg_srv_;
};

}  // namespace dsg_reasoner_bridge

RCLCPP_COMPONENTS_REGISTER_NODE(dsg_reasoner_bridge::KeyframeBowComponent)
