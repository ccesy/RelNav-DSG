#include <spark_dsg/dynamic_scene_graph.h>
#include <spark_dsg/node_attributes.h>
#include <spark_dsg/serialization/graph_binary_serialization.h>
#include <tf2/exceptions.h>
#include <tf2_eigen/tf2_eigen.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include <Eigen/Geometry>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <vector>
#include <string>

#include <hydra_msgs/msg/dsg_update.hpp>
#include <relnav_msgs/msg/execution_status.hpp>
#include <relnav_msgs/msg/semantic_goal_constraint.hpp>
#include <relnav_msgs/msg/topo_route.hpp>
#include <relnav_msgs/msg/localization_status.hpp>

#include "topo_planner_exec/places_astar.hpp"
#include "pct_tomogram_planner.hpp"
#include <openssl/sha.h>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace topo_planner_exec {

class TopoPlannerNode final : public rclcpp::Node {
 public:
  using Localization = relnav_msgs::msg::LocalizationStatus;
  using Goal = relnav_msgs::msg::SemanticGoalConstraint;
  using Status = relnav_msgs::msg::ExecutionStatus;
  explicit TopoPlannerNode(const rclcpp::NodeOptions& options)
      : rclcpp::Node("topo_planner_node", options),
        tf_buffer_(this->get_clock()),
        tf_listener_(tf_buffer_) {
    map_frame_id_ = this->declare_parameter<std::string>("map_frame_id", "map");
    odom_frame_id_ = this->declare_parameter<std::string>("odom_frame_id", "odom");
    base_frame_id_ = this->declare_parameter<std::string>("base_frame_id", "base_link");

    const double robot_radius_m =
        this->declare_parameter<double>("robot_radius_m", 0.25);
    footprint_radius_m_ = robot_radius_m;
    base_height_m_ = declare_parameter("base_height_m", 0.319);
    legacy_places_ = declare_parameter("legacy_places_only", false);
    const double preferred_clearance_m =
        this->declare_parameter<double>("preferred_clearance_m", 0.60);
    const double clearance_penalty_weight_m =
        this->declare_parameter<double>("clearance_penalty_weight_m", 0.25);
    loop_replan_translation_m_ =
        this->declare_parameter<double>("loop_replan_translation_m", 0.15);
    loop_replan_yaw_rad_ =
        this->declare_parameter<double>("loop_replan_yaw_rad", 0.08);
    blocked_sphere_radius_m_ =
        this->declare_parameter<double>("blocked_sphere_radius_m", 0.45);
    blocked_ttl_s_ =
        this->declare_parameter<double>("blocked_ttl_s", 300.0);
    map_package_root_ =
        this->declare_parameter<std::string>("map_package_root", "");
    patrol_route_path_ =
        this->declare_parameter<std::string>("patrol_route_path", "");

    astar_ = std::make_unique<PlacesAstar>(
        robot_radius_m, preferred_clearance_m, clearance_penalty_weight_m);

    plan_cb_group_ = this->create_callback_group(
        rclcpp::CallbackGroupType::MutuallyExclusive);

    pub_route_ = this->create_publisher<relnav_msgs::msg::TopoRoute>(
        "/relnav/topo_route", rclcpp::QoS(1).reliable().durability_volatile());
    pub_status_ = this->create_publisher<relnav_msgs::msg::ExecutionStatus>(
        "/relnav/execution_status", rclcpp::QoS(5).reliable());

    rclcpp::SubscriptionOptions dsg_opts;
    dsg_opts.callback_group = plan_cb_group_;
    sub_dsg_ = this->create_subscription<hydra_msgs::msg::DsgUpdate>(
        this->declare_parameter<std::string>("dsg_topic", "/hydra/backend/dsg"),
        rclcpp::QoS(1).reliable().transient_local(),
        [this](hydra_msgs::msg::DsgUpdate::ConstSharedPtr msg) {
          this->on_dsg_update(msg);
        },
        dsg_opts);

    rclcpp::SubscriptionOptions plan_opts;
    plan_opts.callback_group = plan_cb_group_;
    multi_floor_ = declare_parameter("multi_floor",false);
    max_loc_status_age_s_ = declare_parameter("max_loc_status_age_s", 0.5);
    sub_localization_ = create_subscription<Localization>(
        "/relnav/localization_status", rclcpp::QoS(1).reliable().durability_volatile(),
        [this](Localization::ConstSharedPtr msg) {
          if (msg->session_id < localization_.session_id) return;
          // Only a certified stair route can follow a same-session floor
          // handover, and only into its explicitly named destination.
          if (active_goal_ && stair_route_ && msg->valid &&
              msg->session_id == active_goal_->session_id &&
              msg->map_version == active_goal_->map_version &&
              !active_goal_->submap_id.empty() && active_goal_->submap_id == msg->submap_id)
            active_goal_->floor_id = msg->floor_id;
          if (msg->session_id!=localization_.session_id || msg->map_version!=localization_.map_version)
            locked_floor_.clear();
          if (msg->valid && msg->state==Localization::STATE_TRACKING)
            locked_floor_=msg->floor_id;
          localization_ = *msg;
          astar_->bind_session(localization_.session_id, localization_.map_version);
          sync_forbidden_zones(localization_.map_version);
          // DSG and heartbeat use independent DDS writers. While a certified
          // landing is in flight, keep the old route until the snapshots agree.
          if (active_goal_ && awaiting_handover(*active_goal_)) return;
          if (active_goal_ && !authorized(*active_goal_)) {
            reject(*active_goal_, 0, "Localization changed", Status::STATUS_LOCALIZATION_LOST);
          }
        }, plan_opts);
    sub_status_ = create_subscription<relnav_msgs::msg::ExecutionStatus>(
        "/relnav/execution_status", 5,
        [this](relnav_msgs::msg::ExecutionStatus::ConstSharedPtr msg) {
          if (msg->session_id != 0 && msg->session_id == localization_.session_id &&
              msg->map_version == localization_.map_version &&
              (msg->status == Status::STATUS_TOPO_BLOCKED ||
               msg->status == Status::STATUS_TERRAIN_HAZARD) &&
              msg->blocked_edge_from != 0) {
            astar_->bind_session(msg->session_id, msg->map_version);
            const Eigen::Vector3d blk_pt(
                msg->blocked_point_map.x, msg->blocked_point_map.y, msg->blocked_point_map.z);
            if (dsg_snapshot_ && dsg_snapshot_->hasLayer(spark_dsg::DsgLayers::PLACES)) {
              astar_->record_blocked_from_point(
                  dsg_snapshot_->getLayer(spark_dsg::DsgLayers::PLACES),
                  msg->blocked_edge_from, msg->blocked_edge_to,
                  blk_pt, blocked_sphere_radius_m_, now().seconds(), blocked_ttl_s_);
            } else {
              astar_->record_blocked(
                  msg->blocked_edge_from, msg->blocked_edge_to,
                  blk_pt, blocked_sphere_radius_m_, now().seconds(), blocked_ttl_s_);
            }
          }
          if (!active_goal_ || active_goal_->request_id != msg->request_id ||
              active_goal_->session_id != msg->session_id || active_goal_->map_version != msg->map_version) return;
          if (msg->status == Status::STATUS_CANCELING && msg->detail == "Revalidate global route") {
            execute_planning(*active_goal_);
          } else if (msg->status == Status::STATUS_GOAL_REACHED || msg->status == Status::STATUS_SUBGOAL_REACHED ||
                     msg->status == Status::STATUS_SYSTEM_FAULT || msg->status == Status::STATUS_TOPO_BLOCKED ||
                     msg->status == Status::STATUS_REJECTED || msg->status == Status::STATUS_TIMEOUT ||
                     msg->status == Status::STATUS_LOCALIZATION_LOST || msg->status == Status::STATUS_TERRAIN_HAZARD) {
            active_goal_.reset();
          }
        }, plan_opts);
    sub_goal_ = this->create_subscription<relnav_msgs::msg::SemanticGoalConstraint>(
        "/relnav/goal_constraint",
        rclcpp::QoS(5).reliable(),
        [this](relnav_msgs::msg::SemanticGoalConstraint::ConstSharedPtr msg) {
          this->on_goal_constraint(msg);
        },
        plan_opts);
  }

 private:
  static double extract_yaw_rad(const Eigen::Matrix3d& rot) {
    return std::atan2(rot(1, 0), rot(0, 0));
  }

  void on_dsg_update(const hydra_msgs::msg::DsgUpdate::ConstSharedPtr& msg) {
    // Hydra backend always streams full graphs (upstream DsgReceiver rejects incremental updates)
    if (!msg->full_update) {
      RCLCPP_ERROR(this->get_logger(), "Incremental DsgUpdate is not supported by Hydra contract.");
      return;
    }
    // Freshly deserialized graph is never mutated afterwards -> publish directly as immutable snapshot
    std::shared_ptr<const spark_dsg::DynamicSceneGraph> immutable_snap;
    try {
      immutable_snap = spark_dsg::io::binary::readGraph(msg->layer_contents);
    } catch (const std::exception& e) {
      RCLCPP_ERROR(this->get_logger(), "Failed to deserialize DsgUpdate: %s", e.what());
      return;
    }
    auto previous = std::move(dsg_snapshot_);
    dsg_snapshot_ = std::move(immutable_snap);
    // Rebuild lazily on the first goal against each immutable DSG revision.
    // Mapping in manual mode should pay no cost for planning.
    pct_.reset();
    loaded_zones_version_.clear();
    if (active_goal_ && !awaiting_handover(*active_goal_)) execute_planning(*active_goal_, previous.get());
  }

  // Only entries in the immutable DSG snapshot are resident. Never accept
  // a target simply because another floor has a similar name in the atlas.
  std::optional<std::string> destination(const Goal& goal) const {
    if (!dsg_snapshot_) return std::nullopt;
    const auto& meta=dsg_snapshot_->metadata.get();
    const auto& loc=localization_;
    if (!meta.contains("resident_submaps")) {
      if (goal.floor_id!=loc.floor_id || (!goal.submap_id.empty() && goal.submap_id!=loc.submap_id &&
          goal.submap_id!=loc.floor_id)) return std::nullopt;
      return loc.submap_id;
    }
    if (meta.at("active_submap")!=loc.submap_id || meta.at("map_version")!=loc.map_version)
      return std::nullopt;
    for (const auto& region:meta.at("resident_submaps")) {
      const auto target=region.at("id").get<std::string>();
      if (region.at("outdoor").get<bool>()) {
        const auto& p=goal.goal_pose_map.position;
        if (!(std::abs(p.x)<1e5 && std::abs(p.y)<1e5)) return std::nullopt;
        const auto tile="outdoor_tile_"+std::to_string(int(std::floor(p.x/34.)))+"_"+
                        std::to_string(int(std::floor(p.y/34.)));
        if (tile!=target || (goal.submap_id!=loc.floor_id && !goal.submap_id.empty() &&
            goal.submap_id!=target && goal.submap_id!=loc.submap_id)) continue;
      } else if (!goal.submap_id.empty() && goal.submap_id!=target) continue;
      if (!region.at("outdoor").get<bool>() && goal.submap_id.empty() && goal.floor_id==loc.floor_id && target!=loc.submap_id) continue;
      if (goal.floor_id!=region.at("floor") &&
          (goal.floor_id!=loc.floor_id || goal.submap_id.empty())) continue;
      if (!region.at("outdoor").get<bool>() && goal.floor_id==loc.floor_id && region.at("floor")!=loc.floor_id &&
          legacy_places_) continue;
      // Guard against a nominal F2 request carrying a ground-floor Z.
      if (!region.at("outdoor").get<bool>() && meta.at("resident_submaps").size()>1 &&
          std::abs(goal.goal_pose_map.position.z-region.at("z").get<double>())>region.value("half_height",1.5)) continue;
      return target;
    }
    return std::nullopt;
  }

  bool load_packed(PctTomogramPlanner& planner) const {
    const auto& meta=dsg_snapshot_->metadata.get();
    if (map_package_root_.empty() || !meta.contains("resident_submaps")) return false;
    namespace fs=std::filesystem;
    const auto root=fs::canonical(map_package_root_);
    const auto base=fs::exists(root/"manifest.json") ? root.parent_path().parent_path() : root;
    std::vector<float> rows;
    for (const auto& region:meta.at("resident_submaps")) {
      if (!region.contains("tomogram_sha256")) return false;
      const auto dir=fs::canonical(region.at("path").get<std::string>());
      auto relative=dir.lexically_relative(base);
      if (relative.empty() || *relative.begin()=="..") throw std::runtime_error("Outside atlas root");
      std::ifstream in(dir/"tomogram.f32le",std::ios::binary);
      const std::string bytes{std::istreambuf_iterator<char>(in),{}};
      if (bytes.empty() || bytes.size()%28) throw std::runtime_error("Invalid packed PCT length");
      unsigned char digest[SHA256_DIGEST_LENGTH];
      SHA256(reinterpret_cast<const unsigned char*>(bytes.data()),bytes.size(),digest);
      std::ostringstream hex;
      for (auto byte:digest) hex << std::hex << std::setw(2) << std::setfill('0') << unsigned(byte);
      if (region.at("tomogram_sha256")!=hex.str()) throw std::runtime_error("Packed PCT digest mismatch");
      const size_t offset=rows.size();
      rows.resize(offset+bytes.size()/sizeof(float));
      std::memcpy(rows.data()+offset,bytes.data(),bytes.size());
    }
    planner.load_packed(rows,footprint_radius_m_);
    return true;
  }

  bool awaiting_handover(const Goal& goal) const {
    if (!dsg_snapshot_ || !localization_.valid || goal.session_id != localization_.session_id ||
        goal.map_version != localization_.map_version || goal.submap_id.empty()) return false;
    const auto& meta=dsg_snapshot_->metadata.get();
    if (!meta.contains("active_submap") || meta.at("active_submap")==localization_.submap_id)
      return false;
    return meta.at("active_submap")==goal.submap_id || localization_.submap_id==goal.submap_id;
  }

  bool authorized(const Goal& goal) const {
    return goal.session_id != 0 && localization_.valid && goal.session_id == localization_.session_id &&
           goal.map_version == localization_.map_version && destination(goal).has_value() &&
           (now() - localization_.header.stamp).seconds() <= max_loc_status_age_s_;
  }

  relnav_msgs::msg::TopoRoute route_for(const Goal& goal) {
    relnav_msgs::msg::TopoRoute route;
    route.header.stamp = now();
    route.header.frame_id = map_frame_id_;
    route.session_id = goal.session_id;
    route.map_version = goal.map_version;
    route.floor_id = localization_.floor_id;
    route.submap_id = goal.submap_id;
    route.request_id = goal.request_id;
    route.action_type = goal.action_type;
    return route;
  }

  void sync_forbidden_zones(const std::string& map_version) {
    if (map_version.empty() || map_version == loaded_zones_version_) {
      return;
    }
    loaded_zones_version_ = map_version;
    std::vector<BlockedSphere> zones;
    auto append_zones_from_json = [&](const std::filesystem::path& p) {
      if (!std::filesystem::is_regular_file(p)) return;
      try {
        std::ifstream in(p);
        const auto doc = nlohmann::json::parse(in);
        if (doc.contains("map_version") && doc["map_version"].is_string() &&
            doc["map_version"].get<std::string>() != map_version) {
          return;
        }
        if (!doc.contains("forbidden_zones") || !doc["forbidden_zones"].is_array()) return;
        for (const auto& z : doc["forbidden_zones"]) {
          if (!z.contains("center_map_m") || !z["center_map_m"].is_array() ||
              z["center_map_m"].size() != 3) {
            continue;
          }
          BlockedSphere s;
          s.center_map_m = Eigen::Vector3d(z["center_map_m"][0].get<double>(),
                                           z["center_map_m"][1].get<double>(),
                                           z["center_map_m"][2].get<double>());
          s.radius_m = z.value("radius_m", 0.5);
          s.expire_time_s = 0.0;
          zones.push_back(s);
        }
      } catch (const std::exception& ex) {
        RCLCPP_WARN(get_logger(), "Failed reading forbidden_zones from %s: %s",
                    p.string().c_str(), ex.what());
      }
    };
    if (!map_package_root_.empty()) {
      const std::filesystem::path root(map_package_root_);
      append_zones_from_json(root / "navigation_meta.json");
      append_zones_from_json(root / "versions" / map_version / "navigation_meta.json");
      append_zones_from_json(root / map_version / "navigation_meta.json");
    }
    if (dsg_snapshot_ && !map_package_root_.empty()) {
      const auto& meta=dsg_snapshot_->metadata.get();
      if (meta.contains("resident_submaps") && meta.at("map_version")==map_version)
        for (const auto& region:meta.at("resident_submaps"))
          append_zones_from_json(std::filesystem::path(region.at("path").get<std::string>())/"navigation_meta.json");
    }
    if (!patrol_route_path_.empty()) {
      append_zones_from_json(std::filesystem::path(patrol_route_path_));
    }
    astar_->set_forbidden_zones(std::move(zones));
  }

  void on_goal_constraint(const Goal::ConstSharedPtr& msg) {
    // FollowTrajectory already lives in odom and goes directly to the bridge.
    if (msg->action_type == Goal::ACTION_FOLLOW_TARGET) return;
    // [P0-2] Emergency / operator STOP and CLARIFY take priority unless explicitly from an older session.
    if (msg->action_type == Goal::ACTION_STOP || msg->action_type == Goal::ACTION_CLARIFY) {
      if (msg->session_id != 0 && localization_.session_id != 0 &&
          msg->session_id < localization_.session_id) {
        reject(*msg, 0, "Stale session stop rejected", Status::STATUS_REJECTED);
        return;
      }
      active_goal_.reset();
      has_last_plan_tf_ = false;
      auto route = route_for(*msg);
      if (route.session_id == 0) {
        route.session_id = localization_.session_id;
        route.map_version = localization_.map_version;
        route.floor_id = localization_.floor_id;
      }
      pub_route_->publish(route);
      return;
    }
    if (!msg->session_id || msg->session_id != localization_.session_id ||
        msg->map_version != localization_.map_version ||
        (msg->action_type == Goal::ACTION_DISAMBIGUATE_ODOM ? msg->floor_id != localization_.floor_id :
         !destination(*msg).has_value())) {
      reject(*msg, 0, "Goal session, map or floor mismatch", Status::STATUS_REJECTED);
      return;
    }
    if (msg->action_type == Goal::ACTION_DISAMBIGUATE_ODOM) {
      if ((multi_floor_ && (locked_floor_.empty() || locked_floor_!=localization_.floor_id)) ||
          localization_.state != Localization::STATE_AMBIGUOUS ||
          (now() - localization_.header.stamp).seconds() > max_loc_status_age_s_) {
        reject(*msg, 0, "Odom disambiguation requires live STATE_AMBIGUOUS", Status::STATUS_REJECTED);
        return;
      }
      active_goal_.reset();
      has_last_plan_tf_ = false;
      auto route = route_for(*msg);
      route.header.frame_id = odom_frame_id_;
      route.final_goal_pose_map = msg->goal_pose_map;
      geometry_msgs::msg::Point marker;
      marker.x = msg->goal_pose_map.position.x;
      marker.y = msg->goal_pose_map.position.y;
      route.waypoints_map.push_back(marker);
      pub_route_->publish(route);
      return;
    }

    stair_route_ = false;
    active_goal_ = *msg;
    active_goal_->submap_id = *destination(*msg);
    // IDs are local to one DSG snapshot, including object anchors.
    active_goal_->target_place_id = 0;
    active_goal_->anchor_object_ids.clear();
    execute_planning(*active_goal_);
  }

  bool lookup_transform_isometry(const std::string& target_frame,
                                 const std::string& source_frame,
                                 Eigen::Isometry3d& T_target_source) {
    try {
      const auto tf_msg = tf_buffer_.lookupTransform(
          target_frame, source_frame, tf2::TimePointZero);
      T_target_source = tf2::transformToEigen(tf_msg);
      return true;
    } catch (const tf2::TransformException& ex) {
      RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
                           "TF lookup %s <- %s failed: %s",
                           target_frame.c_str(), source_frame.c_str(), ex.what());
      return false;
    }
  }

  void reject(const Goal& goal, uint64_t nearest_place_id, const std::string& reason,
              uint8_t code = Status::STATUS_TOPO_BLOCKED) {
    Status st;
    st.header.stamp = now();
    st.header.frame_id = map_frame_id_;
    st.request_id = goal.request_id;
    st.session_id = goal.session_id;
    st.map_version = goal.map_version;
    st.status = code;
    st.current_nearest_place_id = nearest_place_id;
    st.detail = reason;
    if (code != Status::STATUS_REJECTED) {
      pub_route_->publish(route_for(goal));
      active_goal_.reset();
    }
    pub_status_->publish(st);
  }

  void plan_supported(const Goal& goal, const Eigen::Vector3d& start,
                      const Eigen::Vector3d& anchor, bool replan) {
    const auto mesh = dsg_snapshot_->mesh();
    if (!mesh || mesh->numFaces() == 0) {
      reject(goal, 0, "PCT requires a mesh with observed support");
      return;
    }
    if (!pct_) {
      try {
        auto next = std::make_unique<PctTomogramPlanner>();
        if (!load_packed(*next)) next->rebuild(*mesh, footprint_radius_m_);
        pct_ = std::move(next);
      } catch (const std::exception& e) {
        reject(goal, 0, std::string("Invalid PCT mesh: ") + e.what());
        return;
      }
    }
    auto path = pct_->plan(start, anchor, base_height_m_, [this](const auto& a, const auto& b) {
      return astar_->segment_blocked(a, b);
    });
    if (path.empty() || std::abs(path.back().base.z()-anchor.z())>.35) {
      reject(goal, 0, "No continuous supported PCT route, clearance or stair geometry failed");
      return;  // Never bypass a rejected mesh edge via a GVD shortcut.
    }
    auto route = route_for(goal);
    route.final_goal_pose_map = goal.goal_pose_map;
    Eigen::Vector3d prev = start;
    for (const auto& wp : path) {
      geometry_msgs::msg::Point point;
      point.x = wp.base.x();
      point.y = wp.base.y();
      point.z = wp.base.z();
      route.waypoints_map.push_back(point);
      route.stair_segments.push_back(wp.stair);
      route.allow_stair_traversal |= wp.stair;
      route.clearance_radii_m.push_back(footprint_radius_m_);
      route.total_length_m += (wp.base-prev).norm();
      prev = wp.base;
      // Preserve real PLACES identifiers only as blockage/diagnostic hints.
      uint64_t place = 0;
      double best = std::numeric_limits<double>::infinity();
      if (dsg_snapshot_->hasLayer(spark_dsg::DsgLayers::PLACES)) {
        for (const auto& [id, node] : dsg_snapshot_->getLayer(spark_dsg::DsgLayers::PLACES).nodes()) {
          if (!node) continue;
          const double d = (node->attributes().position - wp.base).squaredNorm();
          if (d < best) { best = d; place = id; }
        }
      }
      route.waypoint_raw_indices.push_back(route.raw_place_node_ids.size());
      route.raw_place_node_ids.push_back(place);
      route.place_node_ids.push_back(place);
    }
    route.floor_id=localization_.floor_id;
    const auto& meta=dsg_snapshot_->metadata.get();
    if (meta.contains("resident_submaps")) {
      for (const auto& region:meta.at("resident_submaps")) {
        if (region.at("id")!=route.submap_id) continue;
        if (region.at("floor")!=route.floor_id && !route.allow_stair_traversal) {
          reject(goal,0,"Different floor requires a verified stair route");
          return;
        }
      }
    }
    // Never append an unchecked final 3-D segment to a semantic landmark.
    route.final_goal_pose_map.position = route.waypoints_map.back();
    if (replan && stair_route_ == route.allow_stair_traversal && last_route_.size() == path.size() &&
        std::equal(path.begin(), path.end(), last_route_.begin(),
                   [](const auto& a, const auto& b){ return a.base.isApprox(b); })) return;
    stair_route_ = route.allow_stair_traversal;
    last_route_.clear();
    for (const auto& wp : path) last_route_.push_back(wp.base);
    pub_route_->publish(route);
  }

  void execute_planning(const relnav_msgs::msg::SemanticGoalConstraint& goal,
                        const spark_dsg::DynamicSceneGraph* previous = nullptr) {
    if (!authorized(goal)) {
      reject(goal, 0, "Localization unavailable or expired", Status::STATUS_LOCALIZATION_LOST);
      return;
    }
    const auto& snap = dsg_snapshot_;
    if (!snap || (legacy_places_ && !snap->hasLayer(spark_dsg::DsgLayers::PLACES))) {
      reject(goal, 0, "DSG PLACES layer unavailable (Fail-Fast).");
      return;
    }

    Eigen::Isometry3d T_map_base = Eigen::Isometry3d::Identity();
    if (!lookup_transform_isometry(map_frame_id_, base_frame_id_, T_map_base)) {
      reject(goal, 0, "TF T_map_base unavailable", Status::STATUS_LOCALIZATION_LOST);
      return;
    }

    astar_->bind_session(goal.session_id, goal.map_version);
    sync_forbidden_zones(goal.map_version);
    astar_->prune_expired(now().seconds());
    if (!legacy_places_) {
      const auto& p = goal.goal_pose_map.position;
      plan_supported(goal, T_map_base.translation(), Eigen::Vector3d(p.x,p.y,p.z), previous != nullptr);
      return;
    }
    const auto& places_layer = snap->getLayer(spark_dsg::DsgLayers::PLACES);
    const auto nearest_opt =
        astar_->find_nearest_valid_place(places_layer, T_map_base.translation());
    const uint64_t nearest_id = nearest_opt.value_or(0ULL);

    if (!nearest_opt) {
      reject(goal, 0, "No traversable Place near the robot.");
      return;
    }
    const auto& p = goal.goal_pose_map.position;
    const Eigen::Vector3d anchor(p.x, p.y, p.z);
    const auto target = astar_->nearest_reachable_place(places_layer, nearest_id, anchor);
    if (!target) {
      reject(goal, nearest_id, "No reachable Place covers the goal in the current DSG.");
      return;
    }
    const PlannedTopoPath planned =
        astar_->plan_route(places_layer, T_map_base.translation(), *target, anchor);
    if (!planned.success || planned.waypoints.empty()) {
      reject(goal, nearest_id, planned.failure_reason);
      return;
    }

    Eigen::Isometry3d T_map_odom = Eigen::Isometry3d::Identity();
    if (lookup_transform_isometry(map_frame_id_, odom_frame_id_, T_map_odom)) {
      const auto delta = last_plan_T_map_odom_.inverse() * T_map_odom;
      if (previous && has_last_plan_tf_ && delta.translation().norm() < loop_replan_translation_m_ &&
          std::abs(extract_yaw_rad(delta.linear())) < loop_replan_yaw_rad_ &&
          planned.waypoints.size() == last_route_.size() &&
          std::equal(planned.waypoints.begin(), planned.waypoints.end(), last_route_.begin(),
                     [previous](const PlannedWaypoint& wp, const Eigen::Vector3d& point) {
                       // A rebuild can assign a different ID to the same physical position.
                       const auto* prior = previous->findNode(wp.place_id);
                       return prior && prior->attributes().position.isApprox(point) &&
                              wp.position_map_m.isApprox(point);
                     })) return;
      last_plan_T_map_odom_ = T_map_odom;
      has_last_plan_tf_ = true;
    }

    auto route_msg = route_for(goal);
    route_msg.raw_place_node_ids = planned.raw_place_ids;
    route_msg.waypoint_raw_indices = planned.waypoint_raw_indices;
    route_msg.final_goal_pose_map = goal.goal_pose_map;
    route_msg.total_length_m = static_cast<float>(planned.total_length_m);

    route_msg.place_node_ids.reserve(planned.waypoints.size());
    route_msg.waypoints_map.reserve(planned.waypoints.size());
    route_msg.clearance_radii_m.reserve(planned.waypoints.size());

    last_route_.clear();
    for (const auto& wp : planned.waypoints) {
      last_route_.push_back(wp.position_map_m);
      route_msg.place_node_ids.push_back(wp.place_id);
      geometry_msgs::msg::Point pt;
      pt.x = wp.position_map_m.x();
      pt.y = wp.position_map_m.y();
      pt.z = wp.position_map_m.z();
      route_msg.waypoints_map.push_back(pt);
      route_msg.clearance_radii_m.push_back(static_cast<float>(wp.clearance_radius_m));
    }

    pub_route_->publish(route_msg);
  }

  std::string map_frame_id_;
  std::string odom_frame_id_;
  std::string base_frame_id_;
  double loop_replan_translation_m_{0.15};
  double loop_replan_yaw_rad_{0.08};
  double blocked_sphere_radius_m_{0.45};
  double blocked_ttl_s_{300.0};
  std::string map_package_root_;
  std::string patrol_route_path_;
  std::string loaded_zones_version_;

  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;

  std::unique_ptr<PlacesAstar> astar_;
  std::unique_ptr<PctTomogramPlanner> pct_;
  double footprint_radius_m_, base_height_m_;
  bool multi_floor_{false};
  std::string locked_floor_;
  bool legacy_places_, stair_route_{false};


  // DSG, goals and status are serialized by plan_cb_group_.
  std::vector<Eigen::Vector3d> last_route_;
  std::shared_ptr<const spark_dsg::DynamicSceneGraph> dsg_snapshot_;

  Localization localization_;
  double max_loc_status_age_s_;
  rclcpp::Subscription<Localization>::SharedPtr sub_localization_;
  std::optional<Goal> active_goal_;
  Eigen::Isometry3d last_plan_T_map_odom_{Eigen::Isometry3d::Identity()};
  bool has_last_plan_tf_{false};

  rclcpp::Subscription<relnav_msgs::msg::ExecutionStatus>::SharedPtr sub_status_;
  rclcpp::CallbackGroup::SharedPtr plan_cb_group_;

  rclcpp::Subscription<hydra_msgs::msg::DsgUpdate>::SharedPtr sub_dsg_;
  rclcpp::Subscription<relnav_msgs::msg::SemanticGoalConstraint>::SharedPtr sub_goal_;
  rclcpp::Publisher<relnav_msgs::msg::TopoRoute>::SharedPtr pub_route_;
  rclcpp::Publisher<relnav_msgs::msg::ExecutionStatus>::SharedPtr pub_status_;
};

}  // namespace topo_planner_exec

RCLCPP_COMPONENTS_REGISTER_NODE(topo_planner_exec::TopoPlannerNode)
