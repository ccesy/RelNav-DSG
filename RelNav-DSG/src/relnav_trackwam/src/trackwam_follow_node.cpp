#include "trackwam_trt_engine.hpp"
#include "reid_tracker.hpp"
#include <relnav_msgs/srv/follow_event.hpp>
#include <relnav_msgs/msg/localization_status.hpp>
#include <opencv2/aruco.hpp>
#include <opencv2/imgcodecs.hpp>
#include <openssl/sha.h>
#include <nlohmann/json.hpp>
#include <filesystem>
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#include <system_error>
#include <iomanip>
#include <sstream>

#include <cv_bridge/cv_bridge.h>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <relnav_msgs/msg/follow_trajectory.hpp>
#include <relnav_msgs/msg/semantic_goal_constraint.hpp>
#include <relnav_msgs/srv/bind_follow_target.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

namespace relnav_trackwam {
using namespace std::chrono_literals;
using Image = sensor_msgs::msg::Image;
using Boxes = sensor_msgs::msg::PointCloud;
using Info = sensor_msgs::msg::CameraInfo;
using Badge = geometry_msgs::msg::PointStamped;
using Bind = relnav_msgs::srv::BindFollowTarget;
using Event = relnav_msgs::srv::FollowEvent;
using Loc = relnav_msgs::msg::LocalizationStatus;
using Json = nlohmann::json;
namespace fs = std::filesystem;
using Trigger = std_srvs::srv::Trigger;
using Goal = relnav_msgs::msg::SemanticGoalConstraint;
using Trajectory = relnav_msgs::msg::FollowTrajectory;

namespace {
template <class Msg>
int64_t stamp(const Msg& msg) {
  return rclcpp::Time(msg->header.stamp).nanoseconds();
}

template <class Msg>
void remember(std::deque<Msg>& queue, Msg message) {
  if (!queue.empty() && stamp(queue.back()) >= stamp(message)) queue.clear();
  if (queue.size() >= 10) queue.pop_front();
  queue.push_back(std::move(message));
}

struct Detections {
  int64_t time;
  cv::Mat people;
  std::vector<cv::Rect> boxes;
  std::vector<float> scores;
};
}  // namespace

// All callbacks share the default mutually exclusive group. Only the TF listener
// runs independently. Never publish body velocity from a prediction callback.
class TrackWamFollowNode final : public rclcpp::Node {
 public:
  explicit TrackWamFollowNode(const rclcpp::NodeOptions& options)
      : Node("trackwam_follow_node", options), tf_(get_clock()), listener_(tf_) {
    const auto mode = declare_parameter<std::string>("follow_mode", "rgb");
    if (mode != "rgb" && mode != "uwb") throw std::invalid_argument("Invalid follow_mode");
    uwb_enabled_ = mode == "uwb";
    backend_ = declare_parameter<std::string>("follow_backend", "wam");
    if (backend_!="wam" && backend_!="modular") throw std::invalid_argument("Invalid follow_backend");
    evidence_root_ = declare_parameter<std::string>("follow_evidence_dir", ".runtime/follow");
    guide_.horizon_s = declare_parameter("follow_horizon_s", 1.2);
    guide_.speed_mps = declare_parameter("follow_speed_mps", .8);
    base_height_m_ = declare_parameter("base_height_m", .319);
    if (!(guide_.horizon_s>=1. && guide_.horizon_s<=1.5 && guide_.speed_mps>0 &&
          std::isfinite(guide_.speed_mps) && base_height_m_>0 && std::isfinite(base_height_m_)))
      throw std::invalid_argument("Invalid follow lookahead, speed or body height");
    standoff_ = declare_parameter("standoff_m", 1.5);
    if (!std::isfinite(standoff_) || standoff_ < .75)
      throw std::invalid_argument("standoff_m must be at least 0.75 m");
    const auto dino_path = declare_parameter<std::string>("dino_engine_path", "");
    const auto policy_path = declare_parameter<std::string>("trackwam_engine_path", "");
    try {
      dino_ = relnav_vision::shared_dino_engine(dino_path);
      if (backend_ == "wam") policy_ = std::make_unique<TrackWamTrtEngine>(policy_path);
    } catch (const std::exception& error) {
      RCLCPP_ERROR(get_logger(), "Binding disabled, model load failed: %s", error.what());
    }
    goals_ = create_publisher<Goal>("/relnav/goal_constraint", 1);
    paths_ = create_publisher<Trajectory>("/relnav/follow_trajectory", 1);
    // Relay and detector publish reliable ROS images. Avoid BestEffort loss
    // of large fragmented RGB frames while keeping the backlog bounded.
    const auto qos = rclcpp::QoS(2).reliable();
    depths_sub_ = create_subscription<Image>("/perception/synced_depth", qos,
        [this](Image::ConstSharedPtr m) { remember(depths_, m); });
    loc_sub_ = create_subscription<Loc>("/relnav/localization_status", 1,
        [this](Loc::ConstSharedPtr m) { loc_=m; });
    rgb_sub_ = create_subscription<Image>("/perception/synced_rgb", qos,
        [this](Image::ConstSharedPtr m) { remember(frames_, m); });
    mask_sub_ = create_subscription<Image>("/perception/dynamic_person_mask", qos,
        [this](Image::ConstSharedPtr m) { remember(masks_, m); });
    boxes_sub_ = create_subscription<Boxes>("/perception/person_boxes", qos,
        [this](Boxes::ConstSharedPtr m) { remember(boxes_, m); });
    info_sub_ = create_subscription<Info>(declare_parameter<std::string>(
        "camera_info_topic", "/camera/color/camera_info"), rclcpp::SensorDataQoS(),
        [this](Info::ConstSharedPtr m) { intrinsics_ = m; });
    bind_ = create_service<Bind>("/relnav/bind_follow_target",
        [this](Bind::Request::SharedPtr req, Bind::Response::SharedPtr response) {
          try {
            bind(*req);
            response->success = true;
            response->message = "Bound. Waiting for unique visual confirmation";
          } catch (const std::exception& error) {
            response->success = false;
            response->message = error.what();
          }
        });
    release_ = create_service<Trigger>("/relnav/unbind_follow_target",
        [this](Trigger::Request::SharedPtr, Trigger::Response::SharedPtr response) {
          response->success = clear_session();
          if (!response->success) response->message="Unbound but evidence summary could not be synced";
        });
    scan_ = create_service<Event>("~/bind_follow_scan",
        [this](Event::Request::SharedPtr req, Event::Response::SharedPtr resp) {
          try {
            // The operator-provided scan carries an opaque alias, never a file path.
            auto ticket=Json::parse(req->label);
            if (!ticket.at("session_id").is_number_unsigned()) throw std::invalid_argument("Invalid scan session");
            Bind::Request request;
            request.session_id=ticket.at("session_id").get<uint64_t>();
            auto alias=ticket.at("subject").get<std::string>();
            if (alias.empty() || alias.size()>128) throw std::invalid_argument("Invalid scan alias");
            bind(request, alias, ticket.value("tag_id",-1));
            resp->success=true;
            resp->message="Scan associated with unique current detection";
          } catch (const std::exception& e) { resp->message=e.what(); }
        });
    mark_ = create_service<Event>("~/mark_follow_event",
        [this](Event::Request::SharedPtr req, Event::Response::SharedPtr resp) {
          try {
            if (req->label.empty() || req->label.size()>256) throw std::invalid_argument("Invalid event label");
            resp->message=record(req->label,false);
            resp->success=true;
          } catch (const std::exception& e) { resp->message=e.what(); }
        });
    capture_ = create_service<Trigger>("~/capture_follow_photo",
        [this](Trigger::Request::SharedPtr,Trigger::Response::SharedPtr resp) {
          try {
            resp->message=record("photo",true);
            resp->success=true;
          } catch (const std::exception& e) { resp->message=e.what(); }
        });
    for (bool pause:{false,true}) {
      auto cb=[this,pause](Trigger::Request::SharedPtr,Trigger::Response::SharedPtr resp) {
        if (!session_) { resp->message="Not bound"; return; }
        if (paused_==pause) {
          resp->success=true;
          resp->message="Already in requested state";
          return;
        }
        paused_=pause;
        if (pause) stop();
        else { gate_.halt(); history_.clear(); modular_.reset(); announce(); }
        resp->success=true;
        resp->message=pause ? "Paused" : "Resumed, awaiting confirmation";
      };
      auto& service=pause ? pause_ : resume_;
      service=create_service<Trigger>(pause ? "~/pause_follow" : "~/resume_follow",cb);
    }
    tick_ = create_wall_timer(10ms, [this]() { process(); });
  }

 private:
  static void sync_fd(int fd) {
    while (::fsync(fd)!=0) {
      if (errno==EINTR) continue;
      throw std::system_error(errno,std::generic_category(),"Cannot sync follow evidence");
    }
  }

  static void sync_directory(const fs::path& directory) {
    const int fd=::open(directory.c_str(),O_RDONLY|O_DIRECTORY|O_CLOEXEC);
    if (fd<0) throw std::system_error(errno,std::generic_category(),"Open evidence directory");
    try { sync_fd(fd); }
    catch (...) { ::close(fd); throw; }
    ::close(fd);
  }

  static void atomic_write(const fs::path& path, const std::string& data) {
    // Both the bytes and the directory entry must reach persistent storage
    // before a successful photo, event or summary is reported to the caller.
    auto tmp=path.string()+".tmp.XXXXXX";
    int fd=::mkstemp(tmp.data());
    if (fd<0) throw std::system_error(errno,std::generic_category(),"Create evidence file");
    try {
      for (size_t offset=0;offset<data.size();) {
        const auto written=::write(fd,data.data()+offset,data.size()-offset);
        if (written<0 && errno==EINTR) continue;
        if (written<=0) throw std::system_error(written<0 ? errno : EIO,std::generic_category(),"Write evidence");
        offset+=size_t(written);
      }
      sync_fd(fd);
      const int closed=::close(fd);
      fd=-1;
      if (closed!=0) throw std::system_error(errno,std::generic_category(),"Close evidence");
      fs::rename(tmp,path);
      sync_directory(path.parent_path());
    } catch (...) {
      if (fd>=0) ::close(fd);
      ::unlink(tmp.c_str());
      throw;
    }
  }

  geometry_msgs::msg::TransformStamped evidence_tf(const std::string& frame,
                                                    const rclcpp::Time& exposure) {
    try {
      return tf_.lookupTransform(frame,"base_link",exposure,rclcpp::Duration::from_seconds(.05));
    } catch (const tf2::TransformException&) {
      // Only metadata may use this fallback. A stale pose must never enter
      // the motion estimator, nor be recorded as an exact exposure-time pose.
      const auto latest=tf_.lookupTransform(frame,"base_link",tf2::TimePointZero);
      if (std::abs((rclcpp::Time(latest.header.stamp)-exposure).nanoseconds())>100'000'000)
        throw;
      return latest;
    }
  }

  static Json pose_json(const geometry_msgs::msg::Transform& p) {
    const auto& t=p.translation;
    const auto& q=p.rotation;
    return {{"xyz_m",{t.x,t.y,t.z}},{"xyzw",{q.x,q.y,q.z,q.w}}};
  }

  std::string record(const std::string& label,bool photo) {
    if (!session_ || !last_observed_) throw std::runtime_error("No confirmed observation");
    const auto ns=stamp(last_observed_);
    const auto age=now().nanoseconds()-ns;
    if (age<0 || age>300'000'000 || paused_) throw std::runtime_error("No fresh stable identity");
    const rclcpp::Time exposure(last_observed_->header.stamp);
    const auto odom=evidence_tf("odom",exposure);
    Json data={{"session_id",session_},{"subject",subject_},{"stamp_ns",ns},{"label",label},
      {"identity_confidence",gate_.confidence()},{"backend",backend_},{"map",nullptr},
      {"odom",pose_json(odom.transform)},{"odom_tf_stamp_ns",rclcpp::Time(odom.header.stamp).nanoseconds()}};
    if (loc_ && loc_->valid && loc_->state==Loc::STATE_TRACKING &&
        std::abs(stamp(loc_)-ns)<=500'000'000) {
      try {
        const auto mapped=evidence_tf("map",exposure);
        data["map"]=pose_json(mapped.transform);
        data["map_tf_stamp_ns"]=rclcpp::Time(mapped.header.stamp).nanoseconds();
        data["floor_id"]=loc_->floor_id;
        data["submap_id"]=loc_->submap_id;
        data["map_version"]=loc_->map_version;
      } catch (const tf2::TransformException&) {
        data["map_tf_unavailable"]=true;  // Valid odometry evidence is still usable.
      }
    }
    const auto stem=std::to_string(ns)+"_"+std::to_string(events_.size());
    if (photo) {
      auto image=cv_bridge::toCvShare(last_observed_,"bgr8");
      std::vector<uint8_t> png;
      if (!cv::imencode(".png",image->image,png)) throw std::runtime_error("PNG encode failed");
      unsigned char digest[SHA256_DIGEST_LENGTH];
      SHA256(png.data(),png.size(),digest);
      std::ostringstream hex;
      for (auto v:digest) hex<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(v);
      data["sha256"]=hex.str();
      data["photo"]=stem+".png";
      atomic_write(session_dir_/(stem+".png"),std::string(png.begin(),png.end()));
    }
    const auto path=session_dir_/(stem+".json");
    atomic_write(path,data.dump(2));
    events_.push_back(path.filename().string());
    return path.string();
  }

  cv::Mat depth_at(int64_t ns) const {
    for (const auto& m:depths_) if (stamp(m)==ns) {
      if (m->encoding!="32FC1" && m->encoding!="16UC1") break;
      return cv_bridge::toCvShare(m)->image;
    }
    return {};
  }

  // The detector runs at 10 Hz. Match its two messages exactly, retaining a
  // short history so arrival reordering cannot mix masks and instance boxes.
  Detections detections(const Image::ConstSharedPtr& image) const {
    for (auto m = masks_.rbegin(); m != masks_.rend(); ++m) {
      const int64_t age = stamp(image) - stamp(*m);
      if (age < 0 || age > 200'000'000) continue;
      for (auto b = boxes_.rbegin(); b != boxes_.rend(); ++b) {
        if (stamp(*b) != stamp(*m)) continue;
        const auto& cloud = **b;
        if ((*m)->width != image->width || (*m)->height != image->height ||
            (*m)->header.frame_id != image->header.frame_id ||
            cloud.header.frame_id != image->header.frame_id ||
            (cloud.channels.size() != 2 && cloud.channels.size()!=3) ||
            (cloud.channels.size()==3 && (cloud.channels[2].name!="score" ||
              cloud.channels[2].values.size()!=cloud.points.size())) || cloud.channels[0].name != "width" ||
            cloud.channels[1].name != "height" ||
            cloud.channels[0].values.size() != cloud.points.size() ||
            cloud.channels[1].values.size() != cloud.points.size())
          throw std::runtime_error("Mismatched person detections");
        Detections d{stamp(*m), cv_bridge::toCvShare(*m, "mono8")->image, {}};
        for (size_t i = 0; i < cloud.points.size(); ++i) {
          const auto& p = cloud.points[i];
          const float w = cloud.channels[0].values[i], h = cloud.channels[1].values[i];
          if (!(p.x >= 0 && p.y >= 0 && w >= 1 && h >= 1 &&
                p.x + w <= image->width && p.y + h <= image->height))
            throw std::runtime_error("Out-of-bounds person detection");
          float score=cloud.channels.size()==3 ? cloud.channels[2].values[i] : 1.f;
          if (!(score>=0 && score<=1)) throw std::runtime_error("Bad detector confidence");
          d.scores.push_back(score);
          d.boxes.emplace_back(int(p.x), int(p.y), int(w), int(h));
        }
        return d;
      }
    }
    throw std::runtime_error("No fresh paired person detections");
  }

  void bind(const Bind::Request& req, const std::string& subject="", int tag=-1) {
    if (!dino_ || (backend_=="wam" && !policy_)) throw std::runtime_error("DINO or TrackWAM engine unavailable");
    if (!req.session_id || seen_.count(req.session_id))
      throw std::invalid_argument("A new, nonzero session ID is required");
    if (frames_.empty() || !intrinsics_) throw std::runtime_error("Missing camera input");
    const auto d = detections(frames_.back());
    // Bind against the actual detection exposure. The current RGB may be one
    // or two frames ahead and need not contain the same person in this box.
    const auto it = std::find_if(frames_.begin(), frames_.end(),
        [&](const auto& image) { return stamp(image) == d.time; });
    const auto age = now().nanoseconds() - d.time;
    if (it == frames_.end() || age < 0 || age > 250'000'000)
      throw std::runtime_error("No fresh binding image");
    auto rgb=cv_bridge::toCvShare(*it,"rgb8");
    const auto& frame=rgb->image;
    const auto& r=req.bbox_xyxy;
    cv::Rect roi;
    if (!subject.empty()) {
      // Auto-select only after an explicit scan. A station tag alone never
      // starts following. The depth and the human mask must be contemporaneous.
      std::optional<cv::Point2f> center;
      if (tag>=0) {
        std::vector<int> ids;
        std::vector<std::vector<cv::Point2f>> corners;
        cv::aruco::detectMarkers(frame,cv::aruco::getPredefinedDictionary(cv::aruco::DICT_APRILTAG_36h11),
                                 corners,ids);
        for (size_t i=0;i<ids.size();++i) if (ids[i]==tag) {
          if (center) throw std::invalid_argument("Duplicate visible tag");
          center=(corners[i][0]+corners[i][1]+corners[i][2]+corners[i][3])*.25f;
        }
        if (!center) throw std::invalid_argument("Requested tag not visible");
      }
      const auto depth=depth_at(d.time);
      for (const auto& box:d.boxes) {
        if (center && !box.contains(*center)) continue;
        auto z=median_depth(depth,d.people,box);
        if (!z || *z>3.) continue;
        if (!roi.empty()) throw std::invalid_argument("Ambiguous near-field person");
        roi=box;
      }
    } else {
      if (r[0]<0 || r[1]<0 || r[2]<=r[0] || r[3]<=r[1] ||
          r[2]>frame.cols || r[3]>frame.rows) throw std::invalid_argument("Invalid binding box");
      const cv::Rect selected(r[0],r[1],r[2]-r[0],r[3]-r[1]);
      for (const auto& box:d.boxes) {
        const auto area=(selected & box).area();
        if (area<.35*(selected.area()+box.area()-area)) continue;
        if (!roi.empty()) throw std::invalid_argument("Ambiguous binding box");
        roi=box;
      }
    }
    if (roi.empty()) throw std::invalid_argument("No unique matching person");
    auto crop=masked_crop(frame,d.people,roi);
    // Keep the raw crop format expected by the TrackWAM template adapter.
    // ReID, independently, compares only the masked candidate crops.
    auto encoded=dino_->encode_batch({crop,frame(roi)});
    auto proto=appearance(encoded.at(0).patch_tokens.data(),d.people(roi),{0,0,roi.width,roi.height});
    auto& tmpl=encoded.at(1);
    const auto folder=evidence_root_/std::to_string(req.session_id);
    if (!fs::create_directories(folder)) throw std::runtime_error("Session evidence directory already exists");
    sync_directory(folder.parent_path());
    clear_session();
    session_dir_=folder;
    subject_=subject;
    session_=req.session_id;
    seen_.insert(session_);
    started_=d.time;
    last_frame_=d.time;
    next_frame_=d.time+kPeriodNs;
    template_=std::move(tmpl.patch_tokens);
    prototype_.bind(proto);
    if (uwb_enabled_) {
      // Isolate badge measurements by scan session. Never inherit an old badge.
      uwb_sub_ = create_subscription<Badge>(
          "/relnav/follow_uwb/session_" + std::to_string(session_), rclcpp::SensorDataQoS(),
          [this, id=session_](Badge::ConstSharedPtr m) {
            if (id == session_ && m->header.frame_id == "base_link") badge_ = m;
          });
    }
    announce();
  }

  void announce() {
    Goal goal;
    goal.header.frame_id = "map";
    goal.header.stamp = now();
    goal.request_id = goal.session_id = session_;
    goal.action_type = Goal::ACTION_FOLLOW_TARGET;
    goal.allow_stair_traversal = true;
    goals_->publish(goal);
    last_goal_ = now().nanoseconds();
  }

  void stop(bool reset=true) {
    last_observed_.reset();
    if (reset) {
      gate_.halt();
      modular_.reset();
      target_motion_.reset();
      last_modular_ns_=last_metric_ns_=waiting_depth_since_=0;
    }
    if (!session_) return;
    Trajectory halt;
    halt.header.frame_id = "odom";
    halt.header.stamp = now();
    halt.session_id = session_;
    halt.tracking_state = Trajectory::STATE_LOST_HALT;
    paths_->publish(halt);
  }

  bool clear_session() {
    bool saved=true;
    stop();
    if (session_) {
      Goal goal;
      goal.header.frame_id = "map";
      goal.header.stamp = now();
      goal.request_id = goal.session_id = session_;
      goal.action_type = Goal::ACTION_STOP;
      goals_->publish(goal);
    }
    if (session_) {
      try {
        Json summary={{"session_id",session_},{"subject",subject_},{"start_ns",started_},
                      {"end_ns",now().nanoseconds()},{"backend",backend_},{"events",events_}};
        atomic_write(session_dir_/"summary.json",summary.dump(2));
      } catch (const std::exception& e) {
        saved=false;
        RCLCPP_ERROR(get_logger(),"Unable to finalize follow session: %s",e.what());
      }
    }
    events_.clear();
    subject_.clear();
    paused_=false;
    modular_.reset();
    crop_time_=0;
    descriptors_.clear();
    session_ = 0;
    interrupted_ = false;
    uwb_sub_.reset();
    badge_.reset();
    template_.clear();
    prototype_ = {};
    history_.clear();
    return saved;
  }

  void process() {
    if (!session_ || paused_) return;
    const int64_t current = now().nanoseconds();
    if (current < last_frame_) {
      clear_session();  // A clock rewind invalidates every timestamp in the session.
      return;
    }
    if (current - last_frame_ > 300'000'000 && !interrupted_) {
      // Stop motion immediately without discarding the causal window.
      stop(false);
      interrupted_ = true;
      RCLCPP_WARN(get_logger(), "Frame or TF outage, newest frame age %.3fs. Holding",
                  (current - stamp(frames_.back())) * 1e-9);
    }
    if (current-last_frame_>1'500'000'000 && interrupted_) {
      history_.clear();
      gate_.halt();
      modular_.reset();
      target_motion_.reset();
      last_modular_ns_=last_metric_ns_=waiting_depth_since_=0;
    }
    if (current - last_goal_ >= 1'000'000'000) announce();
    // Choose the newest frame with an exposure-time odom transform. VSLAM
    // generally finishes after image delivery. Never extrapolate from "latest".
    for (auto it = frames_.rbegin(); it != frames_.rend(); ++it) {
      auto image = *it;
      const auto t = stamp(image);
      // Follow a fixed 15 Hz phase. Basing every deadline on the previous
      // arrival would drop a full frame whenever 30 Hz timestamps jitter.
      if (t <= last_frame_ || t + 8'000'000 < next_frame_) return;
      const rclcpp::Time time(image->header.stamp);
      if (t > current || current - t > 250'000'000 || !tf_.canTransform("odom", "base_link", time) ||
          !tf_.canTransform("base_link",image->header.frame_id,time)) continue;
      last_frame_ = t;
      next_frame_ = (t - next_frame_ > kPeriodNs ? t : next_frame_) + kPeriodNs;
      interrupted_ = false;
      try {
        predict(image);
      } catch (const tf2::TransformException&) {
        stop(false);
      } catch (const std::exception& error) {
        stop();
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "Follow paused: %s", error.what());
      }
      return;
    }
  }

  void predict(const Image::ConstSharedPtr& image) {
    const auto t = stamp(image);
    const auto d = detections(image);
    const auto& k = intrinsics_->k;
    if (!(k[0] > 0 && k[4] > 0) || intrinsics_->width != image->width ||
        intrinsics_->height != image->height)
      throw std::runtime_error("Missing or incompatible camera calibration");
    const rclcpp::Time time(image->header.stamp);
    tf2::Transform base_camera, odom;
    tf2::fromMsg(tf_.lookupTransform("base_link",image->header.frame_id,time).transform,base_camera);
    tf2::fromMsg(tf_.lookupTransform("odom","base_link",time).transform,odom);
    double yaw,pitch,roll;
    odom.getBasis().getEulerYPR(yaw,pitch,roll);
    const auto& pos=odom.getOrigin();
    const Pose2 base{pos.x(),pos.y(),yaw};
    // ReID must use the exact exposure of the detector, not whichever frame
    // happened to arrive last. Cache once per detector sample at 10 Hz.
    const auto found=std::find_if(frames_.begin(),frames_.end(),
        [&](const auto& m){return stamp(m)==d.time;});
    if (found==frames_.end()) throw std::runtime_error("Missing detector exposure");
    const bool fresh=d.time!=crop_time_;
    if (fresh) {
      auto source=cv_bridge::toCvShare(*found,"rgb8");
      std::vector<cv::Mat> crops;
      for (auto box:d.boxes) crops.push_back(masked_crop(source->image,d.people,box));
      auto encoded=dino_->encode_batch(crops);
      descriptors_.clear();
      for (size_t i=0;i<encoded.size();++i) {
        const auto& r=d.boxes[i];
        descriptors_.push_back(appearance(encoded[i].patch_tokens.data(),d.people(r),{0,0,r.width,r.height}));
      }
      crop_time_=d.time;
    }
    if (descriptors_.size()!=d.boxes.size()) throw std::runtime_error("Inconsistent boxes");
    Prediction p{};
    double bearing=0.,range=0.;
    const bool modular=backend_=="modular";
    if (!modular) {
      const auto rgb=cv_bridge::toCvShare(image,"rgb8");
      const auto& frame=rgb->image;
      auto tokens=dino_->encode_frame(t,frame.data,frame.cols,frame.rows,frame.step,false);
      auto window=history_.append(t,std::move(tokens.patch_tokens));
      const PolarInput uwb=badge_ ? polar(t,stamp(badge_),badge_->point.x,badge_->point.y)
                                  : PolarInput{};
      p=policy_->infer(window,template_.data(),uwb);
      const double norm=std::hypot(p.target[1],p.target[2]);
      if (!(norm>=.5 && norm<=1.5) || !std::isfinite(p.target[0]))
        throw std::runtime_error("Invalid predicted polar geometry");
      range=std::exp(std::clamp(double(p.target[0]),-3.,4.));
      bearing=std::atan2(p.target[2],p.target[1]);
    }
    std::vector<Candidate> candidates;
    size_t winner=0;
    float best=0.f,second=0.f;
    for (size_t i=0;i<d.boxes.size();++i) {
      const auto& r=d.boxes[i];
      // Backproject the observed mid-body ray. The measured vertical pixel
      // automatically changes with camera pitch and floor elevation.
      const tf2::Vector3 ray((r.x+.5*r.width-k[2])/k[0],(r.y+.5*r.height-k[5])/k[4],1.);
      const auto seen=base_camera.getBasis()*ray;
      const double difference=std::remainder(std::atan2(seen.y(),seen.x())-bearing,2*M_PI);
      const bool aligned=modular || std::abs(difference)<.10+std::atan(.7*r.width/k[0]);
      const float score=prototype_.score(descriptors_[i]);
      if (score>best) { second=best; best=score; winner=i; }
      else second=std::max(second,score);
      candidates.push_back({score,aligned});
    }
    auto state=gate_.update(t,d.time,candidates);
    if (state==State::Halt) {
      // Initial confirmation also reports Halt. Preserve the confirmation
      // counter while removing all stale motion and measurement history.
      modular_.reset();
      target_motion_.reset();
      last_modular_ns_=last_metric_ns_=waiting_depth_since_=0;
      stop(false);
      return;
    }
    Guidance guidance=guide_;
    std::optional<double> target_base_z;
    std::vector<TrackObservation> measured;
    if (state==State::Stable) {
      // Only the identity winner can contribute a metric correction. Remove
      // pixels shared with a second box from the detector's union mask.
      const auto& roi=d.boxes.at(winner);
      auto isolated=d.people(roi).clone();
      for (size_t i=0;i<d.boxes.size();++i) {
        const auto overlap=d.boxes[i]&roi;
        if (i!=winner && !overlap.empty())
          isolated(cv::Rect(overlap.tl()-roi.tl(),overlap.size())).setTo(0);
      }
      const auto depth=depth_at(d.time);
      std::optional<PersonDepth> metric;
      if (depth.size()==d.people.size()) {
        metric=person_depth(depth(roi),isolated,{0,0,roi.width,roi.height});
      }
      if (metric) {
        tf2::Transform world_camera;
        tf2::fromMsg(tf_.lookupTransform("odom",(*found)->header.frame_id,
                                         (*found)->header.stamp).transform,world_camera);
        // Apply the measured camera TF at detection exposure, including
        // the down-tilt and optical-centre translation. Express the result
        // relative to the current odometry pose, not the older camera pose.
        auto backproject=[&](const cv::Point3d& m) {
          return world_camera*tf2::Vector3((m.x+roi.x-k[2])*m.z/k[0],
                                           (m.y+roi.y-k[5])*m.z/k[4],m.z);
        };
        const auto point=backproject(metric->body);
        const cv::Point2d xy(point.x(),point.y());
        measured.push_back({roi,d.scores.at(winner),best,xy});
        if (!modular) {
          // A finite depth jump starts a zero-velocity window in observe().
          // Only malformed or out-of-order samples are rejected here.
          if (d.time!=last_metric_ns_ && !target_motion_.observe(d.time,xy)) {
            stop(false);
            return;
          }
          last_metric_ns_=d.time;
          const auto velocity=target_motion_.velocity();
          const double age=(t-d.time)*1.e-9;
          const auto rel=xy+age*velocity-cv::Point2d(pos.x(),pos.y());
          // Never let assumed motion enlarge the immediate separation
          // consumed by the bridge's standoff guard.
          range=std::min(cv::norm(rel),cv::norm(xy-cv::Point2d(pos.x(),pos.y())));
          bearing=std::remainder(std::atan2(rel.y,rel.x)-yaw,2*M_PI);
          if (!(range>.01 && std::isfinite(range))) { stop(false); return; }
          p.target={float(std::log(range)),float(std::cos(bearing)),float(std::sin(bearing))};
          guidance.metric=true;
          guidance.vx=velocity.x;
          guidance.vy=velocity.y;
        }
        if (metric->foot && roi.br().y+2<depth.rows)
          target_base_z=backproject(*metric->foot).z()+base_height_m_;
      }
    } else {
      // No extrapolated velocity from a different person after an occlusion.
      target_motion_.reset();
      last_metric_ns_=0;
    }
    if (modular) {
      const bool depth_gap=state==State::Stable && measured.empty();
      if (depth_gap) {
        if (!modular_.initialized()) {
          // RGB confirmation alone cannot initialize a metric trajectory.
          if (!waiting_depth_since_) waiting_depth_since_=d.time;
          if (t-waiting_depth_since_>ModularTracker::kDepthTimeoutNs) stop();
          return;
        }
        if (!modular_.can_predict_depth_gap(t)) { stop(); return; }
        // Downgrade only this output. Keep the RGB lock, skip appearance
        // adaptation and leave d.time available for a late depth message.
        state=State::Predicting;
      } else if (!modular_.initialized() && measured.empty()) {
        stop(false);
        return;
      } else if (d.time!=last_modular_ns_) {
        const bool accepted=modular_.update(d.time,measured);
        if (!accepted && state==State::Stable) {
          stop(modular_.initialized());  // Only a real association veto revokes identity.
          return;
        }
        last_modular_ns_=d.time;
      }
      if (!modular_.initialized()) { stop(false); return; }
      waiting_depth_since_=0;
      // Coast to the current exposure without adding a future motion lead
      // during a depth gap. reference() also caps Predicting at 0.35 m/s.
      p=modular_.predict(t,base,standoff_,depth_gap ? 0. : guide_.horizon_s,guide_.speed_mps);
      bearing=std::atan2(p.target[2],p.target[1]);
      range=std::exp(p.target[0]);
      if (!measured.empty()) {
        // An approaching person can be closer than the smoothed Kalman estimate.
        range=std::min(range,cv::norm(measured.front().odom-cv::Point2d(pos.x(),pos.y())));
        if (!(range>.01 && std::isfinite(range))) { stop(false); return; }
        const auto velocity=modular_.velocity();
        guidance.metric=true;
        guidance.vx=velocity.x;
        guidance.vy=velocity.y;
      }
    }
    if (state==State::Stable && fresh) prototype_.adapt(descriptors_[winner],second);
    last_observed_=state==State::Stable ? *found : nullptr;
    Trajectory msg;
    msg.header.frame_id = "odom";
    msg.header.stamp = image->header.stamp;
    msg.session_id = session_;
    msg.identity_confidence = gate_.confidence();
    msg.est_target_range_m = range;
    msg.est_target_bearing_rad = bearing;
    msg.tracking_state = state == State::Stable ? Trajectory::STATE_STABLE :
        state == State::Predicting ? Trajectory::STATE_OCCLUDED_PREDICTING : Trajectory::STATE_LOST_HALT;
    if (state != State::Halt) {
      for (const auto& point : reference(p, {pos.x(), pos.y(), yaw}, state, range, standoff_,guidance)) {
        geometry_msgs::msg::Pose pose;
        pose.position.x = point.x;
        pose.position.y = point.y;
        pose.position.z = pos.z();
        // Interpolate base height toward visible feet only. The local
        // traversability map remains the authority on actual ground support.
        if (target_base_z && std::isfinite(*target_base_z)) {
          const double progress=std::hypot(point.x-pos.x(),point.y-pos.y());
          const double slope=std::clamp((*target_base_z-pos.z())/range,-.71,.71);
          pose.position.z+=progress*slope;
        }
        pose.orientation.z = std::sin(.5 * point.yaw);
        pose.orientation.w = std::cos(.5 * point.yaw);
        msg.poses_odom.push_back(pose);
      }
    }
    if (now().nanoseconds() - t > 300'000'000) stop(false);
    else paths_->publish(std::move(msg));
  }

  tf2_ros::Buffer tf_;
  tf2_ros::TransformListener listener_;
  std::shared_ptr<relnav_vision::SharedDinoV2TrtEngine> dino_;
  std::unique_ptr<TrackWamTrtEngine> policy_;
  History history_;
  IdentityGate gate_;
  Prototype prototype_;
  ModularTracker modular_;
  TargetMotion target_motion_;
  Guidance guide_;
  double base_height_m_{.319};
  int64_t waiting_depth_since_{}, last_metric_ns_{}, last_modular_ns_{};
  std::vector<Descriptor> descriptors_;
  std::string backend_, subject_;
  fs::path evidence_root_, session_dir_;
  std::vector<std::string> events_;
  int64_t started_{}, crop_time_{};
  bool paused_{};
  Image::ConstSharedPtr last_observed_;
  Loc::ConstSharedPtr loc_;
  rclcpp::Subscription<Loc>::SharedPtr loc_sub_;
  std::deque<Image::ConstSharedPtr> depths_;
  rclcpp::Subscription<Image>::SharedPtr depths_sub_;
  rclcpp::Service<Trigger>::SharedPtr pause_,resume_,capture_;
  rclcpp::Service<Event>::SharedPtr mark_,scan_;
  std::vector<float> template_;
  std::deque<Image::ConstSharedPtr> frames_, masks_;
  std::deque<Boxes::ConstSharedPtr> boxes_;
  Info::ConstSharedPtr intrinsics_;
  Badge::ConstSharedPtr badge_;
  static constexpr int64_t kPeriodNs = 66'666'667;
  int64_t last_frame_ = 0, next_frame_ = 0, last_goal_ = 0;
  uint64_t session_ = 0;
  std::unordered_set<uint64_t> seen_;
  bool uwb_enabled_ = false, interrupted_ = false;
  double standoff_ = 1.5;
  rclcpp::Subscription<Image>::SharedPtr rgb_sub_, mask_sub_;
  rclcpp::Subscription<Boxes>::SharedPtr boxes_sub_;
  rclcpp::Subscription<Info>::SharedPtr info_sub_;
  rclcpp::Subscription<Badge>::SharedPtr uwb_sub_;
  rclcpp::Service<Bind>::SharedPtr bind_;
  rclcpp::Service<Trigger>::SharedPtr release_;
  rclcpp::Publisher<Goal>::SharedPtr goals_;
  rclcpp::Publisher<Trajectory>::SharedPtr paths_;
  rclcpp::TimerBase::SharedPtr tick_;
};
}  // namespace relnav_trackwam

RCLCPP_COMPONENTS_REGISTER_NODE(relnav_trackwam::TrackWamFollowNode)
