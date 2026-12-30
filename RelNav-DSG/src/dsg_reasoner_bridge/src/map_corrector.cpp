#include "dsg_reasoner_bridge/map_corrector.hpp"

#include <spark_dsg/mesh.h>
#include <spark_dsg/serialization/graph_binary_serialization.h>
#include <tf2_eigen/tf2_eigen.hpp>
#ifdef __linux__
#include <sched.h>
#include <unistd.h>
#endif
#include <sys/resource.h>

namespace dsg_reasoner_bridge {
static std::pair<double, double> max_deviation(const Trajectory& ref, const Trajectory& cur, size_t n) {
  double shift = 0.0, yaw = 0.0;
  for (size_t k = 0; k < n; ++k) {
    const auto delta = ref[k].inverse() * cur[k];
    shift = std::max(shift, delta.translation().norm());
    yaw = std::max(yaw, std::abs(std::atan2(delta.linear()(1, 0), delta.linear()(0, 0))));
  }
  return std::pair<double, double>{shift, yaw};
}

bool detail::matches_integrated_poses(const Trajectory& baked, const Trajectory& poses) {
  return baked.size() == poses.size() &&
         std::equal(baked.begin(), baked.end(), poses.begin(),
                    [](const auto& a, const auto& b) { return a.matrix() == b.matrix(); });
}

bool detail::needs_reintegration(const Trajectory& baked, const Trajectory& poses) {
  const auto [shift, yaw] = max_deviation(baked, poses, std::min(baked.size(), poses.size()));
  return shift >= 0.05 || yaw >= 2.0 * M_PI / 180.0;
}

void detail::record_integrated_poses(Trajectory& baked, const Trajectory& poses, bool reset) {
  if (reset) baked = poses;
  else baked.insert(baked.end(), poses.begin() + baked.size(), poses.end());
}

MapCorrector::MapCorrector(rclcpp::Node& node, KeyframeStore& store,
                           const sensor_msgs::msg::CameraInfo& info,
                           const Eigen::Isometry3d& base_T_camera, const bool& degraded)
    : logger_(node.get_logger()), store_(store), info_(info), base_T_camera_(base_T_camera),
      degraded_(degraded) {
  config_path_ = node.declare_parameter("hydra_config_path", "");
  if (config_path_.empty()) return;
  floor_ = node.get_parameter("floor_id").as_string();
  outdoor_ = node.get_parameter("outdoor_tiles").as_bool();
  height_ = node.get_parameter("floor_height_m").as_double();
  labels_path_ = node.declare_parameter("hydra_label_path", "");
  output_ = std::filesystem::path(node.declare_parameter("hydra_log_path", "")) / "backend";
  if (output_.has_parent_path()) {
    const auto session = std::to_string(rclcpp::Clock(RCL_SYSTEM_TIME).now().nanoseconds());
    store_.set_archive(output_.parent_path() / "keyframes" / session);
  }
  rclcpp::PublisherOptions dsg_options;
  dsg_options.use_intra_process_comm = rclcpp::IntraProcessSetting::Disable;
  publisher_ = node.create_publisher<Update>(
      "/hydra/backend/dsg", rclcpp::QoS(1).reliable().transient_local(), dsg_options);
  // The node's default mutually exclusive group owns store_, calibration and these callbacks.
  online_ = node.create_subscription<Update>("/relnav/online/dsg", 1,
      [this](Update::ConstSharedPtr msg) { on_online_graph(std::move(msg)); });
  trajectory_ = node.create_subscription<Cameras>("/relnav/pgo/camera_poses", 10,
      [this](Cameras::ConstSharedPtr msg) { on_trajectory(*msg); });
  service_ = node.create_service<Trigger>("/relnav/rebuild_global_map",
      [this](Request request, std::shared_ptr<Trigger::Request>) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (poses_.empty() || degraded_) {
          Trigger::Response response;
          response.message = "No valid localized keyframes or VIO degraded";
          service_->send_response(*request, response);
          return;
        }
        store_.flush();
        frames_.assign(store_.frames().begin(), store_.frames().begin() + poses_.size());
        RCLCPP_INFO(logger_, "Archive committed=%zu uncovered_tail=%zu",
                    store_.frames().size(), store_.pending_size());
        if (saved_size_ > 0 && saved_size_ == poses_.size() && saved_revision_ == revision_) {
          Trigger::Response response;
          response.success = true;
          response.message = output_.string();
          service_->send_response(*request, response);
          return;
        }
        requests_.push_back(request);
        global_ = true;
        global_active_.store(true, std::memory_order_relaxed);
        rebuild_ = true;
        ready_.notify_one();
      });
  worker_ = std::thread(&MapCorrector::run, this);
}

MapCorrector::~MapCorrector() {
  if (!worker_.joinable()) return;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
    ready_.notify_one();
  }
  worker_.join();
  try {
    store_.flush();
  } catch (const std::exception& ex) {
    RCLCPP_ERROR(logger_, "Cannot finish keyframe archive on shutdown: %s", ex.what());
  }
}

Eigen::Vector3d MapCorrector::keyframePositionMap(size_t key,
                                                  const Eigen::Isometry3d& odom_T_base) const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (poses_.empty()) return odom_T_base.translation();
  if (key < poses_.size()) return poses_[key].translation();
  const Eigen::Isometry3d map_T_odom =
      poses_.back() * frames_[poses_.size() - 1]->odom_T_base.inverse();
  return (map_T_odom * odom_T_base).translation();
}

bool MapCorrector::latestSnapshot(Trajectory& poses_out,
                                  spark_dsg::DynamicSceneGraph::Ptr& dsg_out,
                                  RegionGraphs& graphs_out) const {
  std::lock_guard<std::mutex> lock(mutex_);
  // The working trajectory can advance during an unlocked regional replay.
  // Never combine a new trajectory with the last published graph.
  if (snapshot_poses_.empty() || !latest_dsg_) return false;
  poses_out = snapshot_poses_;
  graphs_out = latest_regions_;
  dsg_out = latest_dsg_->clone();
  return true;
}

void MapCorrector::on_online_graph(Update::ConstSharedPtr graph) {
  if (degraded_ || !graph->full_update) return;
  std::unique_lock<std::mutex> lock(mutex_);
  if (global_ || poses_.empty()) return;
  online_graph_ = graph;
  if (deform_) {
    dirty_ = true;
    ready_.notify_one();
  } else {
    lock.unlock();
    publisher_->publish(*graph);
  }
}

void MapCorrector::on_trajectory(const Cameras& msg) {
  const auto& frames = store_.frames();
  if (msg.poses.empty() || msg.poses.size() > frames.size() || msg.poses.size() < poses_.size() ||
      frames[msg.poses.size() - 1]->stamp_ns != rclcpp::Time(msg.header.stamp).nanoseconds()) {
    throw std::runtime_error("PGO camera trajectory does not match the local keyframe store");
  }
  Trajectory poses(msg.poses.size());
  for (size_t k = 0; k < poses.size(); ++k) {
    Eigen::Isometry3d camera;
    tf2::fromMsg(msg.poses[k], camera);
    poses[k] = camera * base_T_camera_.inverse();
  }
  std::lock_guard<std::mutex> lock(mutex_);
  if (poses_.empty()) {
    calibration_ = info_;
    extrinsics_ = base_T_camera_;
  }
  const auto [step_shift, step_yaw] = max_deviation(poses_, poses, poses_.size());
  double odom_shift = 0.0, odom_yaw = 0.0;
  for (size_t k = 0; k < poses.size(); ++k) {
    const auto delta = frames[k]->odom_T_base.inverse() * poses[k];
    odom_shift = std::max(odom_shift, delta.translation().norm());
    odom_yaw = std::max(odom_yaw, std::abs(std::atan2(delta.linear()(1, 0), delta.linear()(0, 0))));
  }

  frames_.assign(frames.begin(), frames.begin() + poses.size());
  poses_ = std::move(poses);
  saved_size_ = 0;  // A final save must also include sub-threshold corrections.

  constexpr double kFiveDeg = 5.0 * M_PI / 180.0;
  constexpr double kTwoDeg = 2.0 * M_PI / 180.0;
  if (!global_) {
    if (odom_shift >= 0.50 || odom_yaw >= kFiveDeg) {
      // Switch cleanly to global TSDF reintegration; never mix deform_ with TSDF map_.
      global_ = true;
      global_active_.store(true, std::memory_order_relaxed);
      rebuild_ = true;
      deform_ = false;
      ++revision_;
    } else if (odom_shift >= 0.05 || odom_yaw >= kTwoDeg) {
      deform_ = true;
      if (step_shift >= 0.02 || step_yaw >= 1.0 * M_PI / 180.0) {
        ++revision_;
        if (online_graph_) dirty_ = true;
      }
    }
  } else {
    // Once in global TSDF mode, check deviation against the exact poses baked into map_.
    const size_t baked_n = std::min(baked_poses_.size(), poses_.size());
    if (detail::needs_reintegration(baked_poses_, poses_)) {
      rebuild_ = true;
      deform_ = false;
      ++revision_;
    } else {
      // Throttle pure forward exploration catchup to avoid rebuilding DSG on every keyframe.
      const auto now = std::chrono::steady_clock::now();
      const size_t unbaked = poses_.size() - baked_n;
      if (unbaked >= 3 || (unbaked > 0 && now - last_global_extract_ >= std::chrono::milliseconds(1500))) {
        dirty_ = true;
      }
    }
  }
  if (dirty_ || rebuild_) ready_.notify_one();
}

void MapCorrector::run() {
#ifdef __linux__
  const long total_cores = ::sysconf(_SC_NPROCESSORS_ONLN);
  if (total_cores > 2) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    for (long c = 2; c < total_cores; ++c) {
      CPU_SET(static_cast<int>(c), &mask);  // Keep 0,1 isolated for VIO
    }
    (void)::sched_setaffinity(0, sizeof(mask), &mask);
  }
#endif
  std::unique_ptr<GlobalTsdfDsgRebuilder> builder;
  std::unique_lock<std::mutex> lock(mutex_);
  for (;;) {
    ready_.wait(lock, [&] { return dirty_ || rebuild_ || stop_; });
    if (stop_ && !rebuild_ && (poses_.empty() || (saved_size_ == poses_.size() && saved_revision_ == revision_))) {
      return;
    }
    const bool reset = rebuild_ || stop_;
    const bool global = global_ || reset;
    if (global) global_active_.store(true, std::memory_order_relaxed);
    const bool deform = deform_ && !global;
    const bool urgent = !requests_.empty() || stop_;
    const auto revision = revision_;
    auto frames = frames_;
    auto poses = poses_;
    auto online = online_graph_;
    bool first_integration = reset;
    dirty_ = rebuild_ = false;
    lock.unlock();
    if (!global && !online) {
      lock.lock();
      continue;
    }
    auto execute_pass = [&]() {
      const auto start = std::chrono::steady_clock::now();
      if (!builder) {
        builder = std::make_unique<GlobalTsdfDsgRebuilder>(config_path_, labels_path_, calibration_, extrinsics_);
      }
      Graph::Ptr graph;
      RegionGraphs regions;
      bool regional_volume = !reset && !latest_regions_.empty();
      auto msg = std::make_unique<Update>();
      msg->full_update = true;
      msg->header.frame_id = "map";
      if (reset) {
        builder->reset();
        std::lock_guard<std::mutex> guard(mutex_);
        baked_poses_.clear();
      }
      std::unique_lock<std::mutex> inner(mutex_, std::defer_lock);
      for (;;) {
        if (global) {
          const RegionLayout layout{poses.front().translation(), floor_, outdoor_, height_};
          const auto first = layout.owner(layout.start);
          const bool multi = std::any_of(poses.begin(), poses.end(), [&](const auto& p) {
            return layout.owner(p.translation()) != first;
          });
          if (multi) {
            graph = builder->rebuild_regions(frames, poses, layout, output_ / "regions", regions);
          } else {
            if (regional_volume) {
              builder->reset();
              regions.clear();
              first_integration = true;
            }
            builder->integrate(frames, poses);
            graph = builder->extract(frames);
          }
          regional_volume = multi;
          msg->header.stamp = rclcpp::Time(frames.back()->stamp_ns);
        } else {
          graph = spark_dsg::io::binary::readGraph(online->layer_contents);
          msg->header.stamp = online->header.stamp;
        }
        if (deform) graph = builder->deform(graph, frames, poses, true);
        msg->layer_contents.clear();
        spark_dsg::io::binary::writeGraph(*graph, msg->layer_contents, true);
        inner.lock();
        if (!global || revision != revision_) break;
        detail::record_integrated_poses(baked_poses_, poses, first_integration || regional_volume);
        first_integration = false;
        if (detail::needs_reintegration(baked_poses_, poses_)) {
          ++revision_;
          rebuild_ = true;
          break;
        }
        if (frames.size() == frames_.size()) break;
        if (regional_volume && requests_.empty() && !stop_) break;
        frames = frames_;
        poses = poses_;
        inner.unlock();
      }
      if (revision != revision_ || (!global && global_)) {
        rebuild_ |= global;
        return;
      }
      if (global) {
        last_global_extract_ = std::chrono::steady_clock::now();
        online_graph_.reset();
        deform_ = false;
        dirty_ = frames.size() != frames_.size();
      }
      if (global && !requests_.empty()) {
        rebuild_ = !reset || !detail::matches_integrated_poses(baked_poses_, poses_);
        if (rebuild_) return;
      }
      auto requests = reset ? std::move(requests_) : std::vector<Request>{};
      snapshot_poses_ = global ? baked_poses_ : poses;
      latest_regions_ = std::move(regions);
      latest_dsg_ = graph;
      if (!stop_ && rclcpp::ok()) publisher_->publish(std::move(msg));
      inner.unlock();
      const double elapsed_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - start).count();
      RCLCPP_INFO(logger_, "Map %s frames=%zu vertices=%zu places=%zu rooms=%zu elapsed_ms=%.2f",
                  reset ? "rebuild" : (global ? "catchup" : "deform"), frames.size(),
                  graph->mesh()->numVertices(), graph->getLayer(spark_dsg::DsgLayers::PLACES).numNodes(),
                  graph->getLayer(spark_dsg::DsgLayers::ROOMS).numNodes(), elapsed_ms);
      if (reset) {
        GlobalTsdfDsgRebuilder::save(*graph, output_);
        Trigger::Response response;
        response.success = true;
        response.message = output_.string();
        if (rclcpp::ok()) {
          for (auto& request : requests) service_->send_response(*request, response);
        }
      }
      inner.lock();
      if (reset && revision_ == revision && detail::matches_integrated_poses(baked_poses_, poses_)) {
        saved_size_ = frames.size();
        saved_revision_ = revision;
      }
    };
    if (urgent) {
      execute_pass();
    } else {
      std::thread([&] {
        if (setpriority(PRIO_PROCESS, 0, 10) != 0) RCLCPP_WARN_ONCE(logger_, "Cannot set background catchup niceness");
        execute_pass();
      }).join();
    }
    lock.lock();
  }
}
}  // namespace dsg_reasoner_bridge
