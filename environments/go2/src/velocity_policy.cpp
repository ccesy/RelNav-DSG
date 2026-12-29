#include <ignition/gazebo/EntityComponentManager.hh>
#include <ignition/gazebo/Link.hh>
#include <ignition/gazebo/Model.hh>
#include <ignition/gazebo/System.hh>
#include <ignition/gazebo/components/JointForceCmd.hh>
#include <ignition/gazebo/components/JointPosition.hh>
#include <ignition/gazebo/components/JointVelocity.hh>
#include <ignition/gazebo/components/Pose.hh>
#include <ignition/msgs/twist.pb.h>
#include <ignition/plugin/Register.hh>
#include <ignition/transport/Node.hh>
#include <opencv2/dnn.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <mutex>
#include <stdexcept>

namespace indoor_go2 {

// Both pinned rl_sar exports use 12 PD targets. HIMLoco consumes six
// newest-first frames; the legacy robot_lab model uses one frame. Select
// the contract once at startup, with no gait switching while traversing.
class VelocityPolicy : public ignition::gazebo::System,
                       public ignition::gazebo::ISystemConfigure,
                       public ignition::gazebo::ISystemPreUpdate {
 public:
  void Configure(const ignition::gazebo::Entity& entity,
                 const std::shared_ptr<const sdf::Element>& sdf,
                 ignition::gazebo::EntityComponentManager& ecm,
                 ignition::gazebo::EventManager&) override {
    ignition::gazebo::Model model(entity);
    const std::array<std::string, 4> legs{"FR", "FL", "RR", "RL"};
    const std::array<std::string, 3> axes{"hip", "thigh", "calf"};
    for (size_t i = 0; i < joints_.size(); ++i) {
      const auto name = legs[i / 3] + "_" + axes[i % 3] + "_joint";
      joints_[i] = model.JointByName(ecm, name);
      if (joints_[i] == ignition::gazebo::kNullEntity) {
        throw std::runtime_error("Go2 policy joint missing: " + name);
      }
      ecm.CreateComponent(joints_[i], ignition::gazebo::components::JointPosition());
      ecm.CreateComponent(joints_[i], ignition::gazebo::components::JointVelocity());
      ecm.CreateComponent(joints_[i], ignition::gazebo::components::JointForceCmd({0.0}));
      target_[i] = kDefaultAngles[i % 3] - kStandingOffsets[i % 3];
    }
    base_ = ignition::gazebo::Link(model.LinkByName(ecm, "base_link"));
    base_.EnableVelocityChecks(ecm);
    if (!ecm.Component<ignition::gazebo::components::WorldPose>(base_.Entity())) {
      ecm.CreateComponent(base_.Entity(), ignition::gazebo::components::WorldPose());
    }
    timeout_s_ = sdf->Get<double>("command_timeout_s");
    policy_ = cv::dnn::readNetFromONNX(sdf->Get<std::string>("policy_path"));
    cv::setNumThreads(1);
    int dimension = 0;
    for (const auto& name : policy_.getLayerNames()) {
      const auto layer = policy_.getLayer(policy_.getLayerId(name));
      if (layer->type == "InnerProduct" && !layer->blobs.empty()) {
        dimension = layer->blobs.front().cols;
        break;
      }
    }
    if (dimension != 45 && dimension != 270)
      throw std::runtime_error("Expected rl_sar Go2 robot_lab or HIMLoco ONNX");
    him_ = dimension == 270;
    node_.Subscribe("/go2/cmd_vel", &VelocityPolicy::OnCommand, this);
  }

  void PreUpdate(const ignition::gazebo::UpdateInfo& info,
                 ignition::gazebo::EntityComponentManager& ecm) override {
    if (info.paused) return;
    const double now = std::chrono::duration<double>(info.simTime).count();
    std::array<float, 3> command;
    {
      std::lock_guard<std::mutex> lock(command_mutex_);
      simulation_time_s_ = now;
      command = now - command_time_s_ <= timeout_s_ ? command_ : std::array<float, 3>{};
    }
    std::array<double, 12> position, velocity;
    for (size_t i = 0; i < joints_.size(); ++i) {
      const auto* q = ecm.Component<ignition::gazebo::components::JointPosition>(joints_[i]);
      const auto* dq = ecm.Component<ignition::gazebo::components::JointVelocity>(joints_[i]);
      // Physics fills requested state components after the first simulation step.
      if (q->Data().empty() || dq->Data().empty()) return;
      position[i] = q->Data()[0];
      velocity[i] = dq->Data()[0];
    }
    // Zero command uses the existing standing PD posture; the learned policy
    // alone exhibited residual yaw at zero velocity in this contact model.
    const bool standing = command[0] == 0.0f && command[1] == 0.0f && command[2] == 0.0f;
    if (standing) {
      target_.fill(0.0);
      action_.fill(0.0f);
      history_.fill(0.0f);
      next_policy_time_s_ = now;
    } else if (now >= next_policy_time_s_) {
      const auto rotation = base_.WorldPose(ecm).value().Rot();
      const auto omega = rotation.RotateVectorReverse(base_.WorldAngularVelocity(ecm).value());
      const auto gravity = rotation.RotateVectorReverse(ignition::math::Vector3d(0, 0, -1));
      std::array<float, 45> observation{};
      for (size_t i = 0; i < 3; ++i) {
        observation[(him_ ? 3 : 0) + i] = 0.25f * omega[i];
        observation[(him_ ? 6 : 3) + i] = gravity[i];
        observation[(him_ ? 0 : 6) + i] = command[i] * (him_ ? kCommandScale[i] : 1.f);
      }
      for (size_t i = 0; i < joints_.size(); ++i) {
        // Policy FL/FR/RL/RR is distinct from simulator FR/FL/RR/RL.
        const size_t joint = him_ ? kHimToSim[i] : i;
        const double neutral = him_ ? kHimNeutral[i] : kDefaultAngles[i % 3];
        observation[9 + i] = position[joint] + kStandingOffsets[i % 3] - neutral;
        observation[21 + i] = 0.05f * velocity[joint];
        observation[33 + i] = action_[i];
      }
      for (auto& value : observation) value = std::clamp(value, -100.0f, 100.0f);
      if (him_) {
        std::copy_backward(history_.begin(), history_.end() - observation.size(), history_.end());
        std::copy(observation.begin(), observation.end(), history_.begin());
        policy_.setInput(cv::Mat(1, 270, CV_32F, history_.data()));
      } else {
        policy_.setInput(cv::Mat(1, 45, CV_32F, observation.data()));
      }
      const cv::Mat output = policy_.forward();
      if (output.total() != 12 || !cv::checkRange(output)) {
        throw std::runtime_error("Invalid Go2 policy action");
      }
      for (size_t i = 0; i < joints_.size(); ++i) {
        action_[i] = std::clamp(output.ptr<float>()[i], -100.0f, 100.0f);
        const float scale = i % 3 == 0 ? 0.125f : 0.25f;
        const size_t joint = him_ ? kHimToSim[i] : i;
        const double neutral = him_ ? kHimNeutral[i] : kDefaultAngles[i % 3];
        target_[joint] = neutral + scale * action_[i] - kStandingOffsets[i % 3];
      }
      next_policy_time_s_ += 0.02;
    }
    for (size_t i = 0; i < joints_.size(); ++i) {
      // Derivative acts on measured velocity, not target error: policy steps
      // must not produce derivative kicks in a position-controller plugin.
      const double kp = standing ? 180.0 : (him_ ? 40.0 : 20.0);
      const double kd = standing ? 5.0 : (him_ ? 1.0 : 0.5);
      // Match the effort limits in the vendored Unitree URDF. Each leg
      // is ordered hip, thigh, calf after the policy-to-simulator remap.
      const double limit = (i % 3 == 2) ? 45.43 : 23.7;
      const double torque = std::clamp(kp * (target_[i] - position[i]) - kd * velocity[i], -limit, limit);
      ecm.Component<ignition::gazebo::components::JointForceCmd>(joints_[i])->Data()[0] = torque;
    }
  }

 private:
  void OnCommand(const ignition::msgs::Twist& msg) {
    std::lock_guard<std::mutex> lock(command_mutex_);
    command_ = {static_cast<float>(msg.linear().x()), static_cast<float>(msg.linear().y()),
                static_cast<float>(msg.angular().z())};
    command_time_s_ = simulation_time_s_;
  }

  static constexpr std::array<size_t, 12> kHimToSim{3,4,5, 0,1,2, 9,10,11, 6,7,8};
  static constexpr std::array<double, 12> kHimNeutral{
      0.1,0.8,-1.5, -0.1,0.8,-1.5, 0.1,1.0,-1.5, -0.1,1.0,-1.5};
  static constexpr std::array<float, 3> kCommandScale{2.f,2.f,0.25f};
  bool him_{false};
  std::array<float,270> history_{};
  static constexpr std::array<double, 3> kDefaultAngles{0.0, 0.8, -1.5};
  static constexpr std::array<double, 3> kStandingOffsets{0.0, 0.8, -1.6};
  std::array<ignition::gazebo::Entity, 12> joints_{};
  ignition::gazebo::Link base_;
  cv::dnn::Net policy_;
  ignition::transport::Node node_;
  std::array<float, 12> action_{};
  std::array<double, 12> target_{};
  std::mutex command_mutex_;
  std::array<float, 3> command_{};
  double simulation_time_s_{0.0};
  double command_time_s_{0.0};
  double next_policy_time_s_{0.0};
  double timeout_s_{0.5};
};
}  // namespace indoor_go2

IGNITION_ADD_PLUGIN(indoor_go2::VelocityPolicy, ignition::gazebo::System,
                    indoor_go2::VelocityPolicy::ISystemConfigure,
                    indoor_go2::VelocityPolicy::ISystemPreUpdate)
