// RI 无臂四足 Gazebo Fortress 关节力矩控制器。只使用仿真状态和速度命令。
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
#include <onnxruntime_cxx_api.h>
#include <quadruped_policy/observation_builder.h>
#include <quadruped_policy/observation_history.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <mutex>
#include <stdexcept>

namespace indoor_ri {
namespace gz = ignition::gazebo;
namespace c = gz::components;
namespace qp = quadruped_policy;

// 对应 HT_Quadruped_mjlab/src/actuators/ht_motor.py 的 4438 T-N 曲线。
// 反向制动和实测转速区间外使用峰值力矩，驱动区间内按角速度降额。
double motor(double error, double speed) {
  const double u=32.50652905542791*error - 2.0694299127726685*speed;
  double limit=10.;
  if (u*speed >= 0. && std::abs(speed)<=20.) {
    constexpr double a=.128416, b=.699618;
    const double disc=b*b - 4*a*(std::abs(speed)-19.833274);
    limit=std::clamp((std::sqrt(std::max(0.,disc))-b)/(2*a),0.,10.);
  }
  return std::clamp(u,-limit,limit);
}

class VelocityPolicy final : public gz::System, public gz::ISystemConfigure, public gz::ISystemPreUpdate {
 public:
  void Configure(const gz::Entity& entity, const std::shared_ptr<const sdf::Element>& cfg,
                 gz::EntityComponentManager& ecm, gz::EventManager&) override {
    gz::Model model(entity);
    base_=gz::Link(model.LinkByName(ecm,"base_link"));
    base_.EnableVelocityChecks(ecm);
    if (!ecm.Component<c::WorldPose>(base_.Entity()))
      ecm.CreateComponent(base_.Entity(),c::WorldPose());
    size_t i=0;
    for (const std::string leg:{"FL","FR","RL","RR"}) {
      for (const std::string axis:{"hip","thigh","calf"}) {
        const auto name=leg+"_"+axis+"_joint";
        const auto j=model.JointByName(ecm,name);
        if (j==gz::kNullEntity) throw std::runtime_error("Missing RI joint "+name);
        joints_[i++]=j;
        ecm.CreateComponent(j,c::JointPosition());
        ecm.CreateComponent(j,c::JointVelocity());
        ecm.CreateComponent(j,c::JointForceCmd({0.}));
      }
    }
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);
    options.SetInterOpNumThreads(1);
    session_=Ort::Session(env_,cfg->Get<std::string>("policy_path").c_str(),options);
    Ort::AllocatorWithDefaultOptions alloc;
    const auto dims=session_.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    const auto out=session_.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (session_.GetInputCount()!=1 || session_.GetOutputCount()!=1 ||
        dims.size()!=2 || dims[1]!=235 || out.size()!=2 || out[1]!=12 ||
        std::string(session_.GetInputNameAllocated(0,alloc).get())!=qp::kExpectedInputName ||
        std::string(session_.GetOutputNameAllocated(0,alloc).get())!=qp::kExpectedOutputName)
      throw std::runtime_error("Expected SuperMimic obs_history[1,235] -> actions[1,12]");
    if (cfg->HasElement("trace")) {
      trace_.open(cfg->Get<std::string>("trace"));
      if (!trace_) throw std::runtime_error("Cannot create RI trace");
      trace_<<"t,x,y,z,roll,pitch,yaw,vx,vy,wz,cmd_x,cmd_y,cmd_w,peak_nm,peak_dq\n";
    }
    // 自动测试按模拟时间注入分段恒定指令，避免主机调度抖动。交互模式只收独立仿真话题。
    if (cfg->HasElement("schedule")) {
      heading_feedback_=cfg->HasElement("heading_feedback") && cfg->Get<bool>("heading_feedback");
      std::ifstream file(cfg->Get<std::string>("schedule"));
      Step step;
      while (file>>step.start>>step.cmd[0]>>step.cmd[1]>>step.cmd[2]) schedule_.push_back(step);
      if (!file.eof() || schedule_.empty()) throw std::runtime_error("Invalid command schedule");
    } else {
      node_.Subscribe("/ri/cmd_vel",&VelocityPolicy::OnCommand,this);
    }
  }

  void PreUpdate(const gz::UpdateInfo& info,gz::EntityComponentManager& ecm) override {
    if (info.paused) return;
    const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(info.simTime).count();
    const double now=ns*1e-9;
    qp::ObservationInput obs;
    for (size_t i=0;i<12;++i) {
      const auto& q=ecm.Component<c::JointPosition>(joints_[i])->Data();
      const auto& dq=ecm.Component<c::JointVelocity>(joints_[i])->Data();
      if (q.empty() || dq.empty()) return;
      // SDF 零位已折入站姿。此处还原 URDF 角度，物理仿真不使用硬件电机方向表。
      obs.joint_position[i]=q[0]+qp::kDefaultJointPosition[i];
      obs.joint_velocity[i]=dq[0];
    }
    if (ns<last_ns_) {
      history_.clear();
      action_={};
      next_ns_=0;
      ticks_=0;
      std::lock_guard<std::mutex> lock(mutex_);
      command_={};
    }
    last_ns_=ns;
    if (ns>=next_ns_) {
      if (!base_.WorldPose(ecm) || !base_.WorldAngularVelocity(ecm) || !base_.WorldLinearVelocity(ecm)) return;
      const auto pose=*base_.WorldPose(ecm);
      const auto omega=pose.Rot().RotateVectorReverse(*base_.WorldAngularVelocity(ecm));
      const auto velocity=pose.Rot().RotateVectorReverse(*base_.WorldLinearVelocity(ecm));
      const auto gravity=pose.Rot().RotateVectorReverse({0,0,-1});
      for (int i=0;i<3;++i) {
        obs.base_angular_velocity[i]=omega[i];
        obs.projected_gravity[i]=gravity[i];
      }
      if (!schedule_.empty()) {
        for (const auto& step:schedule_) if (now>=step.start) obs.command=step.cmd;
        // 独立的航向反馈对照试验。仅改变转向指令，不对机身施加外力。
        if (heading_feedback_ && obs.command[0]>0.f) {
          const double error=std::remainder(std::atan2(-pose.Pos().Y(),1.2)-pose.Rot().Yaw(),2*M_PI);
          obs.command[2]=std::clamp(1.5*error,-.6,.6);
        }
      } else {
        std::lock_guard<std::mutex> lock(mutex_);
        current_time_=now;
        if (now-last_cmd_<=.5) obs.command=command_;
      }
      obs.last_action=action_;
      obs.policy_time=(ticks_++ % 30)*.02;
      history_.push(builder_.build(obs));
      auto input=history_.oldestFirst();
      const int64_t shape[]={1,235};
      auto memory=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
      auto tensor=Ort::Value::CreateTensor<float>(memory,input.data(),input.size(),shape,2);
      const char* inputs[]={qp::kExpectedInputName};
      const char* outputs[]={qp::kExpectedOutputName};
      auto result=session_.Run(Ort::RunOptions{nullptr},inputs,&tensor,1,outputs,1);
      const auto* raw=result[0].GetTensorData<float>();
      std::copy_n(raw,12,action_.begin());
      if (!qp::allFinite(action_)) throw std::runtime_error("Nonfinite RI action");
      if (trace_.is_open()) {
        const auto rpy=pose.Rot().Euler();
        trace_<<now<<','<<pose.Pos().X()<<','<<pose.Pos().Y()<<','<<pose.Pos().Z()
              <<','<<rpy.X()<<','<<rpy.Y()<<','<<rpy.Z()<<','<<velocity.X()<<','<<velocity.Y()
              <<','<<omega.Z()<<','<<obs.command[0]<<','<<obs.command[1]<<','<<obs.command[2]
              <<','<<peak_<<','<<peak_dq_<<'\n';
        peak_=peak_dq_=0.;
      }
      next_ns_=ns+20'000'000;
    }
    // 1 kHz PD 只写关节力矩。策略输出是未缩放的上一动作，目标角限幅不改变历史。
    constexpr double lower[]={-1.5,-1.57,-2.53}, upper[]={1.5,3.49,-.84};
    for (size_t i=0;i<12;++i) {
      const double target=std::clamp<double>(qp::kDefaultJointPosition[i]+qp::kDefaultActionScale[i]*action_[i],
                                             lower[i%3],upper[i%3]);
      const double tau=motor(target-obs.joint_position[i],obs.joint_velocity[i]);
      ecm.Component<c::JointForceCmd>(joints_[i])->Data()[0]=tau;
      peak_=std::max(peak_,std::abs(tau));
      peak_dq_=std::max(peak_dq_,std::abs(double(obs.joint_velocity[i])));
    }
  }
 private:
  void OnCommand(const ignition::msgs::Twist& msg) {
    std::lock_guard<std::mutex> lock(mutex_);
    command_={float(std::clamp(msg.linear().x(),-1.,1.)),float(std::clamp(msg.linear().y(),-.8,.8)),
              float(std::clamp(msg.angular().z(),-2.,2.))};
    if (!qp::allFinite(command_)) command_={};
    last_cmd_=current_time_;
  }
  struct Step {double start; qp::Vec3 cmd;};
  std::vector<Step> schedule_;
  bool heading_feedback_{};
  std::ofstream trace_;
  double peak_{}, peak_dq_{}, current_time_{}, last_cmd_{};
  int64_t last_ns_{}, next_ns_{}, ticks_{};
  Ort::Env env_{ORT_LOGGING_LEVEL_WARNING,"ri"};
  Ort::Session session_{nullptr};
  std::array<gz::Entity,12> joints_{};
  gz::Link base_;
  qp::Action action_{};
  qp::ObservationBuilder builder_;
  qp::ObservationHistory history_{5};
  std::mutex mutex_;
  qp::Vec3 command_{};
  ignition::transport::Node node_;
};
}  // namespace indoor_ri

IGNITION_ADD_PLUGIN(indoor_ri::VelocityPolicy,ignition::gazebo::System,
  indoor_ri::VelocityPolicy::ISystemConfigure,indoor_ri::VelocityPolicy::ISystemPreUpdate)
