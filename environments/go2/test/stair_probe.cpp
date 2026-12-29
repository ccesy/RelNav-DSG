// Simulation-only test driver. No ROS messages, TF or hardware control.
// Ground truth measures progress and provides heading correction solely
// in the isolated Fortress policy test, outside the navigation stack.
#include <ignition/msgs/odometry.pb.h>
#include <ignition/msgs/twist.pb.h>
#include <ignition/transport/Node.hh>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <iostream>
#include <thread>

namespace {
std::atomic<double> time_s{0}, lateral{0}, quat_z{0};

void observe(const ignition::msgs::Odometry& m) {
  const auto& p = m.pose().position();
  const auto& q = m.pose().orientation();
  lateral = p.y();
  quat_z = q.z();
  time_s = m.header().stamp().sec() + m.header().stamp().nsec()/1e9;
  std::cout << time_s << " " << p.x() << " " << p.y() << " " << p.z()
            << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << std::endl;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  ignition::transport::Node node;
  node.Subscribe("/go2/odom", observe);
  auto pub = node.Advertise<ignition::msgs::Twist>("/go2/cmd_vel");
  const double speed = std::stod(argv[1]), duration = std::stod(argv[2]);
  while (time_s < duration) {
    ignition::msgs::Twist msg;
    msg.mutable_linear()->set_x(time_s < 0.75 ? 0 : speed);
    msg.mutable_angular()->set_z(time_s < 0.75 ? 0 : std::clamp(-quat_z*4.-lateral*0.35,-0.6,0.6));
    pub.Publish(msg);
    std::this_thread::sleep_for(std::chrono::milliseconds(4));
  }
}
