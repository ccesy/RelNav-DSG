# ReLNav-DSG 仿真环境

该目录独立于定位算法。包括 ROS 2 Humble / Gazebo Fortress 室内世界与道具、Go2 URDF/Xacro/网格、相机/IMU、12 关节控制和速度策略、差速小车、ROS 桥接、RViz、启动及校验脚本。仅用于仿真，不包含实体 Go2 驱动或硬件凭证。

从 `RelNav-DSG` 根目录执行。默认仿真目录为同级的 `../environments`，旧目录仍可回退使用。若另行移动，可设置 `export RELNAV_ENV_ROOT=/绝对路径/environments` 供 `relnav.sh` 使用。

```bash
../environments/run.sh build
../environments/run.sh check
../environments/run.sh check-go2
ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=202 ../environments/run.sh headless \
  robot:=go2 locomotion:=true ground_truth_topics:=true imu_rate:=500
```

后续仿真统一使用 **640×480 @ 30 FPS**（仿真时间），适用于 RGB、对齐深度和左右相机。Go2 的 VIO 和完整 SLAM 使用 500 Hz IMU。固定输入评测使用 `../benchmark/new-data/*-1`，`../benchmark/data` 仅保留作历史对照。

有桌面时将 `headless` 改成 `run`。固定路线可选择 `world_profile:=standard`（默认）或 `world_profile:=near_texture`（只增加近纹理板，不增加碰撞）。切回差速小车：`robot:=car`。构建需要已有 ROS 2 Humble、Gazebo Fortress、ros_gz、colcon、xacro、OpenCV core/dnn 和 ignition-gazebo6 开发文件；无头渲染需可用 EGL。

- 仿真 Go2 速度接口：`/cmd_vel`，类型 `geometry_msgs/msg/Twist`；需启用 `locomotion:=true`。
- 默认站立模式可用 `/go2/joints/<joint>/cmd_pos`（弧度偏移），`/joint_states` 用于反馈。速度策略模式独占关节力矩。
- 传感器在 `/go2/camera/`；启用 `ground_truth_topics:=true` 后，`/simulation/odom` 与 `/simulation/tf` 只供评估，不应输入定位。
- 接口详情见 [环境 README](../environments/README.md)、[Go2 文档](../environments/go2/README.md) 与 [接口契约](../environments/config/platform_contract.yaml)。
- 第三方许可不是统一授权。Unitree 与速度策略的许可证、来源和哈希保留在 `../environments/go2/assets/`；部分 ManiSkill 资产的本地许可与出处注明 CC BY-NC 4.0，保留署名、许可和修改说明，勿将其视作商业可用。见 [ManiSkill 资产说明](../environments/site/assets/MANISKILL_YCB.md)。
- 不提交 `build`、`install`、`log`、`.runtime`、录包、历史截图之外的运行产物、缓存或虚拟环境。

## 本地验证边界

在隔离副本中四个 ROS 包构建通过，默认场景与 Go2 资源静态检查通过。近纹理场景 Gazebo 启动短测读取 13 路话题，Go2 完成 2 秒站立检查，`/cmd_vel` 对应 `go2_bridge`。这次短测没有发送非零速度命令，不是步态或定位验收。
