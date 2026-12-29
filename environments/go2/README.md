# Unitree Go2 + 头部 D435i

本地 ROS 2 包 `indoor_go2` 使用宇树官方 Go2 URDF、COLLADA 网格、质量和碰撞体，适配 Gazebo Fortress 6 / ROS 2 Humble。D435i 安装在头部前上方眼睛位置，随机器人进入现有 `indoor_site` 环境和交互道具场景。

![Go2 在实际 Gazebo 室内场景中站立](docs/go2_in_gazebo.png)

## 启动

在项目根目录执行：

```bash
./environments/run.sh build
./environments/run.sh run robot:=go2 rviz:=true
```

行走控制：`./environments/run.sh run robot:=go2 locomotion:=true imu_rate:=500`，然后在同一 ROS domain 发布 `/cmd_vel` 或运行键盘 teleop。

服务端模式：`./environments/run.sh headless robot:=go2`。仍可用 `robot:=car` 启动原来的差速小车。一次总启动选择一种机器人，因为 `/robot_description`、`/odom`、`/joint_states` 与公共 TF 帧没有多机器人命名空间隔离。

`x/y/yaw` 设置出生位置和朝向；`z` 是足底额外离地间隙，默认 0.05 m，Go2 启动器自动加上 0.3188 m 站立躯干高度。机器人落地后的躯干高度约 0.315 m。相机可用 `camera_width:=848 camera_height:=480 camera_rate:=30` 调整。

## 当前策略与已知限制

`locomotion:=true` 默认使用 [rl_sar Go2 HIMLoco](https://github.com/fan-ziqi/rl_sar/tree/376d42c9b128f963ab08579762d5a216a976ce39/policy/go2/himloco)。按原始 URDF 中髋、大腿各 23.7 N·m 和小腿 45.43 N·m 的力矩上限仿真。Fortress 物理测试中平地和 18 级台阶下行通过，15 cm 和 17 cm 上行均在首阶附近停滞。此策略尚未通过楼梯准出。如已在本地保留旧模型，可在 `go2.launch.py` 指定 `velocity_policy:=/绝对路径/go2_robot_lab.onnx` 复测旧策略。模型来源和校验值见[策略清单](assets/velocity_policy_provenance.json)。

## 当前能力

- 真实四条腿、12 个活动关节，完整碰撞、重力和力矩限幅，关节 PD 控制保持站立；没有固定在世界上，也没有隐形车轮。
- 已接通 ROS 2 的关节位置命令、关节状态、TF，以及头部 RGB、对齐深度、双目灰度和 IMU。
- 默认提供站立和单关节控制；添加 `locomotion:=true` 后，`/cmd_vel` 驱动 Go2 速度策略，以 50 Hz 推理并由关节 PD 输出力矩。零速度或超过 0.5 秒仿真时间未收到指令时，使用原有站姿 PD 停稳。策略来源、模型哈希和输入/输出尺度见 `assets/velocity_policy_provenance.json`。
- 本配置不带新增 3D 雷达；已有小车的 64 线雷达配置保持可用。Go2 的 RGB-D 点云是相机深度点云。
- 默认 `/odom` 来自 Gazebo 3D 真值。添加 `ground_truth_topics:=true` 后只在 `/simulation/odom` 和 `/simulation/tf` 发布真值，便于 OpenVINS 独占导航 TF。真值不进入估计器或规划器。

## 头部相机

银色外壳中心相对 `base_link` 为 `(0.327, 0, 0.055)` m，两侧镜头形成 0.05 m 基线；渲染视点 X≈0.34246 m。相机和 IMU 一起绕机体 +Y 下倾 15°，光学坐标 +Z 向前、+X 向右、+Y 向下。

这是功能近似的 D435i：RGB-D 深度由渲染器生成，左右灰度图来自两个独立视点；未模拟真实固件、主动红外投影和双目匹配算法。

[实际头部相机画面](docs/head_camera.png)

| ROS 接口 | 类型 / 内容 |
| --- | --- |
| `/go2/camera/color/image_raw` | RGB 图像 |
| `/go2/camera/depth/image_rect_raw` | 32FC1 深度，单位米 |
| `/go2/camera/depth/points` | RGB-D PointCloud2，XYZ 为前/左/上，frame 为 `camera_color_frame` |
| `/go2/camera/infra1/image_raw`、`infra2/image_raw` | 左右双目灰度图 |
| `/go2/camera/{color,depth,infra1,infra2}/camera_info` | 内参与投影矩阵 |
| `/go2/camera/imu` | sensor_msgs/Imu，500 Hz |
| `/joint_states` | 12 个活动关节位置 |
| `/odom`、`/tf`、`/tf_static`、`/clock` | 仿真状态和坐标树 |
| `/go2/joints/<joint>/cmd_pos` | std_msgs/Float64 关节目标，弧度 |

默认 `imu_rate:=500` 将 IMU 与世界的 0.002 秒物理步进同步；本地行走 VIO 验证使用此参数，避免 100 Hz 抽样遗漏足端接触的加速度脉冲。

默认四路图像 848×480、30 Hz。深度与 RGB 对齐，使用 `camera_color_optical_frame`；左右相机分别使用 `camera_infra1_optical_frame` 和 `camera_infra2_optical_frame`。

## 关节坐标与控制

为了让 Gazebo 从弯腿站姿开始，而不是从直腿姿态摔落，导入器将站姿写入关节原点，并相应平移关节限位。当前 ROS 关节值是**相对站姿的偏移量**：

```text
官方 URDF 关节角 = 当前 ROS 关节角 + standing_joint_offsets.json 中的偏移
髋关节偏移 0；大腿偏移 +0.8；小腿偏移 -1.6（rad）
```

站立时目标均为 0；重力下实际位置会有小幅 PD 误差。TF、限位和模型碰撞使用同一坐标定义。接入已有 Unitree 控制策略时必须转换角度，不能直接照搬硬件角度命令。

小幅控制示例（先启动 Go2）：

```bash
source /opt/ros/humble/setup.bash
ros2 topic pub --once /go2/joints/FL_thigh_joint/cmd_pos std_msgs/msg/Float64 '{data: 0.12}'
# 恢复站立目标
ros2 topic pub --once /go2/joints/FL_thigh_joint/cmd_pos std_msgs/msg/Float64 '{data: 0.0}'
```

`locomotion:=true` 时由速度策略独占关节力矩，以上单关节位置命令仅用于默认站立模式。

四腿前缀为 `FL/FR/RL/RR`，每条腿关节后缀为 `hip_joint/thigh_joint/calf_joint`。大幅或不协调的关节命令会导致真实失稳，不具备自动步态恢复功能。

## 校验和来源

```bash
./environments/run.sh check-go2
# 另一个终端，对运行中的 Go2 做只读消息和站立验收
./environments/run.sh smoke-go2 --timeout 120 --output environments/.runtime/go2/smoke.json
```

旧版水平相机曾在完整室内世界实测：12 个关节、RGB-D、双目、IMU 和 TF 数据有效，50 mm 基线与右目内参一致；连续 5 秒仿真时间站立，机身高度约 0.31463 m，最大 roll/pitch 约 0.0005 rad。关节命令桥另行验证了小幅大腿关节动作和恢复。

实测数据见 [validation.json](docs/validation.json)。静态检查也确认机器人没有固定到世界、没有替代行走的轮子；原差速小车和场景检查仍通过。

资源来自 [Unitree 官方 go2_description](https://github.com/unitreerobotics/unitree_ros/tree/master/robots/go2_description)，按其 BSD-3-Clause 许可保留 `assets/UNITREE_LICENSE`。原始 URDF、本地网格 SHA256 和改动记录在 `assets/`；运行时无需联网下载。

`scripts/build_model.py` 可从保留的上游 URDF 离线重新生成适配模型。修改相机安装、站姿或碰撞后需重新构建、重启仿真并运行校验。相机宏位于 `urdf/d435i.xacro`，桥接配置位于 `config/bridge.yaml`。

## RViz 时间与资源检查

`Detected jump back in time. Resetting RViz` 表示仿真时钟倒退，常见原因是旧 Gazebo 服务未退出，多个服务共用 Transport 分区。即使 ROS `/clock` 只有一个桥，也可能转发多个 Gazebo 时钟。总启动现已为每次运行分配独立分区，并分别管理服务端和 GUI，防止退出时遗留子进程；同一 ROS domain 的重复启动会被阻止。

运行 `python3 environments/scripts/check_clock.py` 可检查时钟是否单调递增。若使用 `ign topic` 排查，需要先设置启动日志打印的 `IGN_PARTITION`。

Go2 网格使用 `file://` URI，满足 RViz 资源加载要求；不要改成无协议的绝对路径。`Stereo is NOT SUPPORTED` 是 RViz 显示设备的立体渲染提示，与 D435i 左右目数据无关。

## RelNav 全局验证状态

已提供 `relnav_go2.launch.py`，连接仿真传感器、cuVSLAM 或 OpenVINS、RGB-D 回环、Hydra、Nav2 和关节力矩策略。当前短程导航与回环链路已有运行证据，但长转向路线出现 VIO 漂移，全局验收仍未通过。启动方法见 [ReLNav 主机部署](../../RelNav-DSG/README.md#主机部署)。不要将此模型的动态站立/行走通过等同于全局定位导航通过。
