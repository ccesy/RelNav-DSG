# 大型室内场景与传感器小车

[RI4438 四足仿真](ri/README.md) 支持 SuperMimic 50k 和 trot 25k 的 Gazebo 测试，以及 MuJoCo 的盲走和视觉策略对照。在仓库根目录执行 `./environments/run.sh check-ri` 可复测平地运动。

使用本机已有的 **Gazebo Fortress 6.18 / ROS 2 Humble**。场景、模型、桥接、启动及构建产物都收纳在 `environments/`。目录名统一使用 `environments`。

## 场景与车辆

室内场景 **60 × 40 m，2400 m²**，包含 22 个功能房间、44 个门洞、861 个静态几何模型。办公室、会议室、实验室、仓库、服务器机房、接待和休息区通过多条走廊连通。墙、门楣、桌椅、电脑、货架、机柜、托盘等均提供立体遮挡和碰撞。省略屋顶以便俯瞰室内。

小车为双轮差速底盘，配置 **360°、64 线 3D 雷达**以及 **D435i 功能近似模型**：RGB、对齐深度、50 mm 基线左右双目和 IMU。雷达垂直视场为 −45° 至 +30°，减少地面盲区。包含惯量、碰撞、轮关节、里程计及完整 TF。深度来自渲染器，未模拟主动红外投影、真实 RealSense 固件或双目匹配算法。

![室内平面图](site/docs/floorplan.svg)

[三维场景示意图](site/docs/preview.png)由实际 SDF 几何离线绘制，不是 Gazebo 运行截图。

已加入 **15 个道具实例**：真实 ManiSkill YCB 纹理物体、ManiSkill 滑台摆杆展品，以及原创彩色推箱、展示桌、路标和活动抽屉柜。均随主启动器自动加载。[实际 Gazebo 道具画面](site/docs/maniskill_ycb_gazebo.png) · [道具位置和 ROS 2 交互命令](site/docs/PROPS.md)

| 目录 | 内容 |
| --- | --- |
| `site/` | `indoor_site` 包：场景 SDF、生成器、布局 JSON、平面图 |
| `car/` | `indoor_car` 包：Xacro 小车、传感器、ROS 桥接和独立启动器 |
| `go2/` | `indoor_go2` 包：宇树 Go2、12 关节站立控制、头部 D435i |
| `bringup/` | `indoor_bringup` 包：统一启动、时钟桥、RViz 配置 |
| `config/platform_contract.yaml` | SuperNav、Nav2、学习策略和其他 ROS 项目共享的接口契约 |
| `docs/REUSABLE_PLATFORM.md` | 平台分层、任务格式和新项目接入说明 |
| `scripts/` | 静态校验及运行时消息、TF、运动检查 |
| `build/`、`install/`、`log/`、`.runtime/` | 自动生成的构建及诊断文件，已忽略版本控制 |

## 一键启动

在项目根目录的**本机桌面终端**执行：

```bash
./environments/run.sh build
./environments/run.sh run
```

首次 `run` 会在缺少安装空间时自动构建。修改模型、配置或启动文件后可重新执行 `build`。脚本自动加载 `/opt/ros/humble/setup.bash` 与本项目安装空间，不安装或替换系统组件。

总启动器分别管理 Gazebo 服务端和 GUI，关闭 GUI 或按 Ctrl+C 会关闭整套进程。默认每次启动使用新的 Gazebo Transport 分区，避免旧服务端的时钟混入；同一个 `ROS_DOMAIN_ID` 只允许启动一套本项目仿真。并行实验需分别设置 `ROS_DOMAIN_ID`；如显式设置 `IGN_PARTITION`，也应为每套实验使用不同值。ROS 客户端只需匹配 ROS domain，直接使用 `ign topic/service` 时还需使用启动日志打印的分区。

打开 RViz 的点云和相机视图：

```bash
./environments/run.sh run rviz:=true
```

切换为宇树四足 Go2，并加载同一室内场景：

```bash
./environments/run.sh run robot:=go2 rviz:=true
```

Go2 已接入头部 D435i 近似模型、12 关节、TF 与站立仿真。默认只站立；`robot:=go2 locomotion:=true` 启动仿真行走策略，通过 `/cmd_vel` 控制。详细接口、关节角偏移和实测图片见 [go2/README.md](go2/README.md)。`robot:=car` 仍为默认配置。下文的雷达和小车运动命令针对 car。

在仓库根目录执行 `./environments/run.sh run robot:=go2 world_profile:=campus`，可在启动时选择带楼梯、两层走廊和室外区域的测试场景。

在第二个终端控制小车：

```bash
./environments/run.sh teleop
```

按 `i` 前进、`,` 后退、`j/l` 转向、`k` 停车；Ctrl+C 退出。差速插件保持最后一次速度指令，使用自定义控制节点时请在停止时发布零速度。

无桌面时使用 Ogre2/EGL，仍需要能渲染的图形驱动：

```bash
./environments/run.sh headless
```

降低渲染负载：

```bash
./environments/run.sh run camera_width:=320 camera_height:=180 camera_rate:=10 lidar_samples:=360 lidar_channels:=32 lidar_rate:=5
```

统一启动器默认图像为 848 × 480 @ 30 Hz，IMU 为 500 Hz，小车雷达为 720 × 64 @ 10 Hz。频率均基于仿真时间，实际吞吐取决于实时系数。可选 `x/y/z/yaw` 调整出生位置、`paused:=true` 暂停启动。默认出生点 `(0,0,0.05)` 位于中央十字路口；自定义位置需自行避开家具和墙体。

## ROS 2 接口

这些接口属于平台公共契约，具体字段、单位、坐标系和 QoS 见 [`config/platform_contract.yaml`](config/platform_contract.yaml)。SuperNav 以及其他导航项目都应通过这些接口接入。

| 话题 | 类型 |
| --- | --- |
| `/cmd_vel` | `geometry_msgs/msg/Twist`，ROS → Gazebo |
| `/odom` | `nav_msgs/msg/Odometry` |
| `/joint_states` | `sensor_msgs/msg/JointState` |
| `/tf`、`/tf_static`、`/clock` | 坐标树和仿真时钟 |
| `/car/lidar/points` | `sensor_msgs/msg/PointCloud2`，三维雷达点云 |
| `/car/camera/color/image_raw` | RGB 图像 |
| `/car/camera/depth/image_rect_raw` | 深度图，32FC1、米 |
| `/car/camera/depth/points` | RGB-D 点云 |
| `/car/camera/infra1/image_raw`、`/car/camera/infra2/image_raw` | 左右双目灰度图 |
| `/car/camera/{color,depth,infra1,infra2}/camera_info` | 各路内参与投影矩阵 |
| `/car/camera/imu` | `sensor_msgs/msg/Imu` |

开发自己的 ROS 节点时，先加载环境，使用 `use_sim_time:=true`，传感器订阅建议使用 `qos_profile_sensor_data`：

```bash
source /opt/ros/humble/setup.bash
source environments/install/setup.bash
ros2 topic list
ros2 topic hz /car/lidar/points
ros2 topic echo /odom --once
# 明确停车
ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist '{}'
```

TF 主链为 `odom → base_footprint → base_link → 传感器/光学帧`。RGB 与对齐深度共享光学视点。轮里程计从零开始；本项目未包含 SLAM、地图定位或自主导航节点。

## 检查与验证状态

```bash
# 无需启动 Gazebo：解析模型、检查桥接及房间连通性
./environments/run.sh check
python3 environments/scripts/check_platform_contract.py

# 启动仿真后，在另一个终端检查实际传感器消息、时间戳和 TF
./environments/run.sh smoke --timeout 90
python3 environments/scripts/check_clock.py

# 在默认出生点额外执行短距离前进并停车，确认速度命令和里程计
./environments/run.sh smoke --timeout 90 --drive --output environments/.runtime/smoke.json
```

已验证：三个 ROS 2 包构建、场景及车辆 SDF 校验、启动参数解析；按 0.46 m 保守车体半径并计入栅格误差后，全部 22 个房间目标点均可从出生点到达。检查还覆盖多线雷达、双目基线、消息坐标帧及桥接方向。

2026-11-27 已在本机 Fortress 实际加载含道具的完整场景，RGB-D、左右双目、IMU、720×64 点云、时钟和 TF 检查通过；道具落地、接触推动、关节运动及限位测试通过。原先的沙箱阻碍已解除。验证范围及命令见道具文档，未据此宣称 SuperNav 自主导航或小车机械臂操作已实现。

场景修改参见 [site/README.md](site/README.md)，车辆参数及 D435i 近似范围参见 [car/README.md](car/README.md)。模型和纹理已打包，无 Fuel 模型下载依赖。

实现参考：[Fortress 传感器系统](https://gazebosim.org/docs/fortress/sensors/)、[Gazebo/ROS 桥接](https://github.com/gazebosim/ros_gz/tree/ros2/ros_gz_bridge)、[Fortress 相机基线推断](https://github.com/gazebosim/gz-sim/blob/ign-gazebo6/src/systems/sensors/Sensors.cc)。
