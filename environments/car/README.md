# indoor_car：3D 雷达 / D435i 仿真小车

ROS 2 Humble + 本机 Gazebo Fortress（`ign gazebo`），无需下载模型或安装 RealSense 驱动。所有几何使用本地 URDF 基本体，`urdf/car.urdf.xacro` 是唯一模型源。该包可独立安装，也可由 `indoor_bringup` 统一启动。

## 车辆与坐标

- 双轮差速，轮半径 0.125 m、轮距 0.55 m，前后低摩擦球形支撑；底盘 0.62 × 0.46 m，整车含轮宽约 0.62 m。
- `base_footprint` 是地面原点；`base_link` 位于其上方 0.235 m。前为 +X、左为 +Y、上为 +Z。
- 里程计 `odom → base_footprint` 由 Gazebo 差速插件生成；`robot_state_publisher` 发布车体、轮子及传感器 TF。
- 雷达原点：相对地面 `(-0.08, 0, 0.715)` m；D435i 外壳原点 `(0.26, 0, 0.48)` m。
- 相机光学坐标遵循 ROS：+Z 向前、+X 向右、+Y 向下。`ignition_frame_id` 和 `optical_frame_id` 显式配置，避免 Fortress 默认 scoped frame 与 ROS TF 不匹配。
- 轮式里程计从零开始，不是世界坐标真值。修改出生位置不会自动建立 `map → odom`。

## 传感器

| 部件 | 默认配置 | ROS frame |
| --- | --- | --- |
| 3D GPU 雷达 | 720 × 64，360° 水平 / −45° 至 +30° 垂直，0.15–50 m，10 Hz | `lidar_link` |
| RGB + 对齐深度 | 640 × 480，87° 水平视场，30 Hz；深度 0.2–10 m，32FC1 / 米 | `camera_color_optical_frame` |
| 双目灰度相机 | 两台独立相机，基线 0.05 m，640 × 480 / 30 Hz | `camera_infra1_optical_frame`、`camera_infra2_optical_frame` |
| D435i IMU | 100 Hz，角速度及加速度含高斯噪声 | `camera_imu_frame` |

雷达相对车体地面坐标高 0.715 m；小车以 0.05 m 离地间隙生成，因此初始雷达离地约 0.765 m。旧版最低仰角 −15°，向下光束与地面的首个交点约在半径 `0.765 / tan(15°) ≈ 2.85 m`，因此地面视图自然出现大圆形空洞；这不是二维雷达。当前 64 条垂直扫描线扩展至 −45°，理论上把地面空洞收敛至约 **0.77 m**；传感器 0.15 m 的最小测距也会留下紧贴雷达的小盲区。点云每帧约 46,080 个采样点。

这是 **D435i 功能近似仿真**，不是实物固件、主动红外投影或 RealSense 噪声模型。灰度双目来自两个真实分离的渲染视点；右相机 `CameraInfo.P[3] = -fx × 0.05`，可用于双目处理。深度由 Gazebo 深度渲染器生成，不通过双目匹配计算。RGB 与深度共享视点及内参，均使用 `camera_color_optical_frame`，可直接叠加；这与真实 D435i 的独立 RGB/深度视场有差异。`camera_depth_optical_frame` 与颜色光学帧重合。IMU 朝向来自仿真，无真实器件的偏置漂移。

双目传感器挂在保留的 `camera_stereo_link` 上，与 RGB-D 物理链接分离，避免 Fortress 自动基线推断把 RGB-D 当成左相机。Gazebo 内部话题含 `left/right` 用于确定左右关系；ROS 仍桥接为 `infra1/infra2`。

## ROS 2 接口

| ROS topic | 类型 / 用途 |
| --- | --- |
| `/cmd_vel` | `geometry_msgs/msg/Twist`，线速度 x、角速度 z |
| `/odom` | `nav_msgs/msg/Odometry` |
| `/joint_states` | `sensor_msgs/msg/JointState` |
| `/tf`、`/tf_static` | 动态和静态坐标变换 |
| `/clock` | 仿真时钟 |
| `/car/lidar/points` | `sensor_msgs/msg/PointCloud2`，含 XYZ、intensity、ring |
| `/car/camera/color/image_raw` | RGB `sensor_msgs/msg/Image` |
| `/car/camera/color/camera_info` | RGB 内参 |
| `/car/camera/depth/image_rect_raw` | 对齐深度图，32FC1、单位米 |
| `/car/camera/depth/camera_info` | 对齐深度内参，与 RGB 相同 |
| `/car/camera/depth/points` | 彩色深度点云 |
| `/car/camera/infra1/image_raw`、`/car/camera/infra2/image_raw` | 双目灰度图 |
| `/car/camera/infra1/camera_info`、`/car/camera/infra2/camera_info` | 双目内参、投影矩阵 |
| `/car/camera/imu` | `sensor_msgs/msg/Imu` |

桥接配置见 `config/bridge.yaml`。速度命令单向 ROS → Gazebo；其余单向 Gazebo → ROS，避免回路。使用仿真时钟的 ROS 节点应设置 `use_sim_time:=true`。命令限幅 ±1.5 rad/s，前进最大 1.2 m/s、后退最大 0.6 m/s。差速插件保持上次命令，停止时必须发送零速度。

已有 `indoor_site` 仿真世界时单独生成车辆（不要与总启动器重复启动）：

```bash
ros2 launch indoor_car car.launch.py bridge_clock:=true
ros2 run teleop_twist_keyboard teleop_twist_keyboard
```

降低渲染负载或提高图像分辨率：

```bash
ros2 launch indoor_car car.launch.py bridge_clock:=true camera_width:=640 camera_height:=480 camera_rate:=30 lidar_samples:=720 lidar_channels:=32
```

`car.launch.py` 支持 `x/y/z/yaw` 与 `world` 参数；默认由总启动器提供 `/clock`；独立启动时启用 `bridge_clock:=true`，时钟路径自动使用指定世界名。已有其他时钟桥时不要重复启用。Gazebo 世界必须加载 Physics、UserCommands、SceneBroadcaster、Sensors（Ogre2）和 Imu 系统。

`lidar_min_angle` / `lidar_max_angle` 使用弧度，默认 −0.7854 至 +0.5236（−45° 至 +30°）。降低通道数可减轻 GPU 负载，但只增加通道数、不扩大向下视场，地面空洞半径不会改变。

## 静态校验

```bash
xacro environments/car/urdf/car.urdf.xacro > /tmp/indoor_car.urdf
ign sdf -p /tmp/indoor_car.urdf > /tmp/indoor_car.sdf
ign sdf -k /tmp/indoor_car.sdf
```

运行验证由总目录 `environments/scripts` 中的检查工具完成。传感器频率按仿真时间设置，实际墙钟吞吐取决于显卡和实时系数。

开发依据：[Gazebo Sensors 6 的 CameraSensor](https://github.com/gazebosim/gz-sensors/blob/ign-sensors6/src/CameraSensor.cc)、[RGB-D 光学坐标与点云](https://github.com/gazebosim/gz-sensors/blob/ign-sensors6/src/RgbdCameraSensor.cc)、本机 SDFormat 12 与 Gazebo 6 示例。
