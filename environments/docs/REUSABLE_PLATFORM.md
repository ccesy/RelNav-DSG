# 可复用仿真平台契约

`environments` 应作为一个独立的 ROS 2 仿真平台使用。Gazebo、场景和小车是平台核心；Nav2、SuperNav、强化学习策略和自写 ROS 节点都是客户端。客户端不应读取 SDF/XML 或直接依赖 Gazebo Transport 来控制车辆，只使用版本化的 ROS 接口。

统一契约见 [`config/platform_contract.yaml`](../config/platform_contract.yaml)。当前单车启动使用全局话题，后续多车时在 ROS namespace 外层加前缀，消息类型和坐标系不变。

该契约目前对应默认差速小车。Go2 使用独立的 [go2_contract.yaml](../config/go2_contract.yaml) 能力配置：D435i、站立、关节位置控制和仿真真值里程计可用；速度行走及 3D 雷达不可用。客户端应先选择机器人能力配置，不能假定所有模型都实现 `/cmd_vel` 或 `base_footprint`。

## 核心层

启动核心仿真：

```bash
./environments/run.sh build
./environments/run.sh run
```

核心层只负责：

- Gazebo Fortress 世界、道具和碰撞；
- `base_footprint → base_link → 传感器` TF；
- `odom → base_footprint` 轮式里程计；
- `/clock`、RGB-D、双目、IMU、64 线 3D 点云；
- `/cmd_vel` 速度控制和停止时归零。

任何项目都可以只订阅 `/car/camera/color/image_raw`、`/car/camera/depth/image_rect_raw`、`/car/lidar/points` 和 `/odom`，也可以只发布 `/cmd_vel`。这使视觉导航、激光导航、模仿学习和传统 ROS 节点共享同一场景和同一辆车。

## 导航层

Nav2 是可选层，不应写入核心小车包。它使用：

- `map → odom → base_footprint` 的标准 TF 链；
- `nav2_msgs/action/NavigateToPose` 作为高层目标接口；
- `/car/lidar/points` 作为动态障碍来源；
- `/cmd_vel` 作为最终速度接口。

SLAM、AMCL、已知地图、局部规划器和代价地图参数放在单独的 `navigation` 包。其他导航项目可以绕过 Nav2，直接使用点云和里程计；也可以只使用 Nav2 action，不感知 Gazebo。

静态场景布局在 `site/config/layout.json`，适合生成已知地图和评测真值。可移动道具不要写进静态地图，必须依赖实时点云或项目自己的物体状态估计。

## Agent 层

SuperNav 需要一个 ROS 适配器，其他 Agent 可以使用不同适配器：

```text
SuperNav / 自研 Agent / RL policy
          ↓ 适配器
ROS 2 contract: observe + goal/action + stop
          ↓
Nav2 action 或 /cmd_vel
          ↓
indoor_car + indoor_site
```

适配器职责是把项目自己的动作格式转换成 ROS 标准消息，并负责超时、取消、停止和错误返回。SuperNav 的像素目标适配器应同步读取 RGB、深度、CameraInfo 和 TF，再将物体表面点转换成车体可到达的停靠点；不要把桌面物体坐标直接当成底盘目标。

## 任务与评测层

任务文件只描述任务和出生状态，不把内部 SDF 路径暴露给导航 Agent：

```yaml
task_id: find_mustard_01
scene: indoor_site
instruction: 找到黄色芥末瓶并停在展示桌前
spawn: {x: 0.0, y: 0.0, yaw: 0.0}
goal:
  semantic_label: 黄色芥末瓶
  success_radius_m: 0.8
```

评测器单独读取 `props.json`、轨迹、碰撞和到达状态，计算成功率、路径长度、耗时、碰撞次数。SuperNav、Nav2 和学习策略应输出同一种轨迹记录格式，这样可以在同一场景下比较它们。

## 适配新项目的最小检查

新项目只需要验证以下接口：

```bash
source /opt/ros/humble/setup.bash
source environments/install/setup.bash
ros2 topic hz /car/lidar/points
ros2 topic echo /odom --once
ros2 run tf2_ros tf2_echo odom base_footprint
ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist '{}'
```

需要高层导航时，额外检查 `/navigate_to_pose` action 和 `map → odom` 是否由定位模块提供。Nav2 文档也要求这条 TF 链：`map → odom` 通常由 AMCL/SLAM 提供，`odom → base_link` 由里程计提供。[Nav2 TF 说明](https://ros-navigation.github.io/mkdocs.nav2.org/lyrical/configuration_and_development/first_time_robot_setup_guide/transformation/setup_transforms/)

这种分层方式把可复用部分固定在 ROS 消息、TF、单位、QoS 和任务记录上；每个项目只维护自己的规划器、Agent 或评测适配器。
