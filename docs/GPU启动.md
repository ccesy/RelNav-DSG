# Go2 GPU 导航

本文记录早期 OpenVINS 工作站配置。当前版本默认使用 cuVSLAM，启动参数、依赖和构建步骤见 [ReLNav 主机部署](../RelNav-DSG/README.md#主机部署)。

在本机 Ubuntu 22.04 和 ROS 2 Humble 终端运行。若激活了 Conda，先退出该环境。以下命令从 RelNav-DSG 根目录执行。

## 日常启动

```bash
./relnav.sh full
```

默认启动 Gazebo Go2、OpenVINS、TensorRT 语义分割、Hydra、Nav2 和本机 CUDA 版 llama-server。服务监听 127.0.0.1:8080。仿真已在同一 ROS 域单独运行时，追加 `start_simulation:=false`。无界面运行可追加 `gui:=false`。在启动终端按 Ctrl+C 结束。

另开终端并使用与启动时相同的 ROS_DOMAIN_ID 和 ROS_LOCALHOST_ONLY，执行以下检查。

```bash
./relnav.sh check-gpu
```

检查会等待最多 90 秒，核对两个计算进程的显存、模型服务健康状态、语义标签、机身里程计和场景图消息。首次静止初始化需要一定仿真时间。该检查不会让机器狗运动，也不验证导航到达率。

## 构建和切换

- `./relnav.sh setup-gpu` 在本机重新准备 GPU 依赖、编译分割节点、生成引擎并构建 CUDA 版 llama-server。日常启动无需重复执行。
- `./relnav.sh build` 重建本地导航工作空间，默认选择 GPU 后端。
- `RELNAV_SEGMENTATION=cpu ./relnav.sh full` 使用已有 CPU 分割和 CPU 版 llama-server。
- `./relnav.sh prepare` 验证或下载默认 Qwen 权重，再启动系统。

## 本机文件

运行时依赖位于 `.runtime/gpu` 和 `.runtime/cublas`，TensorRT ROS 包安装在 `.runtime/trt`，CUDA 版模型服务在 `.runtime/llama-gpu`。驱动使用主机已有的 NVIDIA 驱动。脚本只在子进程设置库搜索路径。

`.runtime/models` 存放本机已准备好的 ORBvoc.yml.gz、yolov8n-seg.onnx、yolov8n-seg-fp16.engine 和 Qwen GGUF。该目录不受 Git 跟踪。迁移机器时请保留词典、ONNX 和 GGUF，并在目标机重建 TensorRT 引擎。本机脚本指定 RTX 4060 的计算能力 8.9，使用其他型号前请核对。

Go2 的 OpenVINS 配置启用了 stationary_mode=velocity 和 0.1 m/s 速度观测标准差，以便站立时发布里程计。仿真真值用于评估和显示对齐。

## 对齐 RViz 与查看指令反馈

在项目根目录运行 `./relnav.sh full`，在两个新终端分别运行 `./relnav.sh rviz` 和 `./relnav.sh feedback`。等待 VIO 和 Hydra 初始化。内置仿真用同时刻的仿真位姿与估计位姿一次性对齐显示帧 `gazebo_view`，保留后续估计漂移。导航仍使用原来的 map、odom 和 base_link。深度点云 `/go2/camera/depth/points` 使用前左上的 `camera_color_frame`，彩色和深度图像继续使用光学坐标。

单独启动仿真时，若已有 `/simulation/odom` 且导航以 `start_simulation:=false` 启动，可另开终端运行以下命令并保持运行。没有真值时，把 RViz 的 Fixed Frame 设为 `map` 或 `base_link`。

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 run relnav_bringup gazebo_view.py --ros-args -p use_sim_time:=true
```

反馈窗口只读。图像分割出现 chair 表示相机当前识别到了椅子。Hydra 还需将其建成可达物体节点。发送指令后，启动终端会记录请求编号，反馈窗口会显示新决策与执行状态。需要澄清时不会规划行走，观察目标后需重新发送指令。

## 测试 VIO、回环和 RViz 点击导航

先结束同一 ROS 域中的其他仿真与导航启动进程。用系统 ROS 2 环境，在仓库根目录分别开两个终端。

```bash
./relnav.sh test-vio
```

```bash
./relnav.sh rviz-vio
```

第一条命令包含 Go2 仿真、OpenVINS、GPU 图像分割、RGB-D 关键帧与回环、Hydra 建图及优化和 Nav2。该模式不加载 Qwen 与语言目标规划器。初始化时保持站立，等待 lifecycle_manager_click 显示 Managed nodes are active，并确认 gazebo_view 已对齐。初始 odom 尚未生成时可能短暂出现 TF 等待或丢帧。

| RViz 图层 | 内容 |
| --- | --- |
| OpenVINS Odometry | 青色，/ov_msckf/odom_base 的机身轨迹，按当前 map→odom 整体对齐 |
| Hydra Optimized | 绿色，/hydra/backend/pose_graph 优化关键帧轨迹，出现第二个关键帧后才能连线 |
| Accepted Loops | 红线，后端标记为 LOOPCLOSE 的边。两端重合时参考终端计数 |
| Hydra Backend Mesh | /hydra_visualizer/mesh，后端三维网格 |
| Hydra Free Space | /relnav/free_space，局部 GVD 切片，按当前 Hydra 版本的积分坐标使用 odom |
| Nav2 Plan | 橙色，/plan，当前规划路径 |

使用工具栏 2D Goal Pose 在目标位置按下左键，拖出朝向后松开。滚轮缩小视图可选择远处的点。三维网格遮挡时可取消勾选 Hydra Backend Mesh。新点击会取消旧任务并执行最新目标，连续点击只保留最后一次。另开终端运行 `./relnav.sh cancel` 可取消当前任务并清除待发目标。不要同时键控。

全局规划使用 odom 下固定的 80 × 80 米代价地图，范围为每轴 [-40, 40) 米，覆盖当前 60 × 40 米仿真建筑。允许直接选远点和未知区，无需先有 Hydra 栅格。NavFn 根据深度更新的障碍规划，局部控制器继续实时避障。未知区可能有墙或封闭空间，后续观测可能导致改道或导航失败。橙色 /plan 表示当前路线，到达结果看启动终端。

回环测试可改用 `../environments/run.sh teleop -p speed:=0.3 -p turn:=0.5`。通过有明显纹理的区域，间隔至少 25 秒仿真时间后以接近原视角重访。每移动约 0.35 米或转向 15 度触发关键帧候选。用 `ros2 topic echo /clock --once` 查看仿真时间。看终端的“当前接受的回环边”计数变化，结合红线和轨迹观察。近邻重观测也可能产生回环边，评估长路线漂移需另做轨迹误差对比。

如需查看数值，在系统 ROS 环境执行 `ros2 topic echo /ov_msckf/odom_base --field pose.pose`。结束时先取消未完成的目标，再在两个启动终端按 Ctrl+C。

## Gazebo 实时倍率和场景选择

`./relnav.sh test-vio`、`./relnav.sh full` 和 `./relnav.sh vio` 内置仿真默认使用 `world_profile:=fast`。修改场景需要重启仿真，重启前请保存需要的地图和轨迹。单独使用 `../environments/run.sh run` 仍默认加载原版，可追加 `world_profile:=fast`。

性能版合并固定建筑和家具，保留几何、材质及碰撞位置。9 个 YCB 动态道具保留视觉网格、质量、惯性与摩擦，用包围盒近似碰撞。杯柄、曲面接触和滚动行为会有差异，静态部件的模型名称也会改变。测试精确道具交互或依赖原始模型名时，请用 `./relnav.sh test-vio world_profile:=standard`。近纹理版本可选 `near_texture_fast` 或 `near_texture`。

等待初始化完成，在相同 ROS 域的新终端执行 `./relnav.sh rtf`。脚本用 8 秒真实时间内的 /clock 增量计算倍率，1.0 表示实时。测量时保持仿真播放。物理步长仍为 0.002 秒，IMU 500 Hz，旧版图像为 640×480、30 Hz。当前 Go2 默认图像为 848×480、30 Hz，频率均以仿真时间计。需要进一步减轻渲染负担时可使用 `./relnav.sh test-vio gui:=false` 并单独启动 RViz。

修改场景源文件或道具参数后执行 `../environments/run.sh build` 重新生成性能版。

## 查看与评估原始 VIO

在 `./relnav.sh test-vio` 和 `./relnav.sh rviz-vio` 中查看青色 OpenVINS Odometry。绿色轨迹为后端优化结果。若要观察视觉前端，RViz 的 Add → By topic → /ov_msckf/trackhist → Image 可以显示特征跟踪。原始机身里程计为 /ov_msckf/odom_base，500 Hz 包含 IMU 传播。

在仓库根目录的新终端运行以下命令，同时让仿真 Go2 走一段包含直行和转向的路线。评估器只读，不会发出运动指令。单独运行 `./relnav.sh vio` 时也可以使用评估器。

```bash
./relnav.sh eval-vio --seconds 60
```

采集从启动评估器开始，默认 60 秒仿真时间，可按 Ctrl+C 提前计算。按消息时间戳同步 /simulation/odom 和 /ov_msckf/odom_base 的 base_link 位姿。只在首帧对齐 XYZ 与航向，保持尺度固定，不使用 Hydra 的后端修正。轨迹在真值时间轴上配对，跳过需要外推或跨越超过 50 毫秒采样空隙插值的位姿。时间回退时请重新评估。

每次输出到 `.runtime/vio-eval/<时间戳>/`。trajectory.png 左侧比较水平轨迹，右侧显示三维位置误差。metrics.json 记录 ATE、航向误差、1 秒 RPE 的均方根以及终点误差。truth.tum、vio_aligned.tum 为配对轨迹，vio_raw.tum 是未对齐的原始估计。终点误差为同一时刻估计与真值的距离，路线无需闭合。路程按机身真值三维折线累加，包含步态起伏。比较算法时请保持路线、速度和起止点一致，并重复测量。
