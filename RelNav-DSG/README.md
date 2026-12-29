# RelNav-DSG

默认采用 cuVSLAM 双目、对齐 RGB-D、可通行栅格和 PCT 三维规划。建图默认手动，定位默认巡检，无图默认跟随。

跟随任务默认速度上限为 0.80 m/s，其他任务为 0.35 m/s。新配置尚未完成运行验收。实机运控、17 cm 楼梯和完整人员跟随尚未通过验收。

| 部署目标 | 从这里开始 | 传感器与时钟 | 启动入口 |
|---|---|---|---|
| x86_64 主机 | [主机部署](#主机部署) | Gazebo Fortress 中的 Go2，仿真时钟 | [relnav_go2.launch.py](src/relnav_bringup/launch/relnav_go2.launch.py) |
| Jetson Orin 端侧 | [端侧部署](#端侧部署) | 实机双目、对齐 RGB-D 和 IMU，系统时钟 | [relnav_full.launch.py](src/relnav_bringup/launch/relnav_full.launch.py) 或单独运行各节点 |

**只部署 Orin 时直接从第二部分开始。** 板端可独立编译和运行，不需要主机工作区、Gazebo、仿真资产或仿真时钟。两端示例都使用 Bash 和系统 Python，执行前退出 Conda。

已完成 x86 离线回归和 v2 视觉索引复测。Orin 编译、真实传感器同步、底盘制动和现场多日巡检仍待实机验收。仓库提供 ROS 节点及接口，实体相机驱动、厂家底盘适配和实测标定由部署方提供。

## 主机部署

**目标为 Ubuntu 22.04 x86_64 工作站，加载 Gazebo 室内环境与 Go2。** 默认使用 cuVSLAM，显式指定 `frontend:=openvins` 可运行原有对照前端。

### 1. 准备系统和代码

按 [ROS 2 Humble 的 Ubuntu 安装说明](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html) 配置软件源。准备与显卡匹配的 NVIDIA 驱动、CUDA Toolkit 和 TensorRT 开发包。以下原生构建使用系统安装的 CUDA 和 TensorRT。

```bash
sudo apt update
sudo apt install ros-humble-desktop ros-dev-tools ros-humble-ros-gz \
  ros-humble-xacro libignition-gazebo6-dev ros-humble-navigation2 \
  ros-humble-nav2-mppi-controller ros-humble-gtsam libcli11-dev \
  libopencv-dev libopencv-contrib-dev libceres-dev libcurl4-openssl-dev \
  nlohmann-json3-dev libyaml-cpp-dev build-essential cmake ninja-build git
source /opt/ros/humble/setup.bash
nvidia-smi --query-gpu=name,compute_cap --format=csv
/usr/local/cuda/bin/nvcc --version
```

全新检出前请先用 `export RELNAV_REF=实际分支或标签` 指定版本。已有当前工作副本时进入包含 `relnav.sh` 的子目录，保留未提交修改。首次检出可用下面的命令。务必选用包含巡检实现的版本。若远端分支尚未同步本地新增文件，请从开发工作区复制当前源码，不能仅凭历史快照复现最新功能。已有本地代码但子模块目录为空时，从仓库根目录执行下方的子模块命令，再进入项目子目录应用补丁。

```bash
git clone --branch "${RELNAV_REF:?请先设置包含当前功能的发布分支或标签}" https://github.com/ccesy/RelNav-DSG.git "$HOME/indoor"
cd "$HOME/indoor"
git submodule update --init --jobs 4 -- RelNav-DSG/src/third_party
cd RelNav-DSG
test -f src/dsg_reasoner_bridge/src/relnav_map_maintain.cpp
test -f src/relnav_bringup/scripts/patrol.py
test -f src/third_party/open_vins/ov_msckf/src/update/StationaryDetector.cpp
python3 src/third_party/apply_local_patches.py
patchfile="$PWD/tools/ianvs-humble.patch"
if ! git -C src/third_party/ianvs apply --reverse --check "$patchfile" 2>/dev/null; then
  git -C src/third_party/ianvs apply --check "$patchfile" &&
  git -C src/third_party/ianvs apply "$patchfile"
fi
```

### 2. 构建并加载仿真环境

```bash
export RELNAV_ENV_ROOT="$(realpath ../environments)"
"$RELNAV_ENV_ROOT/run.sh" build
"$RELNAV_ENV_ROOT/run.sh" check
"$RELNAV_ENV_ROOT/run.sh" check-go2
source "$RELNAV_ENV_ROOT/install/setup.bash"
ros2 pkg prefix indoor_bringup
```

先确认环境和传感器可用。下面的独立仿真与后面的整栈启动二选一，避免在同一 ROS 域启动两套仿真。

```bash
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=42
"$RELNAV_ENV_ROOT/run.sh" headless robot:=go2 locomotion:=true \
  ground_truth_topics:=true camera_width:=848 camera_height:=480 camera_rate:=30 imu_rate:=500
```

另开同域终端查看 `/clock`、`/go2/camera/color/image_raw` 和 `/go2/camera/imu` 的频率。完成后按 Ctrl+C 停止独立仿真。有桌面时可以把 `headless` 换成 `run`。资源、桥接话题和 EGL 要求见 [SIMULATION.md](SIMULATION.md)。

### 3. 构建导航栈

在 `$HOME/indoor/RelNav-DSG` 下执行。首次使用 rosdep 时先运行 `sudo rosdep init`，已有配置时跳过初始化。根据 `nvidia-smi` 显示的计算能力设置 `SM`，例如 8.9 对应 89，12.0 对应 120。用 `nvcc --list-gpu-code` 确认编译器支持所选目标。

```bash
source /opt/ros/humble/setup.bash
source ../environments/install/setup.bash
export PATH=/usr/local/cuda/bin:$PATH
export SM=120
nvcc --list-gpu-code | grep -x "sm_$SM"
rosdep update
mapfile -t deps < <(colcon list --base-paths src/third_party \
  --packages-up-to hydra_ros dbow2 ov_msckf --paths-only)
apps=(src/relnav_msgs src/relnav_pgo src/topo_planner_exec src/dsg_reasoner_bridge src/trt_semseg_ros src/relnav_trackwam src/relnav_bringup)
rosdep install --from-paths "${deps[@]}" "${apps[@]}" --ignore-src -y --rosdistro humble \
  --skip-keys "indoor_bringup nlohmann_json isaac_ros_nitros isaac_ros_nitros_image_type isaac_ros_managed_nitros"
export CMAKE_BUILD_PARALLEL_LEVEL=2 MAKEFLAGS=-j2
colcon build --base-paths src/third_party --packages-up-to hydra_ros dbow2 ov_msckf \
  --parallel-workers 2 --cmake-args -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release \
  -DOpenCV_DIR=/usr/lib/x86_64-linux-gnu/cmake/opencv4 -DPython3_EXECUTABLE=/usr/bin/python3
source install/local_setup.bash
colcon build --base-paths "${apps[@]}" --parallel-workers 2 --cmake-args \
  -DCMAKE_CUDA_ARCHITECTURES="$SM" -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DPython3_EXECUTABLE=/usr/bin/python3 \
  -DOpenCV_DIR=/usr/lib/x86_64-linux-gnu/cmake/opencv4
source install/local_setup.bash
```

这里跳过的仿真依赖已在前一步编译，JSON 头文件由 apt 提供。默认走标准 ROS 图像传输。首次编译 Hydra 和 TEASER++ 时需联网获取 CMake 依赖。

### 4. 加载仿真并启动整栈

先执行 `mkdir -p .runtime/models`，将 `ORBvoc.yml.gz` 和本机生成的 YOLOv8-Seg FP16 引擎放入该目录。若只有词典压缩包、ONNX 和主机的 `trtexec`，可参考[词典转换和引擎生成](#orin-models)，将 `RN` 设为主机项目下的 `$PWD/.runtime` 并用相应的 `VOCAB`、`ENGINE` 路径。以下示例使用原生安装空间，直接调用 launch。

```bash
cd "$HOME/indoor/RelNav-DSG"
source /opt/ros/humble/setup.bash
source ../environments/install/setup.bash
source install/local_setup.bash
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=42
M="$PWD/.runtime/models"
test -s "$M/ORBvoc.yml.gz" && test -s "$M/yolov8n-seg-fp16.engine" &&
ros2 launch relnav_bringup relnav_go2.launch.py \
  start_simulation:=true gui:=false world_profile:=fast frontend:=cuvslam \
  use_taskset:=false mode:=mapping map_package_root:="$PWD/.runtime/sim-maps" \
  map_version:=sim_v1 floor_id:=F1 hydra_log_path:="$PWD/.runtime/sim-logs" \
  bow_vocabulary_path:="$M/ORBvoc.yml.gz" yolo_engine_path:="$M/yolov8n-seg-fp16.engine"
```

- 已单独启动仿真时改成 `start_simulation:=false`。图形界面用 `gui:=true`。默认前端为 cuVSLAM，依赖见 [cuVSLAM 环境](../benchmark/cuv/README.md)。
- 另开终端，加载相同的三个 setup 文件及域变量，执行 `ros2 topic hz /relnav/odom_base`、`ros2 topic hz /semantic/label_image` 和 `ros2 topic info /hydra/backend/dsg -v`。仿真真值仅用于评测。
- 只读仿真巡检时切到 `mode:=localization`，传入仿真地图根目录、同一词典和匹配的 `patrol_route_path`。实机应使用本机标定生成的地图。
- 现有 [relnav.sh](relnav.sh) 和 [full_nav.sh](tools/full_nav.sh) 提供工作站快捷入口。已有 Hydra 等下层依赖时，`./relnav.sh build-r5` 会将七个业务包编译到 `.runtime/r5/install`。使用系统 CUDA、TensorRT 和 OpenCV，按本机计算能力或环境变量 `SM` 选择架构。

### 5. 工作站脚本与调试

<details>
<summary>展开原有工作站快捷命令、RViz 点击导航和 VIO 评测</summary>

下列快捷命令适用于已经按脚本准备依赖和模型的主机。若已准备完整导航栈但只配置了 OpenVINS 前端，启动时显式加上 `frontend:=openvins`。完整语义导航还需要指定可用的本地语言服务或模型。

#### `./relnav.sh` 命令总览

| 命令 | 说明 |
| --- | --- |
| `./relnav.sh build` | 完整构建导航工作空间（默认 `RELNAV_SEGMENTATION=trt`，`cpu` 仅切换分割与语言模型后端，稠密配准仍需 CUDA）。 |
| `./relnav.sh build-vio` | 仅编译 OpenVINS 并运行 `stationary` 回归测试。 |
| `./relnav.sh setup-gpu` | 构建业务包，使用已安装的 TensorRT 将 YOLO ONNX 转成 FP16 引擎。 |
| `./relnav.sh build-cpu` | 编译 `tools/cpu_semseg` CPU 语义分割节点。 |
| `./relnav.sh prepare [参数...]` | 检查或下载默认 Qwen GGUF 模型后，自动启动完整导航系统。 |
| `./relnav.sh full [参数...]` | 默认手动建图。通过 `mode` 和 `task_mode` 分别选择地图模式和任务。 |
| `./relnav.sh hw-map`、`./relnav.sh hw-patrol` | 实机入口，等价于同名仿真命令附加 `target:=hw`。首次静态检查传 `enable_control:=false`。 |
| `./relnav.sh map` | 纯手动建图，显式传 `task_mode:=reasoner` 启动语义任务。 |
| `./relnav.sh semantic` | 只读静态图语义导航，需已发布地图和本地模型服务。 |
| `./relnav.sh patrol` | 只读巡检，指定 `patrol_route_path`。 |
| `./relnav.sh follow` | 已知地图跟随，加 `mode:=odom_only` 进入无图跟随。 |
| `./relnav.sh check-gpu` | 检查当前启动的同步、里程计、通行栅格、分割与可选语言服务。 |
| `./relnav.sh rviz` | 打开完整语义导航 RViz 配置（`tools/go2.rviz`）。 |
| `./relnav.sh feedback` | 只读终端监听器：实时打印当前分割类别、LLM 决策与导航执行状态。 |
| `./relnav.sh test-vio [参数...]` | 启动无 LLM 的 VIO + 回环 + Hydra + Nav2 RViz 点击导航测试模式。 |
| `./relnav.sh rviz-vio` | 打开 VIO 与回环调试 RViz 配置（`tools/vio.rviz`）。 |
| `./relnav.sh cancel` | 取消当前点击导航任务并清空待发目标（调用 `/relnav/cancel_click`）。 |
| `./relnav.sh vio [参数...]` | 仅启动 Go2 仿真与 OpenVINS（`tools/go2_vio.launch.py`）。 |
| `./relnav.sh eval-vio [参数...]` | 在线只读评估 `/relnav/odom_base` 与 `/simulation/odom` 轨迹误差并生成图表。 |
| `./relnav.sh rtf` | 基于 `/clock` 测量 8 秒真实时间内的 Gazebo 实时倍率（RTF）。 |

#### 场景一：完整语义导航（GPU 默认）

1. **启动导航系统**
   ```bash
   ./relnav.sh map task_mode:=reasoner
   ```
   常用附加参数
   - 无界面模式：`./relnav.sh map task_mode:=reasoner gui:=false`
   - 复用已运行的独立仿真：`./relnav.sh map task_mode:=reasoner start_simulation:=false`
   - 切换仿真场景配置：`./relnav.sh map task_mode:=reasoner world_profile:=standard`（默认为性能版 `fast`，另支持 `near_texture_fast` / `near_texture`）
   - 切换 CPU 后端：`RELNAV_SEGMENTATION=cpu ./relnav.sh map task_mode:=reasoner`

2. **健康检查与可视化**（使用相同 ROS 域的新终端）
   ```bash
   ./relnav.sh check-gpu
   ./relnav.sh rviz
   ./relnav.sh feedback
   ```

3. **在仿真中发送自然语言导航指令**
   ```bash
   source /opt/ros/humble/setup.bash
   ros2 topic pub --once /relnav/instruction std_msgs/msg/String "{data: 'go to the chair'}"
   ```
   在 `feedback` 终端中可实时观察语义目标解析结果（`前往目标` / `探索` / `停止` / `需要澄清`）与执行状态。

#### 场景二：VIO、回环与 RViz 点击导航调试

不加载 Qwen 与语言规划器，专门用于验证里程计、回环闭合、Hydra 建图与 Nav2 跟踪：

```bash
# 终端 1
./relnav.sh test-vio

# 终端 2
./relnav.sh rviz-vio
```

等待初始化完成并在 RViz 工具栏使用 **2D Goal Pose** 拖出目标位姿即可开始导航；如需中止任务，在新终端执行 `./relnav.sh cancel`。

#### 场景三：纯 VIO 评测与实时倍率测量

```bash
# 终端 1：启动仿真与 VIO
./relnav.sh vio

# 终端 2：采集 60 秒仿真时间并输出 ATE/RPE/终点误差与轨迹图至 .runtime/vio-eval/<timestamp>/
./relnav.sh eval-vio --seconds 60

# 终端 3：测量 Gazebo 实时倍率
./relnav.sh rtf
```

</details>

## 端侧部署

**从空白 Jetson Orin 开始，先完成第 1～5 步，再按需选择第 6 步独立调试或第 7 步整栈运行。** 全程使用板上的 CUDA、TensorRT 和 ROS 2，不启动仿真，不加载 `environments/install/setup.bash`，也不调用 `relnav.sh`。该脚本会先检查仿真目录，且其 GPU 安装路径针对 x86_64。

[系统与 ROS](#orin-os) · [获取源码](#orin-code) · [编译](#orin-build) · [模型和路径](#orin-models) · [硬件接入](#orin-hardware) · [独立模块](#orin-nodes) · [整栈运行](#orin-full) · [验收排错](#orin-check)

| 你要运行的功能 | 需要准备 | 入口 |
|---|---|---|
| 独立里程计 | 双目、IMU、标定 | `ov_msckf/run_subscribe_msckf` |
| 语义分割 | 对齐 RGB-D、标签表、板端引擎 | `trt_semseg_ros/trt_seg_node` |
| 2.5D 高程避障 | 对齐深度、内参、IMU、机身及相机 TF、里程计 TF | `trt_semseg_ros/cuda_elevation_node` |
| 只读定位 | 里程计、TF、RGB-D、视觉词典、已发布地图 | `keyframe_bow_node` 和 `relnav_pgo_node` |
| 首日建图 | 上述传感器、视觉词典、分割引擎、Hydra、可写归档目录 | `relnav_full.launch.py mode:=mapping` |
| 五点巡检 | 只读定位、高程、Nav2、实机底盘适配、同版本路线 | `relnav_full.launch.py mode:=localization` |
| 离线验图、重融、版本维护 | 地图包，重融另需归档和复核观测 | `dsg_reasoner_bridge/relnav_map_maintain` |

只做定位和巡检时不启动语义分割、在线 Hydra 或语言服务，无需 ONNX、分割引擎和 GGUF。完整编译仍需要 TensorRT 开发包，高程和分割在同一个 ROS 包中。

<a id="orin-os"></a>

### 1. 安装板端系统与 ROS 2

1. 先确认 Orin 型号、载板和启动介质。新板按载板厂商说明和 [NVIDIA 刷机指南](https://docs.nvidia.com/jetson/jetpack/6.2/install-setup/index.html) 安装匹配的 Jetson Linux。刷机会改写目标介质，先备份已有数据。第三方载板应使用其匹配的 BSP。
2. 本文以 [JetPack 6.2](https://developer.nvidia.com/embedded/jetpack-sdk-62) 的 Ubuntu 22.04、CUDA 12.6 和 TensorRT 10.3 为例。已有匹配的 Jetson Linux 但缺少开发组件时，在板端安装同系列的 `nvidia-jetpack`。不要安装主机的 amd64 驱动、CUDA 包或复制主机引擎。
3. 相机或底盘的具体型号尚未绑定。由对应厂家提供 ARM64 驱动、通信参数和设备权限。软件调试期间让底盘保持独立禁止运动状态。

```bash
uname -m                              # 应为 aarch64
cat /etc/nv_tegra_release
. /etc/os-release
echo "$VERSION_CODENAME"              # 应为 jammy
df -h "$HOME"
free -h
cat /sys/devices/system/cpu/online
sudo apt update
sudo apt install nvidia-jetpack
export PATH=/usr/local/cuda/bin:$PATH
nvcc --version
nvcc --list-gpu-code | grep -x sm_87
dpkg -l | grep -E 'nvidia-jetpack|libnvinfer|libnvonnxparsers'
ldconfig -p | grep libnvinfer.so
```

根据 [ROS 2 Humble 官方安装说明](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html) 确认 UTF-8 语言环境和 Jammy 软件源。已配置 ROS 2 软件源的设备可以跳过下面第一段。每段命令执行成功后再继续，遇到报错先解决，尤其不要跳过补丁校验和构建错误。

```bash
sudo apt install -y locales curl ca-certificates software-properties-common
sudo locale-gen en_US.UTF-8
export LANG=en_US.UTF-8
sudo add-apt-repository -y universe
ROS_APT_SOURCE_VERSION=$(curl -fsSL -o /dev/null -w '%{url_effective}' \
  https://github.com/ros-infrastructure/ros-apt-source/releases/latest | awk -F/ '{print $NF}')
curl -fL -o /tmp/ros2-apt-source.deb \
  "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.jammy_all.deb"
sudo dpkg -i /tmp/ros2-apt-source.deb
```

```bash
sudo apt update
sudo apt install -y ros-humble-ros-base ros-dev-tools python3-vcstool \
  python3-colcon-common-extensions python3-rosdep python3-numpy python3-yaml \
  build-essential git cmake ninja-build pkg-config libcli11-dev libgflags-dev \
  libgoogle-glog-dev libopencv-dev libopencv-contrib-dev libceres-dev \
  libeigen3-dev libpcl-dev libyaml-cpp-dev nlohmann-json3-dev libcurl4-openssl-dev \
  ros-humble-gtsam ros-humble-cv-bridge ros-humble-image-transport \
  ros-humble-robot-state-publisher ros-humble-tf2-tools ros-humble-rosbag2 \
  ros-humble-nav2-controller ros-humble-nav2-mppi-controller ros-humble-nav2-common \
  ros-humble-nav2-behaviors ros-humble-nav2-lifecycle-manager
source /opt/ros/humble/setup.bash
if [ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]; then
  sudo rosdep init
fi
rosdep update
```

<a id="orin-code"></a>

### 2. 获取端侧源码

两种方式选一种。下文统一使用 `$HOME/relnav` 作为板端工作区。首次下载第三方源码和编译 CMake 依赖时需要联网，完成后可在本地运行巡检。

**方式 A，适合开发机上含未提交代码的工作区。** 在开发机的 `RelNav-DSG/` 子目录打包。使用文件清单可带上尚未跟踪的巡检源码，并排除仿真世界、主机库、模型和工作区缓存。

```bash
tar --exclude='__pycache__' -czf "$HOME/relnav-orin.tar.gz" \
  --exclude='open_vins/ov_data/*/*.csv' --exclude='open_vins/ov_data/*/*.txt' \
  --exclude='open_vins/ov_data/kaist/raw/stereoParams.mat' --exclude='open_vins/ov_eval/example/stamped_*.txt' \
  src/{relnav_msgs,relnav_pgo,topo_planner_exec,dsg_reasoner_bridge,trt_semseg_ros,relnav_bringup} \
  src/third_party/{open_vins,relnav.repos,local_modifications.json,apply_local_patches.py,patches} \
  tools/{ianvs-humble.patch,convert_orbvoc.cpp,test_patrol.py,p2_recovery.py,map_change.py} README.md
sha256sum "$HOME/relnav-orin.tar.gz"
```

将压缩包通过 U 盘或局域网传到 Orin 用户主目录，核对摘要后在空工作区解压。OpenVINS 源码随压缩包提供。其余第三方代码按 [relnav.repos](src/third_party/relnav.repos) 的提交重新获取，清单外的本地第三方修改需另行保存。

```bash
sha256sum "$HOME/relnav-orin.tar.gz"
mkdir -p "$HOME/relnav"
cd "$HOME/relnav"
tar -xzf "$HOME/relnav-orin.tar.gz"
vcs import src/third_party < src/third_party/relnav.repos
```

**方式 B，适合已推送且包含巡检源码的版本。** 在 Orin 直接稀疏检出项目目录。先执行 `export RELNAV_REF=实际分支或标签`。

```bash
git clone --filter=blob:none --sparse --branch "${RELNAV_REF:?请先设置版本名}" \
  https://github.com/ccesy/RelNav-DSG.git "$HOME/indoor-src"
cd "$HOME/indoor-src"
git sparse-checkout set RelNav-DSG
git submodule update --init --jobs 2 -- RelNav-DSG/src/third_party
ln -s "$PWD/RelNav-DSG" "$HOME/relnav"
cd "$HOME/relnav"
```

**两种方式均执行以下检查和补丁。** 缺文件、提交号不匹配或补丁失败时先核对源码版本。缺少巡检源码时用方式 A 重新准备空目录。

```bash
cd "$HOME/relnav"
test -f src/dsg_reasoner_bridge/src/relnav_map_maintain.cpp
test -f src/relnav_bringup/scripts/patrol.py
test -f src/third_party/open_vins/ov_msckf/src/update/StationaryDetector.cpp
test -f src/relnav_msgs/msg/LocalizationStatus.msg
python3 src/third_party/apply_local_patches.py
patchfile="$PWD/tools/ianvs-humble.patch"
if ! git -C src/third_party/ianvs apply --reverse --check "$patchfile" 2>/dev/null; then
  git -C src/third_party/ianvs apply --check "$patchfile" &&
  git -C src/third_party/ianvs apply "$patchfile"
fi
```

<a id="orin-build"></a>

### 3. 在 Orin 原生编译

**只需要单个功能时**，下表给出可选的最小构建路径。按下表缩小后面两次 `colcon build` 的目标，保留相同的编译选项。后续只加载已安装的包并运行对应测试。

| 用途 | 第一次构建的 `--packages-up-to` | 第二次构建的 `--base-paths` |
|---|---|---|
| 仅 OpenVINS | `ov_msckf` | 跳过 |
| 仅分割或高程 | 跳过 | `src/relnav_msgs src/trt_semseg_ros` |
| 仅地图工具或只读定位核心 | `hydra_ros dbow2` | `src/relnav_msgs src/topo_planner_exec src/dsg_reasoner_bridge src/relnav_pgo` |
| 完整系统 | 按下文执行 | 按下文执行 |

单独运行高程节点仍需要外部里程计和 TF。只读定位核心也需要上游里程计。仅测试巡检账本时，解压源码后直接执行 `python3 tools/test_patrol.py -v` 和 `python3 tools/p2_recovery.py`，无需编译 C++。

下面三段在同一 Bash 终端中依次执行。第一次建议每次构建一个包，每包两个编译任务。内存不足时改用 `export CMAKE_BUILD_PARALLEL_LEVEL=1 MAKEFLAGS=-j1`。

```bash
cd "$HOME/relnav"
source /opt/ros/humble/setup.bash
export PATH=/usr/local/cuda/bin:$PATH
export CMAKE_BUILD_PARALLEL_LEVEL=2 MAKEFLAGS=-j2
apps=(src/relnav_msgs src/relnav_pgo src/topo_planner_exec src/dsg_reasoner_bridge src/trt_semseg_ros src/relnav_trackwam src/relnav_bringup)
mapfile -t deps < <(colcon list --base-paths src/third_party \
  --packages-up-to hydra_ros dbow2 ov_msckf --paths-only)
printf '%s\n' "${deps[@]}"
rosdep install --from-paths "${deps[@]}" "${apps[@]}" --ignore-src -y --rosdistro humble \
  --skip-keys "indoor_bringup nlohmann_json isaac_ros_nitros isaac_ros_nitros_image_type isaac_ros_managed_nitros"
```

- `indoor_bringup` 是仿真入口的运行依赖。板端只使用通用 launch 和原生节点。
- `nlohmann_json` 已由 `nlohmann-json3-dev` 提供。标准 ROS 消息路径可以跳过三个可选 NITROS 包。若板上已装完整 NITROS，CMake 会尝试启用相应接口，还需匹配的 VPI 和 CUDA 头文件。
- Hydra 上游可能拉入 RViz 相关开发依赖。无桌面部署不必启动 RViz。只构建选中的依赖链。首次编译会通过 CMake 下载 pmc、tinyply、spectra 和 nanoflann 等依赖。

```bash
cvdir=/usr/lib/aarch64-linux-gnu/cmake/opencv4
test -f "$cvdir/OpenCVConfig.cmake"
colcon build --base-paths src/third_party --packages-up-to hydra_ros dbow2 ov_msckf \
  --executor sequential --cmake-args -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release \
  -DOpenCV_DIR="$cvdir" -DPython3_EXECUTABLE=/usr/bin/python3
source install/local_setup.bash
```

```bash
colcon build --base-paths "${apps[@]}" --executor sequential --cmake-args \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DPython3_EXECUTABLE=/usr/bin/python3 \
  -DCMAKE_CUDA_ARCHITECTURES=87 -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCUDAToolkit_ROOT=/usr/local/cuda -DOpenCV_DIR="$cvdir"
source install/local_setup.bash
ros2 launch relnav_bringup relnav_full.launch.py --show-args
ros2 run dsg_reasoner_bridge relnav_map_maintain --help
for package in ov_msckf trt_semseg_ros dsg_reasoner_bridge relnav_pgo topo_planner_exec relnav_bringup; do
  ros2 pkg executables "$package"
done
for package in dsg_reasoner_bridge topo_planner_exec trt_semseg_ros relnav_pgo; do
  ctest --test-dir "build/$package" --output-on-failure --no-tests=error || break
done
python3 tools/test_patrol.py -v
python3 tools/p2_recovery.py
```

确认两个 CUDA 核心和其他 CTest 均通过。最后一项只强制终止测试脚本自己的子进程，使用临时 SQLite 和合成照片，不向底盘发送目标。

<a id="orin-models"></a>

### 4. 准备运行路径和模型

每个新终端先执行以下环境段。可将本段保存为 `$HOME/relnav-env.bash`，后续使用 `source "$HOME/relnav-env.bash"`。下面的域号仅供同一台板上运行所有节点时使用。分布式传感器或外部底盘适配器需要按实际 ROS 网络设置发现范围，保持实机与主机仿真域隔离。

```bash
cd "$HOME/relnav"
source /opt/ros/humble/setup.bash
source install/local_setup.bash
export PATH=/usr/local/cuda/bin:$PATH
export ROS_DOMAIN_ID=43 ROS_LOCALHOST_ONLY=1
export RN="$HOME/relnav-data"
export CFG="$PWD/src/relnav_bringup/config"
export LABELS="$PWD/src/trt_semseg_ros/config/label_space.yaml"
export VOCAB="$RN/models/ORBvoc.yml.gz"
export ENGINE="$RN/models/yolov8n-seg-fp16.engine"
export MAPS="$RN/maps" VERSION=F1_v1 FLOOR=F1
export ROUTE="$RN/routes/route_v1.json"
mkdir -p "$RN"/{models,maps,routes,logs,evidence,ledger,review,bags}
```

**视觉词典。** 优先复制建图使用的同一份 L1 评分 DBoW2 词典到 `$VOCAB`，保留校验和。只有 ORB-SLAM 原始词典压缩包时，把它放到 `$RN/models/ORBvoc.txt.tar.gz`，执行下面的转换。已有词典时不要重复转换。

```bash
g++ -O2 -std=c++17 tools/convert_orbvoc.cpp -Iinstall/dbow2/include \
  -Linstall/dbow2/lib -Wl,-rpath,"$PWD/install/dbow2/lib" -lDBoW2 \
  $(pkg-config --cflags --libs opencv4) -o build/convert_orbvoc
tar -xOzf "$RN/models/ORBvoc.txt.tar.gz" ORBvoc.txt | build/convert_orbvoc "$VOCAB"
gzip -t "$VOCAB" && sha256sum "$VOCAB"
```

**建图和独立分割。** 将静态输入、无内置 NMS、类别与 `$LABELS` 一致的 YOLOv8-Seg ONNX 放到 `$RN/models/yolov8n-seg.onnx`。项目需要 FP16 输入 `[1,3,H,W]`、三维检测输出和四维掩膜原型输出。仅指定 `--fp16` 仍可能得到 FP32 输入。请在目标板生成并试加载引擎。

```bash
TRTEXEC=$(command -v trtexec || echo /usr/src/tensorrt/bin/trtexec)
test -x "$TRTEXEC" && test -s "$RN/models/yolov8n-seg.onnx" &&
"$TRTEXEC" --onnx="$RN/models/yolov8n-seg.onnx" --fp16 \
  --inputIOFormats=fp16:chw --saveEngine="$ENGINE.tmp" &&
"$TRTEXEC" --loadEngine="$ENGINE.tmp" --duration=3 &&
mv "$ENGINE.tmp" "$ENGINE"
```

**可选语言导航。** 在板端编译固定版本的 `llama-server`，另行准备兼容的 GGUF，按可用内存评估是否与建图并行。当前通用 launch 使用本地 8080 端口，传入 `llama_server_bin` 和 `llama_model_path` 并显式指定 `task_mode:=reasoner` 才会启动服务。也可使用外部启动的本地服务。

```bash
cmake -S src/third_party/llama.cpp -B build/llama -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF
cmake --build build/llama --target llama-server -j2
build/llama/bin/llama-server --list-devices
```

<a id="orin-hardware"></a>

### 5. 接入真实传感器和底盘

先安装并启动对应型号的相机和 IMU 驱动。以下是应用侧约定，驱动发布的名称不同可以在驱动端做 remap。逐项调整 [实机配置目录](src/relnav_bringup/config) 和 [通用启动文件](src/relnav_bringup/launch/relnav_full.launch.py)，将实测文件按设备编号另行备份。保留 `go2_*.yaml` 给主机仿真使用。

| 输入或设置 | 端侧接入要求 |
|---|---|
| 左右目 | `/camera/infra1/image_rect_raw`、`/camera/infra2/image_rect_raw`。在 `kalibr_camchain_imucam.yaml` 填两路 `rostopic`、实际分辨率、内参、畸变、时间偏移及 `T_imu_cam`。标定须与输入图像的校正方式一致。 |
| IMU | `/camera/imu`，`sensor_msgs/msg/Imu`。若驱动分开发陀螺仪和加速度计，先提供合并且时间对齐的输出。在 `kalibr_imu_noise.yaml` 填频率、噪声与话题，检查 `openvins_estimator.yaml` 的两个相对路径。 |
| 彩色和内参 | `/camera/color/image_raw` 为 `rgb8` 或 `bgr8`，`/camera/color/camera_info` 为同一光学帧的真实内参。 |
| 对齐深度 | `/camera/aligned_depth_to_color/image_raw`，与彩色同尺寸、同像素坐标。支持 `16UC1` 毫米或 `32FC1` 米。代码配对窗口为 8 ms，需另外检查实际采集时间戳差和运动边缘对齐。 |
| TF | cuVSLAM 或显式选择的 OpenVINS 发布 `odom → base_link`，PGO 发布 `map → odom`。在 `relnav_sensor_rig.urdf` 写实测静态外参。相机驱动和 robot_state_publisher 之间为每条静态变换选一个发布者。核对 Hydra 的 `sensor_frame`。 |
| 机身外参 | 在通用 launch 中同步修改 OpenVINS 与 BoW 的 `T_base_imu_xyz_m`，并设置 OpenVINS 的 `T_base_imu_quat_xyzw` 及 BoW 的 `color_offset_from_left_m`。BoW 的平移偏移检查是简化模型，实际光学姿态以标定和 TF 为准。 |
| 机体与制动 | 量测带载时 `base_link` 离地高度、转身包络和制动距离。同步修改 `nav2_local_odom_only.yaml` 的 `robot_radius`、控制速度上限和 launch 的 `robot_radius_m`。通用默认半径 0.25 m，离线维护工具使用 0.36 m，两者目前未自动联动。实测半径更大时还要同步修改维护工具并重新验图。 |

**首次部署要检查三处启动配置。** 以下是板端现场配置步骤，仓库模板中没有预填现场参数。

1. **同步与分割**　统一配置 `raw_image_topic`、`raw_depth_topic`、`bow_camera_info_topic` 和 `imu_topic`，中继独立发布 `/perception/synced_rgb` 及 `/perception/synced_depth`。请按设备实测修订标定。
2. **CPU 绑核**　首次调试可用 `use_taskset:=false enable_realtime_affinity:=false`。启用前检查现场可用核号和调度权限。
3. **速度出口**　`enable_control:=false` 可关闭自动控制及任务。自动模式下控制器使用 `/relnav/controller_cmd_vel`，桥检查时效、速度和地形后输出 `/cmd_vel`。实机须由底盘适配器执行授权、超时停机、人工接管和最终仲裁。

修改源目录的 launch 或配置后重新安装，再在新终端加载第 4 步环境。

```bash
cd "$HOME/relnav"
colcon build --base-paths src/relnav_bringup --executor sequential
source install/local_setup.bash
ros2 topic list -t
ros2 topic info /camera/aligned_depth_to_color/image_raw -v
ros2 topic echo /camera/color/camera_info --once
ros2 topic hz /camera/imu
```

将实际值写入板端私有文件 `$RN/site.bash`，每个终端加载第 4 步后再执行 `source "$RN/site.bash"`。下列占位符必须替换。数组和标量均使用带小数点的浮点数，四元数按 x、y、z、w 排列。独立 OpenVINS 命令读取这里的 IMU 外参，整栈入口仍需按上表修改 launch 内的外参。

```bash
export RGB=/camera/color/image_raw DEPTH=/camera/aligned_depth_to_color/image_raw
export INFO=/camera/color/camera_info IMU=/camera/imu
export IMU_XYZ='[填写三个实测米制分量]'
export IMU_QUAT='[填写四个实测四元数分量]'
export BASE_HEIGHT='填写离地高度米数'
export RADIUS='填写带载安全半径米数'
export BRAKE='填写控制配置所需制动距离米数'
```

<a id="orin-nodes"></a>

### 6. 独立运行各模块

[里程计](#orin-vio) · [分割](#orin-seg) · [高程](#orin-elevation) · [关键帧与位姿图](#orin-mapping) · [定位](#orin-loc) · [规划与控制桥](#orin-plan) · [巡检](#orin-patrol) · [地图工具](#orin-maintain)

每个长驻命令使用单独终端，加载第 4、5 步的环境。先让底盘保持禁止运动状态。先检查传感器，再运行所需模块。已有同名组件或相同 TF 发布者时不要重复启动。

<a id="orin-vio"></a>

**静态 TF 与 OpenVINS。** 下面的两个终端分别发布静态外参和机身里程计。若已有机器人描述发布者，合并传感器外参并跳过第一个命令。

```bash
ros2 run robot_state_publisher robot_state_publisher --ros-args \
  -p robot_description:="$(cat "$CFG/relnav_sensor_rig.urdf")" -p use_sim_time:=false
```

```bash
ros2 run ov_msckf run_subscribe_msckf --ros-args \
  -r __ns:=/ov_msckf -r __node:=ov_msckf -r /ov_msckf/odom_base:=/relnav/odom_base -p use_sim_time:=false \
  -p config_path:="$CFG/openvins_estimator.yaml" \
  -p odom_frame_id:=odom -p base_frame_id:=base_link \
  -p T_base_imu_xyz_m:="$IMU_XYZ" -p T_base_imu_quat_xyzw:="$IMU_QUAT" \
  -p publish_global_to_imu_tf:=true -p publish_calibration_tf:=false
```

检查 `ros2 topic hz /relnav/odom_base` 和 `ros2 run tf2_ros tf2_echo odom base_link`。独立命令读取源码目录中的标定。整栈启动读取安装目录，修改后应重新安装 `relnav_bringup`。

<a id="orin-seg"></a>

**语义分割。** 只需 RGB-D 驱动、标签配置和引擎。检查 `ros2 topic hz /semantic/label_image` 及同步 RGB、深度输出。

```bash
# 独立终端先启动中继
ros2 run trt_semseg_ros rgbd_sync_relay_node --ros-args -p rgb_topic:="$RGB" -p depth_topic:="$DEPTH"

# 另一个终端启动分割
ros2 run trt_semseg_ros trt_seg_node --ros-args \
  -p engine_path:="$ENGINE" -p label_space_yaml:="$LABELS" \
  -p rgb_topic:=/perception/synced_rgb -p use_sim_time:=false
```

<a id="orin-elevation"></a>

**高程和断崖检测。** 需要相机和机身 TF 在深度采集时刻可用。检查 `/relnav/local_obstacle_points` 和 `/relnav/terrain_status`。单独启动该节点只提供检测结果。

```bash
ros2 run trt_semseg_ros cuda_elevation_node --ros-args \
  -r depth:="$DEPTH" -r camera_info:="$INFO" -r imu:="$IMU" \
  -p base_height_m:="$BASE_HEIGHT" -p half_width_m:="$RADIUS" \
  -p braking_distance_m:="$BRAKE" -p use_sim_time:=false
```

<a id="orin-mapping"></a>

**仅调试关键帧和位姿图，不启动 Nav2。** 启动静态 TF、双目里程计和分割节点，保持原始 RGB-D 与语义标签时间戳一致。用下面两个终端运行 PGO 和 BoW，观察 `/relnav/pgo/keyframe_info`、`/relnav/pgo/camera_poses`。该组合用于核对数据链路和手动全局重融。需要在线 Hydra 前端时采用第 7 步完整入口。

```bash
export SESSION=$(date +%s%N)
echo "$SESSION"
ros2 run relnav_pgo relnav_pgo_node --ros-args -p mode:=mapping \
  -p session_id:="$SESSION" -p use_sim_time:=false
```

```bash
read -rp '粘贴建图 PGO 的会话号 ' SESSION
ros2 run dsg_reasoner_bridge keyframe_bow_node --ros-args \
  -p mode:=mapping -p session_id:="$SESSION" -p use_sim_time:=false \
  -p vocabulary_path:="$VOCAB" -p image_topic:="$RGB" -p depth_topic:="$DEPTH" \
  -p camera_info_topic:="$INFO" -p hydra_config_path:="$CFG/hydra_orin_indoor.yaml" \
  -p hydra_label_path:="$CFG/hydra_label_space.yaml" -p hydra_log_path:="$RN/logs/$SESSION" \
  -p map_package_root:="$RN/test-maps" -p map_version:="test_$SESSION" -p floor_id:="$FLOOR"
```

使用第 7 步的重融和发布服务时，以上调试节点将地图写到 `$RN/test-maps`。正式巡检的 `$MAPS` 不受影响。切换到只读模式前退出这两个进程。

<a id="orin-loc"></a>

**只读定位，不启动控制器。** 如果没有地图，先完成第 7 步。已有地图时先核对 `$MAPS/active_version.json` 及版本目录中的 `manifest.json`，按实际版本和楼层设置 `VERSION`、`FLOOR`。保留 OpenVINS、静态 TF、RGB-D 和 IMU。生成一次正整数会话号，在第二个终端复制同一个值，重启整组时换新号。

```bash
export SESSION=$(date +%s%N)
echo "$SESSION"
ros2 run relnav_pgo relnav_pgo_node --ros-args \
  -p mode:=localization -p session_id:="$SESSION" -p use_sim_time:=false \
  -p map_version:="$VERSION" -p floor_id:="$FLOOR"
```

```bash
read -rp '粘贴上一个终端打印的会话号 ' SESSION
ros2 run dsg_reasoner_bridge keyframe_bow_node --ros-args \
  -p mode:=localization -p session_id:="$SESSION" -p use_sim_time:=false \
  -p map_package_root:="$MAPS" -p vocabulary_path:="$VOCAB" \
  -p image_topic:="$RGB" -p depth_topic:="$DEPTH" -p camera_info_topic:="$INFO"
```

检查 `ros2 topic echo /relnav/localization_status --once`、`ros2 run tf2_ros tf2_echo map odom`。核对会话、版本、楼层和 `valid`。初始状态可能尚未锁定，检查持续输出和实际姿态后再进入控制测试。定位模式不应出现 `trt_seg_node`。

<a id="orin-plan"></a>

**单独检查规划与控制桥。** 只运行规划器时，需要上面的静态 DSG、定位状态、TF 和目标输入。控制桥另需可用的 Nav2 `/follow_path` 动作服务、地形状态和里程计。下列程序不提供厂家底盘接口。

```bash
# 终端一
ros2 run topo_planner_exec topo_planner_node --ros-args \
  -p robot_radius_m:="$RADIUS" -p map_package_root:="$MAPS" -p use_sim_time:=false
```

```bash
# 终端二，先检查动作服务和速度出口
ros2 action info /follow_path
ros2 topic info /cmd_vel -v
ros2 run topo_planner_exec nav2_goal_bridge_node --ros-args \
  -p odom_topic:=/relnav/odom_base -p use_sim_time:=false
```

<a id="orin-patrol"></a>

**单独检查巡检程序。** 离线使用 `python3 tools/test_patrol.py -v`。已有完整定位与控制链时，可以单独启动巡检节点。启动前给上面的规划器命令追加 `-p patrol_route_path:="$ROUTE"` 以加载同一份路线的禁区。检查历史账本和定时触发时间，避免恢复意外任务或重复启动任务管理器。

```bash
ros2 run relnav_bringup patrol.py --ros-args \
  -p route_path:="$ROUTE" -p image_topic:="$RGB" -p odom_topic:=/relnav/odom_base \
  -p ledger_db_path:="$RN/ledger/patrol.sqlite3" -p evidence_dir:="$RN/evidence" \
  -p run_immediately:=false -p use_sim_time:=false
```

<a id="orin-full"></a>

### 7. 运行完整项目

先退出上面的独立算法节点，仅保留现场传感器驱动和已验收的硬件适配。加载第 4 步环境和 `$RN/site.bash`。**整栈启动前先隔离运动输出**，自动任务会启动控制器，手动模式跳过控制器。只想静止检查定位时使用第 6 步的独立节点。

#### 首次建图和发布

已持有同一实机、同一标定的地图包时，可将完整地图根目录复制到 `$MAPS`，直接进入验图。首次建图使用新目录和唯一版本名，确认磁盘空间可容纳原始归档。

```bash
source "$RN/site.bash"
export LOGDIR="$RN/logs/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$LOGDIR"
echo "$LOGDIR"
ros2 launch relnav_bringup relnav_full.launch.py \
  mode:=mapping start_hydra:=true hydra_log_path:="$LOGDIR" \
  map_package_root:="$MAPS" map_version:="$VERSION" floor_id:="$FLOOR" \
  bow_vocabulary_path:="$VOCAB" yolo_engine_path:="$ENGINE" \
  raw_image_topic:="$RGB" raw_depth_topic:="$DEPTH" bow_camera_info_topic:="$INFO" \
  imu_topic:="$IMU" robot_radius_m:="$RADIUS" base_height_m:="$BASE_HEIGHT" \
  braking_distance_m:="$BRAKE"
```

若要同时启用本地语义指令，在上面的启动命令末尾加上 `task_mode:=reasoner`、 `llama_server_bin:="$PWD/build/llama/bin/llama-server"` 和 `llama_model_path:="$RN/models/qwen2.5-3b-instruct-q4_k_m.gguf"`。检查 [推理配置](src/dsg_reasoner_bridge/config/schema_and_prompt.yaml) 的端口和标签。单独启动推理桥时，先提供本地推理服务、DSG、定位状态和 TF。

```bash
ros2 run dsg_reasoner_bridge reasoner_bridge_node --ros-args \
  -p label_space_yaml:="$LABELS" -p robot_radius_m:="$RADIUS" \
  -p schema_and_prompt_yaml:="$(ros2 pkg prefix --share dsg_reasoner_bridge)/config/schema_and_prompt.yaml"
```

在完成静止检查和受控区域验收后采集路线。结束时停稳并保持建图进程运行，在第二个终端依次执行以下服务。先看重融响应，只有 `success: true` 且快照完成后才调用发布。首次发布会更新活动版本指针。

```bash
ros2 service call /relnav/rebuild_global_map std_srvs/srv/Trigger '{}'
```

```bash
ros2 service call /relnav/publish_map_package std_srvs/srv/Trigger '{}'
cat "$MAPS/active_version.json"
ros2 run dsg_reasoner_bridge relnav_map_maintain places-report "$MAPS/versions/$VERSION"
```

将整个地图根目录、同一词典、现场标定、路线和 `$LOGDIR/keyframes/<归档目录名>/` 一起备份。首次发布的视觉索引不含原始 RGB-D。日志下的归档目录名由建图器按系统时间生成，不能直接假定等于 ROS 会话号。检查发布响应、归档完整性、控制点误差和 Places 报告，记录失败点及原因。

#### 路线验收和只读巡检

先从[五点路线示例](src/relnav_bringup/config/patrol_route_example.json) 复制模板。按现场填写稳定的检查点 ID、地图系位置（米）、朝向（弧度）、停留时长、拍照要求、禁区、时区和触发时间。例程中的 `v1` 与本文 `F1_v1` 不同，必须替换。不要把示例坐标直接下发给实机。

```bash
cp -n "$CFG/patrol_route_example.json" "$ROUTE"
# 编辑完成后再执行
ros2 run relnav_bringup patrol.py --validate-route "$ROUTE"
ros2 run dsg_reasoner_bridge relnav_map_maintain switch "$MAPS" "$VERSION" "$ROUTE" --check
```

`--validate-route` 检查路线可解析性。带 `--check` 的命令只读检查地图版本、楼层、五点路线和连通性，不切换地图。运行时加载的是活动版本，因此还要检查 `active_version.json`。地图根目录示例如下。

```text
relnav-data/
├── models/ORBvoc.yml.gz
├── maps/active_version.json
├── maps/versions/F1_v1/
│   ├── manifest.json
│   ├── dsg_with_mesh.bin
│   ├── visual_index.cbor
│   ├── navigation_meta.json
│   └── places_summary.json
├── routes/route_v1.json
├── logs/<采集批次>/keyframes/<归档目录名>/
├── ledger/patrol.sqlite3
└── evidence/<任务 ID>/
```

完全退出建图进程后再启动只读模式。**传入路线会启用任务调度**。`run_immediately:=false` 仍会恢复账本中未完成的任务，或执行当天已到期的计划。首次联合调试先省略 `patrol_route_path`，保持底盘禁止运动，检查无旧目标和异常速度输出。通过现场验收后才能接入运动控制。

```bash
source "$RN/site.bash"
ros2 launch relnav_bringup relnav_full.launch.py \
  mode:=localization map_package_root:="$MAPS" map_version:="$VERSION" floor_id:="$FLOOR" \
  bow_vocabulary_path:="$VOCAB" raw_image_topic:="$RGB" raw_depth_topic:="$DEPTH" \
  bow_camera_info_topic:="$INFO" imu_topic:="$IMU" \
  robot_radius_m:="$RADIUS" base_height_m:="$BASE_HEIGHT" braking_distance_m:="$BRAKE" \
  patrol_route_path:="$ROUTE" run_immediately:=false \
  patrol_ledger_path:="$RN/ledger/patrol.sqlite3" patrol_evidence_dir:="$RN/evidence" \
  change_evidence_dir:="$RN/review"
```

需要立即执行一次时将 `run_immediately` 改为 `true`。不收集地图复核证据时省略 `change_evidence_dir`。巡检照片与待复核的建图观测分别保存。

<a id="orin-maintain"></a>

#### 离线地图维护

退出巡检和控制进程，确认底盘停稳且禁止运动后操作。仅将人工批准、与当前地图和楼层一致的 `.json` 和同名 `.cbor` 放入单独的复核目录。准备对应候选版本的新路线。重融可在资源允许的 Orin 上独立执行，也可在工作站上处理后复制完整版本。

```bash
NEXT=F1_v2
NEXT_ROUTE="$RN/routes/route_v2.json"
read -rp '父版本关键帧归档目录的绝对路径 ' ARCHIVE
read -rp '已批准的复核观测目录的绝对路径 ' APPROVED
ros2 run dsg_reasoner_bridge relnav_map_maintain rebuild-candidate \
  "$MAPS" "$NEXT" "$ARCHIVE" "$APPROVED" "$NEXT_ROUTE" \
  "$CFG/hydra_orin_indoor.yaml" "$CFG/hydra_label_space.yaml" "$VOCAB"
ros2 run dsg_reasoner_bridge relnav_map_maintain places-report "$MAPS/versions/$NEXT"
ros2 run dsg_reasoner_bridge relnav_map_maintain switch "$MAPS" "$NEXT" "$NEXT_ROUTE" --check
```

候选重融不改变活动指针。新版本的 `keyframes/` 保存完整重融归档，视觉索引允许去重。独立重定位、错图、五点和禁区复核通过后，才在离线状态下去掉 `--check` 执行切换。切换后更新 `VERSION` 和 `ROUTE` 并重启定位会话。回滚前使用 `ros2 run dsg_reasoner_bridge relnav_map_maintain rollback "$MAPS" "$ROUTE_V1" --check`，其中 `ROUTE_V1` 指向上一版本路线，例如先执行 `export ROUTE_V1="$RN/routes/route_v1.json"`。确认通过后再执行实际回滚并重新定位。

<a id="orin-check"></a>

### 8. 端侧验收和故障排查

按离线回放、静止通电、受控区域、现场多日、持续负载依次验证。不要将主机仿真数据或软件 IDLE 回执用作实机制动证明。

```bash
ros2 node list
ros2 param get /keyframe_bow_node use_sim_time
ros2 run tf2_ros tf2_echo base_link camera_color_optical_frame
# 上一个命令持续输出，Ctrl+C 后继续
ros2 topic info /cmd_vel -v
ros2 topic echo /relnav/terrain_status --once
ros2 topic echo /relnav/localization_status --once
ros2 action info /follow_path
```

现场录包时把下方的 `/odom` 和 `/cmd_vel` 对应到实际底盘反馈和最终速度出口，另保留 VIO 估计。若厂家接口另有急停信号、速度命令或授权状态，也要记录。

```bash
ros2 bag record -o "$RN/bags/check-$(date +%Y%m%d-%H%M%S)" \
  /cmd_vel /odom /relnav/odom_base /tf /tf_static /relnav/execution_status \
  /relnav/localization_status /relnav/terrain_status /relnav/goal_constraint /relnav/topo_route
```

| 现象 | 优先检查 |
|---|---|
| 出现 `indoor_bringup`、Gazebo 或 `/clock` 等待 | 用新终端仅加载板端 ROS 和安装空间，确认入口为 `relnav_full.launch.py`，实际 `use_sim_time` 为 false。 |
| `taskset` 报无效参数 | 当前在线 CPU、进程允许的核和通用 launch 内固定的 0–7 核编号是否相符。 |
| 找不到 CLI11、GTSAM 或 OpenCV | 检查 `libcli11-dev`、`ros-humble-gtsam`、系统 OpenCV 和 cv_bridge 的版本。排除来自 x86 或 Conda 的缓存路径。 |
| 找不到 `NvInfer.h` 或引擎反序列化失败 | 核对 JetPack 开发包、`CMAKE_CUDA_ARCHITECTURES=87`、TensorRT 版本和 FP16 输入格式，在板上重新生成引擎。 |
| 有 RGB-D 但无分割或高程输出 | 查看节点实际订阅、传感器 QoS、时间差、深度单位及对应采集时刻的 TF。 |
| 定位长期无效 | 先核对视觉词典、相机内外参和地图绑定，再查 `/relnav/map_alignment`、`/relnav/odom_base` 的时间戳与会话号。 |
| 已到点但没有照片 | 核实已收到到点回报、里程计连续停稳、到点后的新图像和拍摄时刻位姿，同时检查目录权限、磁盘空间与 SQLite。 |
| 有规划结果但无实际运动 | 检查 FollowPath 服务、控制器生命周期、定位和地形状态、厂家仲裁授权。不得绕过急停或超时保护。 |

## 系统架构

```mermaid
flowchart LR
    Sim["主机仿真或 Orin 实机传感器"]

    subgraph Perception["感知与定位"]
        VIO["里程计 · OpenVINS 或仿真 cuVSLAM"]
        Seg["trt_semseg_ros / cpu_semseg\nYOLOv8n-Seg 语义分割"]
        BoW["dsg_reasoner_bridge\nKeyframeBoW + 回环候选"]
        PGO["relnav_pgo\n轨迹位姿图优化 (Kimera-RPGO/GTSAM)"]
    end

    subgraph Mapping["3D 场景图与语义推理"]
        Hydra["Hydra-ROS\n在线 3D 场景图 (Mesh/Objects/Places)"]
        Reasoner["dsg_reasoner_bridge\n以自我为中心的 DSG 子图序列化 + GBNF 推理"]
        LLM["llama-server (127.0.0.1:8080)\nQwen2.5-3B-Instruct GGUF"]
    end

    subgraph Planning["拓扑规划与运动控制"]
        Topo["topo_planner_exec\nPlaces 层带净空惩罚 A* + 零跳变 Nav2 桥接"]
        Nav2["Nav2 (MPPI Controller + Behaviors)\nodom 帧局部避障控制"]
    end

    Sim --> VIO
    Sim --> Seg
    Sim -->|RGB-D| BoW
    Sim --> Elev["CUDA 高程与地形判断"]
    Elev --> Nav2
    Elev --> Topo
    Saved["已发布地图包"] -->|只读定位| BoW
    BoW -->|地图对齐| PGO
    BoW -->|静态或重融 DSG| Topo
    Patrol["五点巡检与 SQLite"] --> Topo
    VIO -->|"/relnav/odom_base"| BoW
    Seg -->|建图标签| BoW
    Seg --> Hydra
    BoW -->|"/relnav/pgo/keyframe_info, pose_graph"| PGO
    PGO -->|"/relnav/pgo/camera_poses, map->odom TF"| Hydra
    Hydra -->|"/hydra/backend/dsg"| Reasoner
    Hydra -->|"/hydra/backend/dsg"| Topo
    Reasoner <-->|"HTTP / GBNF 约束解码"| LLM
    Reasoner -->|"/relnav/goal_constraint"| Topo
    Topo -->|"/relnav/topo_route -> FollowPath"| Nav2
    Nav2 --> Adapter["仿真控制器或现场仲裁与底盘适配器"]
```

---

## 目录结构与核心包

```text
RelNav-DSG/
├── relnav.sh                 # x86 仿真和评测快捷入口
├── SIMULATION.md             # Go2 / 差速小车仿真环境与接口说明
├── src/
│   ├── relnav_msgs/          # 跨层强类型 ROS 2 消息定义
│   ├── trt_semseg_ros/       # TensorRT FP16 YOLOv8-Seg 语义分割与 CUDA 高程图
│   ├── dsg_reasoner_bridge/  # 关键帧 BoW 提取、地图校正、DSG 序列化与 LLM GBNF 推理桥接
│   ├── relnav_pgo/           # 基于 GTSAM / Kimera-RPGO 的纯轨迹位姿图优化与全局定位 TF
│   ├── topo_planner_exec/    # 带净空惩罚的 Places A* 拓扑规划器与零跳变 Nav2 桥接节点
│   ├── relnav_bringup/       # 标定参数、URDF、Nav2/Hydra/OpenVINS 配置与总启动文件
│   └── third_party/          # OpenVINS 源码、15 个依赖子模块及其补丁
├── tools/                    # 启动辅助、CPU 分割回退包、点击导航、VIO 批量评测与诊断脚本
├── experiments/              # 实验数据与报告（含 vio_go2 29 次 Go2 VIO 仿真评测）
└── .runtime/                 # 运行期产物、本地模型与依赖（不纳入 Git 跟踪）
```

### 自研 ROS 2 功能包

| 功能包 | 许可证 | 主要职责 |
| --- | --- | --- |
| `relnav_msgs` | Apache-2.0 | 定义跨层通信契约：`SemanticGoalConstraint`、`TopoRoute`、`ExecutionStatus`、`KeyframeInfo`、`LocalizationStatus`、`TerrainStatus`。 |
| `trt_semseg_ros` | Apache-2.0 | TensorRT FP16 语义分割和 CUDA 高程图。支持标准 ROS 图像和可选 NITROS 接入。 |
| `dsg_reasoner_bridge` | Apache-2.0 | 包含 `KeyframeBowComponent`（关键帧采样、DBoW2 回环候选与在线地图校正）及 `ReasonerBridgeNode`（DSG 子图序列化、GBNF 约束的 `llama-server` HTTP 客户端、自由空间目标投影）。 |
| `relnav_pgo` | Apache-2.0 | 基于 GTSAM 与 Kimera-RPGO 的轨迹位姿图优化，发布优化位姿与 `map -> odom` 全局对齐变换及定位退化状态。 |
| `topo_planner_exec` | Apache-2.0 | `TopoPlannerNode` 在 DSG Places 层执行带净空惩罚的 A* 规划；`Nav2GoalBridgeNode` 在 `odom` 帧执行零跳变 Nav2 `FollowPath` 跟踪。 |
| `relnav_bringup` | Apache-2.0 | 整合传感器标定、静态 URDF、OpenVINS / Hydra / Nav2 配置、`gazebo_view.py` 显示对齐节点及 `relnav_go2.launch.py` / `relnav_full.launch.py`。 |
| `tools/cpu_semseg` | — | CPU 语义分割回退包（`relnav_cpu_semseg`），使用 OpenCV DNN 运行 ONNX 模型，独立进程隔离 OpenCV 版本差异。 |

### 上游第三方依赖

[OpenVINS](src/third_party/open_vins/) 基于 [rpng/open_vins 的 69488123 提交](https://github.com/rpng/open_vins/tree/69488123ed9362dd44b6f28e7f4680abbff1442b)，已包含 ReLNav 的本地修改和静止回归测试。源码随主仓库检出，保留[上游许可证](src/third_party/open_vins/LICENSE)和[绘图库许可证](src/third_party/open_vins/ov_core/src/plot/LICENSE)。单独构建时可在本目录执行 `./relnav.sh hw-build-vio`，无需加载 Gazebo。上游 `ov_data` 轨迹、KAIST 原始标定数据和 `ov_eval/example` 示例轨迹不随仓库分发，需要时可从上述固定版本补齐。

`src/third_party/` 通过固定提交的 Git 子模块管理 15 个上游仓库（清单见 [src/third_party/relnav.repos](src/third_party/relnav.repos)），包括 Hydra / Hydra-ROS、Spark-DSG、Kimera-PGMO / Kimera-RPGO、DBoW2、TEASER++、Isaac ROS NITROS、`llama.cpp` 等。工作站补丁与文件校验和记录在 [src/third_party/local_modifications.json](src/third_party/local_modifications.json)。

---

## 核心 ROS 2 接口契约

### 关键话题与服务

| 名称 | 类型 | 方向 / 说明 |
| --- | --- | --- |
| `/go2/camera/color/image_raw` | `sensor_msgs/msg/Image` | 仿真 Go2 彩色相机输入（848×480 @ 30 Hz） |
| `/go2/camera/depth/image_rect_raw` | `sensor_msgs/msg/Image` | 对齐深度图像输入 |
| `/relnav/odom_base` | `nav_msgs/msg/Odometry` | cuVSLAM 或显式选择的 OpenVINS 机身里程计 |
| `/perception/synced_rgb`、`/perception/synced_depth` | `sensor_msgs/msg/Image` | 8 ms 容差，同曝光时间戳 |
| `/perception/dynamic_mask` | `sensor_msgs/msg/Image` | mono8 动态物体并集，用于 TSDF 和地形占用 |
| `/perception/dynamic_person_mask` | `sensor_msgs/msg/Image` | mono8 行人掩膜 |
| `/relnav/traversability_grid` | `relnav_msgs/msg/TraversabilityGrid` | odom 网格、视距和断崖状态 |
| `/relnav/follow_trajectory` | `relnav_msgs/msg/FollowTrajectory` | 七步跟随参考或停机 |
| `/semantic/label_image` | `sensor_msgs/msg/Image` | 语义分割输出的标签图（`16UC1` / `mono16`） |
| `/hydra/backend/dsg` | `hydra_msgs/msg/DsgUpdate` | 经位姿优化校正后的 3D 动态场景图 |
| `/hydra/backend/pose_graph` | `pose_graph_tools_msgs/msg/PoseGraph` | 优化后的关键帧位姿图与回环边 |
| `/relnav/instruction` | `std_msgs/msg/String` | 自然语言导航指令输入 |
| `/relnav/goal_constraint` | `relnav_msgs/msg/SemanticGoalConstraint` | LLM 推理生成的结构化语义目标约束（`map` 帧） |
| `/relnav/execution_status` | `relnav_msgs/msg/ExecutionStatus` | 规划与执行器状态反馈 |
| `/relnav/localization_degraded` | `std_msgs/msg/Bool` | PGO 发布的定位退化标志 |
| `/relnav/localization_status` | `relnav_msgs/msg/LocalizationStatus` | 会话、地图、楼层和定位有效性 |
| `/relnav/terrain_status` | `relnav_msgs/msg/TerrainStatus` | 地形及断崖风险 |
| `/relnav/local_obstacle_points` | `sensor_msgs/msg/PointCloud2` | 局部代价地图输入 |
| `/cmd_vel` | `geometry_msgs/msg/Twist` | 仿真速度接口。实机最终输出由现场仲裁和底盘适配器确定。 |
| `/relnav/publish_map_package` | `std_srvs/srv/Trigger` | 发布当前重融快照并更新活动版本 |
| `/relnav/rebuild_global_map` | `std_srvs/srv/Trigger` | 触发全局地图重建服务 |
| `/relnav/cancel_click` | `std_srvs/srv/Trigger` | 取消点击导航模式下的当前任务 |

> **真值隔离约定**：`/simulation/odom` 与 `/simulation/tf` 仅用于离线/在线精度评估与 `gazebo_view` 可视化对齐，不作为定位算法输入。

---

## 实验评测与已知边界

- **Go2 VIO 基准评测**：[experiments/vio_go2/README.md](experiments/vio_go2/README.md) 记录了 7 类工况、共 29 次冷启动仿真实验（静止、短直线、原地 360° 转向、矩形闭合、51 米长走廊、低纹理走廊及三档速度）。
  - **主要结论**：当前 OpenVINS 配置在静止（60s ATE ~0.01 m）与原地转向（360° 误差 < 0.2°）下表现稳定；但在 51 米长走廊（4/5 次出现持续超 5 m 漂移）及连续转弯工况下漂移显著，**现阶段不宜将纯 VIO 作为长距离导航的唯一定位来源**。
- **仿真场景差异**：`./relnav.sh full` / `test-vio` / `vio` 默认加载性能版 `world_profile:=fast`（合并静态几何并简化动态道具碰撞盒）；如需精确接触交互或依赖原始模型名，请显式指定 `world_profile:=standard`。

---

## 相关文档

- [评测工具与数据采集](../benchmark/README.md) · [RI4438 建图质量评测](../benchmark/ri_quality/README.md)
- [SIMULATION.md](SIMULATION.md) — 仿真环境构建、检查、传感器频率与接口说明
- [experiments/vio_go2/README.md](experiments/vio_go2/README.md) — Go2 视觉惯性里程计 29 次仿真评测报告与复现脚本
- [../README.md](../README.md) — 上层 `indoor` 导航工作区总览（含 RTAB-Map、cuVSLAM、GuideNav 对比实验）
- [../docs/GPU启动.md](../docs/GPU启动.md) — Go2 GPU 导航、RViz 点击导航与实时倍率操作指南

---

## 许可证

- 本项目自研 ROS 2 功能包（`relnav_msgs`、`trt_semseg_ros`、`dsg_reasoner_bridge`、`relnav_pgo`、`topo_planner_exec`、`relnav_bringup`）采用 **Apache-2.0** 许可证。
- `src/third_party/` 下的第三方开源项目及仿真环境资源（如 Unitree Go2 资产、速度策略与 ManiSkill YCB 道具）各自遵循其原有许可证，**不适用统一授权**；其中部分 ManiSkill 资产采用 CC BY-NC 4.0，仅限非商业用途，使用前请核对对应目录中的许可声明。
