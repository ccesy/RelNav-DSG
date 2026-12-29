# RI 无臂四足仿真

## RelNav 上下游联合仿真

先完成下方的 RI 构建，并按 [主机部署](../../RelNav-DSG/README.md#主机部署) 构建仿真和导航工作区。联合仿真使用 `environments/ri/stack.sh`，默认 ROS 域为 187。进入 `environments/ri` 后，每次选择一个任务运行。

| 命令 | 需要准备的本地资源 |
|---|---|
| `./stack.sh map` | 无需现有地图。新地图保存在本次运行的 `.build/sessions/` 子目录。 |
| `./stack.sh click` | 默认读取 `demo/map/`，可用 `map_package_root:=/绝对路径` 指定已有地图包。 |
| `./stack.sh patrol gui:=false` | 需地图包和配套的 `demo/route.json`，可用 `patrol_route_path` 指定路线。 |
| `./stack.sh semantic` | 默认读取 `demo/chair_map/`，通过 `RI_PROCTHOR_MODEL` 指定椅子资源。 |
| `./stack.sh follow` | 需 `demo/walk.dae` 或通过 `RELNAV_WALK_DAE` 指定行走动画文件。 |

`demo/` 和 `results/` 只保留在本地。独立运控测试使用 ROS 域 166。

## 独立运控测试

先按[提取清单](assets.sha256.json)准备源资源，再从仓库根目录执行下方命令。

## 运行 Gazebo Fortress

```bash
cd environments
./run.sh build-ri
./run.sh check-ri --policy sm50k
./run.sh smoke-ri --policy trot25k
./run.sh ri --gui --scene indoor --policy sm50k
```

最后一条打开交互仿真。省略 `--gui` 可无界面运行。省略 `--scene indoor` 使用平地。另开终端，在专用本机 ROS 域发送仿真指令，按 Ctrl+C 停止发送。关节插件在连续 0.5 s 仿真时间收不到新指令时将输入置零。

```bash
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=166 ROS_LOCALHOST_ONLY=1
ros2 topic pub -r 20 /simulation/ri/cmd_vel geometry_msgs/msg/Twist '{linear: {x: 0.5}}'
```

每次启动使用独立的 Gazebo Transport 分区，ROS 桥使用固定域 166，一次启动一个交互实例。反馈在 `/simulation/ri/odom` 和 `/simulation/ri/joint_states`。前者是仿真真值，后者是折入站姿后的关节偏移。相对关节读数加上每腿 `[0,0.9,-1.8]` 后得到 URDF 角度。没有串口、CAN 或实机控制。

## 批量测试

```bash
# 从 environments 目录执行。单项检查未过时退出码为 1，保留轨迹。
./run.sh check-ri --policy sm50k --scene indoor
./run.sh check-ri --policy sm50k --rise .17 --down --heading-feedback
cd ri
.venv/bin/python -B scripts/regression.py --jobs 4 --indoor
.venv/bin/python -B scripts/summarize.py
.venv/bin/python -B scripts/render_replay.py
```

`regression.py` 允许物理未通过的试次继续完成整批，构建、启动或记录不完整时抛错。用 `--engine gazebo` 或 `--engine mujoco` 指定后端。批量命令会更新同名结果，运行 `summarize.py` 后可查看本地汇总表 `results/trials.csv`。单项 MuJoCo 命令如下。

```bash
.venv/bin/python -B scripts/mujoco_check.py --stairs .10 .15 .17 --heading-feedback
.venv/bin/python -B scripts/vision_policy.py --profile deploy --stairs .17 --heading-feedback --stair-seconds 20
```

## 构建和资源

主机已用 Ubuntu 22.04、ROS 2 Humble、ros_gz_bridge、Gazebo Fortress、CMake、G++、uv、curl 和系统 Python 3.10 验证。首次构建会把四个源目录的 52 个文件按 [SHA-256 清单](assets.sha256.json) 对应的目录结构提取到本地 `.assets/`，再用独立 `.venv` 安装依赖。x86 主机使用 ONNX Runtime 1.23.2 CPU wheel 和同版本头文件，头文件经 `ort.sha256` 校验。可选视频重放还需 EGL、Pillow、Noto Sans CJK 和 ffmpeg。

`.assets/`、`.build/` 和 `.venv/` 是本地生成目录，未纳入 Git。当前机器已经完成提取，日常运行无需读取原始仓库。换机首次提取时保持四个原目录与 RelNav-DSG 同级。需要从本地原始目录刷新时，在 `ri` 下执行 `python3 -B scripts/extract.py` 和 `./build.sh`。替换策略需要重新核验接口与摘要。仅提取行走仿真所需文件，不复制训练运行目录、整个硬件栈或机械臂。
