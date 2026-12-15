# Go2 实验工作区

## Go2 完整 SLAM，640×480、30 fps

[本轮交互图](slam_640x480_30fps/Go2完整SLAM对比.html) · [轨迹指标](slam_640x480_30fps/metrics.csv) · [输入质量](slam_640x480_30fps/inputs.csv) · [逐帧误差](slam_640x480_30fps/tracks/) · [GuideNav](slam_640x480_30fps/guide/guidenav.csv)

2026-12-14 在 Gazebo Fortress 中重新采集。左右灰度、RGB 和对齐深度每路 640×480，水平视场 87°，焦距 337.209640 px，主点 (320, 240)，基线 5 cm，IMU 500 Hz。相机设置为 30 fps，仿真时钟下通常交替间隔 32 和 34 ms。OpenVINS 按相邻帧的最小间隔限频，原上限 30 Hz 会跳过约一半双目帧。接收上限设为 34 Hz，以容纳启动时的 30 ms 间隔。ReLNav 保留原来的语义分割限频。

**直线 10 米**的 RTAB RGB-D 默认档从 98/431 帧提高到 877/877 帧，评分期间匹配内点中位数从 11 增至 56。完整 SLAM 终点误差从 9.48 米降至 5.09 米。两轮分别启动仿真，同时改变了分辨率与帧率，不能把差异单独归因于某一项。

下表为单次仿真的在线 SLAM 三维终点误差，单位为米。原地旋转一行采用累计偏航变化的绝对误差，单位为度。ReLNav 在指标表中对应 `OpenVINS` 的 `slam` 行。

| 工况 | ReLNav | RTAB 默认 | RTAB 光流 | cuVSLAM 双目 | cuVSLAM 双目 + IMU |
|---|---:|---:|---:|---:|---:|
| 静止 60 秒 | 0.0095 | 0.0016 | 0.0016 | 0.0067 | 0.0096 |
| 直线 10 米 | 0.146 | 5.089 | 5.714 | 0.405 | 0.472 |
| 原地旋转 | 1.190° | 6.444° | 0.488° | 0.112° | 0.067° |
| 矩形往返 | 850.072 | 无终点 | 2.175 | 2.017 | 78.889 |
| 长走廊 51 米 | 956.722 | 18.281 | 18.823 | 6.022 | 11.211 |
| 低纹理 10 米 | 0.681 | 5.431 | 39.474 | 0.498 | 0.510 |
| 设定 0.20 m/s | 0.357 | 4.794 | 6.116 | 0.403 | 0.571 |
| 设定 0.35 m/s | 0.189 | 4.965 | 3.316 | 0.713 | 1.202 |
| 设定 0.60 m/s | 0.238 | 5.015 | 6.345 | 0.787 | 0.099 |

矩形往返中 RTAB 默认档的有效覆盖率为 90.70%，缺少终点。矩形和长走廊中 OpenVINS 前端已经发散，ReLNav 在线校正后仍有数百米误差。长走廊中 ReLNav 覆盖率为 100%，可见每帧输出位姿也可能严重偏离真值。

本轮原始记录在 `benchmark/new-data`。9 条测试共 12,799 组四路同步图像，211,253 个 IMU 样本，相邻 IMU 时间戳均相差 2 ms。另有 9 条独立 RGB 示教记录。18 条记录实测 30.304–30.308 fps，最大帧间隔 34 ms。静止和长走廊采集出现过缺帧和真值中断，重采记录按输入完整性选取。旧记录留在本机 `benchmark/.previous/`。

长走廊首次并行回放时内存不足，RTAB 默认档被系统终止，Hydra 退出时也未能按时保存地图。两者均用同一份输入分批重跑，ReLNav 重跑时临时把退出保存等待时间从 60 秒延长至 300 秒。沿用原评分窗口和首帧位置、偏航对齐规则，不拟合尺度，不补失跟。每一对前端和后端使用同次记录的里程计。

在仓库根目录用以下命令复核本轮。生成图表只需要已保存的 CSV，核验数据库和重新评分还需要本机原始记录与后端日志。

```bash
python3 benchmark/test_score.py
python3 benchmark/rtab/verify.py --slam
python3 benchmark/score_slam.py
python3 benchmark/dashboard.py --slam
```

采集和 ReLNav 回放前执行 `export FASTRTPS_DEFAULT_PROFILES_FILE="$PWD/RelNav-DSG/src/relnav_bringup/config/fastdds_image_transport.xml"`，让收发两端使用项目的 64 MiB 共享内存配置。采集用 `python3 benchmark/collect.py benchmark/new-data --reps 1 2`，已有 DONE 的序列会跳过。复跑使用 `bash benchmark/rtab/slam.sh`、`benchmark/cuv/run.sh --slam benchmark/new-data/*-1`，以及按[上一轮工作站说明](slam/Go2完整SLAM对比.md)加载环境后执行的 `python3 benchmark/relnav_slam.py benchmark/new-data/*-1`。GuideNav 在独立工作副本运行，将该副本的 `benchmark/data` 指向本轮输入，使用本轮的 `guide/replay.py` 和 `guide/summarize.py`，保持 1 Hz 示教和 4 Hz 回放。

## 历史结果，424×240、15 fps

[完整 SLAM 同输入对照](slam/Go2完整SLAM对比.md) · [交互图](slam/Go2完整SLAM对比.html) · [90 条轨迹指标](slam/metrics.csv)

2026-12-14 上一轮的原始记录在 `benchmark/data/`，结果在 `benchmark/slam/`。下方为 12 月 13 日的首轮记录和命令，仅适用于该轮代码与输入。在当前工作区运行旧命令会混用数据或覆盖历史表格。

> Git 快照包含小型指标、轨迹和报告。以下复跑命令中的原始记录、日志、归档和本机依赖仅保留在实验工作站，需先准备对应输入。

[实测结论](results/Go2对比实验.md) · [离线交互图](results/Go2对比实验.html) · [输入质量](results/inputs.csv) · [定位结果](results/odometry.csv) · [地点匹配](results/guidenav.csv) · [闭环](results/live.csv)

项目根目录为 `/home/csy/Desktop/indoor`。原 `environments` 与 `RelNav-DSG` 同级。ReLNav 默认查找同级目录，兼容原嵌套布局，支持显式给出 `RELNAV_ENV_ROOT`。本次仅重建仿真的构建产物，旧环境生成目录以及更新前的 setup 文件在 `benchmark/.previous/`。下列命令均从项目根目录执行，使用系统 Python 3.10、ROS 2 Humble 和本机已有的隔离环境。

| 软件 | 本机源码和实际运行版本 | 实验适配 |
|---|---|---|
| ReLNav | `RelNav-DSG` 工作区基于 6eaa2b1，保留本地变更 | 启动原 Go2、OpenVINS，复用既有路线控制 |
| RTAB-Map | `rtabmap` 4c6ff3e，运行 0.23.14 ROS 核心库。`rtabmap_ros` 4084dca 仅做参考 | [两档 RGB-D 适配说明](rtab/README.md) |
| cuVSLAM | `cuVSLAM` main 3fc4a8f，运行版本对应该仓库 v17.0.1 标签 51631ba，官方 CUDA 12 wheel | [双目、惯性与诊断](cuv/README.md) |
| GuideNav | `GuideNav` c94abf7，reloc3r 761fac6，croco e348fec，实际使用 CosPlace 与 reloc3r-512 | [模型和静止缓存](guide/README.md)；本机 Python 环境复用 `~/Desktop/yolo/.venv` 的 Torch |

## 复核现有结果

在 Git 快照中可直接执行 `python3 benchmark/test_score.py` 和 `python3 benchmark/dashboard.py`。下面整组命令只适用于已还原原始记录的工作站。

```bash
python3 benchmark/test_score.py
python3 benchmark/score.py
python3 benchmark/score_guide.py
python3 benchmark/verify_results.py
python3 benchmark/dashboard.py
bash benchmark/check_viewer.sh
```

评分只读取现有实验，重写派生表格和图表。交互图内嵌全部曲线，最后一步用本机 Edge 无头检查 9 个工况的两类图。文字报告固定记录首轮，不随复跑自动更新。原始轨迹位于 `benchmark/{rtab,rtab/flow,cuv}/results`、`benchmark/data/*-1/raw_vio.txt`，GuideNav 在 `benchmark/guide/<工况>/matches.csv`，逐帧对齐结果在 `benchmark/results/tracks/`。本轮工作站归档不随 Git 上传。

## 复跑算法

以下回放会更新对应结果目录，首轮归档保持不变。GuideNav 共用同一 GPU，建议和其他推理任务串行运行。模拟单目闭环执行的是新仿真实例，要求先有直线示教图，使用本机 ROS 域 178，脚本加锁防止本套件重复使用。闭环输出路径需是新目录。

```bash
benchmark/rtab/run.sh
benchmark/rtab/flow/run.sh
benchmark/cuv/run.sh benchmark/data/*-1
benchmark/guide/run.sh
benchmark/guide/venv/bin/python benchmark/guide/summarize.py
benchmark/live.sh "$PWD/benchmark/live-repeat-$(date +%s)"
```

## 重新采集

```bash
source /opt/ros/humble/setup.bash
./environments/run.sh check-go2
python3 benchmark/collect.py benchmark/new-data --cases turn straight speed60 speed20 speed35 rectangle static texture long --reps 1 2
```

首次采集默认 ROS 域 151、152，仿真实例各有独立的 Gazebo 分区，只在本机交换消息。新采集写到单独目录，已有 DONE 的序列跳过。不要把不同轮的数据放在同一目录。默认回放和评分使用 `benchmark/data`，如要对新采集全套复跑，先保留旧目录并在单独工作副本中将新数据作为 data。

- `*-1` 为测试，`*-2` 为独立示教。frames.txt 是秒时间戳。二进制文件按帧排列，424×240，左右图 uint8、RGB 三通道 uint8、深度 float32 米。示教仅保留 RGB 图像流。IMU 文本为时间、三轴加速度、三轴角速度。
- `raw_gt.txt` 与所有 TUM 轨迹均为时间、x、y、z、qx、qy、qz、qw。run.json 记录路线的起止时间、同步数、标定与退出原因。collect.py 与 capture_trial.py 基于 ReLNav 原有 run_vio_suite.py 和 vio_trial.py 增加同步记录。传感器队列加深后后续工况使用同一传感器配置。核对各次实收数据见 inputs.csv。
- 本轮使用已有 `fast` 世界。更换地图、调整传感器、启用全局后端或改变控制器均应另建实验。闭环结果只应与闭环比较。该套件不用于控制实机。
