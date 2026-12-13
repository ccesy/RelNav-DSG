# 东立 Go2 实验工作区

> Git 快照包含小型指标、轨迹和报告。以下复跑命令中的原始记录、日志、归档和本机依赖仅保留在实验工作站，需先准备对应输入。

[实测结论](results/东立Go2对比实验.md) · [离线交互图](results/Go2对比实验.html) · [输入质量](results/inputs.csv) · [定位结果](results/odometry.csv) · [地点匹配](results/guidenav.csv) · [闭环](results/live.csv)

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
