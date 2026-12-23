# indoor · Go2 室内导航工作区

此分支以 `indoor/` 为仓库根目录。ReLNav 和 Go2 仿真环境为同级目录。2026-12-13 的单轮对比中，cuVSLAM 双目在 51 米长走廊仍有 12.77 米终点误差。GuideNav 在单独的 10 米自主复走中距示教终点 0.613 米时停车。两个模块尚未联调，实机巡检精度有待验证。

## RelNav 部署入口

| 平台 | 部署说明 |
|---|---|
| x86_64 主机 | [加载 Gazebo 室内场景与 Go2 仿真，构建并运行导航栈](RelNav-DSG/README.md#主机部署) |
| Jetson Orin | [从空白板卡安装 JetPack 和 ROS 2，原生编译、接入实机并运行整套项目](RelNav-DSG/README.md#端侧部署) |

Orin 无需构建或加载仿真环境。可直接查看[各功能的独立启动命令](RelNav-DSG/README.md#orin-nodes)或[建图、只读巡检与地图维护](RelNav-DSG/README.md#orin-full)。下文的历史快照与仿真复核步骤仅供主机参考。

## 先看结果

- [Go2 七类工况对比结论](benchmark/results/Go2对比实验.md) · [下载后离线打开交互图](benchmark/results/Go2对比实验.html)
- [45 组里程计指标](benchmark/results/odometry.csv) · [9 组独立示教匹配](benchmark/results/guidenav.csv) · [自主复走](benchmark/results/live.csv) · [输入质量](benchmark/results/inputs.csv)
- [既有 OpenVINS 29 次试验](RelNav-DSG/experiments/vio_go2/README.md) · [试验明细](RelNav-DSG/experiments/vio_go2/trials.csv)
- [研发总文档](docs/纯视觉导航研发总文档.md) · [PDF](docs/纯视觉导航研发总文档.pdf) · [GPU 启动](docs/GPU启动.md)

## 获取源码

从新目录克隆，保留分支目录结构。四个独立开源项目和 ReLNav 的 16 个上游依赖均以固定提交的 Git 子模块保存。GitHub 的源码压缩包不展开子模块。

```bash
git clone --branch snapshot/relnav-workstation-20261213 --single-branch https://github.com/ccesy/RelNav-DSG.git indoor
cd indoor
git submodule update --init --jobs 4
python3 RelNav-DSG/src/third_party/apply_local_patches.py
```

ReLNav 的上游版本同时见 [relnav.repos](RelNav-DSG/src/third_party/relnav.repos)。工作站补丁与校验和保存在同一目录，`RelNav-DSG/relnav.sh build` 会另行应用 Ianvs 的 Humble 兼容补丁。Go2 模型、速度策略、网格及相关许可随 [environments](environments/README.md) 保留。各第三方代码及资源按各自许可证使用。

## 仿真与复核

基线系统为 Ubuntu 22.04、ROS 2 Humble 和 Gazebo Fortress。安装 [仿真依赖](RelNav-DSG/SIMULATION.md) 后，在仓库根目录执行以下检查。

```bash
./environments/run.sh build
./environments/run.sh check
./environments/run.sh check-go2
python3 benchmark/test_score.py
python3 benchmark/dashboard.py
```

[实验说明](benchmark/README.md) 记录采集与复跑过程。Git 版只保留小型结果、误差曲线、轨迹、运行参数和结论。缺少本地原始数据时可直接阅读结果并重新生成图表。要重跑算法和原始数据校验，须先按说明采集，或在本机还原对应输入。不要将新采集与历史结果混用。

[RTAB-Map](benchmark/rtab/README.md)、[cuVSLAM](benchmark/cuv/README.md) 和 [GuideNav](benchmark/guide/README.md) 的适配程序和运行说明保存在各自的实验目录。cuVSLAM 测试运行官方 v17.0.1 wheel，源码子模块保留工作站检出的 main 提交。GuideNav 需单独获取模型与上游依赖。本分支不包含录包、原始图像和 IMU 流、虚拟环境、下载的模型权重、编译安装目录或运行日志。
