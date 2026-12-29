# RI-4438 建图质量复测

运行前请在本目录准备六条本地轨迹，路径为 `routes/<场景名>-<序号>/raw_gt.txt`。场景名为 `apartment_1`、`van-gogh-room` 和 `skokloster-castle`，序号为 `1` 和 `2`。每行按 `t x y z qx qy qz qw` 排列。轨迹和场景数据由使用者另行准备。运行结束后，打开本次输出目录下的 `results/viewer.html` 查看结果。

使用桌面现有安装，保持 ROS 域 194、195 空闲。在 `RelNav-DSG/benchmark/ri_quality` 下执行 `./run.sh`。默认在独立的 `.runtime/eval_时间戳` 下生成数据和结果。原始生成流约 14 GiB，另需建图及评分空间。复现主流程会重放三张地图、相同图像的重复试验和额外一次城堡单独回放。按场景检查 `stats.json`、`launch.log` 和 `places_summary.json`，任何发布失败均须单独记录。

- `render.py` 使用本机 `~/habitat-data/scene_datasets/habitat-test-scenes`，Habitat-Sim 0.3.3，Python 3.9、numpy-quaternion 和 OpenCV。可用 `HABITAT_PYTHON` 指定解释器。路线模板取自项目已有的 `benchmark/habitat_20261217_mqMGIqXy/data/*/raw_gt.txt`，数据目录内的原始记录未改写。脚本将旧高度减去 0.11 m，主试验再扣除 `floor_offsets.yaml` 的常量。省略 `--offsets` 可复核未校正组。该组实际离地高度可用 `clearance.py` 对原始 GLB 测量。
- `env.sh` 和 `replay.py` 使用系统 Python 3.10、ROS 2 Humble 和现有 R5 构建，必须有 cuVSLAM、ROS 依赖、词典和 TensorRT 模型。仅回放第一条轨迹的四路图像、时间、内参和静态 TF。第二条路线只保留参考深度。真实位姿不会进入正式估计过程。图像按 0.85 倍速推送，帧戳保留模拟时间。
- `geometry.sh`、`surface.py`、`breakdown.py`、`clearance.py` 和 `diagnostics.sh` 使用 Open3D 0.19、SciPy 和 NumPy。可用 `SURFACE_PYTHON` 指定解释器。自检命令为 `"$SURFACE_PYTHON" -B surface.py --self-test`，检查正确平面、偏置平面、光轴深度及缺失像素分母。
- `control.sh`、`pose_control.cpp` 复用已编译的 GlobalTsdfDsgRebuilder，仅读取本次归档，在独立目录采用真值位姿重融。 `pct.sh`、`probe_pct.cpp` 链接当前 PCT 库。两个构建脚本依赖本机的 CMake Makefiles、BUILD_TESTING=ON 与 C++17。
- `report.py` 和 `viewer.py` 需系统 NumPy、SciPy、Matplotlib 和 Noto CJK 字体。主试验保留在 `.runtime/floor/ri10`，可执行 `bash finish.sh .runtime/floor/ri10 .runtime/check_report` 和 `python3 -B viewer.py .runtime/check_report` 单独重建报告。复测时可比对 mesh、轨迹、包内文件哈希和相机标定。
- 主测和重复回放在本次执行中有时间重叠。为控制资源争用，一键复测按顺序启动。切勿使用两个进程同时写入同一路径。
