# Go2 RGB-D 视觉里程计

在 indoor 目录执行 `benchmark/rtab/run.sh` 运行全部九组。可指定一个或多个已经采集完的目录名，例如 `benchmark/rtab/run.sh straight-1 turn-1`。使用 `python3 benchmark/rtab/verify.py straight-1 turn-1` 校验时间对应关系、四元数和输出覆盖率。`--build` 仅构建适配器。

- 直接调用 ROS 2 Humble 发布的 RTAB-Map 核心库 0.23.14，在本目录解包，保留原始 deb 和 SHA256 校验。对应官方源码位于 ../../rtabmap，版本 0.23.14-humble。另有 ../../rtabmap_ros 0.23.13-humble 供参考，离线实验未启动 ROS 封装节点。本机依赖 Ubuntu 22.04 amd64、g++、OpenCV 4.5、PCL 1.12、Eigen 3 和 /opt/ros/humble 中的 g2o、GTSAM。
- 每个序列独立创建 Odometry，显式设置 Odom/Strategy=0（Frame-to-Map）和 Reg/Strategy=0（视觉），其余为库默认值。无图优化回环、外部位姿、IMU 或运动指令输入。
- 只读 ../data/序列名/ 下的 frames.txt、rgb.bin 和 depth.bin，要求 DONE 标记。424×240 RGB 转 BGR，float32 米制深度的非正或非有限值置零。相机 fx=fy=223.401386559564，cx=212，cy=120。将光学坐标 (x,y,z) 转到 base_link 得到 (z+0.343,−x,−y+0.055) 米。
- results/*.tum 记录成功帧的基座位姿（秒、米、qx qy qz qw）。results/*.status.csv 覆盖所有帧，tracked=0 表示库返回空位姿，保留失败且不填补轨迹。process_ms 只测量 Odometry::process，包含初始化和失败帧，不含文件读写与图像格式转换。logs/*.log 保留诊断信息。
- results/*.gaps.csv 逐段列出连续失败帧，索引从 0 开始。first_lost_s 与 last_lost_s 包含两端，recovered_s 是随后第一帧有效位姿的时间，空值表示截至序列结束仍未恢复。自动重置保持关闭（Odom/ResetCountdown 默认 0，见核心源码 corelib/include/rtabmap/core/Parameters.h 和 corelib/src/Odometry.cpp）。程序未调用 reset，也不把失跟后的首帧设为新原点。恢复输出只代表重新产生位姿，精度仍须另行评估。

## 低分辨率光流对照

执行 `benchmark/rtab/flow/run.sh` 重放同样九组，结果和日志分别位于 flow/results 和 flow/logs。共用同一输入和 C++ 适配器，编译时用 flow/params.h 替换参数表。用 straight-1 的有效帧计数检查可运行性后冻结参数，没有使用真值或命令。可在本目录执行 `sha256sum -c flow/params.sha256`。

- Odom/Strategy=1（Frame-to-Frame），Reg/Strategy=0，Vis/CorType=1（Lucas–Kanade 金字塔光流）。RTAB-Map 的 F2M 会强制关闭光流，见 OdometryF2M.cpp 第 141–150 行，因此这档同时改变了里程计策略。F2F 保留库内部的失败回退处理。
- Vis/FeatureType=8（GFTT/ORB），GFTT/MinDistance=4 px，Vis/MinInliers=10，Odom/KeyFrameThr=0.7。较小的角点间距适用于 424×240 图像，降低最少内点数量可减少弱纹理帧被拒的机会，同时可能增加误配风险。提高关键帧内点比例阈值使参考帧更早刷新，限制帧间位移。其余参数采用默认值，深度范围和失跟处理与原版一致。
