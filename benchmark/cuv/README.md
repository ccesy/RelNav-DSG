# Go2 cuVSLAM 离线回放

在本目录执行以下命令。现有 `.venv` 使用 CPython 3.10，内含独立复制的本机 NVIDIA 运行库。重建环境时可用 `python3.10 -m venv .venv` 和 `.venv/bin/python -I -m pip install -r requirements.txt`。依赖文件固定了官方 [v17.0.1 CUDA 12 wheel](https://github.com/nvidia-isaac/cuVSLAM/releases/tag/v17.0.1) 的下载地址和 SHA256。对应源码可在 `../../cuVSLAM` 中通过 `git show v17.0.1:libs/cuvslam/cuvslam2.cpp` 查看，版本为 51631ba。main 的 API 存在差异。

```bash
.venv/bin/python -I smoke.py
./run.sh ../data/turn-1
./run.sh --mode inertial ../data/turn-1
```

只处理有 DONE 标记的目录。每次回放启动独立 tracker，默认对每组数据顺序运行 Multicamera 和 Inertial，均启用 GPU，关闭异步 SBA 和 SLAM 后端。图像为同步、已校正的 424×240 单通道灰度双目。惯性模式按时间顺序输入截至当前图像时刻的 IMU 样本。程序只读取 frames.txt、左右图像、惯性模式所需的 imu.txt 及 Go2 标定。JSON 记录无位姿的帧序号（从零开始），TUM 仅输出有效位姿。丢失后可能重新初始化里程计，程序不修补或拼接轨迹。replay_s 包含回放、IMU 注入和坐标变换，排除初始化、读文本和写结果的时间。

根据 `RelNav-DSG/experiments/vio_go2/config` 中的双目和惯性标定，左相机为 rig，右相机在其右侧 0.05 m。左相机在 base_link 下的位置为 (0.343, 0.025, 0.055) m，光学坐标 (右、下、前) 在机体坐标中对应 (−Y、−Z、+X)。令 B 为 base_from_left，T 为 world_from_rig。输出 B T B⁻¹，将参考系及当前相机均转换为机体坐标，计入旋转引起的杆臂位移。输出字段为秒、x y z（米）、qx qy qz qw。

本机 RTX 4060 驱动 535.309.01 报告支持 CUDA 12.2。wheel 内置 CUDA Runtime 12.6，初始化会打印版本警告。此版本源码只打印该警告，实际测试通过 nvidia-smi 观察到 Python GPU 进程。请保留该兼容性提示，不能据此推断其他硬件或 API 均可正常运行。smoke.py 用静态合成纹理和固定视差检查两种模式的输出形状和有限值，不能代替真实运动序列验证。

`./replay_pending.sh` 会轮询九组 `*-1` 数据，等待上限约 50 分钟，跳过已生成且无更新标记的结果。仅有 RGB 的 `*-2` 不作为双目输入。回放结束后执行 `.venv/bin/python -I verify.py` 可检查已完成数据的帧时间、IMU 数量、四元数及失败索引。

## 矩形序列异常复核

以下两项为独立诊断，不纳入首次回放。各自生成单独的 TUM 和 JSON。

```bash
./run.sh --mode inertial --output repeat ../data/rectangle-1
./diagnose_rw.sh ../data/rectangle-1
```

首次与同配置复跑的矩形序列都出现大幅发散，末端相对起点的位移模长分别约 954 m 和 6575 m。两轮均在 24–26 s 开始出现单次大于 0.3 m 的位移，早于各自唯一一次未输出位姿的时间（60.260 s、55.970 s）。500 Hz IMU 全程间隔 2 ms，图像间隔 132 ms 的两处发生在 9.572 s 和 61.778 s 之后。仅凭位姿覆盖率无法判断轨迹质量。

v17.0.1 的 `libs/imu/linear_solver.cpp` 和 `libs/imu/imu_preintegration.cpp` 对奇异随机游走协方差返回零信息矩阵。因此额外进行一次敏感性检查。将两个随机游走数值固定为各白噪声密度数值的 0.002 倍（每秒），即加速度计 8.94427191e-7、陀螺仪 1.788854382e-8。该值仅为测试假设。输出保存在 `diagnostic_rw/inertial`，仍出现大幅发散。现有证据不足以确定具体原因。
