# GuideNav 的 Go2 单目回放

在室内目录运行 `benchmark/guide/run.sh turn straight`。省略场景名时运行默认九项。用 `benchmark/guide/venv/bin/python benchmark/guide/summarize.py` 汇总已完成的场景。独立预检查可加 `--vpr-only`，只做 CosPlace 与贝叶斯滤波，结果为 vpr.csv，不包含相对位姿或指令。

## 输入与方法

- 由独立仿真实例录制。每个场景以 `benchmark/data/<case>-2` 为示教，以 `<case>-1` 为测试。仅使用 rgb.bin、frames.txt 和 run.json 的起止时间。脚本不读取位置、IMU、深度或真值，不对齐两次录制的时间来决定匹配。
- 示教从 start 到 stop 按 1 Hz 取最近帧并补最后一帧，在场景目录生成连续编号 PNG。teach_indices.txt 各行给出对应的原始帧号。测试从 start 前 1 秒到 finish 按 4 Hz 取最近帧，前四帧建立上下文。测试 RGB 转 BGR 与官方离线模式的 cv2.imread 保持一致。
- 使用官方 GuideNavNode.process_stream_image、默认 CosPlace、贝叶斯滤波器、lookahead=1、reloc3r-512 和 vtr_controller。go2 配置线速度上限 0.15 m/s，角速度上限 1 rad/s。外层适配器在多场景间复用模型，记录实际子目标与输出，拦截速度发布。只离线回放一轮，按原版 goal 停止。指令没有驱动机器人，goal 也不表示闭环实测到达。
- 示教与测试共享仿真模型、场景、光照和预设路线。匹配难度不能代表跨季节、跨场景或不同起点。静止、原地旋转和闭环起终点可能出现外观重复。1 Hz 是按时间采样，空间间距随运动速度变化。

## 输出

- `<case>/matches.csv` 中 test_idx、teach_idx、requested_subgoal_idx、subgoal_idx 均从 0 开始，对应原始帧号，分别为观测、匹配示教帧、初始子目标和最后成功估计的子目标。若相对 x 为负，官方代码会尝试后续子目标。pose_calls 是实际调用次数。
- status 取 warmup、ok、goal、lost。lost 指识别失败或贝叶斯概率非有限。confidence 为最大后验概率，算法不提供误匹配阈值。误匹配需单独对照真值。pose_status=no_pose 表示上游估计无有效输出或向后搜索越界，指令保留原值。v 和 w 为最终指令，goal 时是停车指令。x_rel 与 y_rel 是单位三维平移向量的前向与左向分量，yaw_deg 单位为度，无米制尺度。不得当作里程计。
- latency_ms 计时范围从进入 process_stream_image 到返回，包括同帧重试，不含模型加载、建库、磁盘读图及外部 RGB 转换。GPU 同时运行其他任务时，时延不是独占硬件基准。
- `matches_summary.csv` 排除预热帧。any_identical_rgb 是与任一示教关键帧逐字节相同的观测帧数，以 SHA-256 判定。median_matched_rgb_mae 是观测与匹配关键帧逐通道绝对差均值的中位数，强度范围 0 到 255。

## 环境

GuideNav 版本 c94abf7，reloc3r 761fac6，croco e348fec。按 GuideNav README 应用官方内存读图补丁，并在 croco/models 添加 __init__.py。使用 PyTorch 的 RoPE 回退实现。CosPlace 权重放在 GuideNav/model_weights，reloc3r 取自 siyan824/reloc3r-512 的 config.json 与 model.safetensors，放在本目录同名子目录下离线加载。

本机使用 ROS 2 Humble、Python 3.10，venv 的 guide.pth 只读复用已有 ~/Desktop/yolo/.venv 的 PyTorch 与通用依赖。独立机器可依据 GuideNav 的 README 先建能访问 ROS 的系统包虚拟环境，在其中安装 torch 2.5.1+cu121、torchvision 0.20.1+cu121，随后安装 numpy==1.26.4、opencv-python-headless==4.11.0.86、huggingface-hub==0.36.2、safetensors、einops、imagesize、h5py、pandas、PyYAML、scipy、matplotlib、tqdm、pillow。run.sh 设置隔离 ROS 域并禁用 Hugging Face 联网。

当前机器复用的 opencv-python-headless 为 4.13.0.92。它在包元数据中要求 NumPy 2，ROS 2 Humble 的 cv_bridge 使用 NumPy 1。当前组合下已完成图像转换、读写和实测推理，独立新装建议按上文用兼容 NumPy 1 的 4.11。权重可在此目录运行 `sha256sum -c weights.sha256` 核验。

## 静止场景与缓存

静止时，原版会反复尝试后续节点直至地图末端。在 static/uncached_partial.csv 中保留了最初 5 个未缓存观测（另有 4 个预热帧），每次尝试 60 个节点。中止这一轮后重新从头运行。仅 static 复用两张输入图像均逐字节相同的无状态 reloc3r 结果，按观测和示教图各自 SHA-256 的有序对判定，不做相似阈值近似。CosPlace、贝叶斯状态、子目标选择和控制每步照常执行。pose_calls 统计请求数，cache_hits 统计其中复用的次数，未启用缓存的完整回放均记为 0。静止场景缓存后延时不用于比较。其余场景不启用缓存。

可用 `venv/bin/python verify_static.py` 对照 static/uncached_partial.csv 复验前 5 个观测，统计见 static/cache_verification.json。所有完整回放的日志按批次分为 run1.log（turn、straight、speed60）、run2.log（speed20、speed35）、run3.log（rectangle）、run4.log（texture）、run5.log（static）、run6.log（long）。最初静止回放与重启实例短暂重叠时，后者初始化显存不足。该次未处理数据，日志单独保存为 static/overlap_init.log。
