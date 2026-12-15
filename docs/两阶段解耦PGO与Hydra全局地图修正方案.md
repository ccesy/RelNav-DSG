# 两阶段解耦 PGO 与 Hydra 全局地图修正架构及实现方案

**版本 v1.0 · 2026-12-14 · ReLNav-DSG 定位与建图重构专项文档**

本文档针对当前 `OpenVINS + Kimera-PGMO + Hydra` 紧耦合联合优化架构在室内评测中暴露出的**合法回环被网格刚度全部误拒、周期性走廊假回环簇混淆、里程计协方差严重失配、以及大图求解严重阻塞实时性**四大核心问题，给出完整的**两阶段解耦架构设计、数学与协方差契约、四重回环甄别与高权重拉回机制、全局地图修正双路线（快速变形 + 关键帧深度重融）以及逐模块代码级实现方案**。

---

## 01　问题诊断与重构目标（基于仓库实测证据）

### 1.1 现有耦合架构的实测病灶

当前主线（见 [`hydra_orin_indoor.yaml`](../RelNav-DSG/src/relnav_bringup/config/hydra_orin_indoor.yaml) 与 [`keyframe_bow_component.cpp`](../RelNav-DSG/src/dsg_reasoner_bridge/src/keyframe_bow_component.cpp)）采用 `run_mode: FULL` 与 `add_places_to_deformation_graph: true`，将**机器人历史轨迹、三维简化网格控制顶点、GVD 自由空间场所节点与回环边**放入同一个因子图中由 `Kimera-RPGO`（GNC-TLS）联合求解。在 `benchmark/` 九组实测工况中暴露出三个根源性缺陷：

| 核心问题 | 仓库实测证据 | 底层数学与工程根因 |
|---|---|---|
| **1. 原始里程计建立的网格反过来锁死全局轨迹纠正** | 在 `rectangle-1` 中仅 `356` 个关键帧，联合优化膨胀至 **`5,903` 个变量、`14,556` 个因子**（单次优化 `2,471 ms` + 网格变形 `2,138 ms`），前端送入的 **`36` 条回环被 100% 拒绝**；在 `long-1` 中膨胀至 **`15,331` 个变量、`43,083` 个因子**，单次耗时 **`21,572 ms`**，落盘位姿相比原始 OpenVINS 最大修正 `< 0.5 mm`。 | 一维里程计链的等效刚度随步数 $N$ 按 $1/N$ 衰减；但三维网格控制点通过高连通度 `mesh_mesh`（方差 `0.01`）、`pose_mesh`（`0.01`）、`place_mesh`（`0.01`）构成三维空间刚性桁架（Volumetric Truss），抗弯刚度远大于单条回环边（方差 `0.05`）。GNC 迭代拉不动网格，导致所有回环残差超限被判为外点。 |
| **2. 里程计实际局部误差与配置协方差严重失配** | [`keyframe_bow_component.cpp`](../RelNav-DSG/src/dsg_reasoner_bridge/src/keyframe_bow_component.cpp) 发布 `ODOM` 边时未填 `edge.covariance`，后端统一用各向同性固定方差 `0.01`（等效每 `0.35 m` 步 $\sigma_p = 0.10\text{ m}$、$\sigma_\theta = 5.73^\circ$）。而实测正常 10 米直行（27 关键帧）总误差仅 `0.146 ~ 0.357 m`（单步真实平移误差 **`5 ~ 15 mm`**、航向 **`0.05° ~ 0.20°`**、重力约束下 Roll/Pitch **`< 0.2°`**）；反之在滤波器失锁工况单步误差又跳升至米级。 | 固定各向同性常数既抹杀了双目 VIO 在**纵向尺度与重力方向（Roll/Pitch）上的强可观性**（正常段高估误差 10～50 倍，极易被假回环拉塌），又无法在视觉退化或滤波器失锁段自动膨胀方差（异常段低估误差百倍以上）。 |
| **3. 周期性重复走廊产生“成对自洽假回环簇”，可击穿稀疏 PnP 与常规 PCM/GNC** | 在**物理真值零回环**的单向直线工况中，`straight-1`（10 m）输出 **4 条**双向 PnP 验证通过的假回环（如 `0->24` 内点 `42/61`，声称相距 `0.113 m`，实际相距 `9 m`）；`texture-1` 输出 `0->21`（内点 `50/77`，反向 `48`）；`speed20-1` 输出 **6 条**同周期假回环；`long-1`（单向 51 m）输出 **438 条**假回环。 | ① 走廊每隔固定模数（如 6 m / 9 m）门框与墙地几何完全同构，稀疏 ORB + 双向 3D-2D 重投影无法感知走廊纵深端墙遮挡冲突，且 `loop_min_score_ = 0.0` 放行了低分匹配；② 相距固定周期的多条假回环满足里程计刚体平移闭环一致性，能结成最大团直接通过 PCM；若盲目赋予回环高权重，GNC 首步 L2 初值即被假回环簇拉塌（如同 `RTABflow` 在 `straight-1` 误采 12 条假回环把 10 m 直路压缩为 `4.65 m`）。 |

### 1.2 新架构核心设计目标

1. **彻底解耦轨迹与稠密地图**：第一阶段因子图**仅含关键帧机体位姿变量**，物理剥离全部网格与场所因子，单次 PGO 求解耗时控制在 **`< 20 ms`**，`map -> odom` 实时发布无阻塞。
2. **物理匹配的 6-DoF 里程计协方差与不确定度传播**：打通 OpenVINS 后验状态协方差与运动学各向异性模型，精确传播任意两帧间的 $\text{SE}(3)$ 累积不确定度椭球。
3. **零假阳性的四重回环甄别 + 可靠回环高权重拉回**：对单向直走廊周期性混淆保持 **0 误采**；对真实闭环通过**“温和方差 GNC 甄别内点 $\rightarrow$ 稠密 ICP 紧信息矩阵高权重精化拉回”**两步求解，闭合残余误差控制在 **`< 2 cm`**。
4. **高质量全局一致地图与 Hydra 场景图**：小漂移回环在线走**轨迹插值快速变形**（`< 200 ms`），大漂移回环或建图保存走**后台双缓冲关键帧 TSDF 深度重融 + Hydra 五层场景图重建**，彻底消除双层重影墙（Double Walls）与 Voronoi 拓扑断裂。

---

## 02　两阶段解耦总体架构

### 2.1 数据流与阶段划分

```mermaid
flowchart TD
    OV["OpenVINS (ov_msckf)"] -->|"高频 TF: odom -> base_link 与 /ov_msckf/odom_base"| KF["关键帧与多维回环前端 (KeyframeFrontend)"]
    SEG["语义与图像同步节点 (TrtSeg / CpuSeg)"] -->|"精确同戳 RGB + Depth + MONO16 Label"| KF

    KF -->|"1. 关键帧原始轨迹 + 6x6 相对协方差 ODOM 边"| S1
    KF -->|"2. 词袋唯一性 + 稠密深度遮挡检验 + ICP 候选回环边"| S1
    KF -->|"3. 压缩关键帧传感器包"| STORE["关键帧缓存池 (KeyframeStore)"]

    subgraph STAGE1["第一阶段：独立纯位姿图优化与回环筛选 (relnav_pgo_node)"]
        S1["里程计累积协方差马氏门控"] --> S1B["子步 A: 里程计初值保护下 PCM + GNC-TLS 内点甄别"]
        S1B --> S1C["子步 B: 纯内点图切换 ICP 紧信息矩阵高权重精化拉回"]
    end

    S1C -->|"唯一发布实时 TF: map -> odom"| TF["全局定位 TF 树 (供 Nav2 / TopoPlanner)"]
    S1C -->|"纠正后历史机体轨迹 {T_map_bk*}"| EXT["结合单源标定外参 T_base_cam"]
    EXT -->|"纠正后历史相机位姿 {T_map_ck*} + 最大位姿跳变量 Δp_max"| DISPATCH{"第二阶段分级调度器"}

    subgraph STAGE2["第二阶段：全局地图修正与 Hydra 场景图生成"]
        DISPATCH -->|"中小修正: 0.05m < Δp_max < 0.5m"| ROUTEA["路线 A: 轨迹控制点双四元数快速网格/场所变形"]
        DISPATCH -->|"大漂移修正: Δp_max >= 0.5m 或保存地图指令"| ROUTEB["路线 B: 后台双缓冲关键帧 TSDF 深度重融"]
        STORE -->|"读取历史压缩 RGB + Depth + Label"| ROUTEB
        ROUTEA --> MAP["全局一致几何语义地图 (TSDF / Semantic Mesh)"]
        ROUTEB --> MAP
        MAP --> HYDRA["Hydra 场景图提取层 (Objects / GVD Places / Rooms / Buildings)"]
    end

    HYDRA -->|"原子发布 full_update=true: /hydra/backend/dsg"| PLAN["下游拓扑规划与语义推理 (TopoPlanner / ReasonerBridge)"]
```

### 2.2 坐标树（TF）与模块单一职责契约

系统中任意时刻每个坐标变换严格保持**唯一发布者**：

1. **`map -> odom`**：**唯一由第一阶段 `relnav_pgo_node` 发布**。原 Hydra 配置必须设为 `backend.publish_backend_tf: false`。
2. **`odom -> base_link`**：**唯一由 `ov_msckf` 发布**。保证局部连续平滑（无跳变），供 `nav2_controller` 在局部 `odom` 系下稳定跟踪与滚动避障。
3. **`base_link -> imu_link / camera_color_optical_frame / camera_color_frame`**：**唯一由静态 URDF（`robot_state_publisher` 或仿真静态桥）发布**。OpenVINS 保持 `publish_calibration_tf: false`。
   - **光学系与机体前左上系区分**：彩色图、对齐深度图与 `MONO16` 语义标签图均处于光学坐标系 `camera_color_optical_frame`（RDF：右 $X$、下 $Y$、前 $Z$）；局部避障点云 `/go2/camera/depth/points` 处于 `camera_color_frame`（FLU：前 $X$、左 $Y$、上 $Z$），严禁混用导致二次旋转。

### 2.3 ROS 2 核心话题与服务接口契约

| 接口名称 | 类型 | 发布 / 服务端 | 订阅 / 客户端 | 说明 |
|---|---|---|---|---|
| `/ov_msckf/odom_base` | `nav_msgs/msg/Odometry` | `ov_msckf` | `KeyframeFrontend`, `Nav2` | 含机体位姿及映射到 `base_link` 的 $6\times 6$ 全局切空间协方差 |
| `/semantic/synced_rgb` | `sensor_msgs/msg/Image` | `trt_seg_node` | `KeyframeFrontend`, `Hydra` | 精确保留原始采集时间戳的 RGB 图（`rgb8`/`bgr8`） |
| `/semantic/synced_depth` | `sensor_msgs/msg/Image` | `trt_seg_node` | `KeyframeFrontend`, `Hydra` | 与 RGB 对齐的深度图（`32FC1` 米或 `16UC1` 毫米） |
| `/semantic/label_image` | `sensor_msgs/msg/Image` | `trt_seg_node` | `KeyframeFrontend`, `Hydra` | 语义类别掩膜图（注意编码为 **`MONO16` / `CV_16UC1`**） |
| `/relnav/pgo/pose_graph_raw` | `pose_graph_tools_msgs/msg/PoseGraph` | `KeyframeFrontend` | `relnav_pgo_node` | 增量关键帧节点、带真实 $6\times 6$ 协方差的 `ODOM` 边及四重预筛候选 `LOOPCLOSE` 边 |
| `/hydra/backend/pose_graph` | `pose_graph_tools_msgs/msg/PoseGraph` | `relnav_pgo_node` | `relnav_slam.py`, `MapCorrector` | 优化后全量位姿图（标注生效 `LOOPCLOSE` 与被拒 `REJECTED_LOOPCLOSE`，直接兼容现有评测脚本） |
| `/relnav/pgo/camera_poses` | `geometry_msgs/msg/PoseArray` (或带 key 的自定义消息) | `relnav_pgo_node` | `MapCorrector` | 结合单源标定外参 $T_{b,c}$ 解算的全部历史关键帧纠正相机位姿 $\{T_{\text{map}, c_k}^*\}$ |
| `/relnav/rebuild_global_map` | `std_srvs/srv/Trigger` | `MapCorrector` | 任务管理器 / CLI | 手动或建图结束触发一次全量关键帧深度重融与落盘保存 |
| `/hydra/backend/dsg` | `hydra_msgs/msg/DsgUpdate` | `Hydra / MapCorrector` | `TopoPlannerNode`, `ReasonerBridge` | 全局一致场景图快照（严格保持 `full_update = true`） |

---

## 03　核心数学模型与三大问题根治机制

本节所有刚体变换 $T_{A, B} = (R_{A, B}, p_{A, B}) \in \text{SE}(3)$ 均遵循右乘列向量约定：$p_A = R_{A, B} \, p_B + p_{A, B}$。

### 3.1 问题 1 根治方案：6-DoF 非各向同性里程计协方差双源建模与传播

#### （1）从 OpenVINS `/ov_msckf/odom_base` 到 GTSAM 局部切空间的精确转换

查看本仓库 [`ROS2Visualizer.cpp`](../RelNav-DSG/src/third_party/open_vins/ov_msckf/src/ros/ROS2Visualizer.cpp) 第 353–400 行可知，`ov_msckf` 输出的 `odom_base_msg.pose.covariance`（记为 $\Sigma_{\text{ov}}(t_k) \in \mathbb{R}^{6\times 6}$）定义的扰动顺序与参考系为：
- 前 3 维 `[0..2]`：`base_link` 位置在**全局 `odom` 系**下的平移误差 $\delta p^{(w)}$；
- 后 3 维 `[3..5]`：`base_link` 姿态在**全局 `odom` 系**下的旋转切向量误差 $\delta \theta^{(w)}$。

而 GTSAM 的 `gtsam::BetweenFactor<gtsam::Pose3>` 内部定义的误差向量位于**右端节点 $b_k$ 的机体系局部右扰动切空间**，且顺序为**先旋转后平移** $\delta \xi^{(b_k)} = [\delta\theta^{(b_k)\top},\; \delta p^{(b_k)\top}]^\top$（`[0..2]` 为局部旋转，`[3..5]` 为局部平移）。

因此在相邻关键帧 $k-1 \to k$ 上，相对增量协方差按以下双源融合公式计算：

1. **在线 EKF 增量项（当订阅到 `/ov_msckf/odom_base` 时启用）**：
   由于 EKF 全局边缘协方差近似单调累积，先在全局 `odom` 切空间求相邻关键帧协方差增量并做半正定特征值投影 $\Pi_{\text{PSD}}(\cdot)$（消除内部 SLAM 特征点更新偶发的微小方差回缩）：
   $$\Delta \Sigma_{k}^{(w)} = \Pi_{\text{PSD}}\!\left(\Sigma_{\text{ov}}(t_k) - \Sigma_{\text{ov}}(t_{k-1})\right)$$
   再通过正交旋转重排雅可比 $J_{w \to \text{gtsam}, k}$ 映射到 GTSAM 局部切空间（旋转在前、平移在后）：
   $$J_{w \to \text{gtsam}, k} = \begin{bmatrix} 0_{3\times 3} & R_{\text{odom}, b_k}^\top \\ R_{\text{odom}, b_k}^\top & 0_{3\times 3} \end{bmatrix}, \qquad \Sigma_{\text{ekf}, k}^{(\text{gtsam})} = J_{w \to \text{gtsam}, k} \, \Delta \Sigma_{k}^{(w)} \, J_{w \to \text{gtsam}, k}^\top$$

2. **物理运动学与视觉特征退化下界项（始终启用，且在 `relnav_slam.py` 仅回放 TF 时独立工作）**：
   设关键帧间机体局部增量为 $\Delta T_k = T_{\text{odom}, b_{k-1}}^{-1} T_{\text{odom}, b_k} = (\Delta R_k, \Delta p_k)$，转角 $\Delta\theta_k = \|\mathrm{Log}(\Delta R_k)\|$，时间间隔 $\Delta t_k = t_k - t_{k-1}$，当前帧有效 ORB 特征点数为 $N_{\text{feat}}$（基准值 $N_{\text{nom}} = 250$），定义退化膨胀因子 $\gamma_{\text{tex}} = \mathrm{clamp}(\sqrt{N_{\text{nom}} / \max(N_{\text{feat}}, 15)}, 1.0, 4.0)$：
   - **重力强约束 Roll / Pitch 标准差**（在水平对齐局部系下抑制倾斜畸变）：
     $$\sigma_{r, k} = \sigma_{p\_\text{tilt}, k} = 0.005\text{ rad } (\approx 0.29^\circ)$$
   - **航向 Yaw 标准差**（直行极紧、转弯按角度比例放大）：
     $$\sigma_{\psi, k} = \sqrt{(0.003\text{ rad})^2 + (0.035 \cdot |\Delta \psi_k|)^2} \cdot \gamma_{\text{tex}}$$
   - **平移 XYZ 标准差**（纵向尺度紧，随步长与纹理退化缩放）：
     $$\sigma_{t, k} = \sqrt{(0.008\text{ m})^2 + (0.025 \cdot \|\Delta p_k\|)^2} \cdot \gamma_{\text{tex}}$$
   - **前端发散速度门控（Velocity-Jump Gate）**：若表观线速度 $\|\Delta p_k\| / \Delta t_k > v_{\text{gate}}$（Go2 设为 `1.8 m/s`，为最大指令速度的 3 倍），判定该步发生前端滤波器跳变，将该步协方差乘以惩罚系数 $10^4$（软断开异常边，防止单步失锁拉坏全局图）。

最终单步 GTSAM 协方差取：
$$\Sigma_{\text{odom}, k}^{(\text{gtsam})} = \Sigma_{\text{ekf}, k}^{(\text{gtsam})} + \Sigma_{\text{kin\_floor}, k}^{(\text{gtsam})}$$

> **序列化对齐约定**：`pose_graph_tools_msgs::msg::PoseGraphEdge::covariance`（长度 36 数组）按 ROS 标准顺序 **`[tx, ty, tz, rx, ry, rz]`** 存储；在 `relnav_pgo_node` 读出构造 `gtsam::noiseModel::Gaussian::Covariance` 时，必须将块 `(0..2)` 与 `(3..5)` 对调还原为 GTSAM 顺序 **`[rx, ry, rz, tx, ty, tz]`**。

#### （2）任意两帧 $(i, j)$ 间的李群伴随不确定度椭球传播

沿里程计链从历史帧 $i$ 递推到当前帧 $j$（在 GTSAM 机体系右扰动约定下，相对变换 $T_{b_k, b_j} = T_{\text{odom}, b_k}^{-1} T_{\text{odom}, b_j}$）：
$$\Sigma_{i \to j}^{\text{accum}} = \sum_{k=i+1}^{j} \mathrm{Ad}_{T_{b_k, b_j}^{-1}} \, \Sigma_{\text{odom}, k}^{(\text{gtsam})} \, \mathrm{Ad}_{T_{b_k, b_j}^{-1}}^\top$$
其中 $\text{SE}(3)$ 伴随矩阵（按 GTSAM `[rot, trans]` 块顺序）为：
$$\mathrm{Ad}_{T} = \begin{bmatrix} R & 0_{3\times 3} \\ [t]_\times R & R \end{bmatrix}$$

**物理效果**：由于左下角耦合项 $[t]_\times R$ 的存在：
- 当机器人在走廊**单向直走 9 米**（`straight-1`）时，$\sigma_{\psi}$ 很小且无折返横向力臂，纵向累积不确定度 $3\sigma_x \approx 0.35\text{ m}$，能直接把声称“退回 9 米”的周期性假回环以 $>25\sigma$ 拒之门外；
- 当机器人经过 **4 次 $90^\circ$ 转弯绕矩形一圈 17 米**（`rectangle-1`）时，转弯处的 $\sigma_{\psi, k}$ 经直边力臂 $[t]_\times R$ 自然张开为末端 `1.5 ~ 2.5 m` 的水平位置不确定度椭球，使真实回环平稳通过马氏门控。

---

### 3.2 问题 2 根治方案：四重回环验证与“先甄别、后高权重精化”求解器

为彻底消灭直走廊假回环并对可靠回环实现厘米级高权重拉回，建立**前端两重几何外观硬过滤 + 后端两重统计优化**共四道防线：

#### 第 1 重：DBoW2 底噪门限与空间非邻近唯一性比率（拦截重复纹理走廊）
1. **绝对与相对得分门限**：废除原代码 `loop_min_score_ = 0.0`；要求候选帧词袋 L1 得分 $s(j, i) \ge s_{\min}$（默认 `0.065`），且相对于当前帧与上一关键帧自相似得分 $s(j, j-1)$ 满足归一化比值 $s(j, i) / \max(s(j, j-1), 0.1) \ge 0.25$。
2. **空间簇唯一性比率（Spatial Uniqueness Ratio）**：将所有满足时间间隔 $t_j - t_i \ge T_{\min}$ 的历史帧按里程计位置以半径 `2.5 m` 聚为空间岛屿簇，取最高分簇得分 $S_1$ 与空间相距 $> 3.5\text{ m}$ 的次高分簇得分 $S_2$。若：
   $$\frac{S_1}{S_2} < \eta_{\text{unique}} \quad (\text{默认 } \eta_{\text{unique}} = 1.30)$$
   说明当前场景存在多个非邻近位置的周期性外观混淆（如 `long-1` 中同时匹配 `k=3` 和 `k=140`），直接放弃该帧单帧回环触发。

#### 第 2 重：全幅稠密深度自由空间穿透检验 + Point-to-Plane ICP（堵住稀疏 PnP 盲区）
对通过双向稀疏 EPnP（得初值 $T_{c_i, c_j}^{(0)}$）的候选对 $(i, j)$，取两帧深度图降采样至 `160 × 120`（耗时 `< 1.5 ms`）：
1. **稠密深度重投影遮挡/穿透比对**：将第 $j$ 帧所有有效深度像素（$0.25\text{ m} < z_j < 5.5\text{ m}$）反投影至三维点 $p^{(c_j)}$，变换至第 $i$ 帧相机系 $p^{(c_i)} = T_{c_i, c_j}^{(0)} p^{(c_j)}$ 并投影到像素 $(u_i, v_i)$，读取第 $i$ 帧实测深度 $z_i = D_i(u_i, v_i)$：
   - **自由空间穿透冲突（Free-Space Violation）**：若 $z_i$ 有效且 $p_z^{(c_i)} < z_i - \delta_{\text{occ}}$（$\delta_{\text{occ}} = 0.25\text{ m}$，代表第 $i$ 帧相机视线直接穿过了第 $j$ 帧观测到的实体墙面/走廊端墙），计为穿透冲突像素；
   - **表面几何重叠（Surface Overlap）**：若 $|p_z^{(c_i)} - z_i| < \delta_{\text{surf}}$（$\delta_{\text{surf}} = 0.12\text{ m}$），计为表面一致像素。
   - **硬门限**：必须同时满足**穿透冲突率 $r_{\text{occ}} < 3.0\%$** 且 **表面重叠率 $r_{\text{overlap}} > 40.0\%$**（同时交换 $i \leftrightarrow j$ 双向对称检查）。
2. **稠密 Point-to-Plane ICP 精化与真实协方差提取**：
   在表面一致点集上执行最多 8 步法向点面 ICP，输出精化相对位姿 $T_{c_i, c_j}^{\text{ICP}}$、均方根残差 $e_{\text{rmse}}$（要求 `< 0.04 m`）以及高斯-牛顿近似 Hessian 信息矩阵：
   $$\Lambda_{\text{cam}, ij} = \frac{1}{\sigma_{\text{depth}}^2} \sum_{m \in \mathcal{I}_{\text{icp}}} J_m^\top J_m$$
   通过伴随变换映射到机体系：`relative` 位姿 $T_{b_i, b_j}^{\text{loop}} = T_{b_i, c} \, T_{c_i, c_j}^{\text{ICP}} \, T_{b_j, c}^{-1}$，精化协方差 $\Sigma_{\text{icp}, ij} = \mathrm{Ad}_{T_{b_j, c}} \, \Lambda_{\text{cam}, ij}^{-1} \, \mathrm{Ad}_{T_{b_j, c}}^\top + \Sigma_{\text{icp\_floor}}$（典型标准差下界设为平移 `1.5 cm`、旋转 `0.4°`）。

#### 第 3 重：里程计累积不确定度马氏门控与多帧非共线确认
在第一阶段 `relnav_pgo_node` 收到候选回环 $T_{b_i, b_j}^{\text{loop}}$ 时，计算其与当前里程计累积预测 $T_{b_i, b_j}^{\text{odom}} = T_{\text{odom}, b_i}^{-1} T_{\text{odom}, b_j}$ 的李代数残差 $\delta \xi_{ij} = \mathrm{Log}\!\left((T_{b_i, b_j}^{\text{loop}})^{-1} T_{b_i, b_j}^{\text{odom}}\right)$ 及马氏距离平方：
$$d_M^2(i, j) = \delta \xi_{ij}^\top \left(\Sigma_{i \to j}^{\text{accum}} + \Sigma_{\text{icp}, ij}\right)^{-1} \delta \xi_{ij}$$
- **常规闭环通道**：若 $d_M^2(i, j) \le \chi^2_{6, 0.995}$（`= 18.55`，允许合理膨胀系数 $\kappa = 1.5^2$），且在最近 3 个关键帧窗口内至少有 **2 条**回环边指向同一历史邻域并彼此满足闭环残差 `< 0.15 m / 3°`，送入 GNC 候选池。
- **大漂移重定位通道**（应对前端曾发生局部退化但未数值爆炸的超椭球场景）：若 $d_M^2 > \chi^2_{6, 0.995}$，禁止单帧直接入图，必须攒齐**连续 $M \ge 3$ 个发生过转角或位移变化的关键帧**，全部指向同一历史轨迹段且成对闭环误差 `< 0.10 m / 2°`、稠密重叠率 $> 55\%$，方可放行入图。

#### 第 4 重：“先温和甄别、后高权重精化拉回”两步 PGO 求解
同一轮后端触发内部严格拆分为两个连续子步（总耗时 `3 ~ 15 ms`）：
1. **子步 A（内点甄别步 —— 防止高权重假回环污染初值）**：
   - 保持当前轨迹（首轮为里程计轨迹）作为线性化初值；
   - 所有候选回环边统一使用**温和甄别协方差** $\Sigma_{\text{screen}} = \mathrm{diag}((0.025\text{ rad})^2 I_3,\; (0.06\text{ m})^2 I_3)$（避免单簇候选边在 GNC 首步强行扭曲里程计链），与真实 $\Sigma_{\text{odom}, k}^{(\text{gtsam})}$ 一起送入 `KimeraRPGO`（开启 `PCM` + `GNC-TLS`，`inlier_probability = 0.90`）；
   - 提取 GNC 最终权重 $w_{ij}^* > 0.90$ 的确认内点集 $\mathcal{L}_{\text{inlier}}$（其余标记为 `REJECTED_LOOPCLOSE`）。
2. **子步 B（高权重精化拉回步 —— 严丝合缝闭合真回环）**：
   - 若 $\mathcal{L}_{\text{inlier}} \neq \emptyset$，构建**纯内点因子图**（仅含锚点先验 + 全部 `ODOM` 边 + $\mathcal{L}_{\text{inlier}}$）；
   - 将 $\mathcal{L}_{\text{inlier}}$ 中每条可靠回环的噪声模型替换为**第 2 重提取的稠密 ICP 紧协方差 $\Sigma_{\text{icp}, ij}$**（平移标准差 `1.5 ~ 2.5 cm`，旋转 `0.4° ~ 0.6°`，刚度比累积数百步的里程计链高两个数量级）；
   - 执行 5 步 Levenberg-Marquardt 精化求解，输出全局最优历史机体轨迹 $\{T_{\text{map}, b_k}^*\}_{k=0}^N$。

---

### 3.3 外参合成与纠正后相机位姿解算

设由静态 TF 树查询并经启动自检锁定的唯一机体到彩色光学相机外参为 $T_{b, c} \in \text{SE}(3)$（即 `base_link_T_camera_color_optical_frame`）：
1. **关键帧纠正相机位姿**：
   $$T_{\text{map}, c_k}^* = T_{\text{map}, b_k}^* \cdot T_{b, c}, \qquad k = 0, 1, \dots, N$$
2. **非关键帧时刻 $t \in [t_k, t_{k+1}]$ 的平滑相机位姿插值**（供评测导出稠密 `.tum` 轨迹或补融中间帧）：
   令关键帧修正量 $\Delta T_k = T_{\text{map}, b_k}^* \, T_{\text{odom}, b_k}^{-1}$，$s = \frac{t - t_k}{t_{k+1} - t_k} \in [0, 1]$：
   $$\Delta T(t) = \Delta T_k \cdot \mathrm{Exp}\!\left(s \, \mathrm{Log}\!\left(\Delta T_k^{-1} \Delta T_{k+1}\right)\right), \qquad T_{\text{map}, c}^*(t) = \Delta T(t) \cdot T_{\text{odom}, b}(t) \cdot T_{b, c}$$
3. **启动外参自检公式**：
   对比静态 TF 中的 $T_{b, c}^{\text{tf}}$ 与 OpenVINS 标定链 $T_{b, \text{imu}} \cdot T_{\text{imu}, c_0}$（若 RGB 与左目共架则核对平移基线偏置），若差异超过阈值，启动阶段直接打印明确告警，防止标定文件与 URDF 脱节。

---

## 04　第二阶段：全局地图修正与 Hydra 场景图重建设计

第一阶段输出 $\{T_{\text{map}, b_k}^*\}$ 与 $\{T_{\text{map}, c_k}^*\}$，并计算本次优化引起的最大历史关键帧位移跳变量：
$$\Delta p_{\max} = \max_{0 \le k \le N} \left\| p_{\text{map}, b_k}^{*, (\text{new})} - p_{\text{map}, b_k}^{*, (\text{prev})} \right\|_2, \qquad \Delta \psi_{\max} = \max_{0 \le k \le N} \left| \Delta \psi_k^{(\text{new} - \text{prev})} \right|$$

### 4.1 关键帧压缩存储池 `KeyframeStore`

为了在不撑爆板端内存的前提下支持随时全局深度重融与地图资产落盘，在感知容器中维护 `KeyframeStore`：
- **精确三路时间同步**：由于 [`trt_seg_component.cpp`](../RelNav-DSG/src/trt_semseg_ros/src/trt_seg_component.cpp) 第 205–230 行对同一帧传感器时间戳同步发布了 `/semantic/synced_rgb`、`/semantic/synced_depth` 和 `/semantic/label_image`，前端直接使用 `message_filters::sync_policies::ExactTime` 订阅三路图像，保证零时间错位。
- **注意语义图像编码契约**：`trt_seg_node` 光栅化输出的 `/semantic/label_image` 编码为 **`MONO16`（`CV_16UC1`，每像素 2 字节无符号整数）**，缓存与喂给 Hydra 重融时必须保持 `CV_16UC1`（或 `uint32_t` 转换），严禁按 `CV_8UC1` 读取导致步长错位。
- **轻量内存压缩格式（`640 × 480` 分辨率）**：
  - `rgb_jpeg`：OpenCV `imencode(".jpg", quality=90)`，单帧约 `35 ~ 50 KB`；
  - `depth_quant_lz4`：将有效深度 `[0.25m, 5.5m]` 量化为 `uint16_t`（单位 `0.5 mm`，无效置 `0`）后用 LZ4 / Zlib 压缩（或直接 `imencode(".png")` 16-bit 无损 PNG），单帧约 `45 ~ 70 KB`；
  - `label_png`：16-bit 无损 PNG 压缩语义掩膜，单帧 `< 4 KB`。
  - **资源预算**：单个关键帧总占用 **`~100 KB`**；连续巡检 **1,000 个关键帧（约 350 米行程）仅占 `~100 MB` 内存**，且可异步落盘至 `<hydra_log_path>/keyframes/`。

### 4.2 路线 A：轨迹驱动在线快速网格与场景图变形（中小漂移 $0.05\text{ m} \le \Delta p_{\max} < 0.50\text{ m}$）

当回环修正量较小、局部 TSDF 尚未产生明显双层墙重影时，不重跑体素积分，直接执行非迭代几何蒙皮变形：
1. **网格顶点变形**：对全局 `spark_dsg::Mesh` 中每个顶点 $v_i$（带首次观测时间戳 $\tau_i$），在关键帧时间序列中二分查找最邻近的 $K = 4$ 个关键帧（时间窗 `10.0 s` 内），按时间距离反比权重 $\omega_{ik}$ 对关键帧修正变换 $\Delta T_k = T_{\text{map}, b_k}^* T_{\text{odom}, b_k}^{-1}$ 进行双四元数混合（Dual-Quaternion Blending）或线性混合变换：
   $$v_i^* = \mathrm{DQBlend}\!\left(\{(\omega_{ik}, \Delta T_k)\}_{k=1}^K\right) \circ v_i$$
2. **Hydra 场景图层级级联更新**：
   - `OBJECTS` 层：根据关联网格顶点索引集重新计算质心与 `AABB` 包围盒，执行 `UpdateObjectsFunctor` 合并重叠物体；
   - `PLACES` 层：通过 `DeformationInterpolator` 按控制点时间戳插值更新所有自由空间节点坐标，重算边距离并执行 `UpdatePlacesFunctor` 节点合并（距离门限 `0.4 m`）；
   - `ROOMS` & `BUILDINGS` 层：基于更新后的 `PLACES` 拓扑图运行 `UpdateRoomsFunctor`（形态学膨胀腐蚀分割）更新房间归属。
   - **总耗时**：`50 ~ 200 ms`。

### 4.3 路线 B：后台双缓冲全局 TSDF 深度重融与 Hydra 场景图重建（大漂移 $\Delta p_{\max} \ge 0.50\text{ m}$ 或 $\Delta \psi_{\max} \ge 5^\circ$ 或保存地图）

当累积漂移较大时，在线滑动窗口已在错误位姿下将同一走廊或门洞集成为错位双层墙，此时由后台工作线程启动**影子重融器（Shadow Global Reintegrator）**：

```mermaid
sequenceDiagram
    participant PGO as relnav_pgo_node (Stage 1)
    participant Store as KeyframeStore
    participant Shadow as 后台重融线程 (Cores 6,7)
    participant Online as 在线 Hydra DSG 服务
    participant Planner as TopoPlannerNode

    PGO->>Shadow: 触发大回环重融 (快照帧号 N_snap, 纠正相机位姿 {T_map_ck*})
    Note over Online,Planner: 重融期间在线导航不中断，新关键帧写入追赶队列 Q_catchup
    Shadow->>Store: 批量读取 k = 0..N_snap 压缩 RGB / Depth / Label
    Shadow->>Shadow: 1. 新建空白 hydra::VolumetricMap (voxel=0.09m, trunc=0.27m)
    Shadow->>Shadow: 2. ProjectiveIntegrator 多线程融合 TSDF + MLESemanticIntegrator
    Shadow->>Shadow: 3. MeshIntegrator 提取全局无重影 Semantic Mesh
    Shadow->>Shadow: 4. MeshSegmenter(Objects) + GvdPlaceExtractor(Places/Frontiers)
    Shadow->>Shadow: 5. GraphConnector + RoomFinder 生成完整五层 DSG
    Shadow->>Store: 拉取 Q_catchup (k = N_snap+1..N_now) 按最新 T_map_ck* 补融
    Shadow->>Online: 原子指针交换 (Atomic Swap) 替换全局 Mesh 与 Backend DSG
    Online->>Planner: 发布 full_update=true 的 /hydra/backend/dsg
    Planner->>Planner: 按 map 系空间三维锚点重吸附当前目标 Place 节点并重规划
```

**直接复用的 Hydra 原生 C++ 核心类（零重复造轮子）**：
- 体素地图与积分：`hydra::VolumetricMap`、`hydra::ProjectiveIntegrator`（自动驱动 `MLESemanticIntegrator`）、`hydra::MeshIntegrator`；
- 场景图几何提取：`hydra::MeshSegmenter`（生成 `OBJECTS`）、`hydra::gvd::GvdIntegrator` + `hydra::gvd::CompressionGraphExtractor`（生成 `PLACES` 与自由空间边）；
- 高层拓扑组装：`hydra::GraphConnector`（连接 `OBJECTS <-> PLACES`）、`hydra::RoomFinder`（生成 `ROOMS`）、`hydra::UpdateBuildingsFunctor`（生成 `BUILDINGS`）。

**耗时预算**：在 `voxel_size = 0.09 m`、`max_range = 5.5 m` 下，对 `350` 个关键帧批量积分与提取场景图在多线程下耗时约 **`0.6 ~ 1.8 s`**（比原耦合架构单次 `21.6 s` 优化快一个数量级，且完全异步不卡主线程）。

---

## 05　分步代码级实现方案

按风险递增顺序分为 **Step 0 ～ Step 4**，每一步均可独立编译并通过 `benchmark/relnav_slam.py` 回归测试。

### Step 0：最小配置基线验证（不改 C++ 源码，1 天内验证剥离网格刚度效果）

先在现有二进制上验证“剥离网格与场所因子后纯位姿图的优化耗时与行为”：
1. 修改 [`RelNav-DSG/src/relnav_bringup/config/hydra_orin_indoor.yaml`](../RelNav-DSG/src/relnav_bringup/config/hydra_orin_indoor.yaml)：
   ```yaml
   backend:
     publish_backend_tf: true
     add_places_to_deformation_graph: false   # 原为 true：停止把数千个 Place 节点塞入因子图
     optimize_on_lc: true
     enable_node_merging: true
     pgmo:
       run_mode: POSE_GRAPH                   # 原为 FULL：切换为纯位姿图优化 + 轨迹驱动网格插值变形
       embed_trajectory_delta_t: 5.0
       num_interp_pts: 4
       interp_horizon: 10.0
       optimizer:
         type: KimeraRpgoOptimizer
         solver: LM
         use_pcm: true                        # 开启成对一致性预筛
         pcm:
           trans_threshold: 0.15
           rot_threshold: 0.05
         gnc:
           inlier_probability: 0.90
           mu_step: 1.6
           max_iterations: 100
   ```
2. 修改 [`RelNav-DSG/src/relnav_bringup/launch/relnav_go2.launch.py`](../RelNav-DSG/src/relnav_bringup/launch/relnav_go2.launch.py) 第 104 行与 [`relnav_full.launch.py`](../RelNav-DSG/src/relnav_bringup/launch/relnav_full.launch.py) 第 157 行：
   - 将 `enable_lcd: true` 改为 `enable_lcd: false`（关闭 Hydra 内部耦合场景图的子图回环，消除 399 次 `Invalid query`，仅保留前端视觉几何回环）。
   > **注意**：Step 0 仅用于验证优化耗时从 `2.5~21.6 s` 降至 `< 20 ms`，尚未包含防走廊周期混淆的稠密深度遮挡检验，因此在进入直走廊评测前必须继续完成 Step 1 与 Step 2。

---

### Step 1：升级前端 `KeyframeFrontend`（协方差双源提取 + 稠密深度遮挡检验 + `KeyframeStore`）

**涉及包与文件**：[`RelNav-DSG/src/dsg_reasoner_bridge/`](../RelNav-DSG/src/dsg_reasoner_bridge/)
- 新增头文件：`include/dsg_reasoner_bridge/keyframe_store.hpp`、`include/dsg_reasoner_bridge/dense_loop_verifier.hpp`、`include/dsg_reasoner_bridge/odom_covariance_adapter.hpp`
- 新增源文件：`src/keyframe_store.cpp`、`src/dense_loop_verifier.cpp`、`src/odom_covariance_adapter.cpp`
- 改造源文件：[`src/keyframe_bow_component.cpp`](../RelNav-DSG/src/dsg_reasoner_bridge/src/keyframe_bow_component.cpp)

#### 1.1 `OdomCovarianceAdapter` 核心接口设计
```cpp
namespace dsg_reasoner_bridge {

struct OdomSample {
  double stamp_s{0.0};
  Eigen::Isometry3d T_odom_base{Eigen::Isometry3d::Identity()};
  // 全局 odom 切空间协方差: [0..2]=p_BinOdom, [3..5]=theta_Odom
  Eigen::Matrix<double, 6, 6> cov_global_odom{Eigen::Matrix<double, 6, 6>::Zero()};
  bool has_ekf_cov{false};
};

class OdomCovarianceAdapter {
 public:
  struct Config {
    double sigma_rp_rad{0.005};          // 重力约束 Roll/Pitch 下界 (~0.29 deg)
    double sigma_yaw_base_rad{0.003};    // 单步基础航向标准差
    double sigma_yaw_scale{0.035};       // 随 |Δψ| 比例系数
    double sigma_trans_base_m{0.008};    // 单步基础平移标准差 (8 mm)
    double sigma_trans_scale{0.025};     // 随 ||Δp|| 比例系数 (2.5%)
    int nominal_orb_features{250};       // 基准特征数
    double max_valid_speed_mps{1.8};     // 异常跳变门控线速度上限
  };

  explicit OdomCovarianceAdapter(const Config& cfg);

  // 缓存来自 /ov_msckf/odom_base 的带协方差里程计消息
  void pushOdometryMsg(const nav_msgs::msg::Odometry& msg);

  // 计算相邻关键帧 k-1 -> k 的相对位姿协方差，按 ROS 顺序 [tx,ty,tz, rx,ry,rz] 写入 row-major 36 数组
  std::array<double, 36> computeRelativeCovarianceRosOrder(
      const Eigen::Isometry3d& prev_T_odom_base,
      double prev_stamp_s,
      const Eigen::Isometry3d& curr_T_odom_base,
      double curr_stamp_s,
      int curr_num_orb_features) const;
};

}  // namespace dsg_reasoner_bridge
```

#### 1.2 `DenseLoopVerifier` 核心接口设计（第 1 重 + 第 2 重防线）
```cpp
namespace dsg_reasoner_bridge {

struct DenseVerifyResult {
  bool accepted{false};
  Eigen::Isometry3d T_prev_curr_cam{Eigen::Isometry3d::Identity()};
  // 机体系相对位姿 previous_base_T_current_base
  Eigen::Isometry3d T_prev_curr_base{Eigen::Isometry3d::Identity()};
  // ROS 顺序 [tx,ty,tz, rx,ry,rz] 的 ICP 紧协方差
  std::array<double, 36> icp_covariance_ros{};
  double overlap_ratio{0.0};
  double occlusion_violation_ratio{1.0};
  double icp_rmse_m{0.0};
};

class DenseLoopVerifier {
 public:
  struct Config {
    double min_bow_score{0.065};
    double min_rel_prev_bow_ratio{0.25};
    double spatial_cluster_radius_m{2.5};
    double spatial_separation_m{3.5};
    double uniqueness_ratio_min{1.30};    // S1 / S2 >= 1.30 才允许单帧触发
    int downsample_width{160};
    int downsample_height{120};
    double min_depth_m{0.25};
    double max_depth_m{5.50};
    double occlusion_margin_m{0.25};      // 穿透实心墙判定阈值
    double surface_match_thresh_m{0.12};  // 表面重叠判定阈值
    double max_occlusion_ratio{0.03};     // 穿透冲突像素占比 < 3%
    double min_overlap_ratio{0.40};       // 稠密表面重叠占比 > 40%
    int icp_max_iters{8};
    double max_icp_rmse_m{0.04};
  };

  explicit DenseLoopVerifier(const Config& cfg);

  // 第 1 重：带空间簇唯一性比率的词袋候选筛选（若存在周期性多峰混淆则返回空）
  std::vector<size_t> selectUniqueCandidates(
      const DBoW2::BowVector& query_bow,
      double prev_self_bow_score,
      double query_time_s,
      double min_loop_time_s,
      const std::vector<Eigen::Vector3d>& history_odom_positions,
      const std::vector<double>& history_times_s,
      const std::vector<DBoW2::BowVector>& history_bows,
      const OrbVocabulary& vocab) const;

  // 第 2 重：双向稠密深度遮挡冲突检验 + 法向 Point-to-Plane ICP 精化
  DenseVerifyResult verifyAndRefineIcp(
      const cv::Mat& prev_depth_32f,
      const cv::Mat& curr_depth_32f,
      const cv::Matx33d& K_full,
      const Eigen::Isometry3d& init_T_curr_prev_cam,
      const Eigen::Isometry3d& prev_T_base_cam,
      const Eigen::Isometry3d& curr_T_base_cam) const;
};

}  // namespace dsg_reasoner_bridge
```

#### 1.3 `KeyframeStore` 核心接口设计
```cpp
namespace dsg_reasoner_bridge {

struct CompressedKeyframe {
  uint64_t key{0};
  builtin_interfaces::msg::Time stamp;
  std::string camera_frame_id;
  Eigen::Isometry3d T_odom_base{Eigen::Isometry3d::Identity()};
  Eigen::Isometry3d T_base_cam{Eigen::Isometry3d::Identity()};
  std::vector<uint8_t> rgb_jpeg;          // 3通道 RGB JPEG
  std::vector<uint8_t> depth_png_16u;     // 0.5mm 量化 16-bit PNG 无损深度
  std::vector<uint8_t> label_png_16u;     // MONO16 (CV_16UC1) 16-bit PNG 无损语义图
};

class KeyframeStore {
 public:
  void insert(uint64_t key,
              const builtin_interfaces::msg::Time& stamp,
              const std::string& frame_id,
              const Eigen::Isometry3d& T_odom_base,
              const Eigen::Isometry3d& T_base_cam,
              const cv::Mat& rgb_8uc3,
              const cv::Mat& depth_32fc1,
              const cv::Mat& label_16uc1);

  bool decode(uint64_t key, cv::Mat& rgb_out, cv::Mat& depth_32f_out, cv::Mat& label_16u_out) const;
  size_t size() const;
  void dumpToDisk(const std::filesystem::path& dir) const;
};

}  // namespace dsg_reasoner_bridge
```

---

### Step 2：新增第一阶段独立纯 PGO 包 `src/relnav_pgo`（第 3 重 + 第 4 重防线）

**新建 ROS 2 组件包**：`RelNav-DSG/src/relnav_pgo/`
- **依赖项**：`rclcpp`、`rclcpp_components`、`tf2_ros`、`tf2_eigen`、`pose_graph_tools_msgs`、`nav_msgs`、`geometry_msgs`、`gtsam`、`kimera_rpgo`。
- **核心类 `TrajectoryPgoComponent` 处理流程**：
  1. **增量接收与里程计链维护**：
     - 订阅 `/relnav/pgo/pose_graph_raw`；
     - 插入新位姿节点 `gtsam::Symbol('a', key)`，首帧 `key == 0` 添加紧先验因子（$\sigma_{\text{rot}} = 10^{-3}\text{ rad}, \sigma_{\text{trans}} = 10^{-3}\text{ m}$）；
     - 将 `ODOM` 边的 36 维 ROS 顺序协方差块对调为 GTSAM `[rot, trans]` 顺序，构建 `gtsam::BetweenFactor<gtsam::Pose3>` 存入 `known_inlier_graph_`，并同步更新伴随累积协方差缓存表。
  2. **第 3 重马氏门控与时序一致性缓冲**：
     - 收到候选 `LOOPCLOSE` 边 $(i, j)$ 时，计算 $\Sigma_{i \to j}^{\text{accum}}$ 与马氏距离平方 $d_M^2(i, j)$；
     - 维护滑动候选窗口 `pending_loops_`：常规通道要求 $d_M^2 \le \kappa \cdot 18.55$ 且最近 3 帧内至少 2 条边刚体闭环一致；超椭球大漂移通道要求连续 3 帧非共线运动一致且重叠率 $> 55\%$。
  3. **第 4 重两步优化（甄别 + 高权重精化）**：
     ```cpp
     // 子步 A: 温和方差下调用 Kimera-RPGO (PCM + GNC-TLS) 甄别真假回环
     kimera_rpgo::RobustSolverParams rpgo_params;
     rpgo_params.setPcmSimple3DParams(0.15, 0.05, kimera_rpgo::Verbosity::QUIET);
     rpgo_params.setGncInlierCostThresholdsAtProbability(0.90);
     kimera_rpgo::RobustSolver screening_solver(rpgo_params);
     // known_inlier_graph_ 作为已知内点，candidate_loops_ 使用温和方差 sigma_screen
     screening_solver.update(new_odom_and_screen_loop_factors, odom_protected_init_values);

     // 提取 GNC 权重 > 0.90 的确认内点回环集合 verified_inlier_loops
     const auto gnc_weights = screening_solver.getGncWeights();

     // 子步 B: 纯内点图上切换稠密 ICP 紧协方差高权重精化拉回
     gtsam::NonlinearFactorGraph refined_graph = known_inlier_graph_;
     for (const auto& loop : verified_inlier_loops) {
       auto tight_icp_noise = gtsam::noiseModel::Gaussian::Covariance(loop.cov_gtsam_icp);
       refined_graph.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(
           gtsam::Symbol('a', loop.key_from),
           gtsam::Symbol('a', loop.key_to),
           loop.T_bi_bj,
           tight_icp_noise);
     }
     gtsam::LevenbergMarquardtParams lm_params;
     lm_params.maxIterations = 10;
     optimized_values_ = gtsam::LevenbergMarquardtOptimizer(
         refined_graph, screening_solver.calculateEstimate(), lm_params).optimize();
     ```
  4. **输出发布**：
     - 更新原子变量 $T_{\text{map}, \text{odom}} = T_{\text{map}, b_N}^* \cdot T_{\text{odom}, b_N}^{-1}$，由独立 `30 Hz` 定时器持续广播 TF `map -> odom`（时间戳对齐最新里程计戳，避免 TF 过期）；
     - 发布 `/hydra/backend/pose_graph`（包含所有节点优化后位姿、生效 `LOOPCLOSE` 边及被拒 `REJECTED_LOOPCLOSE` 边）；
     - 右乘静态外参 $T_{b, c}$ 发布 `/relnav/pgo/camera_poses` 及本次跳变量 $(\Delta p_{\max}, \Delta \psi_{\max})$。

---

### Step 3：实现第二阶段地图修正器 `MapCorrector`（变形 A + 深度重融 B）

为保证进程内零拷贝读取 `KeyframeStore`，将后台全局重融器作为组件或子模块与 `KeyframeStore` 同进程共享只读快照指针，并与 Hydra 场景图提取器对接：

1. **在线局部窗口与快速变形模式（路线 A）**：
   - `hydra_ros_node` 关闭 `publish_backend_tf: false`、`enable_lcd: false`、`add_places_to_deformation_graph: false`；
   - 当 `relnav_pgo_node` 发布小幅回环更新（$0.05\text{ m} \le \Delta p_{\max} < 0.50\text{ m}$）时，直接以 `{T_map_bk*}` 驱动网格顶点与 DSG 节点执行双四元数时间邻近插值变形，更新 `/hydra/backend/dsg`。
2. **异步全量关键帧 TSDF 重融模式（路线 B）**：
   - 新增 `GlobalTsdfDsgRebuilder` 类（链接 `hydra` 与 `spark_dsg`）：
     ```cpp
     class GlobalTsdfDsgRebuilder {
      public:
       explicit GlobalTsdfDsgRebuilder(const hydra::PipelineConfig& pipeline_cfg,
                                       const hydra::VolumetricMap::Config& map_cfg,
                                       const hydra::ProjectiveIntegratorConfig& tsdf_cfg,
                                       const hydra::MeshIntegratorConfig& mesh_cfg);

       // 在后台低优先级线程池 (CPU Cores 6,7) 中执行
       spark_dsg::DynamicSceneGraph::Ptr rebuildFromKeyframes(
           const KeyframeStore& store,
           const std::vector<std::pair<uint64_t, Eigen::Isometry3d>>& corrected_T_map_base,
           const hydra::Sensor::ConstPtr& camera_sensor);
     };
     ```
   - 重融流程内部对每个关键帧 $k$ 解码出 `(rgb_8uc3, depth_32fc1, label_16uc1)`，构造 `hydra::InputData`（设置 `world_T_body = T_map_bk*`，`camera_sensor` 内部持有外参 $T_{b, c}$，自动得到相机世界位姿 $T_{\text{map}, c_k}^* = T_{\text{map}, b_k}^* T_{b, c}$），调用 `tsdf_integrator_.updateMap(input_data, shadow_map, true)`；
   - 全部关键帧及追赶队列补融完毕后，顺序调用 `mesh_integrator_.generateMesh`、`mesh_segmenter_.detect`、`gvd_integrator_.updateFromTsdf`、`graph_connector_.connect` 和 `room_finder_.findRooms` 生成全新五层 `spark_dsg::DynamicSceneGraph`；
   - 序列化为 `hydra_msgs::msg::DsgUpdate`（`full_update = true`）发布至 `/hydra/backend/dsg`，并将无重影全局网格保存至 `<hydra_log_path>/backend/mesh.ply`。

---

### Step 4：下游拓扑规划适配与 Launch 启动编排

1. **拓扑规划器跨重融目标锚点适配**（修改 [`RelNav-DSG/src/topo_planner_exec/src/topo_planner_node.cpp`](../RelNav-DSG/src/topo_planner_exec/src/topo_planner_node.cpp)）：
   - 现有 `on_dsg_update` 已具备根据 `T_map_odom` 跳变重规划的逻辑（第 106–135 行）；
   - 核查并确保目标解析函数在每次收到新的 `dsg_snapshot_` 时，均按**目标在 `map` 系下的三维空间坐标（或语义物体几何中心）重新检索新图中的最近可达 `PLACES` 节点**，绝不跨 `DsgUpdate` 缓存旧的 `spark_dsg::NodeId`（因为路线 B 重融重建 GVD 后 Place 节点编号会重新分配）。
2. **多核实时资源隔离编排**（更新 [`relnav_full.launch.py`](../RelNav-DSG/src/relnav_bringup/launch/relnav_full.launch.py) 与 [`relnav_go2.launch.py`](../RelNav-DSG/src/relnav_bringup/launch/relnav_go2.launch.py)）：
   - `Cores 0, 1`：`ov_msckf`（高频 VIO 滤波与 `odom -> base_link` 广播）；
   - `Core 5`：`nav2_controller` + `topo_planner_exec` + `relnav_pgo_node` 的 `map -> odom` 广播线程（纯位姿图求解仅几毫秒，保证定位控制零抖动）；
   - `Cores 2, 3, 4`：在线 Hydra 活动窗口感知建图；
   - `Cores 6, 7`：`relnav_perception_container`（`TrtSegComponent` + `KeyframeFrontend`）以及后台低优先级 `nice -n 10` 的 `GlobalTsdfDsgRebuilder` 重融线程，确保后台重融期间不影响前端 VIO 帧率与底盘控制周期。

---

## 06　验收标准、评测回归与物理边界说明

### 6.1 基于 `benchmark/relnav_slam.py` 的量化验收门槛

改造完成后，在同一套录包输入上运行 `python3 benchmark/relnav_slam.py` 与 `python3 benchmark/score_slam.py`，须同时通过以下正向与反例指标：

| 验收维度 | 测试工况 | 原耦合架构基线 | 新架构通过门槛 | 验证的核心机制 |
|---|---|---|---|---|
| **反例：防周期走廊假回环误采** | `straight-1`, `speed20-1`, `speed35-1`, `texture-1`, `long-1`（全部为单向无折返路线） | 前端放出 `4 ~ 438` 条假回环（靠网格锁死才未拉塌轨迹） | **PGO 采纳的假回环数 `loops == 0`**（100% 在前端四重过滤或 GNC 阶段拦截），轨迹无反向回缩 | 第 1 重词袋空间唯一性 + 第 2 重稠密深度穿透冲突检验 + 第 3 重伴随协方差马氏门控 |
| **正例：真回环高权重拉回** | `rectangle-1`（正常累积漂移版，如 17 m 矩形闭环漂移 `~1.6 m`） | `loops == 0`（真回环被网格刚度 100% 误拒），终点误差 `1.591 m` | **真回环稳定采纳（`loops >= 3`）**，闭合后历史轨迹首尾残差 **`< 0.05 m`**，终点误差相比纯 VIO 下降 **`> 80%`** | 剥离网格刚度 + 两步求解器（温和方差 GNC 甄别 $\rightarrow$ ICP 紧协方差精化拉回） |
| **实时性与阻塞消除** | 全套 9 组工况，重点核查 `rectangle-1` 与 `long-1` | 单次优化耗时 `2,471 ~ 21,572 ms`，TF 滞后 `> 5.2 s` | **第一阶段单次 PGO 耗时 P99 `< 25 ms`**，`map -> odom` 更新间隔 **`< 0.10 s`**，无退出超时丢图 | 第一阶段变量规模缩减 16～28 倍 + 第二阶段后台异步双缓冲 |
| **地图与场景图几何一致性** | `rectangle-1` 及多房间巡检闭环落盘 `backend/mesh.ply` 与 DSG | 闭环处存在错位双层墙面（Double Walls）及断开的 Place 拓扑边 | 重融后 `mesh.ply` **闭环墙面单层无重影**，起点与终点 `PLACES` 节点连通合并为单一闭环拓扑环 | 纠正后相机位姿 $\{T_{\text{map}, c_k}^*\}$ 驱动 `GlobalTsdfDsgRebuilder` 深度重融 |

### 6.2 前端 VIO 数值发散与后端 PGO 的职责边界

在 `640×480 @ 30fps` 采集集（[`benchmark/slam_640x480_30fps/metrics.csv`](../benchmark/slam_640x480_30fps/metrics.csv)）中，`rectangle`（第 `11.22 s` 起）和 `long`（第 `2.77 s` 起）出现了 OpenVINS EKF 状态本身飞出 `850 m` 和 `1862 m` 的滤波器数值发散。对此必须明确系统工程边界：
1. **后端 PGO 的保护动作**：Step 1 中的**表观速度跳变门控（`max_valid_speed_mps = 1.8 m/s`）**会在检测到单步里程计异常飞出时自动将该步协方差膨胀 $10^4$ 倍并冻结 `map -> odom` 异常跳变，向上层发布定位退化状态以触发底盘安全减速停车，防止错误位姿写入永久地图。
2. **前端 VIO 的独立治理**：任何后端位姿图优化只能纠正**局部连续、有界累积漂移**的里程计轨迹，无法把中段已发散飞出数百米的滤波器轨迹凭一条末端回环边还原为真实几何。针对 `640×480 @ 30fps` 下的前端发散，应按研发总文档 `T02` 独立核查 OpenVINS 的运动中误触发零速更新（`zupt_only_at_beginning: false` 下低视差走廊误触发 ZUPT 锁死速度并破坏 IMU 零偏线性化点）及特征跟踪参数，与本两阶段后端改造并行推进、分别验收。
