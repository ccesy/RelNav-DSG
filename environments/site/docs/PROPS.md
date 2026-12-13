# 可交互道具

全部道具随 `./environments/run.sh run rviz:=true` 加载，不需要运行 ManiSkill，也不需要联网。位置和名称由 `site/config/props.json` 管理；共 15 个新增实例。

![实际 Gazebo 渲染的 YCB 道具](maniskill_ycb_gazebo.png)

[正式场景中的展示桌与打开的抽屉](props_gazebo.png) · [小车相机视角](props_car_view.png)

| 道具 | 来源 | 默认位置 / 能力 |
| --- | --- | --- |
| 红色饼干盒、红白汤罐、黄色芥末瓶、香蕉、黑红杯子 | ManiSkill2 YCB 原始带纹理模型 | 出生点东南侧黄色展示桌，均为可碰撞动态刚体 |
| 两倍尺寸红色饼干盒 | 同一 YCB 网格，明确放大 2 倍 | `(2,-0.65)` 和仓库 `(12.2,16)`，高度约 0.43 m，可与车体接触推动 |
| 芥末瓶、杯子副本 | 同上 | 餐厅和接待区茶几，可做多目标搜索 |
| 青色滑台、橙色摆杆 | ManiSkill 仓库 CartPole MJCF 转 SDF | 机器人实验室 `(16.2,-8)`；滑动和转动关节 |
| 青色柜体、橙色抽屉 | 本项目原创几何 | `(6.4,-1.75)`；固定柜体，抽屉可伸出 0.38 m |
| 白十字红/蓝推箱 | 本项目原创几何 | `(3.4,0.8)`、`(5,0.8)`，各 1.2 kg，尺寸 0.36 m |
| 黄色展示桌、青色路标 | 本项目原创几何 | 交互区域固定地标 |

所有坐标为 Gazebo 世界坐标、单位米。默认车头向 +X，前进后即可接近主要交互区。日用品保留真实尺度；香蕉和杯子较小，需要靠近观察。动态物体可被撞倒、推走，修改初始摆放或恢复全部道具需重启仿真。

## ROS 2 交互

在另一个终端加载 ROS 环境后操作。以下命令控制道具的仿真执行器，小车本身没有机械臂，不能把它解释成小车完成了抓取或拉抽屉。

```bash
source /opt/ros/humble/setup.bash
# 抽屉打开 0.30 m / 关闭
ros2 topic pub --once /props/cabinet/cmd_pos std_msgs/msg/Float64 '{data: 0.30}'
ros2 topic pub --once /props/cabinet/cmd_pos std_msgs/msg/Float64 '{data: 0.0}'
ros2 topic echo /props/cabinet/joint_states --once

# 实验台滑块移动 0.5 m，摆杆转动 0.4 rad
ros2 topic pub --once /props/cartpole/slide_cmd std_msgs/msg/Float64 '{data: 0.5}'
ros2 topic pub --once /props/cartpole/hinge_cmd std_msgs/msg/Float64 '{data: 0.4}'
ros2 topic echo /props/cartpole/joint_states --once
```

范围：抽屉 `[0,0.38]` m；滑台 `[-1.8,1.8]` m；摆杆 `[-1.2,1.2]` rad。动作时间按仿真时钟计算，低实时系数时需要等待更久。键盘控制小车推动地面箱体使用 `./environments/run.sh teleop`；请低速接近，避免倒伏后压住道具。

## 来源与转换

YCB 源自 ManiSkill 官方 25 MB 归档，已核对官方 SHA256；导入器保存原 OBJ、纹理和 PLY，并将分块凸碰撞转换成独立 STL，补质量、组合惯量和摩擦。另生成带显式法线的 `visual.obj`，避免本机 Ogre2 2.2.5 加载无 normals 网格崩溃；材质及纹理名称按模型唯一化，避免不同物体贴图串用。

PartNet-Mobility 原计划导入柜子，但其官方文件服务器不可用，未使用受限镜像。当前可动抽屉柜明确为原创模型；真实导入的关节资产是 ManiSkill 自带 CartPole。CartPole 加了固定台座、颜色、阻尼、限位及控制器，属于交互展品，不等价于原始控制 benchmark。

来源和转换记录：`site/assets/ycb_models.json`、`site/assets/partnet-integration.json` 和各模型的 `provenance.json` / 许可文件。ManiSkill 分发资产按其 CC BY-NC 4.0 声明保留许可，原创道具另行标注，不能用项目代码许可替代第三方资产许可。

重建（只在需要修改模型时执行）：

```bash
# 原创地标与关节模型可离线生成
python3 environments/site/scripts/generate_landmarks.py
python3 environments/site/scripts/import_maniskill_articulated.py
# YCB 重建需要独立 Python 环境中的 numpy/scipy/trimesh/networkx/Pillow
environments/.runtime/asset-tools/bin/python environments/site/scripts/import_maniskill_ycb.py
python3 environments/site/scripts/generate_site.py
./environments/run.sh build
```

## 验证

```bash
./environments/run.sh check
python3 environments/scripts/validate_props.py
# 创建、测试并关闭独立分区中的物理世界；不改动当前运行的场景
python3 environments/scripts/smoke_props.py
# 当前完整场景传感器与 TF 检查
./environments/run.sh smoke
```

已实测六种 YCB 模型稳定落地、大号饼干盒通过真实碰撞推动约 0.295 m；抽屉、滑台、摆杆的移动、归位和关节限位通过。完整场景已运行并通过 RGB-D、双目、IMU、720×64 点云和 TF 检查。静态连通性检查包含道具初始碰撞包围盒，全部 22 个房间目标点保持可达；动态移动后的通行状态需使用实时传感器判断。

实测摘要见 [props_validation.json](props_validation.json)；正式场景内通过 ROS 命令打开抽屉测得 0.285 m，关闭测得 0.015 m（此次验收容差 0.015 m）。

`props.json` 的实例身份与真实位置供场景配置/评测使用。它不会自动增加物体识别算法，也不应直接提供给视觉搜索 Agent 作为答案。SuperNav 的观察、导航和交互工具接入仍是后续适配工作。
