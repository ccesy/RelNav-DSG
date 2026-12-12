# 大型室内环境 / indoor_site

面向本机 **ROS 2 Humble + Gazebo Fortress 6** 的独立场景包。占地 **60 × 40 m（2400 m²）**，包含 **22 个功能房间、44 个敞开门洞**。861 个建筑/家具几何模型和 15 个新增道具实例均本地封装，运行时无需联网下载。

新增带纹理 ManiSkill YCB 道具、CartPole 关节展品、彩色推箱和原创活动抽屉柜。详见 [交互道具与控制方法](docs/PROPS.md)，摆放配置见 `config/props.json`。

- 四排房间：办公室、会议室、接待区、休息区、机器人/电子/计量/原型实验室、服务器机房、配电间、档案库、零件库，以及 27 × 8 m 物流仓库。
- 东西主走廊宽 5 m、南北中轴宽 6 m、两条服务走廊宽 3 m，形成可循环通行的网络。普通门洞宽 1.8 m，仓库门洞宽 2.4 m，净高 2.5 m。
- 墙体高 3 m；门楣、桌椅、电脑、机柜、长椅、沙发、盆栽、货架、托盘和货箱提供不同高度与遮挡的雷达/视觉特征。
- 结构和家具具有碰撞体，地面色块、导向线和装饰没有碰撞体。固定家具不参与动态刚体求解。
- 为方便观察内部，场景省略屋顶。室内照明通过环境光和方向光提供；不模拟真实建筑的光度学。
- 默认出生位置 `(x=0, y=0, z=0.05, yaw=0)`，处于中央十字路口，+X 方向保持通行。

平面图：[docs/floorplan.svg](docs/floorplan.svg)。房间、门洞和碰撞体坐标：[config/layout.json](config/layout.json)。坐标采用米，+X 向东、+Y 向北、+Z 向上。

## 启动

在项目根目录查看 `environments/README.md`，使用整合启动脚本可同时启动小车和 ROS 2 通信。

仅查看场景（不需要 colcon 编译）：

```bash
export IGN_GAZEBO_RESOURCE_PATH="$PWD/environments/site/models${IGN_GAZEBO_RESOURCE_PATH:+:$IGN_GAZEBO_RESOURCE_PATH}"
ign gazebo -r environments/site/worlds/indoor_site.sdf
```

已构建并 source 本项目安装空间后：

```bash
ros2 launch indoor_site site.launch.py
# 仅运行服务端：
ros2 launch indoor_site site.launch.py gz_args:='-r -s'
```

场景默认加载 Physics、UserCommands、SceneBroadcaster、Sensors（Ogre2）和 Imu 系统。自带俯瞰室内的 GUI 初始视角。世界名固定为 `indoor_site`，不包含车辆，便于复用。

## 修改和校验

在源码目录修改 `scripts/generate_site.py` 中的尺寸、分区和家具布置，然后重新生成：

```bash
python3 environments/site/scripts/generate_site.py
ign sdf -k environments/site/worlds/indoor_site.sdf
python3 environments/site/scripts/check_layout.py
```

生成器确定性输出 SDF、SVG 和 JSON。校验脚本会把低于 0.8 m 的障碍物轮廓膨胀 **0.40 m**，以 0.15 m 栅格检查从出生点到全部 22 个房间导航点的连通性。此检查采用保守的平面包围盒，包含道具初始位置，不替代真实动力学或导航规划测试；门楣高于车身，不作为地面障碍。

安装后的生成脚本需要显式指定可写输出目录，避免写入安装空间：

```bash
ros2 run indoor_site generate_site.py --output /tmp/custom_indoor_site
ros2 run indoor_site check_layout.py --layout /tmp/custom_indoor_site/config/layout.json
```

高负载主要来自小车相机/3D 雷达渲染。场景使用静态简单几何，无动态人群；可在车辆配置中降低传感器分辨率或帧率。
