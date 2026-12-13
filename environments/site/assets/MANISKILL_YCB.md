# ManiSkill YCB 道具来源与转换

本目录对应 `models/ms_ycb_*` 六种 Gazebo 模型：五个真实尺寸 YCB 道具，以及一个放大 2 倍的饼干盒。它们来自官方 ManiSkill2 YCB 分发包，不是程序生成的替代外形。

| 模型 | 外观与用途 | 尺寸（米，XYZ） | 质量 kg |
| --- | --- | --- | --- |
| `ms_ycb_cracker_box` | 红色 Cheez-It 饼干盒，桌面搜索目标 | 0.072 × 0.164 × 0.217 | 0.10 |
| `ms_ycb_tomato_soup_can` | 红白番茄汤罐头 | 0.069 × 0.069 × 0.103 | 0.35 |
| `ms_ycb_mustard_bottle` | 黄色芥末瓶 | 0.099 × 0.060 × 0.196 | 0.45 |
| `ms_ycb_banana` | 黄色弯曲香蕉 | 0.070 × 0.199 × 0.038 | 0.12 |
| `ms_ycb_mug` | 黑红印花杯子，保留杯口和把手的分块碰撞 | 0.107 × 0.095 × 0.081 | 0.25 |
| `ms_ycb_cracker_box_large` | 放大 2 倍的红盒，适合底盘推动 | 0.145 × 0.328 × 0.434 | 0.80 |

质量为本项目的近似交互参数，不是实物测量值。各模型原点为 XY 中心、Z=0 在最低点；摆放高度应为桌面或地面高度再加 0.004 m 左右。模型均为动态刚体 `static=false`。最小物体不能保证被车身接触，应放桌面供视觉搜索；放大红盒能够与底盘接触。

下载来源：<https://huggingface.co/datasets/haosulab/ManiSkill2/resolve/main/data/mani_skill2_ycb.zip>。完整归档约 25 MB，已匹配官方注册表 SHA256：

```text
1551724fd1ac7bad9807ebcf46dd4a788caed5c9499c1225b9bfa080ffbefcb3
```

转换保留原始 OBJ、MTL、PNG，并生成含顶点法线的 `visual.obj`，避免 Fortress/Ogre2 在缺少法线时崩溃。生成材质和纹理文件使用独立名称，避免不同道具共享缓存导致贴图串用。碰撞 PLY 按连通分块分别求凸包并写为 STL；这保留香蕉曲率和杯子中空形状，比单一整体凸包更合理。每块凸体用于组合惯量计算，然后按近似质量归一化。

每个模型的 `provenance.json` 记录尺寸、尺度、分块数和源文件 SHA256；`ycb_models.json` 是汇总清单。许可证为上游声明的 **CC BY-NC 4.0**，完整文本在 `licenses/` 及各模型的 `LICENSE.txt`，每个模型带 `ATTRIBUTION.md`。代码与资产许可不同；品牌图案权利仍属于原权利人。

复现转换（仅转换阶段需要 Python 包，Gazebo 运行无需 ManiSkill/SAPIEN）：

```bash
python3 -m venv environments/.runtime/asset-tools
./environments/.runtime/asset-tools/bin/pip install 'numpy>=1.26,<2' 'scipy>=1.11,<1.15' 'trimesh==4.5.3' networkx Pillow
./environments/.runtime/asset-tools/bin/python environments/site/scripts/import_maniskill_ycb.py
```

可用 `--archive` 指定已下载 zip，脚本仍会校验完整 SHA256。默认缓存放在 `environments/.runtime/maniskill-cache/`。

实际验证：六个模型在 Gazebo Fortress、Ogre2 及 DART 下加载、重力下落并接触地面；通过 ROS 图像桥采集了 `docs/maniskill_ycb_gazebo.png`，该文件是仿真相机图像。各 SDF 通过 `ign sdf -k`。碰撞物理和动态推动的集成测试由项目主流程执行。

来源依据：

- ManiSkill 资产注册表：<https://github.com/mani-skill/ManiSkill/blob/main/mani_skill/utils/assets/data.py>
- YCB 加载器：<https://github.com/mani-skill/ManiSkill/blob/main/mani_skill/utils/building/actors/ycb.py>
- 许可说明：<https://github.com/mani-skill/ManiSkill#license>
- 原始 YCB 数据集：<https://www.ycbbenchmarks.com/>
