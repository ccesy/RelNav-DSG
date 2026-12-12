# ReLNav-DSG · Go2 运动偏航基线

在 ROS 2 Humble / Gazebo Fortress 上重建 A 方案前的双目惯性定位。父树 b500fbb 保留原有第三方版本引用。只从已有的本地 OpenVINS Git 对象导出三个包，应用 recovery/patches/open_vins.patch。其余历史工程和安装目录均不参与链接。RGB-D 同步改动保留在原组件和 launch，本次不启动该链。

## 入口

在本工程根目录执行。要求同级 RelNav-DSG 提供本地源对象，同级 environments 提供已安装的 indoor_bringup、indoor_go2 和 indoor_site。系统已有 Humble、OpenCV 4、Ceres、Eigen、Boost、Python 3、NumPy、SciPy。无需拉取资源。

```bash
bash recovery/build.sh
bash recovery/run.sh
python3 recovery/yaw.py
```

第二条只供一次独立实况使用。已有实况目录时不允许覆盖。隔离域内由仿真时钟驱动固定指令，仿真自带 12 关节策略控制 Go2。只有被动记录器接收仿真里程计，离线对齐一次航向。旧惯性零速逻辑开启，A1、A2、A3 均不编入。禁止把结果解释为导航验收。

## 证据与退出

构建和运行成功返回 0，预检或子进程异常返回非零。进程原始退出码、实际映射、命令及观测保存在 .local/run/，构建日志在 .local/log/，校验材料在 .local/proof/。这些目录均不加入版本管理。源码及仓外资源身份见 recovery/freeze.json，变更白名单及结论见 STAGE.md。

## 冻结与核验

- 本地 OpenVINS 源对象取自 src/third_party/relnav.repos 对应的固定提交。build.sh 不导出旧工作树，不依赖旧工作树中 A 的状态。三包合计 141 个上游与补丁后文件由 verify.py 逐个校验。仿真运行参数在 recovery/config，里程计和时间统计的输出绝对路径只在运行目录生成。
- freeze.json 中 archived_only_sha256 标识原第三方补丁包其余成员，未应用、未构建。未引入新的嵌套仓库。原工程历史验证档仅用于溯源，在本基线上复算偏航只需要本次实况文件。
- 本机使用 GNU 11.4、OpenCV 4.5.4、Ceres 2.0 和 Boost 1.74。构建时使用系统 Humble，运行时仅增加同级 environments 的三个仿真包和本地安装。实际动态链接清单在 .local/proof/ldd.txt，依赖内容哈希在 linked.json。freeze.json 的树哈希按相对文件名到 SHA-256 的字典排序，以 Python json.dumps 默认格式编码后再次取 SHA-256。不同机器重编二进制不保证相同哈希。
- bash recovery/run.sh 只通过 indoor_bringup 的 simulation.launch.py 启动仿真，估计器入口为新构建的 run_subscribe_msckf。实况时命令和时钟见 .local/run/entry.json、commands.csv、clock.csv。实际库和关节插件见 loaded.json、physics.json，退出见 exit.json。模拟种子由入口默认选择，未取得数值，固定指令不保证相同轨迹。
- 已有实况时只执行下列只读检查和离线计算。结果为 .local/proof/yaw.json 和 increments.csv。后者每行对应相邻后验，角度单位为度，位置单位为米，visual_net 为离线残差估计。

```bash
python3 recovery/verify.py
sha256sum -c .local/proof/build.sha256
(cd .local/run && sha256sum -c ../proof/raw.sha256)
python3 recovery/yaw.py
```

## 独立检出后重建

原始实测使用工作站的冻结仿真环境。若不用旧工作目录，另检出同仓库
`simulation/go2-gazebo`，固定为 `6eaa2b142efc52cafcd4285e5756f62f443f4680`；
按分支的 `SIMULATION.md` 在其 `environments/` 目录构建仿真资源。定位基线只编译
OpenVINS 三包。先另建 OpenVINS 对象库，从公开上游取固定对象：

```bash
git clone --no-checkout --filter=blob:none https://github.com/rpng/open_vins.git open-vins-source
git -C open-vins-source cat-file -e '69488123ed9362dd44b6f28e7f4680abbff1442b^{commit}'
```

在算法分支根目录运行，以下变量用外部检出的绝对路径：

```bash
export RELNAV_OPEN_VINS_REPO=/path/to/open-vins-source
export RELNAV_SIM_ROOT=/path/to/simulation-checkout/environments
bash recovery/build.sh
bash recovery/run.sh
python3 recovery/yaw.py
```

仿真分支的启动文件只新增可选近纹理场景，默认仍是原室内房间。仍严格检查
实际加载的运控插件哈希；换系统或编译器造成二进制不同会停止，不把不同二进制
冒充历史同版本对照。这套分支入口已在现有两份独立检出上验证资源校验，未用它
重跑历史路线或做另一台机器的验收。
