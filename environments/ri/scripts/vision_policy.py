#!/usr/bin/env python3
"""在 MuJoCo 的实时碰撞几何上验证 RI 双帧深度策略。仅用于仿真。"""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import onnxruntime as ort
import yaml

import mujoco_check as check


class DepthCamera:
    def __init__(self, camera, noise):
        self.period = camera["update_period"]
        self.position = np.asarray(camera["pos"])
        self.near, self.far = noise["depth_range"]
        w, h = camera["width"], camera["height"]
        # 像素中心构造 FLU 单位射线，俯角按相机相对机体的安装角施加。
        v, u = np.mgrid[:h, :w] + .5
        left = (1.-2.*u/w)*np.tan(np.deg2rad(camera["hfov_deg"])/2)
        up = (1.-2.*v/h)*np.tan(np.deg2rad(camera["vfov_deg"])/2)
        rays = np.stack([np.ones_like(u), left, up], axis=-1).reshape(-1, 3)
        self.cosine = 1./np.linalg.norm(rays, axis=1)
        pitch = np.deg2rad(camera["pitch_deg"])
        c, s = np.cos(pitch), np.sin(pitch)
        self.rays = (rays*self.cosine[:, None]) @ np.array([[c, 0., -s], [0., 1., 0.], [s, 0., c]])
        self.dist = np.empty(w*h)
        self.ids = np.empty(w*h, dtype=np.int32)
        self.frames = np.empty((3, h-4, w-4), np.float32)
        # 对应部署预处理的 3×3 高斯核。裁边后输出的每个像素都在原图内。
        k = np.exp(-.5*np.arange(-1, 2)**2 / noise["blur_sigma"]**2)
        self.kernel = np.outer(k, k) / k.sum()**2

    def reset(self):
        self.count = 0
        self.hits = 0
        self.nearest = self.far

    def update(self, d):
        if d.time + 1.e-9 < self.count*self.period:
            return
        if not self.count:
            self.scene = mj.MjData(d.model)
        # 使用独立几何快照，保证当前时刻的关节和机身位姿一致，
        # 相机采样不修改实际求解器中的接触缓存。
        self.scene.qpos[:] = d.qpos
        mj.mj_fwdPosition(d.model, self.scene)
        base = self.scene.body("base_link")
        rotation = base.xmat.reshape(3, 3)
        origin = base.xpos + rotation @ self.position
        directions = (self.rays @ rotation.T).ravel()
        # MuJoCo 的 cutoff 还会按 geom 原点预剔除无限地面，远离世界原点
        # 后不能用相机量程做此剔除。先求交，再按像素光轴深度限制量程。
        mj.mj_multiRay(d.model, self.scene, origin, directions, None, 1, base.id,
                       self.ids, self.dist, None, self.dist.size, np.inf)
        # 射线长度转换为光轴深度，再按部署端的空值、裁边、平滑及归一化顺序处理。
        z = self.dist*self.cosine
        valid = (self.ids >= 0) & (z > 0.) & (z <= self.far)
        self.hits += np.count_nonzero(valid)
        z = np.where(valid, z, self.far).reshape(27, 48)
        self.nearest = min(self.nearest, float(z.min()))
        windows = np.lib.stride_tricks.sliding_window_view(z[1:-1, 1:-1], (3, 3))
        blurred = np.einsum("ijkl,kl->ij", windows, self.kernel)
        frame = (np.clip(blurred, self.near, self.far)-self.near)/(self.far-self.near)
        if self.count:
            self.frames[:-1] = self.frames[1:]
            self.frames[-1] = frame
        else:
            self.frames[:] = frame
        self.count += 1


class VisionPolicy(check.Controller):
    def __init__(self, path, profile, software, hardware, task):
        # 视觉 ONNX 仅导出策略，本体、PD 及 T-N 电机曲线复用同机型 trot 的契约。
        super().__init__(path.parent.parent/"trot/policy.onnx", profile, software, hardware, task)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        meta = {k: json.loads(v) for k, v in self.session.get_modelmeta().custom_metadata_map.items()}
        cam, noise = meta["depth_camera"], meta["depth_noise"]
        if (meta["format"] != "proof_depth_student_policy_v1" or
                meta["joint_names"] != check.JOINTS or meta["action_joint_names"] != check.JOINTS or
                meta["history_order"] != "frame_major_oldest_first" or
                meta["history_reset"] != "repeat_initial_frame" or
                meta["depth_frame_order"] != "oldest_first_10hz" or
                meta["control_dt_seconds"] != self.dt or
                (meta["history_length"], meta["observation_dim"]) != (10, 45) or
                not np.array_equal(meta["default_joint_positions"], self.q0) or
                not np.array_equal(meta["action_scales"], self.scale) or
                (cam["width"], cam["height"], cam["update_period"]) != (48, 27, .05) or
                noise["crop"] != [2]*4 or noise["blur_kernel"] != 3):
            raise ValueError("Unsupported RI vision contract")
        self.iteration = meta["iteration"]
        self.camera = DepthCamera(cam, noise)

    def reset(self):
        self.camera.reset()
        self.history = np.empty((10, 45), dtype=np.float32)
        self.action = np.zeros(12)
        self.state = {name: np.zeros((1, 2, width), dtype=np.float32)
                      for name, width in (("deter_in", 128), ("stoch_in", 32), ("gate_open_in", 1))}

    def infer(self, d, tick, cmd):
        self.camera.update(d)
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, d.qpos[3:7])
        # 视觉模型的指令位于索引 6，整帧无周期相位，与盲走模型布局不同。
        frame = np.concatenate((d.qvel[3:6], -rotation[6:], cmd, d.qpos[7:]-self.q0,
                                d.qvel[6:], self.action))
        if tick:
            self.history[:-1] = self.history[1:]
            self.history[-1] = frame
        else:
            self.history[:] = frame
        feed = dict(self.state, obs_history=self.history.reshape(1, 450),
                    depth_image=self.camera.frames[None, ::2])
        outputs = self.session.run(["actions", "deter_out", "stoch_out", "gate_open_out"], feed)
        if not all(np.isfinite(a).all() for a in outputs):
            raise FloatingPointError("Non-finite vision policy output")
        self.action = outputs[0][0]
        self.state.update(zip(self.state, outputs[1:]))
        target = self.q0 + self.scale*self.action
        self.target = np.clip(target, self.lo, self.hi) if self.deploy else target

    def torque(self, d):
        # 20 Hz 深度帧落在 50 Hz 策略拍之间时，仍按物理时钟精确采样。
        self.camera.update(d)
        return super().torque(d)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=check.HERE/".assets")
    parser.add_argument("--output", type=Path, default=check.HERE/"results/mujoco/vision")
    parser.add_argument("--stairs", type=float, nargs="*", default=[.10, .15, .17])
    parser.add_argument("--heading-feedback", action="store_true",
                        help="单独评估楼梯段使用仿真真值反馈航向的对照组")
    parser.add_argument("--stair-seconds", type=float, default=15., help="台阶段速度指令的持续秒数")
    parser.add_argument("--profile", choices=("native", "deploy", "both"), default="both")
    args = parser.parse_args()
    if any(not 0 < rise <= .30 for rise in args.stairs):
        parser.error("Expected stair rise in (0, 0.30] m")
    if not 1 <= args.stair_seconds <= 20:
        parser.error("Expected 1–20 s of walking on the test course")
    if args.heading_feedback:
        args.output /= "heading_feedback"
    if args.stair_seconds != 15:
        args.output /= f"walk_{args.stair_seconds:g}s"
    root = args.root
    args.output.mkdir(parents=True, exist_ok=True)
    xml = root/"HT_Quadruped_mjlab/src/assets/robots/ri_4438/xmls/ri_4438.xml"
    config = root/"ri_4438_supermimic/2026-12-18_14-36-53_701438_axis_symmetry_50k/task_config.json"
    robot = root/"Quadruped_Sim2real/robot/ri_4530"
    software, hardware = robot/"software/config.yaml", robot/"hardware/config.yaml"
    path = robot/"policy/locomotion/vision/policy.onnx"
    task = json.loads(config.read_text())["config"]
    assets = [xml, config, software, hardware, path, path.parent.parent/"trot/policy.onnx"]
    results = {"mujoco": mj.__version__, "onnxruntime": ort.__version__, "numpy": np.__version__,
               "sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in assets}, "trials": []}
    for profile in (("native", "deploy") if args.profile == "both" else (args.profile,)):
        policy = VisionPolicy(path, profile, yaml.safe_load(software.read_text()),
                              yaml.safe_load(hardware.read_text()), task)
        for rise in [0., *args.stairs]:
            for down in ([False, True] if rise else [False]):
                case = ("down" if down else "up")+f"_{rise:g}" if rise else "flat"
                out = args.output/f"{profile}_vision_{case}.csv"
                m = check.model(xml, task["sim"], policy.physics_dt, rise, down)
                result = check.trial(m, policy, rise, down, out, args.heading_feedback, args.stair_seconds)
                camera = policy.camera
                if not camera.hits:
                    raise RuntimeError("No valid ray intersections")
                result.update(profile=profile, iteration=policy.iteration, dt_s=policy.physics_dt,
                              mass_kg=float(m.body_mass.sum()), rise_m=rise, down=down,
                              depth_samples=camera.count, min_depth_m=camera.nearest,
                              hit_ratio=camera.hits/(camera.count*camera.dist.size))
                results["trials"].append(result)
                print(out.name, result["passed"], np.round(result["final_xyz_m"], 3),
                      round(result["max_tilt_deg"], 2), flush=True)
    (args.output/"summary.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
