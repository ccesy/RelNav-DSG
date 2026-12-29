#!/usr/bin/env python3
"""用 RI-4438 原生 MJCF 和两份 SuperMimic ONNX 进行无界面动力学对照。"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import onnxruntime as ort
import yaml


HERE = Path(__file__).resolve().parents[1]
JOINTS = [f"{leg}_{axis}_joint" for leg in ("FL", "FR", "RL", "RR")
          for axis in ("hip", "thigh", "calf")]
STEPS, RUN, START = 18, 0.28, 1.0
END = START + STEPS * RUN


def model(xml, sim, dt, rise, down):
    # 只去掉不参与碰撞的视觉网格。保留原惯量、所有碰撞体和自由基座。
    tree = ET.parse(xml)
    world = tree.find("worldbody")
    for body in world.iter("body"):
        for geom in body.findall("geom"):
            if geom.get("type") == "mesh" and geom.get("contype") == geom.get("conaffinity") == "0":
                body.remove(geom)
            elif geom.get("name").endswith("_foot_collision"):
                geom.set("friction", "0.6 0.005 0.0001")
            else:
                geom.set("condim", "1")
    for mesh in tree.findall("asset/mesh"):
        tree.find("asset").remove(mesh)
    # 与 go2/test/check_stairs.py 采用同一梯级数量、起点与踏面宽度。
    ET.SubElement(world, "geom", type="plane", size="0 0 0.1", friction="1 .005 .0001")
    if rise:
        def block(x, length, z):
            ET.SubElement(world, "geom", type="box", size=f"{length/2} 2 {z/2}",
                          pos=f"{x} 0 {z/2}", friction="1 .005 .0001")
        block(START-3 if down else END+3, 6, STEPS*rise)
        for i in range(STEPS):
            z = (STEPS-1-i if down else i+1)*rise
            if z > 0:
                block(START+(i+.5)*RUN, RUN, z)
    ET.SubElement(tree.getroot(), "option", timestep=str(dt), solver=sim["solver"].upper(),
                  cone="pyramidal", iterations=str(sim["iterations"]),
                  ls_iterations=str(sim["ls_iterations"]), ccd_iterations=str(sim["ccd_iterations"]))
    m = mj.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"))
    if [m.joint(i).name for i in range(1, m.njnt)] != JOINTS or m.nv != 18:
        raise ValueError("Unexpected RI-4438 MJCF layout")
    # HT_Quadruped_mjlab/src/config/motors/motor_config.py 中 4438 关节侧被动项。
    m.dof_armature[6:] = .008234
    m.dof_frictionloss[6:] = .06
    m.dof_damping[6:] = .02
    return m


class Controller:
    def __init__(self, path, profile, software, hardware, task):
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        meta = {k: json.loads(v) for k, v in self.session.get_modelmeta().custom_metadata_map.items()}
        self.iteration = meta["iteration"]
        self.dt = meta["control_dt_seconds"]
        self.phase = meta["gait_phase"]
        self.q0 = np.array(meta["default_joint_positions"])
        self.scale = np.array(meta["action_scales"])
        self.pd = meta["pd"]
        self.deploy = profile == "deploy"
        if (meta["robot"] != "ri_4438" or meta["joint_names"] != JOINTS or
                meta["action_joint_names"] != JOINTS or meta["history_length"] != 5 or
                meta["history_order"] != "frame_major_oldest_first" or
                meta["history_reset"] != "repeat_initial_frame" or meta["observation_dim"] != 47 or
                self.dt != .02 or meta["action_transform"] != "identity"):
            raise ValueError("Unsupported policy contract")
        self.kp, self.kd = (np.array([self.pd[key][joint.split("_")[1]] for joint in JOINTS])
                            for key in ("kp", "kd"))
        if self.deploy:
            # 部署侧在 URDF 关节坐标中限位和计算 PD，仿真无电机方向和电气零偏。
            self.lo = np.array(software["joint_lower"])
            self.hi = np.array(software["joint_upper"])
            self.kp, self.kd = np.array(hardware["kp"]), np.array(hardware["kd"])
            self.physics_dt = 1. / software["pd_hz"]
            if self.dt * software["rl_hz"] != 1.:
                raise ValueError("Policy and deployment frequencies differ")
        else:
            self.physics_dt = task["sim"]["timestep"]
        self.decimation = round(self.dt/self.physics_dt)
        if not math.isclose(self.decimation*self.physics_dt, self.dt):
            raise ValueError("Non-integral policy decimation")

    def reset(self):
        self.history = np.zeros((5, 47), dtype=np.float32)
        self.action = np.zeros(12)

    def infer(self, d, tick, cmd):
        # MuJoCo 自由关节转速使用机体系。投影重力取当前旋转矩阵第三行的相反数。
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, d.qpos[3:7])
        angle = 2*math.pi*(tick % round(self.phase["period_seconds"]/self.dt))*self.dt/self.phase["period_seconds"]
        moving = math.hypot(*cmd[:2])+abs(cmd[2]) > self.phase["standing_command_threshold"]
        phase = (math.sin(angle), math.cos(angle)) if moving else (0., 0.)
        frame = np.concatenate((d.qvel[3:6], -rotation[6:], d.qpos[7:]-self.q0,
                                d.qvel[6:], self.action, cmd, phase))
        if tick == 0:
            self.history[:] = frame
        else:
            self.history[:-1] = self.history[1:]
            self.history[-1] = frame
        self.action = self.session.run(["actions"], {"obs_history": self.history.reshape(1, 235)})[0][0]
        if not np.isfinite(self.action).all():
            raise FloatingPointError("Invalid ONNX action")
        target = self.q0 + self.scale*self.action
        self.target = np.clip(target, self.lo, self.hi) if self.deploy else target

    def torque(self, d):
        vel = d.qvel[6:]
        effort = self.kp*(self.target-d.qpos[7:]) - self.kd*vel
        peak = self.pd["effort_limit_nm"]
        if self.deploy:
            return np.clip(effort, -peak, peak)
        # 对应 ht_motor.py 的驱动方向二次 T-N 曲线。制动和超出曲线量测域时按峰值限矩。
        curve = self.pd["tn_curve"]
        a, b, c = -curve["a"], -curve["b"], curve["c"]
        disc = np.maximum(0., b*b-4*a*(np.abs(vel)-c))
        limit = np.clip((-b+np.sqrt(disc))/(2*a), 0., peak)
        limit = np.where((effort*vel < 0.) | (np.abs(vel) > self.pd["max_velocity_rad_s"]), peak, limit)
        return np.clip(effort, -limit, limit)


def trial(m, policy, rise, down, outfile, heading_feedback=False, stair_seconds=15.):
    # 仿真全程仅对十二个驱动关节施加力矩，零指令也由网络处理。
    policy.reset()
    d = mj.MjData(m)
    d.qpos[7:] = policy.q0
    if down:
        d.qpos[2] += STEPS*rise
    mj.mj_forward(m, d)
    schedule = [("stand", 2., (0., 0., 0.))]
    if rise:
        schedule.append(("stairs", stair_seconds, (.65, 0., 0.)))
    else:
        schedule.extend([("forward", 5., (.65, 0., 0.)), ("turn", 3., (0., 0., .6))])
    schedule.append(("stop", 2., (0., 0., 0.)))
    peak, worst_tilt, max_drift, tick = 0., 0., 0., 0
    min_z = d.qpos[2]
    summary = {}
    with outfile.open("w", newline="") as file:
        log = csv.writer(file, lineterminator="\n")
        log.writerow(["sim_s", "stage", "cmd_vx", "cmd_vy", "cmd_wz", "x", "y", "z",
                      "yaw_rad", "tilt_deg", "vx_world", "vy_world", "max_torque_nm"])
        for stage, seconds, command in schedule:
            origin = d.qpos[:3].copy()
            rot = np.empty(9)
            mj.mju_quat2Mat(rot, d.qpos[3:7])
            angles, speed = [math.atan2(rot[3], rot[0])], []
            for i in range(round(seconds/policy.dt)):
                cmd = command
                if heading_feedback and stage == "stairs":
                    # 仅在单独对照中使用仿真真值回正，输入仍是速度指令。不能视为 SLAM 或 Nav2 成果。
                    heading_error = math.atan2(-d.qpos[1], 1.2) - angles[-1]
                    cmd = (command[0], 0., np.clip(1.5*math.remainder(heading_error, math.tau), -.6, .6))
                policy.infer(d, tick, cmd)
                tick += 1
                max_torque = 0.
                for _ in range(policy.decimation):
                    d.qfrc_applied[6:] = policy.torque(d)
                    max_torque = max(max_torque, np.max(np.abs(d.qfrc_applied[6:])))
                    mj.mj_step(m, d)
                if not np.isfinite(d.qpos).all() or d.warning.number.any():
                    raise FloatingPointError("MuJoCo warning or non-finite state")
                mj.mju_quat2Mat(rot, d.qpos[3:7])
                angles.append(math.atan2(rot[3], rot[0]))
                tilt = math.degrees(math.acos(np.clip(rot[8], -1., 1.)))
                speed.append(np.linalg.norm(d.qvel[:2]))
                max_drift = max(max_drift, abs(d.qpos[1]))
                min_z = min(min_z, d.qpos[2])
                peak, worst_tilt = max(peak, max_torque), max(worst_tilt, tilt)
                if i % 5 == 4 or tilt >= 60:
                    values = [*cmd, *d.qpos[:3], angles[-1], tilt, *d.qvel[:2], max_torque]
                    log.writerow([round(d.time, 3), stage, *(round(float(v), 6) for v in values)])
                if tilt >= 60:
                    break
            delta = d.qpos[:3]-origin
            summary[stage] = dict(dx_m=float(delta[0]), dy_m=float(delta[1]),
                                  yaw_rad=float(np.unwrap(angles)[-1]-angles[0]),
                                  last_second_mean_speed_mps=float(np.mean(speed[-50:])))
            if worst_tilt >= 60:
                break
    x, _, z = d.qpos[:3]
    # 各工况共用完整性、姿态与停车检查。跌倒提前中止时没有停车段。
    steady = (worst_tilt < 60 and min_z > .12 and peak <= 10.
              and summary["stop"]["last_second_mean_speed_mps"] < .1)
    if rise:
        passed = steady and x > END and max_drift < 2. and abs(z-(0 if down else STEPS*rise)-.25) < .10
    else:
        passed = steady and summary["forward"]["dx_m"] > 2. and summary["turn"]["yaw_rad"] > 1.
    return dict(file=outfile.name, passed=bool(passed), elapsed_s=round(d.time, 3),
                min_z_m=float(min_z),
                max_abs_y_m=float(max_drift), heading_feedback=bool(rise and heading_feedback),
                max_tilt_deg=worst_tilt, peak_torque_nm=float(peak), final_xyz_m=d.qpos[:3].tolist(),
                phases=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE/".assets")
    parser.add_argument("--output", type=Path, default=HERE/"results/mujoco")
    parser.add_argument("--stairs", type=float, nargs="*", default=[], help="梯级高度（米），分别测上下行")
    parser.add_argument("--heading-feedback", action="store_true", help="楼梯段用仿真真值反馈航向，单独保存结果")
    parser.add_argument("--stair-seconds", type=float, default=15., help="楼梯前进时间，站立和停车各另加 2 s")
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
    export = root/"ri_4438_supermimic/2026-12-18_14-36-53_701438_axis_symmetry_50k"
    robot = root/"Quadruped_Sim2real/robot/ri_4530"
    software = yaml.safe_load((robot/"software/config.yaml").read_text())
    hardware = yaml.safe_load((robot/"hardware/config.yaml").read_text())
    task = json.loads((export/"task_config.json").read_text())["config"]
    files = {"sm50k": export/"policy.onnx", "trot25k": robot/"policy/locomotion/trot/policy.onnx"}
    results = {"mujoco": mj.__version__, "onnxruntime": ort.__version__, "numpy": np.__version__,
               "sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in [xml, *files.values()]}, "trials": []}
    for profile in (("native", "deploy") if args.profile == "both" else (args.profile,)):
        for name, path in files.items():
            policy = Controller(path, profile, software, hardware, task)
            for rise in [0., *args.stairs]:
                for down in ([False, True] if rise else [False]):
                    case = ("down" if down else "up")+f"_{rise:g}" if rise else "flat"
                    out = args.output/f"{profile}_{name}_{case}.csv"
                    m = model(xml, task["sim"], policy.physics_dt, rise, down)
                    result = trial(m, policy, rise, down, out, args.heading_feedback, args.stair_seconds)
                    result.update(profile=profile, iteration=policy.iteration, dt_s=policy.physics_dt,
                                  mass_kg=float(m.body_mass.sum()), rise_m=rise, down=down)
                    results["trials"].append(result)
                    print(out.name, result["passed"], np.round(result["final_xyz_m"], 3),
                          round(result["max_tilt_deg"], 2), flush=True)
    (args.output/"summary.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
