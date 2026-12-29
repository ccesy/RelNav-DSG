#!/usr/bin/env python3
"""重跑 50k 上楼实验，校验轨迹，再用实测关节状态渲染无声视频。"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import yaml

import mujoco_check as check


WIDTH, HEIGHT, FPS = 1280, 720, 25
RISE = .17
NAME = "ri4438-sm50k-up17"


class ReplayPolicy(check.Controller):
    """记录每一物理拍的实际基座和关节状态，不改写模型与控制量。"""
    def reset(self):
        super().reset()
        self.qpos = []

    def torque(self, data):
        self.data = data
        self.qpos.append(data.qpos.copy())
        return super().torque(data)


def replay(root):
    robot = root/"Quadruped_Sim2real/robot/ri_4530"
    exp = root/"ri_4438_supermimic/2026-12-18_14-36-53_701438_axis_symmetry_50k"
    xml = root/"HT_Quadruped_mjlab/src/assets/robots/ri_4438/xmls/ri_4438.xml"
    cfg = json.loads((exp/"task_config.json").read_text())["config"]
    actor = ReplayPolicy(exp/"policy.onnx", "native",
                         yaml.safe_load((robot/"software/config.yaml").read_text()),
                         yaml.safe_load((robot/"hardware/config.yaml").read_text()), cfg)
    physics = check.model(xml, cfg["sim"], actor.physics_dt, RISE, False)
    recorded = check.HERE/"results/mujoco/heading_feedback/native_sm50k_up_0.17.csv"
    with TemporaryDirectory() as tmp:
        trace = Path(tmp)/recorded.name
        result = check.trial(physics, actor, RISE, False, trace, heading_feedback=True)
        if not result["passed"] or trace.read_bytes() != recorded.read_bytes():
            raise RuntimeError("Replay differs from the published simulation trace")
    actor.qpos.append(actor.data.qpos.copy())
    result["trace_sha256"] = hashlib.sha256(recorded.read_bytes()).hexdigest()
    result["physics_dt_s"] = actor.physics_dt
    result["policy_sha256"] = hashlib.sha256((exp/"policy.onnx").read_bytes()).hexdigest()
    result["csv_byte_match"] = True
    return xml, physics, np.asarray(actor.qpos), result


def visual_model(xml, physics):
    # 独立显示场景从原始 OBJ 读取外观，楼梯使用动力学模型的真实尺寸。
    # 额外配色、踏面标线和地面纹理只用于渲染。
    doc = ET.parse(xml)
    assets = doc.find("asset")
    for mesh in assets.findall("mesh"):
        mesh.set("file", str(xml.parent/mesh.get("file")))
    world = doc.find("worldbody")
    for body in world.iter("body"):
        for geom in body.findall("geom"):
            if geom.get("group") == "3":
                body.remove(geom)
                continue
            name = geom.get("mesh")
            color = ".62 .68 .75 1"
            if "_hip" in name:
                color = ".02 .59 .62 1"
            if "_calf" in name or "_foot" in name:
                color = ".18 .24 .30 1"
            geom.set("rgba", color)
    ET.SubElement(assets, "texture", type="skybox", builtin="gradient", rgb1=".44 .57 .68",
                  rgb2=".77 .83 .88", width="256", height="1536")
    ET.SubElement(assets, "texture", type="2d", name="tiles", builtin="checker", rgb1=".27 .34 .41",
                  rgb2=".30 .37 .44", width="512", height="512")
    ET.SubElement(assets, "material", name="floor", texture="tiles", texrepeat="2 2", texuniform="true")
    ET.SubElement(world, "geom", type="plane", size="0 0 .1", material="floor")
    ET.SubElement(world, "light", pos="2 -3 7", dir=".35 .45 -1", type="directional",
                  diffuse=".64 .64 .64", specular=".09 .09 .09", castshadow="true")
    for geom_id in np.flatnonzero(physics.geom_bodyid == 0):
        geom = physics.geom(geom_id)
        if geom.type[0] != mj.mjtGeom.mjGEOM_BOX:
            continue
        x, y, z = geom.pos
        l, w, h = geom.size
        ET.SubElement(world, "geom", type="box", size=f"{l} {w} {h}",
                      pos=f"{x} {y} {z}", rgba=".24 .32 .40 1")
        if l < .2:
            ET.SubElement(world, "geom", type="box", size=f".014 {w} .0015",
                          pos=f"{x-l+.018} {y} {z+h}", rgba=".97 .68 .23 1")
    m = mj.MjModel.from_xml_string(ET.tostring(doc.getroot(), encoding="unicode"))
    if not np.array_equal(m.jnt_qposadr, physics.jnt_qposadr) or m.nq != physics.nq:
        raise ValueError("Playback and physics joint layouts differ")
    m.vis.global_.offwidth, m.vis.global_.offheight = WIDTH, HEIGHT
    m.vis.global_.fovy = 34.
    m.vis.quality.shadowsize = 4096
    m.vis.headlight.ambient[:] = .45
    m.vis.headlight.diffuse[:] = .18
    m.vis.headlight.specular[:] = .08
    return m


def annotate(frame, t, p, fonts):
    image = Image.fromarray(frame)
    g = ImageDraw.Draw(image, "RGBA")
    dark = (11, 26, 41, 226)
    mint = "#69e9d4"
    g.rounded_rectangle((32, 26, 482, 105), radius=12, fill=dark)
    g.text((51, 34), "RI-4438    /    SuperMimic 50k", font=fonts[0], fill="white")
    g.text((52, 70), "MuJoCo 动力学仿真   ·   真值航向反馈", font=fonts[1], fill=mint)
    g.rounded_rectangle((968, 26, 1248, 105), radius=12, fill=dark)
    g.text((1108, 50), "18 级楼梯", font=fonts[0], fill="white", anchor="mm")
    g.text((1108, 82), "级高 17 cm   ·   踏面 28 cm", font=fonts[1], fill=mint, anchor="mm")
    g.rounded_rectangle((32, 625, 1248, 695), radius=12, fill=dark)
    label = "起始站立" if t <= 2 else ("停车" if t > 17 else "前进")
    g.text((54, 648), f"{label}     {t:05.2f} s", font=fonts[1], fill=mint, anchor="lm")
    g.text((585, 648), f"前进方向位置    {p[0]:.2f} m", font=fonts[1], fill="white", anchor="mm")
    g.text((1224, 648), f"机身高度（世界系）    {p[2]:.2f} m", font=fonts[1], fill="white", anchor="rm")
    g.rectangle((54, 674, 1225, 678), fill="#345061")
    g.rectangle((54, 674, 54+round(1171*t/19), 678), fill=mint)
    return image


def render(xml, physics, positions, result, output, still):
    m = visual_model(xml, physics)
    d = mj.MjData(m)
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    camera.distance = 1.74
    camera.elevation = -16
    fonts = [ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-"+weight+".ttc", size, index=2)
             for weight, size in (("Bold", 25), ("Medium", 19))]
    # 仅平滑相机跟拍位置，实际关节和基座位姿逐帧取自 MuJoCo。
    stride = round(1./FPS/result["physics_dt_s"])
    duration = result["elapsed_s"]
    if len(positions)-1 != round(duration*FPS)*stride:
        raise ValueError("Replay timestamps do not line up with physics steps")
    with mj.Renderer(m, height=HEIGHT, width=WIDTH) as renderer:
        def frame(i):
            tick = i*stride
            d.qpos[:] = positions[tick]
            mj.mj_forward(m, d)
            camera.lookat[:] = positions[max(0, tick-34):tick+35, :3].mean(axis=0)
            camera.lookat[0] += .1
            camera.lookat[2] -= .04
            camera.azimuth = 111 - 8*math.sin(math.pi*i/(duration*FPS))
            renderer.update_scene(d, camera, scene_option=opt)
            return annotate(renderer.render(), i/FPS, d.qpos, fonts)

        if still:
            frame(9*FPS).save(output/(NAME+".jpg"), quality=95)
            return
        with TemporaryDirectory(dir=output) as tmp:
            video = Path(tmp)/(NAME+".mp4")
            cmd = ["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "pipe:0",
                   "-an", "-c:v", "libx264", "-threads", "4", "-pix_fmt", "yuv420p", "-crf", "18",
                   "-movflags", "+faststart", str(video)]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as ffmpeg:
                for i in range(1, round(duration*FPS)+1):
                    ffmpeg.stdin.write(frame(i).tobytes())
                ffmpeg.stdin.close()
                if ffmpeg.wait() != 0:
                    raise RuntimeError("ffmpeg failed")
            result.update(fps=FPS, frames=round(duration*FPS), width=WIDTH, height=HEIGHT,
                          video_sha256=hashlib.sha256(video.read_bytes()).hexdigest())
            video.replace(output/video.name)
            (output/(NAME+".json")).write_text(json.dumps(result, indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=check.HERE/".assets")
    parser.add_argument("--output", type=Path, default=check.HERE.parents[1]/"docs/ri")
    parser.add_argument("--still", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    render(*replay(args.root.resolve()), args.output, args.still)


if __name__ == "__main__":
    main()
