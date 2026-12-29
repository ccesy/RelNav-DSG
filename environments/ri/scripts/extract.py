#!/usr/bin/env python3
"""从四个本地目录按白名单复制 RI 步行仿真所需的文件，保留来源和摘要。"""
from pathlib import Path
import hashlib
import json
import shutil
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
ASSETS = HERE/'.assets'
URDF = ROOT/'HTDW_Opendog/ri-4530/urdf/ri-4530.urdf'
MJCF = ROOT/'HT_Quadruped_mjlab/src/assets/robots/ri_4438/xmls/ri_4438.xml'
DEPLOY = ROOT/'Quadruped_Sim2real'
POLICY = DEPLOY/'src/quadruped_policy'
CONFIG = DEPLOY/'robot/ri_4530'
RUN = ROOT/'ri_4438_supermimic/2026-12-18_14-36-53_701438_axis_symmetry_50k'


def main():
    files = [URDF, MJCF, RUN/'policy.onnx', RUN/'task_config.json',
             CONFIG/'hardware/config.yaml', CONFIG/'software/config.yaml', DEPLOY/'config/hardware.yaml',
             CONFIG/'policy/locomotion/trot/config.yaml', CONFIG/'policy/locomotion/vision/policy.json']
    files += [CONFIG/'policy/locomotion'/mode/'policy.onnx' for mode in ('trot', 'vision')]
    files += [POLICY/'src'/f'{name}.cpp' for name in ('observation_builder','observation_history')]
    files += [POLICY/'include/quadruped_policy'/f'{name}.h' for name in
              ('observation_builder','observation_history','policy_profile','policy_types')]
    # 模型只取 XML 明确引用的网格，不打包 CAD、手臂、硬件程序或训练检查点。
    for model, attr in ((URDF,'filename'),(MJCF,'file')):
        files.extend(model.parent/node.attrib[attr] for node in ET.parse(model).iter('mesh'))
    hashes = {}
    for source in sorted(set(p.resolve(strict=True) for p in files)):
        rel = source.relative_to(ROOT)
        dest = ASSETS/rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        hashes[str(rel)] = hashlib.sha256(source.read_bytes()).hexdigest()
        shutil.copyfile(source,dest)
        if hashlib.sha256(dest.read_bytes()).hexdigest()!=hashes[str(rel)]:
            raise IOError(f"Copy mismatch for {rel}")
    (HERE/'assets.sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    print(f"Extracted {len(hashes)} files to {ASSETS}")


if __name__ == '__main__':
    main()
