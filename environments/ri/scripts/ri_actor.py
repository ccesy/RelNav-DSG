"""给 RI 室内走廊添加一个由 Fortress 渲染的真实跟随测试对象。"""
import os
from pathlib import Path
import xml.etree.ElementTree as ET


def add_actor(world, wait=20.0):
    """人在原点前 2.88 m 等待绑定，再沿走廊中心线前行 6 m。时间均为仿真秒。"""
    if not wait >= 2.0:
        raise ValueError("RI actor needs a minimum two-second hold")
    mesh = Path(os.environ.get('RELNAV_WALK_DAE', str(Path(__file__).resolve().parents[1]/'demo/walk.dae'))).expanduser()
    if not mesh.is_file():
        raise FileNotFoundError(f"Set RELNAV_WALK_DAE to Gazebo's walk.dae (missing {mesh})")
    # 复用已在跟随测试中使用的骨骼动画，仿真只提供图像，不发布身份、检测框或速度。
    sub = ET.SubElement
    person = sub(world, 'actor', name='bound_person')
    sub(sub(person, 'skin'), 'filename').text = str(mesh.resolve())
    animation = sub(person, 'animation', name='walk')
    sub(animation, 'filename').text = str(mesh.resolve())
    sub(animation, 'interpolate_x').text = 'true'
    script = sub(person, 'script')
    # Fortress 6.18 的非循环 actor 会阻塞 RGB-D。末端长停留覆盖整个评测时窗。
    sub(script, 'loop').text = 'true'
    sub(script, 'auto_start').text = 'true'
    path = sub(script, 'trajectory', id='0', type='walk')
    # 恒定位置会使按里程插值的步态除零，等待时只移动 1 cm。起止段加密路点，
    # 避免三次插值使人物在等候期间大幅前后摆动。行走区间平均约 0.30 m/s。
    points = [(0., 2.88), (wait-1., 2.888), (wait, 2.89)]
    points.extend((wait+i, 2.89+.30*i) for i in range(1, 21))
    points.extend([(wait+21., 8.892), (wait+141., 8.90)])
    for t, x in points:
        waypoint = sub(path, 'waypoint')
        sub(waypoint, 'time').text = f'{t:g}'
        sub(waypoint, 'pose').text = f'{x:.3f} 0 1 0 0 0'
    return person
