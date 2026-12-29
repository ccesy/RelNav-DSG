#!/usr/bin/env python3
"""按物理配置和反馈条件汇总完整试验矩阵，保留未通过的试次。"""
import csv
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1]/'results'


def collect():
    for path in sorted((RESULTS/'gazebo').rglob('*.json')):
        s=json.loads(path.read_text())
        if not path.with_suffix('.csv').is_file():
            raise FileNotFoundError(path)
        case=s['case']
        stairs=case.startswith(('up','down'))
        yield ['Gazebo','disk' if s['armature_approx'] else 'urdf',s['policy'],case,
               s['heading_feedback'],s['duration_s']-4 if stairs else 5,s['passed'],*s['xyz_m'],
               s['max_abs_y_m'],s['max_tilt_deg'],s['stop_speed_mps'],str(path.relative_to(RESULTS))]
    for path in sorted((RESULTS/'mujoco').rglob('summary.json')):
        for s in json.loads(path.read_text())['trials']:
            csv_path=path.parent/s['file']
            if not csv_path.is_file():
                raise FileNotFoundError(csv_path)
            height=round(s['rise_m']*100)
            case=('down' if s['down'] else 'up')+str(height) if height else 'flat'
            duration=20 if 'walk_20s' in path.parts else 15
            stop=s['phases']['stop']['last_second_mean_speed_mps'] if 'stop' in s['phases'] else ''
            yield ['MuJoCo',s['profile'],s['file'].split('_')[1],case,s['heading_feedback'],
                   duration if height else 5,s['passed'],*s['final_xyz_m'],s['max_abs_y_m'],
                   s['max_tilt_deg'],stop,str(csv_path.relative_to(RESULTS))]


if __name__=='__main__':
    rows=list(collect())
    with (RESULTS/'trials.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow('engine profile policy case heading_feedback command_s passed x_m y_m z_m max_drift_m max_tilt_deg stop_speed_mps source'.split())
        writer.writerows(rows)
    groups=sorted({(r[0],r[1],r[4],r[5]) for r in rows if r[5]!=5})
    for label in groups:
        trials=[r for r in rows if (r[0],r[1],r[4],r[5])==label]
        print(*label,*(f"{key} {sum(r[6] for r in trials if r[3].startswith(key))}/{sum(r[3].startswith(key) for r in trials)}" for key in ('up','down')))
    print(f'{len(rows)} results in trials.csv')
