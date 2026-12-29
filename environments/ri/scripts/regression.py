#!/usr/bin/env python3
"""一键复测 RI 平地与上下楼梯。区分物理未通过和测试基础设施错误。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parents[1]


def run(script, options):
    return subprocess.run([sys.executable,'-B',HERE/'scripts'/script,*options],
                          cwd=HERE, env=dict(os.environ,OPENBLAS_NUM_THREADS='1'),
                          capture_output=True,text=True)


def gazebo(options):
    result=run('gazebo_check.py',options)
    if result.returncode in (0,1):
        for line in reversed(result.stdout.splitlines()):
            if line.startswith('{"policy":'):
                stats=json.loads(line)
                if stats['passed']==(result.returncode==0):
                    return stats
    raise RuntimeError(f"Gazebo failed {options} {result.stdout} {result.stderr}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine',choices=['gazebo','mujoco','both'],default='both')
    parser.add_argument('--jobs',type=int,default=2)
    parser.add_argument('--indoor',action='store_true',help='另加载大型室内场景')
    args=parser.parse_args()
    if args.jobs<1:
        parser.error('Use at least one worker')
    if args.engine!='mujoco':
        cases=[]
        for name in ('sm50k','trot25k'):
            if args.indoor:
                cases.append(['--policy',name,'--scene','indoor'])
            for inertia in ('0','.008234'):
                base=['--policy',name,'--armature',inertia]
                cases.append(base)
                for rise in ('.10','.15','.17'):
                    for direction in ([],['--down']):
                        for feedback in ([],['--heading-feedback']):
                            cases.append(base+['--rise',rise]+direction+feedback)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            stats=list(pool.map(gazebo,cases))
        print(f"Gazebo {sum(s['passed'] for s in stats)}/{len(stats)} cases passed")
    if args.engine!='gazebo':
        for vision in (False,True):
            script='vision_policy.py' if vision else 'mujoco_check.py'
            for cmd in ([],['--heading-feedback'],['--heading-feedback','--stair-seconds','20',
                                                    '--profile','deploy','--stairs','.17']):
                if '--stairs' not in cmd:
                    cmd+=['--stairs','.10','.15','.17']
                res=run(script,cmd)
                if res.returncode:
                    raise RuntimeError(f"{script} {cmd} {res.stdout} {res.stderr}")
                print(res.stdout,end='')


if __name__=='__main__':
    main()
