#!/usr/bin/python3
"""Run a fresh, partitioned Gazebo + Go2 + OpenVINS process per trial."""
import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from math import pi

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / 'RelNav-DSG'
SPAWN = {'long': (-26,10.5,0), 'texture': (-20,-10.5,0), 'rectangle': (-1.25,3,pi/2),
         'turn': (0,0,0), 'static': (0,0,0)}
CASES = ['long','static','turn','straight','speed20','speed35','speed60','texture','rectangle']


def trial(item):
    case,rep,domain,out = item
    path = out / f'{case}-{rep}'
    if (path/"DONE").is_file():return 0
    path.mkdir(parents=True,exist_ok=False)
    partition = 'go2_trial_' + uuid.uuid4().hex
    env=dict(os.environ,ROS_DOMAIN_ID=str(domain), ROS_LOCALHOST_ONLY='1',
             IGN_PARTITION=partition, GZ_PARTITION=partition, OPENBLAS_NUM_THREADS='1',
             OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    x,y,yaw=SPAWN.get(case,(-20,0,0))
    cmd=['./relnav.sh','vio','gui:=false','headless_rendering:=true','world_profile:=fast',
         f'x:={x!s}',f'y:={y!s}',f'yaw:={yaw!s}']
    print(time.strftime('%T'), 'starting',path.name,domain,flush=True)
    with (path/'sim.log').open('w') as log:
        sim=subprocess.Popen(cmd,env=env,cwd=ROOT,start_new_session=True,stdout=log,stderr=subprocess.STDOUT)
        try:
            with (path/'control.log').open('w') as control:
                code=subprocess.call(['/usr/bin/python3',str(HERE/'capture_trial.py'),case,str(rep),str(path)],
                    cwd=ROOT,env=env,stdout=control,stderr=subprocess.STDOUT,timeout=750)
            print(time.strftime('%T'),path.name,'exit',code,(path/'control.log').read_text()[-540:],flush=True)
            return code
        finally:
            for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGKILL):
                # The ROS launcher may exit before its Gazebo children.
                try:
                    os.killpg(sim.pid, sig)
                except ProcessLookupError:
                    break
                deadline = time.monotonic() + 6
                while time.monotonic() < deadline:
                    sim.poll()
                    try:
                        os.killpg(sim.pid, 0)
                    except ProcessLookupError:
                        break
                    time.sleep(.1)
                else:
                    continue
                break
            sim.wait(timeout=6)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--cases',nargs='+',choices=CASES,default=CASES)
    parser.add_argument('--reps',nargs='+',type=int,default=[1,2])
    parser.add_argument('--domain',default=151,type=int)
    args=parser.parse_args()
    if not 120 <= args.domain <= 210 - len(args.reps) + 1: parser.error("Use isolated ROS domains between 120 and 210")
    if len(set(args.reps)) != len(args.reps) or len(set(args.cases)) != len(args.cases): parser.error("Use distinct repeat and case identifiers")
    if not os.environ.get('ROS_DISTRO'): parser.error('Source /opt/ros/humble/setup.bash first')
    def series_idx(pair):
        idx,rep=pair
        domain=args.domain+idx
        with (HERE/f'.ros-{domain}.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            return [trial((k,rep,domain,args.out.resolve())) for k in args.cases]
    with ThreadPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(series_idx,enumerate(args.reps)))
    sys.exit(int(any(map(any,results))))
