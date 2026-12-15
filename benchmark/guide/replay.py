"""Offline RGB replay through GuideNav's unmodified navigation functions."""
import argparse
import csv
import json
from hashlib import sha256
import sys
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from guidenav.navigate import GuideNavNode, parser, rclpy, feature_match

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parents[1] / 'GuideNav'
CASES = 'straight turn static rectangle long texture speed20 speed35 speed60'.split()
FIELDS = ('test_idx teach_idx subgoal_idx status v w x_rel y_rel yaw_deg latency_ms '
          'pose_status confidence pose_calls requested_subgoal_idx cache_hits').split()


def stream(folder, hz, teach=False):
    if not (folder / 'DONE').is_file():
        raise ValueError(f'Incomplete recording: {folder}')
    ts = np.loadtxt(folder / 'frames.txt', ndmin=1)
    if not np.all(np.diff(ts)>0) or (folder/'rgb.bin').stat().st_size != len(ts)*480*640*3:
        raise ValueError(f'Invalid RGB stream: {folder}')
    rgb = np.memmap(folder / 'rgb.bin', dtype='u1', mode='r', shape=(len(ts),480,640,3))
    # Trim the simulator startup. Use only recording boundaries and camera times.
    meta = json.loads((folder / 'run.json').read_text())
    begin = meta['start'] if teach else meta['start'] - 4/hz
    end = meta['stop'] if teach else meta['finish']
    grid = np.arange(max(ts[0], begin),min(end,ts[-1])+1e-7,1/hz)
    indices = np.searchsorted((ts[1:] + ts[:-1])/2,grid)
    if teach:
        indices = np.append(indices,np.argmin(abs(ts-end)))
    return np.unique(indices), rgb


def config(folder):
    cli = ['replay', '--robot','go2','--robot-config-path',str(SOURCE/'config/robots.yaml'),
           '--model-config-path',str(SOURCE/'config/models.yaml'),
           '--model-weight-dir',str(SOURCE/'model_weights'),
           '--topomap-base-dir',str(folder),'--topomap-dir','topomap',
           '--offline-images','--offline-fps','4','--recompute-place-recognition-db']
    with patch.object(sys,'argv',cli):
        return parser.parse_args()


class Recorder(GuideNavNode):
    def publish_cmd_vel(self,v,w):
        # No ROS velocity publication, even if an unrelated robot is listening.
        self.cmd = (v,w)

    def navigate_with_feature_matching(self, rgb, depth, subgoal):
        self.requested = subgoal
        if self.vpr_only:
            return (None,)*5
        match = feature_match.matching_features_reloc3r_inv
        def capture(img1,img2,*args):
            self.attempts.append(self.map_indices[id(img2)])
            if getattr(self,'pose_cache',None) is None:
                return match(img1,img2,*args)
            key = (self.observation_hash, self.node_hash[id(img2)])
            if key in self.pose_cache:
                self.cache_hits += 1
            else:
                self.pose_cache[key] = match(img1,img2,*args)
            return self.pose_cache[key]
        with patch.object(feature_match,'matching_features_reloc3r_inv',capture):
            result = super().navigate_with_feature_matching(rgb,depth,subgoal)
        self.pose = result[:3]
        return result

    def observe(self,i,img,teach):
        self.cmd = self.pose = self.requested = None
        self.attempts = []
        t0 = time.perf_counter()
        self.cache_hits = 0
        if getattr(self,'pose_cache',None) is not None:
            self.observation_hash = sha256(img).digest()
        before = self.frame_counter
        self.process_stream_image(img,None,None)
        elapsed = 1000*(time.perf_counter()-t0)
        row = dict(test_idx=i,latency_ms=round(elapsed,3),pose_calls=len(self.attempts),cache_hits=self.cache_hits)
        if len(self.context_queue)<=self.context_size:
            return dict(row,status='warmup')
        if self.frame_counter==before or not np.isfinite(self.place_recognition_querier.belief).all():
            return dict(row,status='lost')
        row.update(status='goal' if self.reached_goal else 'ok',
                   teach_idx=teach[self.closest_node_idx],
                   requested_subgoal_idx=teach[self.requested],
                   confidence=self.place_recognition_querier.belief[self.closest_node_idx])
        if self.vpr_only:
            return dict(row,pose_status='disabled',subgoal_idx=teach[self.requested])
        row.update(v=self.cmd[0],w=self.cmd[1])
        if self.pose is None or not np.isfinite(self.pose).all() or not any(self.pose):
            return dict(row,pose_status='no_pose')
        x,y,yaw = self.pose
        return dict(row,subgoal_idx=teach[self.attempts[-1]],pose_status='ok',x_rel=x,y_rel=y,yaw_deg=yaw)


def run(case,base,vpr_only,model):
    out = ROOT/case
    topomap = out/'topomap'
    topomap.mkdir(parents=True,exist_ok=True)
    teach, ref = stream(base/(case+'-2'),1,True)
    test, obs = stream(base/(case+'-1'),4)
    for f in topomap.glob('*.png'):
        if f.stem.isdecimal():
            f.unlink()
    for j,i in enumerate(teach):
        if not cv2.imwrite(str(topomap/f'{j}.png'),cv2.cvtColor(ref[i],cv2.COLOR_RGB2BGR)):
            raise OSError(f'Failed writing node {j} to {topomap}')
    np.savetxt(out/'teach_indices.txt',teach,fmt='%d')
    print(case, 'map size',len(teach),'test size',len(test))
    with patch.object(feature_match,'init_reloc3r',lambda:model):
        node = Recorder(config(out))
    node.vpr_only = vpr_only
    node.map_indices = {id(img):i for i,img in enumerate(node.topomap_images)}
    # In the stationary trial, many RGB pairs are byte-identical. Reuse only
    # deterministic eval-mode model outputs, never the stateful VPR or controller.
    if case=='static':
        node.pose_cache = {}
        node.node_hash = {id(im):sha256(im).digest() for im in node.topomap_images}
    node.start_navigation()
    name = 'vpr' if vpr_only else 'matches'
    tmp = out/(name+'.tmp')
    with tmp.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=FIELDS)
        writer.writeheader()
        for i in test:
            row = node.observe(i,cv2.cvtColor(obs[i],cv2.COLOR_RGB2BGR),teach)
            writer.writerow(row)
            f.flush()
            if node.reached_goal:
                break
    node.ros_node.destroy_node()
    rclpy.shutdown()
    tmp.replace(out/(name+'.csv'))
    print('Completed',case,'frames',node.frame_counter,'goal',node.reached_goal)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('cases',nargs='*',default=CASES)
    p.add_argument('--data',type=Path,default=ROOT.parent/'data')
    p.add_argument('--vpr-only',action='store_true')
    a=p.parse_args()
    if set(a.cases)-set(CASES):
        p.error(f'Unknown case, expected one of {CASES}')
    cv2.setNumThreads(1)
    model=(None,None) if a.vpr_only else feature_match.init_reloc3r()
    for case in a.cases:
        run(case,a.data,a.vpr_only,model)
