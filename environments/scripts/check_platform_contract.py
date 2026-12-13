#!/usr/bin/env python3
"""Check the machine-readable reusable ROS contract against local bridges."""
from pathlib import Path
import sys
import yaml

ROOT=Path(__file__).resolve().parents[1]

def main():
    contract=yaml.safe_load((ROOT/'config/platform_contract.yaml').read_text())
    assert contract['version']==1
    bridge=yaml.safe_load((ROOT/'car/config/bridge.yaml').read_text())
    actual={x['ros_topic_name']:(x['ros_type_name'],x['direction']) for x in bridge}
    for item in contract['topics'].values():
        name=item['name']; typ=item['type']
        if name not in actual: raise AssertionError(f'missing bridge topic: {name}')
        if actual[name][0]!=typ: raise AssertionError(f'{name}: {actual[name][0]} != {typ}')
    assert actual['/cmd_vel'][1]=='ROS_TO_GZ'
    assert actual['/odom'][1]=='GZ_TO_ROS'
    for frame in ('base_footprint','base_link','lidar_link'):
        assert frame in contract['frames'].values()
    print(f"Platform contract v{contract['version']} OK: {len(contract['topics'])} topics, {len(contract['frames'])} frames")

if __name__=='__main__':
    try: main()
    except (AssertionError, KeyError, TypeError) as exc:
        print(f'Platform contract FAILED: {exc}', file=sys.stderr); raise SystemExit(1)
