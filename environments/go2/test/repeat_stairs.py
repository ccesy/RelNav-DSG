#!/usr/bin/env python3
"""Repeat isolated Go2 locomotion probes. Results do not certify autonomy."""
import argparse
import concurrent.futures
import csv
from pathlib import Path
import re
import subprocess
import sys


def run(trial):
    index, down, rise, speed, duration = trial
    command = [sys.executable, str(Path(__file__).with_name('check_stairs.py')),
               '--rise', str(rise), '--speed', str(speed), '--duration', str(duration)]
    if down:
        command.append('--down')
    result = subprocess.run(command, capture_output=True, text=True, timeout=100)
    measurement = re.search(r't=(\S+) x=(\S+) y=(\S+) z=(\S+) m', result.stdout)
    if measurement is None:
        raise RuntimeError(result.stderr[-800:] + result.stdout[-300:])
    return [index, 'down' if down else 'up', rise, speed, *measurement.groups(),
            int(result.returncode == 0)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', type=int, default=10)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--csv', type=Path, required=True)
    args = parser.parse_args()
    trials = [(i, down, rise, speed, duration)
              for i in range(1, args.trials+1) for down in (False, True)
              for rise, speed, duration in ((.15, .5, 18), (.17, .65, 15))]
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool, args.csv.open('x') as out:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(['trial', 'direction', 'rise_m', 'speed_mps', 'seconds', 'x', 'y', 'z', 'pass'])
        for row in pool.map(run, trials):
            writer.writerow(row)
            out.flush()


if __name__ == '__main__':
    main()
