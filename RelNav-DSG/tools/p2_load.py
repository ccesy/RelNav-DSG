"""Workstation-only concurrent replay smoke test, separate from board T12."""
import argparse
import csv
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import psutil
from p2_recovery import exercise


def measure(args, group, work, writer):
    replay = args.build / 'dsg_reasoner_bridge/p2_replay'
    elev = args.build / 'trt_semseg_ros/cuda_elevation_core_test'
    dense = args.build / 'dsg_reasoner_bridge/cuda_dense_align_core_test'
    repeats = 3
    jobs = ''.join(f'{args.map} {args.data} {args.odom} {work}/{i}.csv\n' for i in range(repeats))
    counters = {}

    def load(kind, cmd=None):
        count = 0
        while process.poll() is None:
            if cmd:
                subprocess.run([cmd], check=True, stdout=subprocess.DEVNULL, timeout=30)
            else:
                with tempfile.TemporaryDirectory(dir=work) as run:
                    exercise(Path(run))
                time.sleep(.2)
            count += 1
        counters[kind] = count

    psutil.cpu_percent()
    start = time.monotonic()
    process = subprocess.Popen([replay, args.voc], stdin=subprocess.PIPE, text=True)
    process.stdin.write(jobs)
    process.stdin.close()
    root = psutil.Process()
    with ThreadPoolExecutor(3) as pool:
        tasks = [pool.submit(load, 'elevation', elev)]
        if group in 'BC':
            tasks.append(pool.submit(load, 'patrol'))
        if group == 'C':
            tasks.append(pool.submit(load, 'dense', dense))
        samples = []
        while process.poll() is None:
            fields = 'utilization.gpu,memory.used,temperature.gpu,clocks.sm,power.draw,clocks_event_reasons.active'
            raw = subprocess.check_output(['nvidia-smi', '-i', '0', '--query-gpu=' + fields,
                                           '--format=csv,noheader,nounits'], text=True)
            gpu, mem, temp, freq, watts, reasons = raw.strip().split(', ')
            rss = 0
            for p in [root, *root.children(recursive=True)]:
                try:
                    rss += p.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            samples.append([time.monotonic()-start, psutil.cpu_percent(), float(gpu), float(mem),
                            int(temp), float(freq), float(watts), rss/2**20, int(reasons, 16)])
            time.sleep(.25)
        elapsed = time.monotonic()-start
        for task in tasks:
            task.result()
    if process.returncode:
        raise RuntimeError('replay failed')
    with (args.output / f'load_{group}.csv').open('w') as f:
        series = csv.writer(f, lineterminator='\n')
        series.writerow('seconds,cpu_pct,gpu_pct,vram_MiB,temp_C,clock_MHz,power_W,rss_MiB,event_mask'.split(','))
        series.writerows(samples)
    values = np.asarray(samples)
    queries = np.vstack([np.loadtxt(work / f'{i}.csv', delimiter=',', skiprows=1, ndmin=2)
                         for i in range(repeats)])
    writer.writerow([group, round(elapsed, 2), len(queries), int(queries[:,2].sum()),
                     *np.round(np.percentile(queries[:,-1],[50,95,99,100]), 3),
                     *np.round(values[:,1:3].mean(axis=0), 1), *np.round(values[:,[3,4,6,7]].max(axis=0), 1),
                     *[counters.get(k, 0) for k in ('elevation','patrol','dense')]])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ['build', 'voc', 'map', 'data', 'odom', 'output']:
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('group,seconds,queries,valid,p50_ms,p95_ms,p99_ms,max_ms,cpu_mean,gpu_mean,vram_peak_MiB,temp_peak_C,power_peak_W,rss_peak_MiB,elevation_runs,patrol_runs,dense_runs'.split(','))
    for group in 'ABC':
        with tempfile.TemporaryDirectory() as work:
            measure(args, group, Path(work), writer)
        sys.stdout.flush()
