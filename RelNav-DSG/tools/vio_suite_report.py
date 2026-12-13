#!/usr/bin/python3
"""Summarize independent Go2 VIO trials stored as RUN_DIR/*/metrics.json."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np


CASES = {
    'static': '静止', 'straight': '直线', 'turn': '原地转向', 'rectangle': '矩形',
    'long': '长距离', 'texture': '低纹理', 'speed20': '速度 0.20 m/s',
    'speed35': '速度 0.35 m/s', 'speed60': '速度 0.60 m/s',
}
METRICS = (
    'samples', 'duration_s', 'distance_m', 'ate_rmse_m', 'endpoint_error_m',
    'yaw_rmse_deg', 'rpe_pairs', 'rpe_1s_rmse_m', 'rpe_1s_rmse_deg',
    'gt_displacement_m', 'scale_error_pct', 'gt_turn_deg', 'turn_error_deg',
    'max_error_m', 'feature_median', 'coverage_pct', 'speed_actual_mps',
    'gt_closure_m', 'vio_closure_m', 'p95_error_m', 'max_gt_radius_m', 'max_vio_radius_m',
    'horizontal_rmse_m', 'vertical_rmse_m', 'max_gap_s', 'max_lateral_m',
    'drift_pct', 'max_relative_yaw_deg', 'speed_set_mps', 'vio_turn_deg', 'feature_frames',
)
INK, MUTED, TEAL, ORANGE = '#132e48', '#486279', '#00796f', '#cb550a'


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def read_trials(root):
    trials = []
    for path in sorted(root.glob('*/metrics.json')):
        row = json.loads(path.read_text(encoding='utf-8'))
        case = row.get('case')
        if not case:
            raise ValueError(f'{path} 缺少 case')
        row['trial_dir'] = path.parent.name
        row['case_zh'] = CASES.get(case, case)
        row['valid'] = row.get('valid') is True
        for key in METRICS:
            if not finite(row.get(key)):
                row[key] = None
        trials.append(row)
    if not trials:
        raise ValueError(f'未找到 {root}/*/metrics.json')
    order = {key: i for i, key in enumerate(CASES)}
    return sorted(trials, key=lambda r: (order.get(r['case'], len(order)),
                                          r['case'], r.get('repeat') or 0))


def summarize(trials):
    """Weight repeats equally. Null metrics never contribute to that metric's count."""
    rows = []
    for case in dict.fromkeys(r['case'] for r in trials):
        group = [r for r in trials if r['case'] == case]
        valid = [r for r in group if r['valid']]
        row = dict(case=case, case_zh=group[0]['case_zh'], total=len(group),
                   valid=len(valid), failed=len(group) - len(valid),
                   sustained_5m_count=sum(bool(r.get('sustained_5m')) for r in valid))
        for key in METRICS:
            values = [r[key] for r in valid if r[key] is not None]
            row[key + '_n'] = len(values)
            row[key + '_mean'] = mean(values) if values else None
            row[key + '_std'] = stdev(values) if len(values) > 1 else None
        rows.append(row)
    return rows


def write_csv(path, rows, first=()):
    fields = list(dict.fromkeys([*first, *(k for row in rows for k in row)]))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                             for k, v in r.items()})


def number(v):
    if 0 < abs(v) < .01:
        return f'{v:.2g}'
    return f'{v:.2f}' if abs(v) < 100 else f'{v:.1f}' if abs(v)<1000 else f'{v:.1e}'


def display(row, key, scale):
    avg, sd = row[key + '_mean'], row[key + '_std']
    if avg is None:
        return '—'
    text = number(avg * scale)
    return text if sd is None else text + ' ± ' + number(sd * scale)


def overview(root, trials, summary):
    n = len(summary)
    height = 3.3 + max(n, 3) * .60
    fig = plt.figure(figsize=(16, height))
    title = 'Go2 视觉惯性里程计   /   重复实验'
    fig.text(.035, 1 - .51/height, title, fontsize=21, weight='bold', color=INK)
    counts = f"{len(summary)} 个实验分组     有效采集 {sum(t['valid'] for t in trials)} / {len(trials)} 次"
    fig.text(.965, 1 - .49/height, counts, ha='right', color=TEAL, fontsize=13)
    fig.text(.035, 1 - .95/height, 'OpenVINS 与 Gazebo 机身真值对比，首帧对齐平移和航向，尺度固定。',
             color=MUTED, fontsize=12)
    top, bottom = 1 - 1.95/height, 1.35/height
    table = fig.add_axes([.035, bottom, .688, top - bottom])
    dots = fig.add_axes([.75, bottom, .215, top - bottom])
    table.set_xlim(0, 1)
    table.axis('off')
    for ax in (table, dots):
        ax.set_ylim(n - .5, -.5)
        for i in range(0, n, 2):
            ax.axhspan(i-.5, i+.5, color='#f1f6fa', zorder=-3)
    columns = [
        (.012, '测试条件', None, 1), (.177, '采集 / 总数', None, 1),
        (.300, 'ATE (cm)', 'ate_rmse_m', 100), (.456, '终点误差 (cm)', 'endpoint_error_m', 100),
        (.612, '1 s 平移 (cm)', 'rpe_1s_rmse_m', 100),
        (.769, '1 s 旋转 (°)', 'rpe_1s_rmse_deg', 1),
        (.923, '航向 (°)', 'yaw_rmse_deg', 1),
    ]
    for j, (x, heading, key, scale) in enumerate(columns):
        ha = 'left' if j == 0 else 'center'
        table.text(x, -.84, heading, color=MUTED, fontsize=11, ha=ha, va='center', weight='bold')
        for i, row in enumerate(summary):
            text = row['case_zh'] if j == 0 else f"{row['valid']} / {row['total']}"
            if key:
                text = display(row, key, scale)
            color = TEAL if j == 2 else ORANGE if j == 1 and row['failed'] else INK
            table.text(x, i, text, ha=ha, va='center', color=color, fontsize=10.5)
    dots.text(0, -.84, transform=dots.get_yaxis_transform(), s= '每次 ATE (cm，对数轴)', color=MUTED, fontsize=11, va='center', weight='bold')
    for i, row in enumerate(summary):
        vals = [t['ate_rmse_m'] * 100 for t in trials
                if t['case'] == row['case'] and t['valid'] and t['ate_rmse_m'] is not None]
        if vals:
            y = i + np.linspace(-.17, .17, len(vals)) if len(vals) > 1 else [i]
            dots.scatter(vals, y, s=32, c=TEAL, edgecolors='white', lw=.7, zorder=4)
    dots.set_yticks([])
    dots.spines[:].set_visible(False)
    dots.set_xscale('log')

    dots.tick_params(colors=MUTED, labelsize=10, length=0)
    dots.grid(axis='x', color='#dce5eb', lw=.8)
    fig.text(.035, .66/height,
             '有效指完成路线和数据采集，包含定位发散。数值为均值 ± 样本标准差，各次等权。',
             fontsize=11, color=MUTED)
    fig.text(.035, .31/height,
             'ATE 为三维位置误差的均方根。1 s 平移和旋转为相对位姿误差的均方根，航向为角度误差的均方根。',
             fontsize=11, color=MUTED)
    fig.savefig(root / 'overview.png', dpi=160)
    plt.close(fig)


def representative(root, runs):
    """Prefer the available valid run closest to the condition's median ATE."""
    good = [r for r in runs if r['valid'] and r['ate_rmse_m'] is not None]
    if not good:
        return None
    mid = median(r['ate_rmse_m'] for r in good)
    for run in sorted(good, key=lambda r: abs(r['ate_rmse_m'] - mid)):
        folder = root / run['trial_dir']
        try:
            paths = [np.loadtxt(folder / f'{name}.tum', usecols=(1, 2), ndmin=2)
                     for name in ('truth', 'vio_aligned')]
        except (OSError, ValueError):
            continue
        if all(len(path) >= 2 and np.isfinite(path).all() for path in paths):
            return run, paths
    return None


def trajectories(root, trials, summary):
    nr = math.ceil(len(summary) / 3)
    height = 2.1 + nr * 4.2
    fig, axes = plt.subplots(nr, 3, figsize=(15, height), squeeze=False)
    fig.subplots_adjust(left=.065, right=.975, bottom=.8/height, top=1-1.8/height,
                        wspace=.25, hspace=.45)
    fig.text(.043, 1-.54/height, '机身轨迹   /   水平投影', fontsize=21, color=INK, weight='bold')
    fig.text(.043, 1-.98/height, '各组展示 ATE 最接近组内中位数且轨迹完整的有效重复。横纵坐标等比例，单位为米。',
             color=MUTED, fontsize=12)
    fig.legend(handles=[Line2D([], [], color=INK, lw=3, label='Gazebo 真值'),
                        Line2D([], [], color=ORANGE, lw=2, label='OpenVINS'),
                        Line2D([], [], color=TEAL, marker='o', lw=0, label='起点')],
               ncol=3, loc='center right', bbox_to_anchor=(.985, 1-.48/height),
               frameon=False, fontsize=12)
    for i, ax in enumerate(axes.flat):
        if i >= len(summary):
            ax.axis('off')
            continue
        row = summary[i]
        sample = representative(root, [t for t in trials if t['case'] == row['case']])
        ax.set_title(row['case_zh'], loc='left', fontsize=13, weight='bold', color=INK, pad=10)
        if sample is None:
            ax.text(.5, .5, '无可用的有效轨迹', ha='center', va='center', color=MUTED)
            ax.axis('off')
            continue
        run, (gt, vio) = sample
        info = f"第 {run.get('repeat', '—')} 次    ATE {number(run['ate_rmse_m'] * 100)} cm"
        ax.set_title(info, loc='right', color=MUTED, fontsize=10, pad=10)
        ax.plot(*gt.T, color=INK, lw=3.4)
        ax.plot(*vio.T, color=ORANGE, lw=1.55)
        ax.scatter(*gt[0], color=TEAL, s=40, edgecolors='white', zorder=4)
        ax.set_aspect('equal', adjustable='datalim')
        ax.set_xlabel('X (m)', color=MUTED)
        ax.set_ylabel('Y (m)', color=MUTED)
        ax.grid(color='#dae6ef', lw=.7)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=MUTED, labelsize=9)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(nbins=5))
    fig.savefig(root / 'trajectories.png', dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root
    trials = read_trials(root)
    summary = summarize(trials)
    write_csv(root / 'trials.csv', trials, ('case', 'case_zh', 'repeat', 'valid', 'reason',
                                           'trial_dir', *METRICS))
    write_csv(root / 'summary.csv', summary)
    plt.rcParams.update({'font.family': ['Noto Sans CJK SC', 'Noto Sans CJK JP',
                                         'WenQuanYi Zen Hei', 'DejaVu Sans'],
                         'axes.unicode_minus': False})
    overview(root, trials, summary)
    trajectories(root, trials, summary)
    print(f"{len(summary)} 个条件，{len(trials)} 次实验，输出位于 {root.resolve()}")


if __name__ == '__main__':
    main()
