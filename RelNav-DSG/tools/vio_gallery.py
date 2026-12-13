"""Create a self-contained, offline HTML comparison of each recorded trajectory."""
import base64
import html
import io
from pathlib import Path
import subprocess
import argparse
from vio_suite_report import read_trials, plt, np, INK, ORANGE, MUTED, TEAL


def png(fig):
    stream = io.BytesIO()
    fig.savefig(stream, dpi=115, format='png')
    plt.close(fig)
    return base64.b64encode(stream.getvalue()).decode()


def detail(folder, run):
    name = html.escape(folder.name)
    if not run['valid'] or not (folder / 'errors.csv').exists():
        return f'<p>{name} · {html.escape(run["reason"])}</p>'
    errors = np.loadtxt(folder / 'errors.csv', delimiter=',', skiprows=1)
    gt = np.loadtxt(folder / 'truth.tum')
    vio = np.loadtxt(folder / 'vio_aligned.tum')
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), constrained_layout=True)
    xy, pos, yaw = axes
    xy.plot(gt[:,1], gt[:,2], color=INK, lw=3, label='Gazebo 真值')
    xy.plot(vio[:,1], vio[:,2], color=ORANGE, lw=1.5, label='VIO')
    xy.scatter(gt[0,1], gt[0,2], color=TEAL, s=22, zorder=5)
    xy.set_aspect('equal', adjustable='datalim')
    xy.legend(fontsize=8, frameon=False)
    xy.set(xlabel='X (m)', ylabel='Y (m)', title='水平轨迹')
    pos.plot(errors[:,0],errors[:,4],color=TEAL)
    pos.set(xlabel='时间 (s)', ylabel='误差 (m)', title='三维位置误差')
    yaw.plot(errors[:,0],errors[:,5],color=ORANGE)
    yaw.set(xlabel='时间 (s)', ylabel='误差 (°)', title='累积航向差')
    for ax in axes:
        ax.grid(alpha=.2)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,colors=MUTED,labelsize=8)
    flag = ' · 误差持续超过 5 m' if run['sustained_5m'] else ''
    title = f"{run['case_zh']} · 第 {run['repeat']} 次"
    details = (f"时长 {run['duration_s']:.2f} s　同步 {run['samples']} 对　"
               f"终点偏差 {run['endpoint_error_m']:.4f} m　航向 RMSE {run['yaw_rmse_deg']:.3f}°")
    return (f'<details><summary>{title}　<span>ATE {run["ate_rmse_m"]:.4f} m{flag}</span></summary>'
            f'<p>{details}</p><img loading="lazy" alt="{name}" src="data:image/png;base64,{png(fig)}"></details>')


STYLE = """<style>
body{max-width:1160px;margin:auto;padding:3vw 5vw 7vw;font:16px/1.78 "Noto Sans CJK JP","Microsoft YaHei",sans-serif;color:#20384e;background:white}
h1{font-size:clamp(26px,4vw,42px);letter-spacing:-.03em;margin-bottom:.25em;line-height:1.35}
h2{margin-top:2em;border-top:2px solid #d2e5e7;padding-top:.6em;color:#123350}
h3,strong,summary span{color:#00736b} p{max-width:95ch} a{color:#135d91}
pre,blockquote{margin:1em 0;padding:1em 1.5em;background:#eff7f7;border-left:4px solid #008578;overflow:auto}
code{font-size:.92em}img{max-width:100%;height:auto}figure{margin:1em 0}
table{width:100%;border-collapse:collapse;font-size:14px;text-align:right;display:block;overflow:auto}
th,td{white-space:nowrap;padding:.45em .8em;border-bottom:1px solid #d7e0e6}
tr:nth-child(even){background:#f2f6f8}th{color:white;background:#183851}td:first-child,th:first-child{text-align:left}
details{border-bottom:1px solid #d2e5e7;padding:.65em}
summary{cursor:pointer;font-weight:600}summary span{font-size:.9em;font-weight:400}
@media print{details:not([open]){display:none}figure,table,details{break-inside:avoid}body{font-size:11pt;padding:0}h2,h3{break-after:avoid}table{font-size:9pt}}
</style>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False})
    runs = read_trials(root)
    body = subprocess.check_output(['pandoc','--from=gfm','--to=html5','README.md'],
                                   cwd=root,text=True)
    for image in root.glob('*.png'):
        data = base64.b64encode(image.read_bytes()).decode()
        body = body.replace(f'src="{image.name}"',f'src="data:image/png;base64,{data}"')
    with (root/'report.html').open('w') as out:
        out.write('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Go2 · VIO 仿真实验报告</title>')
        out.write(STYLE+'<body>'+body)
        out.write('<h2>逐次实验图册</h2><p>点击展开轨迹、位置误差和连续航向差。各图按该次数据独立缩放。</p>')
        for run in runs:
            out.write(detail(root / run['trial_dir'], run))
        out.write('</body></html>')


if __name__=='__main__':
    main()
