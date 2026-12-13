"""Diagnostics for the Go2 VIO benchmark. Run after score_vio_suite.py."""
import argparse
from pathlib import Path
from vio_suite_report import read_trials, plt, np, TEAL, INK, ORANGE, MUTED

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('root', type=Path)
root = parser.parse_args().root
plt.rcParams.update({'font.family':'Noto Sans CJK JP', 'axes.unicode_minus':False})
trials = read_trials(root)
colors=[TEAL,ORANGE,'#4967ad','#8d3674','#627b32']

def group(case):
    return [t for t in trials if t['case']==case and t['valid']]


def style(ax):
    ax.grid(color='#d6dfe6',alpha=.55)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=MUTED,length=0)


fig, axes=plt.subplots(2,2,figsize=(12,7.3),constrained_layout=True)
for column,case in enumerate(['straight','texture']):
    runs=group(case)
    cam=axes[0,column]
    if not runs:
        cam.set_title('无有效数据')
        cam.axis('off')
        axes[1,column].axis('off')
        continue
    snapshot=root/runs[0]['trial_dir']/'camera_35.png'
    if snapshot.is_file():
        cam.imshow(plt.imread(snapshot),cmap='gray',vmin=0,vmax=1)
    else:
        cam.text(.5,.5,'无相机截图',ha='center')
    cam.axis('off')
    title='主走廊' if column==0 else '重复门洞服务走廊'
    cam.set_title(f"{title}   /   FAST 角点中位数均值 {np.mean([r['feature_median'] for r in runs if r['feature_median'] is not None]):.1f}",loc='left',color=INK,fontsize=14)
    ax=axes[1,column]
    for j,r in enumerate(runs):
        color=colors[j%len(colors)]
        folder=root / r['trial_dir']
        a=np.loadtxt(folder/'truth.tum')
        e=np.loadtxt(folder/'errors.csv',delimiter=',',skiprows=1)
        ax.plot(a[:,1]-a[0,1],e[:,4],color=color,lw=2,label=f"第 {r['repeat']} 次")
    ax.set(xlabel='沿走廊前进距离 (m)',ylabel='位置误差 (m)',xlim=(0,10))
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False,loc='upper left')
    style(ax)
fig.savefig(root/'corridors.png',dpi=140)
plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(12.5,4.4),constrained_layout=True)
for i,r in enumerate(group('long')):
    folder=root/r['trial_dir']
    e=np.loadtxt(folder/'errors.csv',delimiter=',',skiprows=1)
    a=np.loadtxt(folder/'truth.tum')
    x=a[:,1]-a[0,1]
    name=f"第 {r['repeat']} 次"
    axes[0].semilogy(x[1:],np.maximum(e[1:,4],.001),lw=1.8,label=name,color=colors[i%len(colors)])
    axes[1].plot(x,e[:,5],lw=1.8,label=name,color=colors[i%len(colors)])
axes[0].axhline(5,ls='--',lw=1.1,color=MUTED)
axes[0].set_ylabel('位置误差 (m，对数轴)')
axes[1].set_ylabel('连续航向差 (°)')
for ax,title in zip(axes,['位置误差随距离变化','航向误差随距离变化']):
    ax.set(xlabel='沿走廊前进距离 (m)',xlim=(0,51.2))
    ax.set_title(title,loc='left',color=INK,fontsize=14)
    style(ax)
axes[0].legend(frameon=False,ncol=2,loc='lower right')
fig.savefig(root/'long.png',dpi=140)
plt.close(fig)
