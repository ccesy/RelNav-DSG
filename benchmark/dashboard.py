"""Generate a single-file experiment viewer with all plotted measurements embedded."""
import argparse
from score import ROOT, SLAM, CASES, csv, json, np
from pathlib import Path

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--slam',action='store_true',help='render the paired frontend / SLAM run')
slam=parser.parse_args().slam
OUT=SLAM if slam else ROOT/'results'

def read(name):
    with (OUT/f'{name}.csv').open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
data={}
results=read('metrics' if slam else 'odometry')
guide_name='guide/guidenav' if slam else 'guidenav'
matches=read(guide_name)
names=['静止 60 秒','走廊直线 10 米','原地旋转 360°','矩形往返','长走廊 51 米','低纹理 10 米','速度 0.20 m/s','速度 0.35 m/s','速度 0.60 m/s']
for c,name in zip(CASES,names):
    q=[r for r in read('inputs') if r['case']==c]
    if not q:continue
    metrics=[r for r in results if r['case']==c]
    guide=[r for r in matches if r['case']==c]
    lines={}
    for r in metrics:
        stage='-'+r['stage'] if slam else ''
        f=OUT/'tracks'/f"{c}-{r['method']}{stage}.csv"
        if f.exists():
            a=np.loadtxt(f,delimiter=',',skiprows=1,ndmin=2)
            lines[r['method']+stage]=np.round(a[:,[0,7,8]],6).tolist()
    data[c]=dict(title=name,q=q[0],m=metrics,g=guide[0] if guide else None,l=lines)
live=read('live')[0] if (OUT/'live.csv').exists() else None
text=Path(__file__).with_name('viewer.html.in').read_text()
text=text.replace('%%DATA%%',json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False))
text=text.replace('%%LIVE%%',json.dumps(live,allow_nan=False))
text=text.replace('%%TITLE%%','Go2 前端与完整 SLAM 对比 · 640×480 · 30 fps' if slam else 'Go2 定位与路线复走')
text=text.replace('%%DATE%%','2026.12.14' if slam else '2026.12.13')
text=text.replace('%%SLAM%%',json.dumps(slam))
(OUT/('Go2完整SLAM对比.html' if slam else 'Go2对比实验.html')).write_text(text)
