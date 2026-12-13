"""Generate a single-file experiment viewer with all plotted measurements embedded."""
from score import OUT, CASES, METHODS, csv, json, np
from pathlib import Path

def read(name):
    with (OUT/f'{name}.csv').open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
data={}
names=['静止 60 秒','走廊直线 10 米','原地旋转 360°','矩形往返','长走廊 51 米','低纹理 10 米','速度 0.20 m/s','速度 0.35 m/s','速度 0.60 m/s']
for c,name in zip(CASES,names):
    q=[r for r in read('inputs') if r['case']==c]
    if not q:continue
    metrics=[r for r in read('odometry') if r['case']==c]
    guide=[r for r in read('guidenav') if r['case']==c]
    lines={}
    for r in metrics:
        f=OUT/'tracks'/f"{c}-{r['method']}.csv"
        if f.exists():
            a=np.loadtxt(f,delimiter=',',skiprows=1,ndmin=2)
            lines[r['method']]=np.round(a[:,[0,7,8]],6).tolist()
    data[c]=dict(title=name,q=q[0],m=metrics,g=guide[0] if guide else None,l=lines)
live=read('live')[0] if (OUT/'live.csv').exists() else None
text=Path(__file__).with_name('viewer.html.in').read_text()
text=text.replace('%%DATA%%',json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False))
text=text.replace('%%LIVE%%',json.dumps(live,allow_nan=False))
(OUT/'Go2对比实验.html').write_text(text)
