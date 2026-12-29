"""独立 HTML 视图。将真实路线、渲染误差和 PCT 端点对应到同一份重建几何。"""
from pathlib import Path
import csv,json,sys
import numpy as np


def data(root):
    output=[]
    with (root/'pct_segments.csv').open() as f:
        pct=list(csv.DictReader(f))
    for name,title in [('apartment_1','公寓'),('van-gogh-room','梵高房间'),('skokloster-castle','城堡')]:
        d=root/name
        # 俯视背景只绘制 PLY 顶点，不对稀疏区域填洞。
        with (d/'mesh.ply').open() as fp:
            for line in fp:
                if line.startswith('element vertex '):
                    count=int(line.split()[-1])
                if line.strip()=='end_header':
                    break
            pts=np.loadtxt(fp,max_rows=count,usecols=(0,1,2))
        one,two=[np.loadtxt(d/f'{i}_raw_gt.txt') for i in [1,2]]
        origin=one[0,1:3]
        with (d/(name+'.holdout.csv')).open() as f:
            sample=list(csv.DictReader(f))
        test=[]
        for row in sample:
            x=two[int(row['frame'])]
            test.append([*(x[1:3]-origin),2*np.arctan2(x[6],x[7]),x[0],
                         *[float(row[k]) for k in ('within_5cm','within_10cm','coverage','mae_m')]])
        opt=np.loadtxt(d/'pgo.tum')
        nodes=[[int(r['route']),float(r['x0']),float(r['y0']),int(r['start_supported']),int(r['start_center_only'])]
               for r in pct if r['scene']==name]
        output.append(dict(title=title,pts=np.round(pts,3).tolist(),train=(one[::5,1:3]-origin).round(4).tolist(),
                       opt=opt[:,1:3].round(4).tolist(),test=np.round(test,5).tolist(),nodes=nodes))
    return output


page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>RI-4438 · 独立视角地图检查</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:24px;max-width:1180px;background:#f3f5f6;color:#17374b;font:15px/1.6 system-ui,sans-serif}
h1{font-size:26px;margin:6px 0 16px}select,button{background:white;border:1px solid #b7c7cf;color:inherit;padding:8px 14px;font:inherit;border-radius:6px}
header,.row{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
main{display:grid;grid-template-columns:1.55fr 1fr;gap:22px;margin-top:12px}
section{padding:18px;background:white;border-radius:12px}canvas{width:100%;display:block}
small{color:#526a77}b{font-variant-numeric:tabular-nums}input{accent-color:#007d78}
label{display:block;margin:10px 0}#metric{font-size:38px;color:#007d78}
#bar{height:13px;border-radius:6px;overflow:hidden;background:#d7e1e4;display:flex;margin:14px 0 18px}
#bar i{display:block}#slider{width:100%;margin:16px 0}hr{border:0;border-top:1px solid #dfe7ea;margin:18px 0}
@media(max-width:750px){main{grid-template-columns:1fr}body{padding:10px}}
</style>
<header><div><small>RELNAV　/　RI-4438　·　HABITAT TEST SCENES</small><h1>沿第二条路线检查建图质量</h1></div>
<select id="scene" aria-label="测试场景"><option>公寓</option><option>梵高房间</option><option>城堡</option></select></header>
<main><section><canvas id="map" width="1000" height="800"></canvas>
<small>灰色为地图顶点，深蓝为建图真值，虚线为估计轨迹。绿色为第二条路线，箭头指示当前视角。</small>
<label><input type="checkbox" id="nodes" checked> 显示第二条路线的 PCT 采样点</label>
<small>● 蓝色可用　● 红色仅中心点有支撑　× 红色中心点也不可用。机器人半径 0.36 米。</small></section>
<section><div class="row"><b id="pos"></b><button id="worst">定位到最差视角</button></div><hr>
<small>当前帧深度达标率</small><div class="row"><b id="metric"></b><select id="threshold"><option value="4">5 cm</option><option value="5">10 cm</option></select></div>
<div id="bar"><i style="background:#008b82"></i><i style="background:#efa340"></i></div>
<div class="row"><span>命中但超差</span><b id="bad"></b></div><div class="row"><span>未命中</span><b id="miss"></b></div>
<div class="row"><span>命中像素平均绝对误差</span><b id="mae"></b></div>
<hr><b>各视角达标率</b><canvas id="curve" width="700" height="180"></canvas><input id="slider" aria-label="相机时刻" type="range" min="0" value="0">
<small>拖动滑块浏览不同视角。每 5 帧抽一帧，每 4 像素采样。未命中计入失败。整条路线的汇总按有效像素数加权。</small></section></main>
<script>
const data=DATA, el=id=>document.getElementById(id), map=el("map"),c=map.getContext("2d"),a=el("curve").getContext("2d"),s=el("slider");
const pct=x=>(x*100).toFixed(1)+"%";
function draw(){
 const r=data[el("scene").selectedIndex],k=Number(el("threshold").value);s.max=r.test.length-1;
 const i=+s.value,p=r.test[i],xs=r.pts.map(v=>v[0]),ys=r.pts.map(v=>v[1]),l=Math.min(...xs),b=Math.min(...ys),
 w=Math.max(...xs)-l,h=Math.max(...ys)-b,scale=Math.min(900/w,700/h),X=x=>500+(x-l-w/2)*scale,Y=y=>400-(y-b-h/2)*scale;
 c.clearRect(0,0,1000,800);for(const [x,y,z] of r.pts){c.fillStyle=z>-.1?'#91a2ae':'#d3dde2';c.fillRect(X(x)-2,Y(y)-2,4,4)}
 function path(pts,color,dash=[]){c.beginPath();c.setLineDash(dash);c.lineWidth=4;c.strokeStyle=color;pts.forEach(([x,y])=>c.lineTo(X(x),Y(y)));c.closePath();c.stroke();c.setLineDash([])}
 path(r.train,'#17374b');path(r.opt,'#ea9339',[9,7]);path(r.test,'#008b82');
 if(el('nodes').checked) for(const [route,x,y,ok,center] of r.nodes){if(route!==2)continue;c.fillStyle=ok?'#2567bd':'#c94341';c.beginPath();c.arc(X(x),Y(y),9,0,7);c.fill();c.strokeStyle='white';c.lineWidth=2;c.stroke();if(!center){c.beginPath();c.moveTo(X(x)-4,Y(y)-4);c.lineTo(X(x)+4,Y(y)+4);c.moveTo(X(x)-4,Y(y)+4);c.lineTo(X(x)+4,Y(y)-4);c.stroke()}}
 c.save();c.translate(X(p[0]),Y(p[1]));c.rotate(-p[2]);c.fillStyle='#ffb00055';c.beginPath();c.moveTo(0,0);c.arc(0,0,90,-.76,.76);c.fill();c.fillStyle='#17374b';c.beginPath();c.moveTo(27,0);c.lineTo(-12,-14);c.lineTo(-6,0);c.lineTo(-12,14);c.closePath();c.fill();c.strokeStyle='white';c.lineWidth=2;c.stroke();c.restore();
 c.fillStyle='#17374b';c.fillRect(45,765,scale,4);c.font='22px sans-serif';c.fillText('1 m',45,750);
 el('pos').textContent=r.title+'　'+p[3].toFixed(2)+' s';el('metric').textContent=pct(p[k]);el('miss').textContent=pct(1-p[6]);el('bad').textContent=pct(p[6]-p[k]);el('mae').textContent=(p[7]*100).toFixed(1)+' cm';
 el('bar').children[0].style.width=pct(p[k]);el('bar').children[1].style.width=pct(p[6]-p[k]);
 a.clearRect(0,0,700,180);a.beginPath();r.test.forEach((v,j)=>a.lineTo(j*698/s.max,174-165*v[k]));a.strokeStyle='#008b82';a.lineWidth=4;a.stroke();a.fillStyle='#17374b';a.fillRect(698*i/s.max,6,3,169);
}
el('scene').onchange=()=>{s.value=0;draw()};el('threshold').onchange=el('nodes').onchange=s.oninput=draw;
el('worst').onclick=()=>{const r=data[el('scene').selectedIndex].test.map(p=>p[+el('threshold').value]);s.value=r.indexOf(Math.min(...r));draw()};draw();
</script></html>"""
dest=Path(sys.argv[1])
(dest/'viewer.html').write_text(page.replace('=DATA,','='+json.dumps(data(dest),separators=(',',':'),allow_nan=False)+','))
