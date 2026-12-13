"""Validate the published experiment set against the raw recordings and estimator outputs."""
from score import ROOT,OUT,CASES,METHODS,load_case,frames,assessment,np,json,csv
def read(path):
    with path.open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
rows=read(OUT/'odometry.csv')
assert len(rows)==len(CASES)*len(METHODS)==45
summary=read(OUT/'guidenav.csv')
assert len(summary)==9 and {r['case'] for r in summary}==set(CASES)
for c in CASES:
    d,m,t,g=load_case(c)
    teach,teach_m,tt,tg=load_case(c,2)
    assert (teach/'rgb.bin').stat().st_size==len(tt)*424*240*3
    assert m['capture']['max_skew']==0
    for key in ('rgb','left','right','depth'):
        k=m['capture']['calibration'][key]['k']
        np.testing.assert_allclose(np.array(k)[[0,4,2,5]],[223.40138656,223.40138656,212,120])
    a=frames(m,t,g)
    for name,pattern in METHODS.items():
        result=[r for r in rows if r['case']==c and r['method']==name]
        assert len(result)==1
        r=result[0]
        e=np.loadtxt(ROOT/pattern.format(c+'-1'))
        assert np.isfinite(e).all() and np.all(np.diff(e[:,0])>0)
        np.testing.assert_allclose(np.linalg.norm(e[:,4:],axis=1),1,atol=1e-5)
        if name!='OpenVINS':
            assert np.isin(e[:,0],t).all()
            assert int(r['valid'])==np.isin(a[:,0],e[:,0]).sum()
        assert (r['end_m']!='')==(r['both_ends']=='1')
        paired=np.loadtxt(OUT/'tracks'/f'{c}-{name}.csv',skiprows=1,delimiter=',',ndmin=2)
        delta=np.linalg.norm(paired[:,1:4]-paired[:,4:7],axis=1)
        assert len(delta)==int(r['valid'])
        np.testing.assert_allclose(float(r['ate_m']),np.sqrt(np.mean(delta**2)),atol=1e-6)
        if r['end_m']:np.testing.assert_allclose(float(r['end_m']),delta[-1],atol=1e-6)
    guide=read(ROOT/'guide'/c/'matches.csv')
    assert len(guide)-4==int(next(r['n'] for r in summary if r['case']==c))
    assert all(0<=int(r['test_idx'])<len(t) for r in guide)
    assert all(0<=int(r['teach_idx'])<len(tt) for r in guide if r['teach_idx'])
    assert c=='static' or not any(int(r.get('cache_hits',0)) for r in guide)
    print(c, 'OK')
assert read(OUT/'live.csv')[0]['reason']==json.loads((ROOT/'live/run.json').read_text())['reason']
print('PASS: 18 recordings, 45 odometry records, 9 GuideNav replays and 1 live test')
