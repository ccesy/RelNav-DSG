"""Teach–repeat correspondence metrics. No metric pose is inferred from the unit direction."""
from score import ROOT, OUT, CASES, np, _sample, degrees, csv, load_case, write_csv, json

def positions(gt,stamps):
    mask,p=_sample(gt,np.round(np.array(stamps),9))
    assert mask.all()
    return p

def match_quality(case):
    d,meta,t,g=load_case(case)
    td,tm,tt,tg=load_case(case,2)
    path=ROOT/'guide'/case
    with (path/'matches.csv').open() as f:rows=[r for r in csv.DictReader(f) if r['status']!='warmup']
    successes=[r for r in rows if r['status'] in ('ok','goal')]
    if not successes:
        (OUT/'tracks'/f'{case}-GuideNav.csv').write_text('t_s,distance_m,match_yaw_deg\n')
        return dict(case=case,n=len(rows),matched=0,subgoals=0,subgoal_pct=0 if rows else None,
                    median_m=None,p95_m=None,max_m=None,yaw_med_deg=None,yaw_p95_deg=None,
                    goal=0,at_goal_remaining_s=None,goal_to_last_teach_image_m=None,
                    goal_to_test_finish_m=None,last_test_s=None,duration_s=meta['finish']-meta['start'],
                    p95_ms=None if case=='static' or not rows else np.percentile([float(r['latency_ms']) for r in rows],95))
    matched=positions(g,[t[int(r['test_idx'])] for r in successes])
    nodes=positions(tg,[tt[int(r['teach_idx'])] for r in successes])
    # Both simulations share a map frame. This quantifies matched PLACE, not a global pose estimate.
    err=np.linalg.norm(nodes[:,1:3]-matched[:,1:3],axis=1)
    angle=abs((degrees(nodes)-degrees(matched)+180)%360-180)
    goal=(successes[-1]['status']=='goal')
    last=matched[-1]
    target=positions(g,[meta['finish']])[0]
    final_idx=int(np.loadtxt(path/'teach_indices.txt',dtype=int,ndmin=1)[-1])
    taught=positions(tg,[tt[final_idx]])[0]
    sub=sum(r['pose_status']=='ok' for r in rows)
    matchlist=[]
    for r,e,a in zip(successes,err,angle):
        matchlist.append(dict(t_s=t[int(r['test_idx'])]-meta['start'],distance_m=e,match_yaw_deg=a,**r))
    write_csv(OUT/'tracks'/f'{case}-GuideNav.csv',matchlist)
    return dict(case=case,n=len(rows),matched=len(successes),subgoals=sub,subgoal_pct=100*sub/len(rows),
                median_m=np.median(err),p95_m=np.percentile(err,95),max_m=max(err),
                yaw_med_deg=np.median(angle),yaw_p95_deg=np.percentile(angle,95),
                goal=int(goal),at_goal_remaining_s=meta['stop']-last[0] if goal else None,
                goal_to_last_teach_image_m=np.linalg.norm(last[1:3]-taught[1:3]) if goal else None,
                goal_to_test_finish_m=np.linalg.norm(last[1:3]-target[1:3]) if goal else None,
                last_test_s=last[0]-meta['start'],duration_s=meta['finish']-meta['start'],
                p95_ms=None if case=='static' else np.percentile([float(r['latency_ms']) for r in rows],95))

def live_report():
    p=ROOT/'live'
    if not (p/'run.json').is_file():return
    gt=np.loadtxt(p/'raw_gt.txt')
    rows=json.loads((p/'commands.json').read_text())
    teach=load_case('straight',2)
    stop=positions(teach[-1],[teach[1]['stop']])[0]
    moving=[r for r in rows if r['status']!='warmup']
    if not moving:return
    begin=positions(gt,[moving[0]['t']])[0]
    delta=degrees(np.vstack((stop,gt[-1])))
    r=dict(teach_end_yaw_error_deg=abs(delta[1]-delta[0]),reason=json.loads((p/'run.json').read_text())['reason'],steps=len(moving),
           valid_direction=sum(x['pose_status']=='ok' for x in moving if 'pose_status' in x),
           duration_s=moving[-1]['t']-moving[0]['t'],dx_m=gt[-1,1]-begin[1],
           max_cross_track_m=max(abs(gt[:,2])),teach_end_error_m=np.linalg.norm(gt[-1,1:3]-stop[1:3]),
           mean_command_mps=np.mean([x.get('v',0) for x in moving]))
    write_csv(OUT/'live.csv',[r])
    print('live',r)

if __name__=='__main__':
    (OUT/'tracks').mkdir(exist_ok=True,parents=True)
    records=[match_quality(c) for c in CASES if (ROOT/'guide'/c/'matches.csv').is_file()]
    write_csv(OUT/'guidenav.csv',records)
    live_report()
