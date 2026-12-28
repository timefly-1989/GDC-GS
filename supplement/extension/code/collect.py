"""Check matrices against split plans. Include only scored records, no performance filtering."""
from prepare import *
from follow import schedule
from collections import Counter
import glob,zipfile,csv,io
strict='final' in sys.argv
k=load(W/'plan.json')
jobs=[(c,m,0) for c in k['dev_empty'] for m in k['empty_arms']]+[(p['case'],m,0) for p in k['panel'] for m in k['arms']]+schedule()
jobs[36:36]=[(x['case'],m,0) for m in k['arms'] for x in load(W/'middle_plan.json')['panel']]
assert len(jobs)==len(set(jobs))==88
a=load(R/'adjacency.json')
for f in (W/'warm').glob('*/graph.json'):a[f.parent.name]=load(f)
status=Counter();rows=[]
with zipfile.ZipFile(W/'r19_records.zip','w',zipfile.ZIP_DEFLATED) as z:
    for c,m,s in jobs:
        name=m+('_s%d'%s if s else '')
        out=W/'scores'/c/name
        path=out.with_suffix('.json')
        if not path.exists():status['pending']+=1;continue
        st=load(path);status[st['status']]+=1
        if st['status']!='scored':
            if st['status']=='failed':print('ERROR',path,st['message'])
            continue
        a0=a[c]['original'];g=a[c]['neighbors']
        rec=load(out/'training_receipt.json')
        assert rec['mode']==m and rec['seed_after_safe_state']==s and rec['iterations']==10000
        assert rec['cache_sha256']==st['cache']
        assert rec.get('totals',{}).get('limit_violations',0)==0
        v=load(out/'visible_score.json');r=load(out/'raw_score.json')
        assert v['visible']==st['visible'] and r['visible']==st['raw']
        assert v['mesh_available'] and r['mesh_available'] and v['scan']==int(c[4:7])
        assert st['score_sha256']==sha(out/'visible_score.json') and st['train_sha256']==sha(out/'training_receipt.json')
        assert rec['intervention_sha256']==sha(W/('arm_ctrl.py' if m=='no_propagation' else 'arm.py' if (c,m,s) in jobs[:27] else 'arm_more.py'))
        if strict:
            assert st['mesh_sha256']==sha(out/'train/ours_10000/fuse_post.ply')
        if m=='native':used=a0
        else:
            used=load(out/'used_graph.json')
            if m=='complete':assert all(len(x)==2 for x in used.values())
            elif m=='count':assert sum(map(len,used.values()))==sum(map(len,g.values()))+2
            else:assert used==g
        if m in ['graph_corr','half_plus']:assert rec['gains']==([1,1] if m=='graph_corr' else [.5,.5])
        edges=lambda g:sum(map(len,g.values()))//2
        row=dict(case=c,scene=int(c[4:7]),mode=m,seed=s,original_edges=edges(a0),used_edges=edges(used),**v['visible'],raw_cd20_mm=r['visible']['cd20_mm'],raw_recall_1mm=r['visible']['recall_1mm'],propagation_calls=st['calls'],available=st['n'].get('available'),corrected=st['n'].get('corrected'),changed_sign=st['n'].get('gradient_sign_changed'),mesh_sha256=st['mesh_sha256'],score_sha256=st['score_sha256'],training_sha256=st['train_sha256'],warm_sha256=st['cache'])
        rows.append(row)
        for f in [path,out/'visible_score.json',out/'raw_score.json',out/'training_receipt.json',out/'used_graph.json']:
            if f.exists():z.write(f,str(f.relative_to(W)))
    print(status)
    if strict:assert len(rows)==88
    if rows:
        buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows);z.writestr('r19_scores.csv',buf.getvalue())
    for path in (W/'warm').glob('*/graph.json'):z.write(path,str(path.relative_to(W)))
    for name in ['middle_plan.json','plan.json','stress_plan.json','follow_plan.json','all_screen.csv','all_screen_details.json','all_screen_excluded.csv','replay_dev.csv','replay_extra.csv']:
        z.write(W/name,name)
    z.writestr('jobs.json',json.dumps(jobs))
print('size', (W/'r19_records.zip').stat().st_size)