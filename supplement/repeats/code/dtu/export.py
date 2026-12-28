"""Verify remote receipts and mesh identities, then export small anonymized records."""
import json, hashlib, zipfile, sys, datetime
from pathlib import Path
W=Path(__file__).resolve().parent
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def load(path):return json.loads(path.read_text())
def add(name,record):
    assert name not in archive.namelist()
    archive.writestr(name,json.dumps(record,indent=2,allow_nan=False)+'\n')
def panel(root,tag):
    plan=load(root/'plan.json')
    add(tag+'/plan.json',plan)
    panel={p['case']:p for p in plan['panel']}
    expected={(case,m,s) for case,p in panel.items() for s in plan['seeds'] for m in plan['arms'] if not(m=='complete' and int(p['expanded'])==3)}
    print(tag,'expected',len(expected))
    assert sha(root.parents[1]/'results/r18_development_20261217/manifest.json')==plan['base']
    cache={};traces={}
    for c,p in panel.items():
        src=root/'warm'/c
        if not (src/'graph.json').exists():continue
        g=load(src/'graph.json')
        assert sum(map(len,g['neighbors'].values()))==int(p['expanded'])*2 and not any(g['original'].values())
        cache[c]=sha(src/'chkpnt3000.pth')
        add(tag+'/graphs/'+c+'.json',dict(graph=g,checkpoint=cache[c],initialization=sha(root/'input'/c/'initialization.json'),views=[sha(f) for f in sorted(src.glob('view_*.npz'))]))
    packed=0
    for c,m,s in sorted(expected):
        name=m+'_s%d'%s
        path=root/'scores'/c/name
        st=path.with_suffix('.json')
        if not st.is_file() or load(st)['status']!='scored':continue
        state=load(st)
        f=path/'training_receipt.json'
        tr=load(f)
        assert sha(f)==state['train_sha256'] and tr['intervention_sha256']==sha(root/'arm.py')
        assert tr['cache_sha256']==state['cache']==cache[c] and tr['mode']==m and state['mode']==m
        assert tr['draws']==7000 and tr['iterations']==10000 and tr['seed_after_safe_state']==state['seed']==s
        assert tr['source_sha256']==sha(path/'draws.txt')
        trace=tr['source_sha256']
        if (c,s) not in traces:
            traces[c,s]=trace
            archive.writestr(tag+'/traces/'+c+'_s%d.txt'%s,(path/'draws.txt').read_bytes())
        assert traces[c,s]==trace
        assert (path/'train/ours_10000/fuse_post.ply').is_file() and sha(path/'train/ours_10000/fuse_post.ply')==state['mesh_sha256']
        assert sha(path/'visible_score.json')==state['score_sha256']
        assert state['visible']==load(path/'visible_score.json')['visible']
        assert state['raw']==load(path/'raw_score.json')['visible']
        if m!='native':
            assert tr['graph']==load(path/'used_graph.json')
            g=load(root/'warm'/c/'graph.json')['neighbors']
            if m=='complete':
                for v,a in g.items():a.extend(sorted(set(g)-set(a)-{v}))
            assert g==tr['graph']
        info={k:tr[k] for k in ('seed_after_safe_state','draws','source_sha256','training_seconds','peak_reserved_bytes','graph','intervention_sha256','gains','calibration_sha256','matcher_sha256','iterations') if k in tr}
        info.update(raw_score_sha256=sha(path/'raw_score.json'),raw_mesh_sha256=sha(path/'train/ours_10000/fuse.ply'))
        if tag=='rock':
            info['whole_object']=load(path/'visible_score.json')['whole_object']
            info['reference_sha256']=load(path/'visible_score.json')['reference_sha256']
        add(tag+'/runs/'+c+'_'+name+'.json',dict(**state,**info))
        packed+=1
    print(tag,'verified',packed,'traces',len(traces))
    return packed==len(expected)
def probes():
    n=0
    for path in sorted(W.glob('probe/*/posthoc.json')):
        c=path.parent.name
        add('profile/'+c+'.json',load(path))
        for f in sorted(path.parent.glob('*_s[12]/training_receipt.json')):
            q=load(f)
            assert q['probe_sha256']==sha(W/'probe.py') and sha(f.parent/'sampled_anchors.npy')==q['event_sha256']
            assert q['timing_steps']==400 and q['iterations']==4500
            q.pop('warmup');q.pop('sampled_routing',None)
            add('profile/'+c+'_'+f.parent.name+'.json',q)
            n+=1
    print('probe receipts',n)
    return n==12
if __name__=='__main__':
    with zipfile.ZipFile(W/'package.tmp','w',compression=zipfile.ZIP_DEFLATED) as archive:
        dtu=panel(W,'dtu')
        rock=panel(W.parent/'r20_rock_20261228','rock')
        perf=probes()
        add('validation.json',dict(dtu=dtu,rock=rock,profile=perf,verified_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    (W/'package.tmp').replace(W/'verified.zip')
    print(sha(W/'verified.zip'))
