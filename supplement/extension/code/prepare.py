"""Fixed pre-score panel. Work in a separate sibling of the R18 result folder."""
from pathlib import Path
import os,sys,json,shutil,hashlib
W=Path(__file__).resolve().parent
P=W.parents[1]
R=P/'results/r18_development_20261217'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
def write(p,obj):
    if p.exists():assert load(p)==obj,p
    else:p.write_text(json.dumps(obj,indent=2))
def key(n,t):return 'scan%03d'%n+''.join('_%02d'%v for v in t['views_rectified_one_based'])
if __name__=='__main__':
    m=load(R/'manifest.json')
    for p,h in m['versions'].items():assert sha(P/p)==h,p
    ts=P/'results/r15_continuation/test_reference_candidates/triplets.json'
    new=[]
    for s in load(ts)['scenes']:
        n=s['scan']
        if n not in [37,40,55]:continue
        for level in ['low','high']:
            for rank,t in enumerate(s[level],1):
                case=key(n,t)
                src=P/'data/dpgs_r16_inputs/test'/case
                f=src/'initialization.json'
                if not f.exists() or load(f)['points']<12: continue
                dest=W/'input'/case
                if not dest.exists():
                    dest.mkdir(parents=True)
                    for fn in ('images','sparse','dense','initialization.json'):
                        if (src/fn).is_dir():shutil.copytree(src/fn,dest/fn)
                        else:shutil.copy2(src/fn,dest/fn)
                new.append(dict(case=case,level=level,scan=n,rank=rank,overlap=t['jaccard_mean'],points=load(f)['points'],sha256=sha(f)))
                break
    assert len(new)==6
    adj=load(R/'adjacency.json')
    empty=sorted(c for c in m['cases'] if not any(adj[c]['original'].values()))
    delta=sorted(c for c in m['cases'] if sum(map(len,adj[c]['neighbors'].values()))<6)
    assert len(empty)==3 and len(delta)==16
    plan=dict(panel=new,protocol='First three registered objects after excluding scan 24 used in engineering, first initialized (>=12 sparse points) in each low/high list in recorded order. Fixed R18 settings. Mean paired CD20 reduction, recall and precision, F1 at 1mm. Keep all errors. Small out-of-development replication, not a benchmark.',dev_empty=empty,dev_changed_by_all=delta,source=sha(ts),base=sha(R/'manifest.json'),arms=['native','graph_native','graph_corr'],empty_arms=['complete','no_ncc','no_propagation'],seeds='upstream safe_state=0 for main continuations; independent source RNG only in explicit repeats')
    write(W/'plan.json',plan)
    print(new,empty)
