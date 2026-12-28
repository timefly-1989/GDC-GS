"""Derived tables from raw scores. Python 3.10+, standard library. Run from any directory."""
import json,csv,itertools,random,statistics,collections,math
from pathlib import Path
p=Path(__file__).resolve().parent
mean=statistics.mean
def read(name):return list(csv.DictReader((p/name).open(encoding='utf-8-sig')))
def save(name,data):
    with (p/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def by(rows,key):
    a=collections.defaultdict(list)
    for x in rows:a[key(x)].append(x)
    return {k:a[k] for k in sorted(a)}
def pct(xs,u):
    a=u*(len(xs)-1); i=int(a)
    return xs[i]+(xs[min(len(xs)-1,i+1)]-xs[i])*(a-i)
def boot(d):
    rng=random.Random(20261217); n=len(d)
    samples=sorted(sum(d[rng.randrange(n)] for _ in range(n))/n for _ in range(10000))
    return pct(samples,.025),pct(samples,.975)
d0=[x for x in read('../triplet_scores.csv') if x['arm_type'] in ('main','external')]
assert len(d0)==168
metrics=['cd20_mm','precision_1mm','recall_1mm','fscore_1mm','single_view_recall_1mm','raw_cd20_mm']
def s(x):return int(x[4:7])
def avg(r,k):return mean(float(x[k]) for x in r) if all(x.get(k) not in ('',None) for x in r) else None
def val(r,k):return (1 if k.endswith('_mm') else 100)*float(r[k])
def stat(r,k):
    z=avg(r,k)
    return z*(1 if k.endswith('_mm') else 100) if z!=None else ''
def group(row):
    o,e=int(row['original_edges']),int(row['expanded_edges'])
    return 'empty' if not o else 'added' if e>o else 'unchanged'
old={(x['triplet'],x['method']):x for x in d0}
dev=sorted({c for c,m in old})
assert len(dev)==24
summary=[];pairs=[]
def compare(tag,ds,methods,weight='case'):
    keys=list(ds.keys())
    def weight_mean(rows,k):
        if weight=='case':return stat(rows,k)
        b=by(rows,lambda x:int(x['scene']))
        u=[stat(v,k) for v in b.values()]
        return mean(u) if '' not in u else ''
    for m in methods:
        rr=[v[m] for v in ds.values()]
        summary.append(dict(group=tag,method=m,n=len(rr),scenes=len(set(map(s,keys))),weight=weight,**{k:weight_mean(rr,k) for k in metrics}))
    for a,b in itertools.combinations(methods,2):
        for k in metrics[:4]:
            eff={c:(val(d[a],k)-val(d[b],k))*(-1 if k.endswith('_mm') else 1) for c,d in ds.items()}
            groupmeans=[mean(eff[c] for c in cs) for cs in by(keys,s).values()]
            lo,hi=boot(groupmeans) if len(groupmeans)>=5 and (weight=='scene' or len(groupmeans)==len(eff)) else ('','')
            pairs.append(dict(group=tag,method=a,reference=b,metric=k,unit='mm' if k.endswith('_mm') else 'pp',weight=weight,improvement=mean(groupmeans if weight=='scene' else list(eff.values())),scene_ci_low=lo,scene_ci_high=hi,wins=sum(x>0 for x in eff.values()),total=len(eff),scene_wins=sum(x>0 for x in groupmeans),scenes=len(groupmeans)))
ms=['graph_corr','graph_native','native','sparse2dgs','uforecon']
for tag in ['all','empty','added','unchanged','nonempty']+sorted(set(c[:7] for c in dev)):
    cs=[c for c in dev if tag in ['all',group(old[c,'native']),c[:7]] or (tag=='nonempty' and group(old[c,'native'])!='empty')]
    compare(tag,{c:{m:old[c,m] for m in ms} for c in cs},ms,'scene' if tag=='all' else 'case')
radius=read('radii.csv')
assert len(radius)==720 and len(set((x['triplet'],x['method'],x['threshold_mm']) for x in radius))==720
assert max(abs(float(x['cd_diff_mm'])) for x in radius)<1e-6
for r in radius:
    if float(r['threshold_mm']) in (1,2):
        for x,y in [('precision','precision'),('recall','recall'),('f1','fscore')]:
            assert abs(float(r[x])-float(old[r['triplet'],r['method']][f"{y}_{int(float(r['threshold_mm']))}mm"]))<1e-10
save('radius_means.csv',[dict(threshold_mm=t,method=m,n=len(v),**{k:100*avg(v,k) for k in ['precision','recall','f1']}) for (t,m),v in by(radius,lambda x:(x['threshold_mm'],x['method'])).items()])
scene_rows=[]; agg=[]
for split in ['dev','extra']:
    records=read('replay_'+split+'.csv')
    for m,rr in by(records,lambda x:x['arm']).items():
        st=[]
        for n,v in by(rr,lambda x:s(x['case'])).items():
            a={k:sum(float(x[k]) for x in v) for k in ['labeled','accepted','helped','harmed','sum_before_mm','sum_before_accepted_mm','gain_mm','shared_with_full','shared_gain_mm','full_on_shared_mm']}
            assert a['accepted']<=a['labeled'] and a['accepted']>0
            st.append(dict(panel=split,arm=m,scene=n,labeled=int(a['labeled']),accepted=int(a['accepted']),fraction_pct=100*a['accepted']/a['labeled'],mae_change_all_mm=a['gain_mm']/a['labeled'],mae_change_accepted_mm=a['gain_mm']/a['accepted'],help_pct=100*a['helped']/a['accepted'],joint_effect_vs_full_mm=(a['shared_gain_mm']-a['full_on_shared_mm'])/a['shared_with_full']))
        scene_rows.extend(st)
        agg.append(dict(panel=split,arm=m,nscenes=len(st),labeled=sum(x['labeled'] for x in st),accepted=sum(x['accepted'] for x in st),**{k:avg(st,k) for k in list(st[0])[5:]}))
save('replay_scene.csv',scene_rows)
save('replay_summary.csv',agg)
screen=read('all_screen.csv')
assert len(screen)==259 and len(read('all_screen_excluded.csv'))==11
gstats=[]
for level,v in by(screen,lambda x:x['level']).items():
    gstats.append(dict(level=level,n=len(v),empty=sum(int(r['original'])==0 for r in v),still_empty=sum(int(r['expanded'])==0 for r in v),**{k:sum(int(r[k]) for r in v) for k in ['original','expanded','count','changed','different','isolated_before','isolated_after']}))
save('topology.csv',gstats)
gate=read('gates.csv')
assert len(gate)==389
save('gate_summary.csv',[dict(gate=k,admitted=sum(int(r[k]) for r in gate),different=sum(r[k]!=r['full'] for r in gate)) for k in list(gate[0])[3:]])
save('time_summary.csv',[dict(method=k,n=len(v),median_s=statistics.median(float(x['worker_elapsed_s']) for x in v)) for k,v in by(read('worker_times.csv'),lambda r:r['method']).items()])
if (p/'r19_scores.csv').exists():
    api=read('r19_scores.csv')
    a={(x['case'],x['mode'],int(x['seed'])):x for x in api}
    jobs=json.loads((p/'jobs.json').read_text())
    assert set(a)=={tuple(job) for job in jobs} and len(a)==len(api)==88
    for case,rows in by(api,lambda x:x['case']).items():assert len({x['warm_sha256'] for x in rows})==1
    pl=json.loads((p/'plan.json').read_text())
    mid=json.loads((p/'middle_plan.json').read_text())['panel']
    st=json.loads((p/'stress_plan.json').read_text())['panel']
    empty=pl['dev_empty']
    diff=[r['case'] for r in screen if int(r['different'])]
    for label,cases in [('low',[r['case'] for r in pl['panel'] if r['level']=='low']),('high',[r['case'] for r in pl['panel'] if r['level']=='high']),('stress',[r['case'] for r in st]),('mid',[r['case'] for r in mid]),('three_levels',[r['case'] for r in pl['panel']+mid]),('both',[r['case'] for r in pl['panel']])]:
        compare('extra_'+label,{c:{m:a[c,m,0] for m in ms[:3]} for c in cases},ms[:3],'scene')
    compare('changed_rule',{c:{m:a[c,m,1] for m in ['graph_native','count']} for c in diff},['graph_native','count'],'scene')
    compare('changed_rule_case',{c:{m:a[c,m,1] for m in ['graph_native','count']} for c in diff},['graph_native','count'])
    compare('repeat1',{c:{m:a[c,m,1] for m in ms[:3]} for c in empty},ms[:3])
    inter=['complete','no_ncc','no_propagation','half_plus']
    compare('mechanism',{c:{**{m:a[c,m,0] for m in inter},**{m:old[c,m] for m in ms[:3]}} for c in empty},ms[:3]+inter)
    d=pl['dev_changed_by_all']
    assert len(d)==16 and all((c in d)==(int(old[c,'native']['expanded_edges'])<3) for c in dev)
    for tag,cs in [('complete16',d),('complete24',dev)]:
        compare(tag,{c:dict(complete=a[c,'complete',0] if c in d else old[c,'graph_native'],graph_native=old[c,'graph_native']) for c in cs},['graph_native','complete'],'scene' if tag=='complete24' else 'case')
    save('per_input.csv',[dict(case=c,scope=tag,method=m,**{k:stat([r],k) for k in metrics}) for tag,db in [('dev',[(c,m,old[c,m]) for c in dev for m in ms]),('new',[(c,m+'_s'+str(t),r) for (c,m,t),r in a.items()])] for c,m,r in db])
save('means.csv',summary);save('contrasts.csv',pairs)
print('Checked and computed',len(summary),'group means,',len(pairs),'paired contrasts,',len(agg),'replay summaries')
