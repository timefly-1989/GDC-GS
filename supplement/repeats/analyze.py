"""Verify all paired continuations and compute tables using only Python 3.10+."""
from pathlib import Path
from statistics import mean,stdev
from itertools import product
import json,hashlib,csv,math
H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def save(f,rows):
    with (H/f).open('w',encoding='utf8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def signflip(d):
    return sum(abs(sum(a*b for a,b in zip(t,d)))>=abs(sum(d))-1e-12 for t in product([-1,1],repeat=len(d)))/2**len(d)
def sd(a):return stdev(a) if len(a)>1 else ''
def digest(t):return hashlib.sha256(t).hexdigest()
def panel(name):
    root=H/name
    plan=read(root/'plan.json')
    cases=[r['case'] for r in plan['panel']]
    arms=plan['arms']
    seeds=plan['seeds']
    runlist=list((root/'runs').glob('*.json'))
    assert len(runlist)==(33 if name=='dtu' else 8)
    rows=[]
    index={}
    for r in plan['panel']:
        c=r['case']
        config=read(root/'graphs'/(c+'.json'))
        g=config['graph']
        assert not any(g['original'].values()) and sum(map(len,g['neighbors'].values()))==int(r['expanded'])*2
        traces=set()
        for s in seeds:
            t=(root/'traces'/f'{c}_s{s}.txt').read_bytes()
            draws=t.decode('ascii').splitlines()
            assert len(draws)==7000 and set(draws)==set(g['original'])
            assert all(len(set(draws[j:j+3]))==3 for j in range(0,6999,3))
            traces.add(digest(t))
            for m in arms:
                actual='graph_native' if m=='complete' and int(r['expanded'])==3 else m
                a=read(root/'runs'/f'{c}_{actual}_s{s}.json')
                assert a['mode']==actual and a['case']==c and a['seed']==a['seed_after_safe_state']==s
                assert a['source_sha256']==digest(t) and a['cache']==config['checkpoint']
                assert a['iterations']==10000 and a['draws']==7000 and a['status']=='scored'
                if actual in ('graph_corr','graph_native'): assert g['neighbors']==a['graph']
                if actual=='complete': assert all(len(z)==2 for z in a['graph'].values())
                if actual=='graph_corr':assert a['n']['limit_violations']==0
                o=a['visible']
                p,q=o['precision_1mm'],o['recall_1mm']
                assert abs(2*p*q/max(1e-12,p+q)-o['fscore_1mm'])<1e-12
                assert math.isclose(o['cd20_mm'],(o['accuracy_cd20_mm']+o['completeness_cd20_mm'])/2)
                row=dict(case=c,seed=s,arm=m,run=actual,reused=int(actual!=m),pairs=(0 if m=='native' else 3 if m=='complete' else int(r['expanded'])),
                         cd20=o['cd20_mm'],raw=a['raw']['cd20_mm'],precision=100*p,recall=100*q,f1=100*o['fscore_1mm'],
                         raw_recall=100*a['raw']['recall_1mm'],surface_to_reference=o['accuracy_cd20_mm'],reference_to_surface=o['completeness_cd20_mm'],
                         calls=a['calls'],available=a['n'].get('available',''),changed=a['n'].get('corrected',''),
                         worker_gpu=a['gpu'],continuation_s=a['training_seconds'],trace=a['source_sha256'],mesh=a['mesh_sha256'])
                if name=='rock':row['whole_cd20']=a['whole_object']['cd20_mm']
                rows.append(row)
                index[c,s,m]=row
        assert len(traces)==len(seeds)
    assert len([r for r in rows if not r['reused']])==len(runlist)
    save(name+'_scores.csv',rows)
    metrics=['cd20','raw','precision','recall','f1','raw_recall','surface_to_reference','reference_to_surface']
    if name=='rock':metrics+=['whole_cd20']
    means=[]
    for c in cases+(['mean'] if name=='dtu' else []):
        for m in arms:
            vals=[r for r in rows if (r['case']==c or c=='mean') and r['arm']==m]
            row=dict(case=c,arm=m,n=len(vals),reuse=sum(r['reused'] for r in vals))
            for k in metrics:
                row[k]=mean(q[k] for q in vals)
                row[k+'_seed_sd']=sd([q[k] for q in vals]) if c!='mean' else ''
            means.append(row)
            print(c,m,*[f'{row[k]:.4f}' for k in metrics[:5]])
    save(name+'_means.csv',means)
    if name!='dtu':return
    contrasts=[]
    for m,b in [('graph_native','native'),('complete','native'),('graph_corr','native'),('graph_corr','graph_native'),('graph_native','complete'),('graph_corr','complete')]:
        for k in metrics:
            direction=-1 if k in ('cd20','raw','surface_to_reference','reference_to_surface') else 1
            delta=[[direction*(index[c,s,m][k]-index[c,s,b][k]) for s in seeds] for c in cases]
            d=list(map(mean,delta))
            seedmeans=list(map(mean,zip(*delta)))
            contrasts.append(dict(method=m,base=b,metric=k,mean=mean(d),objects_won=sum(x>0 for x in d),signflip_p=signflip(d),
                                  cells_won=sum(x>0 for a in delta for x in a),cells_tied=sum(x==0 for a in delta for x in a),
                                  seed1=seedmeans[0],seed2=seedmeans[1],seed3=seedmeans[2],across_seed_sd=sd(seedmeans),
                                  **{'scan'+c[4:7]:x for c,x in zip(cases,d)},**{'seed_sd_'+c[4:7]:sd(a) for c,a in zip(cases,delta)}))
    save('dtu_contrasts.csv',contrasts)
def profile():
    root=H/'profile'
    rows=[];summary=[]
    for case in ['scan105_01_34_40','scan114_05_15_29']:
        a=read(root/(case+'.json'))
        for s in (1,2):
            draws=(H/'dtu/traces'/f'{case}_s{s}.txt').read_bytes().splitlines(keepends=True)
            for mode in ['graph_native','complete','graph_corr']:
                d=read(root/f'{case}_{mode}_s{s}.json')
                assert d['timing_steps']==400 and d['iterations']==4500
                assert d['trace_sha256']==digest(b''.join(draws[:1500]))
                group=[r for r in a if r['arm']==mode and r['seed']==s]
                row=dict(case=case,arm=mode,seed=s,gpu=d['gpu'],ms_per_step=d['seconds']*1000/d['timing_steps'],iterations_with_matches=d['event_iterations'])
                for key in group[0]:
                    if key=='anchors' or key.startswith('bad') or key in ('n1','n2','n5'):row[key]=sum(r[key] for r in group)
                assert row['anchors']==d['event_count'] and row['n2']>0
                for mm in [1,2,5]:
                    for px in [1,2,5]:
                        row[f'rate_{mm}mm_{px}px']=100*row[f'bad{mm}mm{px}px']/row[f'n{mm}']
                rows.append(row)
    save('online.csv',rows)
    for c in ['scan105_01_34_40','scan114_05_15_29','mean']:
        for mode in ['graph_native','complete','graph_corr']:
            z=[r for r in rows if r['arm']==mode and (c=='mean' or r['case']==c)]
            q=dict(case=c,arm=mode,n=len(z),ms_per_step=mean(r['ms_per_step'] for r in z),
                   anchors=sum(r['anchors'] for r in z),eligible=sum(r['n2'] for r in z),outliers=sum(r['bad2mm2px'] for r in z),
                   equal_rate=mean(r['rate_2mm_2px'] for r in z))
            q['pooled_rate']=100*q['outliers']/q['eligible']
            summary.append(q)
            print(q)
    save('online_means.csv',summary)
if __name__=='__main__':
    assert all(read(H/'validation.json')[k] for k in ('dtu','rock','profile'))
    panel('dtu')
    panel('rock')
    profile()
