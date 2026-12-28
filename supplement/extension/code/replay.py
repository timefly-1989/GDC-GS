"""Single-factor fixed-checkpoint experiments. No gradient updates or reference-based sampling."""
from prepare import *
from calibrate import native_map,front_depth,reference_path,reference_cloud,DEV
import torch,numpy as np,csv
from matcher import Match
src=P/'scripts/r18/matcher.py'
assert sha(src)==load(R/'calibration.json')['matcher']
modes={
'fixed2':('step=torch.minimum(.004*d,1.2/sensitivity.clamp_min(1e-6))','step=torch.full_like(d,.002)'),
'ls':('robust=(.15/r.abs().clamp_min(1e-6)).clamp(max=1.)','robust=torch.ones_like(r)'),
'no_check_gain':('&(check>chk+.0001)',''),
'no_veto':('return torch.where(disagreement,torch.zeros_like(delta),delta),key','return delta,key'),
'fit_only':[('xv,tv=unit(x[:,13:])','xv,tv=xf,tx'),('yv,tz=unit(y[:,:,13:])','yv,tz=yf,ty'),('check=(unit(trial[:,13:])[0]*xv).sum(1)','check=fit')],
}
def modify(change):
    text=src.read_text()
    for k,v in change if isinstance(change,list) else [change]:
        assert text.count(k)==1
        text=text.replace(k,v)
    ns={};exec(compile(text,'<ablation>','exec'),ns);return ns['Match']
classes={'full':Match,**{k:modify(c) for k,c in modes.items()}}
@torch.no_grad()
def replay(cache,graph,truth):
    by={k:cls(cache,graph['neighbors']) for k,cls in classes.items()}
    model=by['full'];rows=[]
    for i,n in enumerate(model.names):
        with np.load(cache/f'view_{i:02d}.npz') as f:
            frozen={k:torch.tensor(f[k],device='cuda',dtype=torch.float32) for k in ('depth','K','normal_prior','normal_edge')}
            conf=torch.tensor(f['pair_confidence'],device='cuda')
            ref=front_depth(truth,f['K'],f['world_to_camera'],f['depth'].shape)
        opts=model.meta['views'][i]['neighbor_views']
        for target in model.neighbors[n]:
            c=conf[opts.index(target)]
            if not (c>.6).any():continue
            frozen['confidence']=c
            depth,mask,_=native_map(frozen,10)
            y,x=(mask & (depth>0) & torch.isfinite(depth)).nonzero(as_tuple=True)
            if not y.numel():continue
            ix=torch.linspace(0,len(y)-1,min(8192,len(y)),device='cuda').long()
            uv=torch.stack((x[ix],y[ix]),1); d=depth[y[ix],x[ix]]
            steps={k:m.suggest(n,uv,d)[0] for k,m in by.items()}
            steps['half']=steps['full']*.5
            steps['one_view']=model.pair(n,target,uv,d)[0]
            steps['twice']=steps['full']+model.suggest(n,uv,d+steps['full'])[0]
            gt=torch.as_tensor(ref,device='cuda')[y[ix],x[ix]]
            ok=(gt>0)&torch.isfinite(gt)
            before=(d-gt)[ok].double()*1000
            active=steps['full'][ok]!=0
            for mode,delta in steps.items():
                dx=delta[ok].double()*1000
                gain=before.abs()-(before+dx).abs()
                accept=dx!=0
                common=active&accept
                rows.append(dict(case=cache.name,source=n,target=target,arm=mode,labeled=len(dx),accepted=int(accept.sum()),helped=int((gain>0).sum()),harmed=int((gain<0).sum()),sum_before_mm=float(before.abs().sum()),sum_before_accepted_mm=float(before[accept].abs().sum()),gain_mm=float(gain.sum()),shared_with_full=int(common.sum()),shared_gain_mm=float(gain[common].sum()),full_on_shared_mm=float((before.abs()-(before+steps['full'][ok].double()*1000).abs())[common].sum())))
    return rows
if __name__=='__main__':
    new='extra' in sys.argv
    adj=load(R/'adjacency.json')
    cs=[W/'warm'/x['case'] for x in load(W/'plan.json')['panel']] if new else [DEV/'validation'/c for c in load(R/'manifest.json')['cases']]
    records=[]
    for s in sorted(set(int(c.name[4:7]) for c in cs)):
        truth=reference_cloud(reference_path(s),voxel_mm=None)
        for cache in cs:
            if int(cache.name[4:7])!=s:continue
            g=load(cache/'graph.json') if new else adj[cache.name]
            records+=replay(cache,g,truth)
        print('finished',s,len(records))
    for k in classes:
        v=[r for r in records if r['arm']==k]
        print(k,*[sum(x[a] for x in v) for a in ('labeled','accepted','gain_mm')])
    if not new:
        v=[r for r in records if r['arm']=='full']
        assert sum(x['labeled'] for x in v)==607244 and sum(x['accepted'] for x in v)==42800
    with open(W/('replay_extra.csv' if new else 'replay_dev.csv'),'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)