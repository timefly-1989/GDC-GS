"""Fit on 12 calibration scenes only. Validation reference used only to evaluate a frozen rule."""
from experiment import RUN, DEV, REPO, read, put, digest, now
from matcher import Match, moment_weight
import sys
sys.path.insert(0,str(REPO))
from dpgs_r16_replay import native_map
from dtu_r15_protocol import reference_path, reference_cloud
from fit_dtu_depth_intervals import front_depth
import torch
import numpy as np
from collections import defaultdict

@torch.no_grad()
def replay(cc,graph,truth):
    model=Match(cc,graph['neighbors'])
    totals={'case':cc.name,'views':[]}
    full=[]
    for i,n in enumerate(model.names):
        with np.load(cc/f'view_{i:02d}.npz') as f:
            frozen={k:torch.tensor(f[k],device='cuda',dtype=torch.float32) for k in ('depth','K','normal_prior','normal_edge')}
            conf=torch.tensor(f['pair_confidence'],device='cuda')
            ref=front_depth(truth,f['K'],f['world_to_camera'],f['depth'].shape)
        targets=model.neighbors[n]
        if not targets:continue
        opts=model.meta['views'][i]['neighbor_views']
        # Each allowed neighbor produces native propagation anchors separately.
        for target in targets:
            c=conf[opts.index(target)]
            sel=(c>.6).nonzero()
            if not len(sel):continue
            frozen['confidence']=c
            depth,mask,_=native_map(frozen,10)
            y,x=(mask & (depth>0) & torch.isfinite(depth)).nonzero(as_tuple=True)
            if not y.numel():continue
            # Equal strides across the image. Never sample using ground truth.
            ix=torch.linspace(0,len(y)-1,min(8192,len(y)),device='cuda').long()
            uv=torch.stack((x[ix],y[ix]),1)
            d=depth[y[ix],x[ix]]
            delta,key=model.suggest(n,uv,d)
            gt=torch.as_tensor(ref,device='cuda')[y[ix],x[ix]]
            ok=(gt>0)&torch.isfinite(gt)
            valid=(delta!=0)&ok
            totals['views'].append(dict(n=n,target=target,sampled=len(ix),matched=int((delta!=0).sum()),with_ref=int(ok.sum()),accepted_with_ref=int(valid.sum())))
            if valid.any():
                full.append(torch.stack(((d-gt)[valid],delta[valid],key[valid].float()),1).cpu().numpy().astype(np.float64))
    return totals,np.concatenate(full) if full else np.empty((0,3))

def collect(split,graphs):
    rows=[]
    data=defaultdict(list)
    cases=sorted(p for p in (DEV/split).glob('scan*') if (p/'cache.json').is_file())
    if split=='validation':assert {p.name for p in cases}==set(read(RUN/'manifest.json')['cases'])
    else:assert len(cases)==33
    for scene in sorted({int(p.name[4:7]) for p in cases}):
        points=reference_cloud(reference_path(scene),voxel_mm=None)
        for cc in cases:
            if scene!=int(cc.name[4:7]):continue
            rec,arr=replay(cc,graphs[cc.name],points)
            rows.append(rec)
            data[scene].append(arr)
        print(split,scene,'labeled matches',sum(len(q) for q in data[scene]),flush=True)
    return rows,{k:np.concatenate(v) for k,v in data.items()}

def fit(data,bin_id):
    by_scene={}
    for scene,r in data.items():
        t=r if bin_id is None else r[r[:,2]==bin_id]
        if len(t)<25:continue
        # Robust weighting applied equally to both signed errors. The second
        # moment includes bias and correlation. Ground truth enters only here.
        x=t[:,0]*1000
        y=x+t[:,1]*1000
        wt=np.minimum(1.,10/np.maximum(np.maximum(abs(x),abs(y)),1e-6))
        vec=np.average(np.stack([x*x,y*y,x*y,x,y,(x-y)**2,x*(x-y)],1),weights=wt,axis=0)
        by_scene[scene]=dict(n=len(t),moments=vec.tolist())
    if len(by_scene)<4:return None
    a,b,c,u,v,den,num=np.mean([r['moments'] for r in by_scene.values()],axis=0)
    eta=moment_weight(a,b,c)
    assert abs(eta-np.clip(num/den,0,1))<1e-5
    return dict(scene_count=len(by_scene),per_scene=by_scene,Ep2=a,Em2=b,Epm=c,Ep=u,Em=v,
                rho=float((c-u*v)/np.sqrt(max((a-u*u)*(b-v*v),1e-12))),eta=eta)

def main():
    graphs=read(RUN/'adjacency.json')
    dest=RUN/'calibration.json'
    if not dest.exists():
        rows,data=collect('calibration',graphs)
        assert set(data)=={1,4,5,12,17,18,30,42,46,51,60,75}
        assert not set(data)&{6,10,23,33,44,50,61,74}
        global_fit=fit(data,None)
        assert global_fit
        bins=[fit(data,k) or global_fit for k in [0,1]]
        out=dict(time=now(),calibration_only=True,scenes=sorted(data),cases=rows,global_fit=global_fit,bins=bins,
                 weights=[r['eta'] for r in bins],matcher=digest(RUN.parents[1]/'scripts/r18/matcher.py'),
                 units='mm and mm squared. Moments per scene: Ep2 Em2 Epm Ep Em E_delta2 E_neg_p_delta')
        put(dest,out)
    cfg=read(dest)
    print('FROZEN',cfg['weights'],flush=True)
    rows,data=collect('validation',graphs)
    metrics={}
    for scene,r in data.items():
        vv=[v for row in rows if int(row['case'][4:7])==scene for v in row['views']]
        total=sum(v['with_ref'] for v in vv)
        stat=dict(accepted=len(r),sampled=sum(v['sampled'] for v in vv),with_ref=total,matched=sum(v['matched'] for v in vv))
        if len(r):
            x,delta=r[:,0]*1000,r[:,1]*1000
            for name,w in [('bounded',.5),('corr',np.array(cfg['weights'])[r[:,2].astype(int)])]:
                new=x+w*delta
                stat[name]=dict(mae_before=float(abs(x).mean()),mae_after=float(abs(new).mean()),
                    all_labelled_mae_change=float((abs(new)-abs(x)).sum()/total),improved=float((abs(new)<abs(x)).mean()),
                    mse_change=float(np.mean(new**2-x**2)))
        metrics[scene]=stat
    put(RUN/'offline_validation.json',dict(time=now(),calibration_hash=digest(dest),cases=rows,metrics=metrics,
              scope='Frozen 3000-step proposals. Adaptive neighbors. Not mesh quality.'))
    print(metrics,flush=True)
if __name__=='__main__':main()
