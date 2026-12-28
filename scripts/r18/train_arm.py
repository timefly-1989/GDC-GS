"""Inject only target correction and optional camera adjacency into the R16 continuation."""
import argparse, sys, json
from pathlib import Path
import torch
from experiment import RUN, DEV, HERE, read, put, digest
from matcher import Match, SAMPLES
import run_dpgs_r16_variant as base

class TargetRouter(base.Router):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        graph=read(RUN/'adjacency.json')[self.cache.name]
        self.graph=graph['neighbors' if ARM.startswith('graph_') else 'original']
        self.correction=ARM in ('bounded','corr','graph_corr','zero')
        self.matcher=None
        self.gains=None
        self.calls=0
        self.totals=None
        if self.correction:
            params=read(RUN/'calibration.json')
            assert params['matcher']==digest(HERE/'matcher.py') and params['calibration_only']
            assert not set(params['scenes']) & {6,10,23,33,44,50,61,74}
            self.gains=[.5,.5] if ARM=='bounded' else params['weights']

    def install(self,scene):
        if ARM.startswith('graph_'):
            views=scene.getTrainCameras()
            lookup={v.image_name:k for k,v in enumerate(views)}
            assert set(lookup)==set(self.graph)
            for v in views:
                v.nearest_id=[lookup[other] for other in self.graph[v.image_name]]
                v.nearest_names=list(self.graph[v.image_name])
        else:
            views=scene.getTrainCameras()
            for v in views:
                assert [views[j].image_name for j in v.nearest_id]==self.graph[v.image_name]
        # Leave the upstream multi_view.json as the original graph.
        put(Path(scene.model_path)/'used_graph.json',self.graph)
        if self.correction:
            self.matcher=Match(self.cache,self.graph)
            self.eta=torch.tensor(self.gains,dtype=torch.float32,device='cuda')
            self.totals=torch.zeros(7,dtype=torch.float64,device='cuda')

    @torch.no_grad()
    def target(self,name,depth,proposed,mask,iteration):
        p=proposed.reshape(-1)
        ids=(mask.reshape(-1).bool() & torch.isfinite(p) & (p>.01)).nonzero().flatten()
        n=ids.numel()
        if not n:return proposed
        # Stratified cyclic offset, no use of training RNG.
        if n>SAMPLES:
            offset=(iteration*2654435761)%n
            ids=ids[(torch.arange(SAMPLES,device=p.device)*n//SAMPLES+offset)%n]
        xy=torch.stack((ids%self.matcher.w,ids//self.matcher.w),1)
        raw=p[ids]
        step,key=self.matcher.suggest(name,xy,raw)
        shift=step*self.eta[key]
        if ARM=='zero':shift=torch.zeros_like(shift)
        new=raw+shift
        change=((depth.reshape(-1)[ids]-raw).sign()!=(depth.reshape(-1)[ids]-new).sign())
        info=torch.stack([step.new_tensor(n),step.new_tensor(len(ids)),(step!=0).sum(),
                          (shift!=0).sum(),change.sum(),shift.abs().sum()*1000,(shift.abs()>.004001*raw).sum()])
        self.totals+=info.double()
        if self.calls<=3 or self.calls%250==0:
            self.stats.append(dict(step=iteration,view=name,stats=info.cpu().tolist()))
        if ARM=='zero':return proposed
        result=p.clone()
        result[ids]=new
        return result.view_as(proposed)

    def loss(self,name,depth,proposed,mask,iteration):
        self.calls+=1
        if self.correction:proposed=self.target(name,depth,proposed,mask,iteration)
        return super().loss(name,depth,proposed,mask,iteration)

def main():
    global ARM
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--arm',required=True,choices=['zero','graph_native','bounded','corr','graph_corr'])
    parser.add_argument('--run',type=Path,required=True)
    args,rest=parser.parse_known_args()
    ARM=args.arm
    assert args.run.resolve()==RUN and rest[rest.index('--mode')+1]=='native'
    out=Path(rest[rest.index('--output')+1]).resolve()
    assert out.parent.name in read(RUN/'manifest.json')['cases']
    cache=Path(rest[rest.index('--cache')+1]).resolve()
    assert cache==DEV/'validation'/out.parent.name
    active=[]
    def factory(*a,**kw):
        router=TargetRouter(*a,**kw)
        active.append(router)
        return router
    original=base.replace_once
    def add_graph(source,old,new):
        if old=='app_model.load_weights(scene.model_path)':
            anchor='    scene = Scene(dataset, gaussians, load_iteration=None)'
            source=original(source,anchor,anchor+'\n    routing.install(scene)')
        return original(source,old,new)
    base.Router=factory
    base.replace_once=add_graph
    sys.argv=[str(base.__file__),*rest]
    base.main()
    r=active[0]
    keys=['available','sampled','matched','corrected','gradient_sign_changed','sum_abs_mm','limit_violations']
    totals=dict(zip(keys,r.totals.tolist())) if r.correction else {}
    path=out/'training_receipt.json'
    rec=read(path)
    rec.update(mode=ARM,underlying_loss='native',gains=r.gains,propagation_calls=r.calls,stats_keys=keys,
               calibration_sha256=digest(RUN/'calibration.json') if r.correction else None,
               totals=totals,seed_after_safe_state=0,graph=r.graph,matcher_sha256=digest(HERE/'matcher.py'))
    for k in ('weak','space_weight','filter_threshold','interval_file'):rec.pop(k,None)
    if totals.get('limit_violations',0):raise RuntimeError('step exceeded trust region')
    put(path,rec)
if __name__=='__main__':main()
