"""Short independent profiling branches. No GT here. No surface scores from this program."""
from prepare import *
import time, numpy as np,torch
case,mode,seed=sys.argv[1:]
assert case in ('scan105_01_34_40','scan114_05_15_29') and mode in ('graph_native','complete','graph_corr') and int(seed) in (1,2)
src=(W/'arm.py').read_text()
src=src[:src.index("file=out/'training_receipt.json'")]
src=src.replace("W/'scores'/case","W/'probe'/case")
src=src.replace("    return orig(s,old,repl)", r'''        a1='                    ncc_confidence_all[valid_indices] = ncc_confidence'
        a2='        iter_start.record()'
        s=orig(s,a1,a1+'\n                    if 4001 <= iteration <= 4100:\n                        routing.record_match(iteration, viewpoint_cam, nearest_cam, pixels_selected, grid, ncc_confidence)')
        s=orig(s,a2,'        if iteration==4101: routing.begin_timer()\n'+a2)
        a3='            if (iteration in args.checkpoint_iterations):'
        s=orig(s,a3,'            if iteration==4500:\n                routing.end_timer()\n                return\n'+a3)
    return orig(s,old,repl)''')
src=src.replace("base.Router.source_trace=draws","""base.Router.source_trace=draws
base.Router.record_match=record_match
base.Router.begin_timer=begin_timer
base.Router.end_timer=end_timer""")
probe_events=[]
durations=[]
def begin_timer(self):
    torch.cuda.synchronize()
    durations.append(time.perf_counter())
def end_timer(self):
    torch.cuda.synchronize()
    durations.append(time.perf_counter())
@torch.no_grad()
def record_match(self,it,source,target,pix,grid,confidence):
    assert source.ncc_scale==target.ncc_scale==1 and grid.shape[1]==49
    mask=confidence.detach().mean(1)>.6
    dst=(grid.detach()[mask,24,:]+1)*grid.new_tensor([759/2.,559/2.])
    assert torch.isfinite(dst).all()
    a=pix.detach()[mask].cpu().numpy()
    b=dst.cpu().numpy()
    probe_events.append((it,source.image_name,target.image_name,a,b))
exec(compile(src,str(W/'arm.py'),'exec'),globals())
file=out/'training_receipt.json'
rec=load(file)
assert len(draws)==1500 and len(durations)==2 and durations[1]>durations[0]
assert len(probe_events)<=100
keys=['iteration','source','target','x','y','u','v']
arr=np.concatenate([np.column_stack((np.full((len(a),3),[it,int(i),int(j)]),a,b)) for it,i,j,a,b in probe_events],axis=0)
eventpath=out/'sampled_anchors.npy'
np.save(eventpath,arr,allow_pickle=False)
rec.update(mode=mode,seed_after_safe_state=seed,iterations=4500,optimizer_budget=10000,
           step_first=4101,step_last=4500,seconds=durations[1]-durations[0],timing_steps=400,
           cache_sha256=sha(cache/'chkpnt3000.pth'),trace_sha256=hashlib.sha256(('\n'.join(draws)+'\n').encode()).hexdigest(),
           event_sha256=sha(eventpath),event_keys=keys,event_iterations=len(probe_events),event_count=len(arr),probe_sha256=sha(W/'probe.py'),
           gpu=os.getenv('CUDA_VISIBLE_DEVICES'))
a.put(file,rec)
print(case,mode,seed,len(arr),rec['seconds'],flush=True)
