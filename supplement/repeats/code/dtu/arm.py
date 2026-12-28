"""Frozen DP-GS continuation. One change to view selection, common source sampling in every arm."""
from prepare import *
import train_arm as a
import run_dpgs_r16_variant as base
case,mode,seed=sys.argv[1:]
seed=int(seed)
plan=load(W/'plan.json')
assert case in [q['case'] for q in plan['panel']] and mode in plan['arms'] and seed in plan['seeds']
cache=W/'warm'/case
adj=load(cache/'graph.json')
assert not any(adj['original'].values())
if mode=='complete':
    assert sum(map(len,adj['neighbors'].values()))<6
    for view,names in adj['neighbors'].items():
        names.extend(sorted(set(adj['neighbors'])-set(names)-{view}))
        assert len(names)==2 and len(set(names))==2
out=W/'scores'/case/(mode+'_s%d'%seed)
original_read=a.read
def read(path):
    if path==R/'adjacency.json':return {case:adj}
    if path==R/'manifest.json':return {'cases':[case]}
    return original_read(path)
a.read=read
class Warm:
    def __truediv__(self,q):
        assert q=='validation'
        return W/'warm'
a.DEV=Warm()
orig=base.replace_once
draws=[]
def install(s,old,repl):
    if old=='app_model.load_weights(scene.model_path)':
        s=orig(s,'safe_state(args.quiet)','safe_state(args.quiet)\n    setup_seed('+str(seed)+')')
        s=orig(s,'    image_height = viewpoint_stack[0].image_height','    source_rng = random.Random('+str(seed)+')\n    image_height = viewpoint_stack[0].image_height')
        s=orig(s,'viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))','viewpoint_stack.pop(source_rng.randint(0, len(viewpoint_stack)-1))\n        routing.source_trace.append(viewpoint_cam.image_name)')
    return orig(s,old,repl)
base.Router.source_trace=draws
base.replace_once=install
args=['--repo',str(P/'repos/DP-GS'),'--cache',str(cache),'--output',str(out),'--mode','native','--seed','22']
if mode=='native':
    sys.argv=[str(base.__file__),*args]
    base.main()
else:
    arm='graph_corr' if mode=='graph_corr' else 'graph_native'
    sys.argv=[str(a.__file__),'--arm',arm,'--run',str(R),*args]
    a.main()
file=out/'training_receipt.json'
r=load(file)
assert len(draws)==7000,len(draws)
trace=('\n'.join(draws)+'\n').encode()
(out/'draws.txt').write_bytes(trace)
r.update(mode=mode,seed_after_safe_state=seed,cache_sha256=sha(cache/'chkpnt3000.pth'),draws=len(draws),source_sha256=hashlib.sha256(trace).hexdigest(),intervention_sha256=sha(W/'arm.py'))
a.put(file,r)
