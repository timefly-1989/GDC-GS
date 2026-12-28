"""Run the R18 training algorithm unchanged except for one declared intervention."""
from prepare import *
import train_arm as a
import run_dpgs_r16_variant as base
case,mode,seed=sys.argv[1:]; seed=int(seed)
plan=load(W/'follow_plan.json')
mid=load(W/'middle_plan.json')['panel']
plan['panel']+=mid
new=case in [x['case'] for x in plan['panel']]
cache=(W/'warm' if new else a.DEV/'validation')/case
adj=load(cache/'graph.json') if new else load(R/'adjacency.json')[case]
if mode in ('no_ncc','no_propagation'):assert case in plan['dev_empty']
if mode=='count':
    pairs=load(W/'all_screen_details.json')[case]['count']
    for x,y in pairs:
        if y not in adj['neighbors'][x]:adj['neighbors'][x].append(y)
        if x not in adj['neighbors'][y]:adj['neighbors'][y].append(x)
    assert sum(map(len,adj['neighbors'].values()))==len(pairs)*2
if mode=='complete':
    assert case in plan['dev_changed_by_all']
    for view,names in adj['neighbors'].items():
        names.extend(sorted(set(adj['neighbors'])-set(names)-{view}))
        assert len(names)==2 and len(set(names))==2
out=W/'scores'/case/(mode+('_s%d'%seed if seed else ''))
original_read=a.read
def read(path):
    if path==R/'adjacency.json':return {case:adj}
    if path==R/'manifest.json':return {'cases':[case]}
    return original_read(path)
a.read=read
# Override only the case path validator for new cache directory.
if new:
    class Warm:
        def __truediv__(self,q):
            assert q=='validation'
            return W/'warm'
    a.DEV=Warm()
orig=base.replace_once
def install(s,old,repl):
    if old=='app_model.load_weights(scene.model_path)':
        if mode=='no_ncc':s=orig(s,'loss += ncc_loss','loss += 0.0 * ncc_loss')
        if mode=='no_propagation':s=orig(s,'loss += normal_guided_depth_loss','loss += 0.0 * normal_guided_depth_loss')
        if seed:
            s=orig(s,'safe_state(args.quiet)','safe_state(args.quiet)\n    setup_seed('+str(seed)+')')
            s=orig(s,'    image_height = viewpoint_stack[0].image_height','    source_rng = random.Random('+str(seed)+')\n    image_height = viewpoint_stack[0].image_height')
            s=orig(s,'viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))','viewpoint_stack.pop(source_rng.randint(0, len(viewpoint_stack)-1))')
    return orig(s,old,repl)
base.replace_once=install
if mode=='half_plus':
    oldinit=a.TargetRouter.__init__
    def half(self,*args,**kwargs):
        oldinit(self,*args,**kwargs)
        self.gains=[.5,.5]
    a.TargetRouter.__init__=half
args=['--repo',str(P/'repos/DP-GS'),'--cache',str(cache),'--output',str(out),'--mode','native','--seed','22']
if mode=='native':
    sys.argv=[str(base.__file__),*args]
    base.main()
else:
    assert mode in ['graph_corr','graph_native','half_plus','no_ncc','no_propagation','complete','count']
    arm='graph_corr' if mode in ['graph_corr','half_plus'] else 'graph_native'
    sys.argv=[str(a.__file__),'--arm',arm,'--run',str(R),*args]
    a.main()
file=out/'training_receipt.json'
r=load(file)
r.update(mode=mode,seed_after_safe_state=seed,cache_sha256=sha(cache/'chkpnt3000.pth'),new_object=new,intervention_sha256=sha(W/'arm_more.py'))
a.put(file,r)