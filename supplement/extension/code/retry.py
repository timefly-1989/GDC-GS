from prepare import *
from experiment import launch,REPO,put,now,DEV
import time,fcntl,traceback
plan=load(W/'plan.json')
def run(c,m,seed=0):
    name=m+('_s%d'%seed if seed else '')
    parent=W/'scores'/c;parent.mkdir(exist_ok=True,parents=True)
    out=parent/name;log=parent/(name+'.log');st=parent/(name+'.json')
    cache=(W/'warm' if c in [x['case'] for x in plan['panel']] else DEV/'validation')/c
    with (parent/(name+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if st.is_file() and load(st)['status']=='scored':return
        print(now(),'begin',c,name,flush=True)
        state=dict(case=c,mode=m,seed=seed,start=now(),gpu=os.getenv('CUDA_VISIBLE_DEVICES'),status='started')
        put(st,state)
        try:
            if cache.parent.name=='warm':
                for _ in range(600):
                    if (cache/'graph.json').is_file():break
                    time.sleep(2)
                assert (cache/'graph.json').is_file()
            else:
                h=load(R/'manifest.json')['input_sha256'][c]
                for file,v in h.items(): assert sha((P/'data/dpgs_r16_inputs/validation'/c if file=='initialization.json' else cache)/file)==v
            if not (out/'training_receipt.json').is_file():
                if out.exists():out.rename(parent/(name+'.interrupted.'+str(time.time_ns())))
                launch([W/('arm_ctrl.py' if m=='no_propagation' else 'arm.py'),c,m,seed],log)
            tr=load(out/'training_receipt.json')
            assert tr['iterations']==10000 and tr['warmup']==str(cache) and tr['mode']==m
            mesh=out/'train/ours_10000/fuse_post.ply'
            if not mesh.exists():
                launch([REPO/'render_and_mesh_extract.py','--model_path',out,'--dataset_name','DTU','--iteration','10000','--skip_test','--skip_train','--num_cluster','1','--voxel_size','.002'],log,REPO)
            for path,key in [(mesh,'visible_score.json'),(mesh.with_name('fuse.ply'),'raw_score.json')]:
                assert path.exists()
                if not (out/key).exists():
                    launch([P/'scripts/score_dtu_visible_mesh.py','--mesh',path,'--cache',cache,'--scan',int(c[4:7]),'--output',out/key],log)
            state.update(status='scored',end=now(),visible=load(out/'visible_score.json')['visible'],raw=load(out/'raw_score.json')['visible'],mesh_sha256=sha(mesh),score_sha256=sha(out/'visible_score.json'),train_sha256=sha(out/'training_receipt.json'),calls=tr.get('propagation_calls'),n=tr.get('totals',{}),cache=tr['cache_sha256'])
            print(now(),'done',c,name,state['visible']['cd20_mm'],flush=True)
        except Exception as e:
            state.update(status='failed',message=str(e)[-900:])
            traceback.print_exc()
            raise
        finally:put(st,state)
if __name__=='__main__':
    n=int(sys.argv[1]);k=int(sys.argv[2]);suite=sys.argv[3]
    em=plan['dev_empty'];new=[x['case'] for x in plan['panel']]
    first=[(c,m) for m in plan['empty_arms'] for c in em]
    panel=[(c,m) for low in (0,1) for m in plan['arms'] for c in new[low::2]]
    jobs={'main':first[:3]+panel[:9]+first[3:]+panel[9:],'more':[(c,'complete') for c in plan['dev_changed_by_all'] if c not in em],'repeat':[(c,m,seed) for seed in (1,2) for c in em for m in ['native','graph_native','graph_corr']],'half':[(c,'half_plus') for c in em]}[suite]
    print('registered',jobs[n::k])
    jobs=[(c,'no_propagation') for c in em]+panel[9:]
    for task in jobs[n::k]:run(*task)
