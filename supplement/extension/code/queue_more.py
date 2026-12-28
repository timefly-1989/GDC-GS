from prepare import *
from experiment import launch,REPO,put,now,DEV
import time,fcntl,traceback
plan=load(W/'follow_plan.json')
mid=load(W/'middle_plan.json')['panel']
plan['panel']+=mid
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
                launch([W/'arm_more.py',c,m,seed],log)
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
    from follow import schedule
    n,k=map(int,sys.argv[1:3])
    jobs=schedule()
    assert [list(x) for x in jobs]==plan['tasks']
    jobs[9:9]=[(x['case'],m,0) for m in ['native','graph_native','graph_corr'] for x in mid]
    for task in jobs[n::k]:run(*task)
