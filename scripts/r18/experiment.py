"""One DTU development arm. Root cwd, CUDA_VISIBLE_DEVICES fixed by the worker."""
import sys, os, json, time, argparse, hashlib, subprocess, uuid, fcntl
from pathlib import Path
from datetime import datetime, timezone
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
S=HERE.parent
DEV=ROOT/'results/r16_development'
REPO=ROOT/'repos/DP-GS'
RUN=ROOT/'results/r18_development_20261217'
sys.path.insert(0,str(S))
from dtu_dpgs_batch import registered_cases

def read(p):
    return json.loads(p.read_text('utf-8'))

def put(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name('.'+p.name+uuid.uuid4().hex)
    t.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n','utf-8')
    os.replace(t,p)

def now():
    return datetime.now(timezone.utc).isoformat()

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def prepare():
    cases=[x for x,scan,layer in registered_cases(ROOT/'results/r15_continuation/validation_reference_candidates/triplets.json') if layer=='low']
    assert len(set(cases))==len(cases)==24
    assert sorted({int(x[4:7]) for x in cases})==[6,10,23,33,44,50,61,74]
    cases=sorted(cases)
    pilots=['scan006_01_18_21','scan033_06_15_21','scan074_17_40_45','scan023_01_06_47','scan033_20_28_34','scan061_24_29_39']
    cases=pilots+[c for c in cases if c not in pilots]
    assert len(cases)==24
    manifest=dict(cases=cases,modes=['native','bounded','corr','graph_native','graph_corr'],
                  controls=['zero','native_repeat'],control_cases=pilots,external=['uforecon','sparse2dgs'],
                  legacy=str(DEV/'validation_matrix'),primary='graph_corr',development_only=True,
                  seed_argument=22,seed_after_safe_state=0,shared_warmup=3000,total_steps=10000,
                  semantics='CVaR90 is a development diagnostic. No test entrypoint.',
                  input_sha256={},versions={})
    for case in cases:
        cache=DEV/'validation'/case
        assert read(cache/'cache.json')['warmup_iteration']==3000
        source=ROOT/'data/dpgs_r16_inputs/validation'/case
        assert Path(read(cache/'cache.json')['source'])==source and (source/'initialization.json').is_file()
        manifest['input_sha256'][case]={p.name:digest(p) for p in [source/'initialization.json',cache/'chkpnt3000.pth', cache/'cache.json',*sorted(cache.glob('view_*.npz'))]}
    for p in [REPO/'train.py',S/'run_dpgs_r16_variant.py',S/'score_dtu_visible_mesh.py',REPO/'render_and_mesh_extract.py',S/'geometry_core.py',HERE/'experiment.py']:
        manifest['versions'][str(p.relative_to(ROOT))]=digest(p)
    mp=RUN/'manifest.json'
    if mp.exists():assert read(mp)==manifest
    else:put(mp,manifest)
    print('R18 frozen validation scope',len(cases),'cases',flush=True)

def launch(cmd,log,cwd=ROOT,timeout=4500):
    with log.open('ab') as h:
        h.write(('\n'+now()+' '+ ' '.join(map(str,cmd))+'\n').encode())
        h.flush()
        subprocess.run([sys.executable,'-u',*map(str,cmd)],stdout=h,stderr=subprocess.STDOUT,cwd=cwd,check=True,timeout=timeout)

def run_one(case,mode):
    m=read(RUN/'manifest.json')
    assert case in m['cases'] and (mode in m['modes']+m['external'] or (case in m['control_cases'] and mode in m['controls']))
    co=RUN/'validation_matrix'/case
    co.mkdir(parents=True,exist_ok=True)
    out=co/mode
    log=co/(mode+'.log')
    state=co/(mode+'.state.json')
    cache=DEV/'validation'/case
    with (co/(mode+'.lock')).open('a') as fh:
        fcntl.flock(fh,fcntl.LOCK_EX)
        if (out/'visible_score.json').exists() and state.exists() and read(state)['status']=='scored':return
        t=time.time()
        receipt=dict(case=case,mode=mode,started=now(),gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),status='running')
        put(state,receipt)
        print('begin',case,mode,now(),flush=True)
        try:
            if mode in m['external']:
                launch([HERE/'external.py','--run',RUN,'--case',case,'--mode',mode],log,timeout=10800)
            else:
                if not (out/'training_receipt.json').is_file():
                    if out.exists():out.rename(co/(mode+'.incomplete-'+uuid.uuid4().hex[:12]))
                    args=['--repo',REPO,'--cache',cache,'--output',out,'--mode','native','--seed',22]
                    if mode in ('native','native_repeat'):
                        launch([S/'run_dpgs_r16_variant.py',*args],log)
                    else:
                        launch([HERE/'train_arm.py','--arm',mode,'--run',RUN,*args],log)
                train=read(out/'training_receipt.json')
                assert train['iterations']==10000 and train['warmup']==str(cache) and train['seed']==22
                mesh=out/'train/ours_10000/fuse_post.ply'
                if not mesh.is_file():
                    launch([REPO/'render_and_mesh_extract.py','--model_path',out,'--dataset_name','DTU','--iteration','10000','--skip_test','--skip_train','--num_cluster','1','--voxel_size','.002'],log,REPO)
                if not mesh.exists():raise FileNotFoundError(str(mesh))
                for path,key in [(mesh,'visible_score.json'),(mesh.with_name('fuse.ply'),'raw_score.json')]:
                    if path.exists() and not (out/key).exists():
                        launch([S/'score_dtu_visible_mesh.py','--mesh',path,'--cache',cache,'--scan',int(case[4:7]),'--output',out/key],log)
            score=read(out/'visible_score.json')
            assert score['scan']==int(case[4:7]) and 0<=score['visible']['cd20_mm']<=20
            receipt.update(status='scored',cd20=score['visible']['cd20_mm'],recall=score['visible']['recall_1mm'])
        except Exception as exc:
            receipt.update(status='failed',error=str(exc)[-1200:])
            raise
        finally:
            receipt.update(ended=now(),elapsed=time.time()-t)
            put(state,receipt)
            print('end',receipt,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prepare',action='store_true')
    p.add_argument('--case')
    p.add_argument('--mode')
    a=p.parse_args()
    if a.prepare:prepare()
    if a.case:run_one(a.case,a.mode)
