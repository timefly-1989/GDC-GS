from prepare import *
from experiment import launch,now
import time
i=int(sys.argv[1])
assert i in [0,1] and os.getenv("CUDA_VISIBLE_DEVICES")==str(i)
case=['scan105_01_34_40','scan114_05_15_29'][i]
arms=['graph_native','complete','graph_corr'][::1-2*i]
log=W/f'profile{i}.log'
def idle():
    s=subprocess.check_output(['nvidia-smi','-i',str(i),'--query-compute-apps=pid','--format=csv,noheader']).decode().strip()
    return not s
if __name__=='__main__':
    for j in range(420):
        if len([p for p in W.glob('scores/*/*.json') if load(p)['status']=='scored'])==33 and idle():break
        time.sleep(20)
    else:raise RuntimeError("Check queue and GPU before retrying")
    for seed in [1,2]:
        for mode in arms[::1 if seed==1 else -1]:
            path=W/'probe'/case/(mode+'_s%d'%seed)
            if (path/'training_receipt.json').exists() and load(path/'training_receipt.json').get('timing_steps')==400: continue
            if path.exists(): path.rename(path.with_name(path.name+'.interrupted.'+str(time.time_ns())))
            assert idle()
            print(now(),case,mode,seed,flush=True)
            launch([W/'probe.py',case,mode,seed],log,timeout=900)
            tr=load(path/'training_receipt.json')
            actual=(W/'scores'/case/(mode+'_s%d'%seed)/'draws.txt').read_bytes().splitlines(keepends=True)
            assert tr['trace_sha256']==hashlib.sha256(b''.join(actual[:1500])).hexdigest()
            print(now(),'finished',tr['seconds'],tr['event_count'])
    launch([W/'probe_score.py',case],log,timeout=900)
    print(now(),'scored')
