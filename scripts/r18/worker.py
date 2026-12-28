"""Resume one of two fixed development shards. Execute from the remote project root."""
import argparse
import fcntl
import os
import subprocess
import sys
import traceback
from experiment import DEV, ROOT, RUN, HERE, read, put, digest, now, run_one

QUEUE = RUN / 'queue.json'

def tasks(m):
    jobs = [[], []]
    for i, case in enumerate(m['cases']):
        shard = i % 2
        modes = ['native', 'graph_corr', 'graph_native', 'corr', 'bounded']
        if case in m['control_cases']:
            modes.extend(m['controls'])
        for name in modes:
            jobs[shard].append([case, name])
        # The two external methods for each case are assigned to different cards.
        for k, name in enumerate(m['external']):
            jobs[(shard+k)%2].append([case, name])
    expected = {(c, a) for c in m['cases'] for a in
                m['modes'] + m['external'] + (m['controls'] if c in m['control_cases'] else [])}
    assert len(expected) == 180 and list(map(len, jobs)) == [90, 90]
    assert {tuple(j) for part in jobs for j in part} == expected
    first = m['cases'][0]
    for i, part in enumerate(jobs):
        part.insert(0, part.pop(part.index([first, m['external'][i]])))
    return jobs

def verify_inputs(m, case):
    source = ROOT / 'data/dpgs_r16_inputs/validation' / case
    cache = DEV / 'validation' / case
    for name, wanted in m['input_sha256'][case].items():
        actual = (source if name == 'initialization.json' else cache) / name
        if digest(actual) != wanted:
            raise ValueError('Changed input: '+str(actual))
    images = sorted((source/'images').glob('*.png'))
    assert len(images) == 3
    return {im.name: digest(im) for im in images}

def verify_files(files):
    for p, h in files.items():
        if digest(ROOT/p) != h:
            raise RuntimeError('Frozen file changed: '+p)

def register():
    m = read(RUN/'manifest.json')
    assert m['development_only'] and m['primary']=='graph_corr'
    verify_files(m['versions'])
    paths = [RUN/f for f in ('manifest.json','adjacency.json','calibration.json')]
    paths += [HERE/f for f in ('matcher.py','train_arm.py','adjacency.py','calibrate.py','external.py')]
    paths += [HERE.parent/f for f in ('run_sparse2dgs_triplet.py','run_uforecon_triplet.py')]
    h = {str(f.relative_to(ROOT)):digest(f) for f in paths}
    images = {case:verify_inputs(m,case) for case in m['cases']}
    queue = dict(jobs=tasks(m), hashes=h, images=images, development_only=True)
    if QUEUE.exists():
        assert queue == read(QUEUE)
    else:
        put(QUEUE,queue)
    print('registered',list(map(len,queue['jobs'])),digest(QUEUE))

def publish():
    with (RUN/'publish.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        ok = True
        for script, extra in [('report.py',[]),('post_audit.py',['--summary-only'])]:
            result = subprocess.run([sys.executable, str(HERE/script), '--run',str(RUN), *extra],cwd=ROOT)
            ok = ok and result.returncode == 0
        return ok

def worker(i):
    assert str(i) == os.environ['CUDA_VISIBLE_DEVICES']
    with (RUN/f'shard{i}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue = read(QUEUE)
        m = read(RUN/'manifest.json')
        assert queue['development_only'] and tasks(m) == queue['jobs']
        jobs = queue['jobs'][i]
        record = dict(gpu=i, started=now(), total=len(jobs), scored=0, failed=[], queue_sha256=digest(QUEUE))
        def update(status,current=None):
            record.update(status=status, current=current, updated=now())
            put(RUN/f'shard{i}.json',record)
        try:
            for case, mode in jobs:
                update('running',[case,mode])
                verify_files({**m['versions'], **queue['hashes']})
                assert verify_inputs(m,case) == queue['images'][case]
                try:
                    run_one(case,mode)
                    state = read(RUN/'validation_matrix'/case/(mode+'.state.json'))
                    assert state['status']=='scored'
                    record['scored']+=1
                except Exception as e:
                    traceback.print_exc()
                    record['failed'].append(dict(case=case, mode=mode, error=str(e)[-900:]))
                record['reports_ok']=publish()
            done = record['scored']==len(jobs) and record['reports_ok']
            update('complete' if done else 'incomplete')
            if not done:
                raise SystemExit(1)
        except Exception as e:
            record['error']=str(e)
            update('interrupted',record.get('current'))
            raise

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--register',action='store_true')
    action.add_argument('--shard',type=int,choices=[0,1])
    args=parser.parse_args()
    if args.register:
        register()
    else:
        worker(args.shard)
