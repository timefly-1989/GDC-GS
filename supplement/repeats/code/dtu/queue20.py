from worker import *
jobs=[(r['case'],m,s) for s in plan['seeds'] for m in ['graph_native','native','graph_corr','complete'] for r in plan['panel'] if m!='complete' or int(r['expanded'])!=3]
assert len(jobs)==33
if __name__=='__main__':
    (W/'locks').mkdir(exist_ok=True)
    for c,m,s in jobs:
        with (W/'locks'/('%s-%s-%s'%(c,m,s))).open('a') as f:
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            run(c,m,s)
    print('end',now())
