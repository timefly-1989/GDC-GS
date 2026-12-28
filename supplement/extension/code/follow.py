"""Additional cases and contrasts fixed by adjacency, with no use of a reconstruction score."""
from prepare import *
import csv,subprocess
def select():
    panel=load(W/'stress_plan.json')['panel']
    cnt=[r for r in csv.DictReader(open(W/'all_screen.csv')) if int(r['different'])]
    assert len(cnt)==9
    return [p['case'] for p in panel],[p['case'] for p in cnt]
def schedule():
    plan=load(W/'plan.json')
    stress,ct=select()
    e=plan['dev_empty']
    tests=[(c,m,0) for m in plan['arms'] for c in stress]
    tests.extend((c,m,1) for c in e for m in plan['arms'])
    tests.extend((c,'half_plus',0) for c in e)
    tests.extend((c,m,1) for c in ct for m in ['graph_native','count'])
    tests.extend((c,'complete',0) for c in plan['dev_changed_by_all'] if c not in e)
    return tests
if __name__=='__main__':
    stress,ct=select()
    old=load(W/'plan.json')
    plan=dict(panel=old['panel']+[{'case':c} for c in stress+ct],dev_empty=old['dev_empty'],dev_changed_by_all=old['dev_changed_by_all'],tasks=schedule(),registered='All nine count vs full disagreements. Paired continuations have identical source camera draws under seed 1. Only graph changes. First extraneous views appended by name. Rerun all 16 changed complete graphs. Reuse eight unchanged lists. One additional matched triple (seed 1) and half-step check per initially empty development triplet.')
    write(W/'follow_plan.json',plan)
    for c in ct:
        src=P/'data/dpgs_r16_inputs/test'/c
        dest=W/'diff'/c
        if not dest.exists():
            dest.mkdir(parents=True)
            for fn in ('images','sparse','dense','initialization.json'):
                if (src/fn).is_dir():shutil.copytree(src/fn,dest/fn)
                else:shutil.copy2(src/fn,dest/fn)
    subprocess.run([sys.executable,'scripts/prepare_metric3d_normals.py','--repo','repos/DP-GS/Metric3D','--checkpoint','weights/metric_depth_vit_large_800k.pth','--input',W/'diff','--cache',W/'diff_normals','--receipt',W/'diff_normals.json'],check=True)
    from adjacency import build_graph
    for c in ct:
        out=W/'warm'/c;dest=W/'diff'/c
        if not (out/'cache.json').exists():
            out.parent.mkdir(exist_ok=True)
            with open(out.with_suffix('.log'),'ab') as h:
                subprocess.run([sys.executable,'-u','scripts/dpgs_r16_warmup.py','--repo','repos/DP-GS','--scene',dest,'--output',out,'--warmup','3000'],check=True,stdout=h,stderr=h)
        a=build_graph(dest,out)
        detail=load(W/'all_screen_details.json')[c]
        assert sum(map(len,a['neighbors'].values()))==2*(len(detail['count'])-1)
        write(out/'graph.json',a)
        print(c,a['original'],a['neighbors'])