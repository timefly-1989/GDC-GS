from prepare import *
import subprocess
alt=W/'stress'
plan=load(W/'stress_plan.json')
assert [x['scan'] for x in plan['panel']]==[63,65,69]
for row in plan['panel']:
    c=row['case']
    src=P/'data/dpgs_r16_inputs/test'/c
    dest=alt/c
    if not dest.exists():
        dest.mkdir(parents=True)
        for fn in ('images','sparse','dense','initialization.json'):
            if (src/fn).is_dir():shutil.copytree(src/fn,dest/fn)
            else:shutil.copy2(src/fn,dest/fn)
subprocess.run([sys.executable,'scripts/prepare_metric3d_normals.py','--repo','repos/DP-GS/Metric3D','--checkpoint','weights/metric_depth_vit_large_800k.pth','--input',alt,'--cache',W/'stress_normals','--receipt',W/'stress_normals.json'],check=True)
from adjacency import build_graph
for row in plan['panel']:
    c=row['case'];dest=alt/c
    out=W/'warm'/c
    if not (out/'cache.json').exists():
        out.parent.mkdir(exist_ok=True)
        with open(out.with_suffix('.log'),'ab') as h:
            subprocess.run([sys.executable,'-u','scripts/dpgs_r16_warmup.py','--repo','repos/DP-GS','--scene',dest,'--output',out,'--warmup','3000'],check=True,stdout=h,stderr=h)
    a=build_graph(dest,out)
    assert sum(map(len,a['original'].values()))==0
    assert sum(map(len,a['neighbors'].values()))==2*row['expanded']
    write(out/'graph.json',a)
    print(c,a['original'],a['neighbors'])