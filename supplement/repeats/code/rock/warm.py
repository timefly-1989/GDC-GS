from prepare import *
import subprocess,time
for x in load(W/'plan.json')['panel'][int(sys.argv[1])::int(sys.argv[2])]:
    c=x['case'];d=W/'input'/c; out=W/'warm'/c
    for i in range(120):
        if len(list((d/'normals_metric3d').glob('*.npy')))==3:break
        time.sleep(1)
    else:raise RuntimeError('Normals missing')
    if not (out/'cache.json').exists():
        out.parent.mkdir(exist_ok=True)
        print(c,'start',time.asctime())
        with open(out.with_suffix('.log'),'ab') as h:
            subprocess.run([sys.executable,'-u','scripts/dpgs_r16_warmup.py','--repo','repos/DP-GS','--scene',d,'--output',out,'--warmup','3000'],check=True,stdout=h,stderr=h)
    from adjacency import build_graph
    a=build_graph(d,out)
    write(out/'graph.json',a)
    print(c,'done',time.asctime(),a['original'],a['neighbors'])