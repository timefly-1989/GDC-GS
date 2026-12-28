"""Supplementary middle-overlap stratum. Select by overlap before observing the corresponding meshes."""
from prepare import *
from dtu_r15_protocol import reference_path, reference_cloud, projections, build_catalog
from prepare_dtu_dpgs_inputs import PROJECTIONS,run,DATA
from statistics import median
from adjacency import build_graph
import subprocess
panel=[]
for n in (37,40,55):
    ms=projections(n,PROJECTIONS,{str(n):list(range(1,50))})
    rows,_,_=build_catalog(reference_cloud(reference_path(n)),ms,256)
    ref=load(P/f'results/r15_continuation/test_official_camera_candidates/scan{n}.json')
    assert len(rows)==ref['connected_triplets']
    med=median(r[0] for r in rows)
    candidates=sorted([(abs(v-med),tuple(i+1 for i in t),v) for v,t in rows if all((DATA/f'Rectified/scan{n}/rect_{i+1:03d}_3_r5000.png').is_file() for i in t)])
    delta,views,ov=candidates[0]
    assert delta<.001
    c=key(n,dict(views_rectified_one_based=views))
    panel.append(dict(case=c,level='mid',scan=n,overlap=ov,median=med,views=list(views)))
write(W/'middle_plan.json',dict(panel=panel,rule='Nearest scene median of original connected 49-view triplets using three available light 3 images, lexicographic tie break. Supplementary comparison. No error-based selection.',arms=['native','graph_native','graph_corr']))
for row in panel:
    name,meta=run(('middle',row['scan'],row['views'],W,False))
    assert name==row['case'] and meta['points']>=12
    print(name,meta['points'])
subprocess.run([sys.executable,'scripts/prepare_metric3d_normals.py','--repo','repos/DP-GS/Metric3D','--checkpoint','weights/metric_depth_vit_large_800k.pth','--input',W/'middle','--cache',W/'middle_normals','--receipt',W/'middle_normals.json'],check=True)
for row in panel:
    c=row['case'];out=W/'warm'/c;dest=W/'middle'/c
    if not (out/'cache.json').exists():
        with open(out.with_suffix('.log'),'ab') as h:
            subprocess.run([sys.executable,'-u','scripts/dpgs_r16_warmup.py','--repo','repos/DP-GS','--scene',dest,'--output',out,'--warmup','3000'],check=True,stdout=h,stderr=h)
    a=build_graph(dest,out)
    write(out/'graph.json',a)
    print(c,a['original'],a['neighbors'])