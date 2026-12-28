"""Exploratory component sensitivity. Does not change the registered score."""
import copy
import fcntl
import subprocess
import tempfile
import time
from statistics import fmean
from collections import defaultdict
from experiment import RUN, DEV, ROOT, read, put, digest, now
from post_audit import LEGACY, SEED, scorer, save
import numpy as np
import open3d as o3d

def eval_one(case, mode, folder, score):
    directory=folder/'train/ours_10000'
    path=directory/'fuse.ply'
    mesh=o3d.io.read_triangle_mesh(str(path))
    labels, sizes, areas = map(np.asarray,mesh.cluster_connected_triangles())
    if not len(sizes):
        raise ValueError('empty input mesh')
    def keep(k):
        threshold=max(50,int(np.sort(sizes)[-min(k,len(sizes))]))
        part=copy.deepcopy(mesh)
        part.remove_triangles_by_mask(sizes[labels]<threshold)
        part.remove_unreferenced_vertices()
        part.remove_degenerate_triangles()
        return part,threshold
    base,_=keep(1)
    post=o3d.io.read_triangle_mesh(str(directory/'fuse_post.ply'))
    if not (np.array_equal(base.triangles,post.triangles) and np.array_equal(base.vertices,post.vertices)):
        raise ValueError('cannot reproduce registered component selection')
    alt,threshold=keep(4)
    with tempfile.TemporaryDirectory(dir=RUN,prefix='.clusters-') as temp:
        from pathlib import Path
        tmp=Path(temp)/'four.ply'
        if not o3d.io.write_triangle_mesh(str(tmp),alt):
            raise ValueError('four-component extraction failed')
        metrics=score(tmp,DEV/'validation'/case,int(case[4:7]),SEED)
    ordered=np.argsort(-sizes)
    return dict(case=case,mode=mode,input_sha256=digest(path),registered_mesh_verified=True,
                components=len(sizes),area_m2=float(areas.sum()),threshold=threshold,
                retained=int(np.count_nonzero(sizes>=threshold)),
                largest=[dict(triangles=int(sizes[i]),area_m2=float(areas[i])) for i in ordered[:4]],
                one=read(folder/'visible_score.json')['visible'],four=metrics['visible'])

def publish(data):
    rows=data['rows']
    data['updated']=now()
    lines=['# 网格连通分量敏感性复评','',
           '看到先导组的原始与后处理差异后追加本项诊断。登记主评分保持单簇参数。先复现单簇网格并逐顶点、逐三角核对，再统一改用第 4 大分量的三角形数作为下限。分量少于 4 时用最小分量，阈值至少 50，阈值处并列者都保留。使用相同可见域评分与采样种子。','',
           f"已复评 {len(rows)}/300 项，异常 {len(data['errors'])} 项。数字为已配对样本的场景等权均值。各行覆盖组可能不同，不能跨行直接排名。",'',
           '| 方法 | 组数 | 单簇 CD20 mm | 四簇 CD20 mm | 单簇 R1 % | 四簇 R1 % |',
           '|---|---:|---:|---:|---:|---:|']
    for method in sorted({v['mode'] for v in rows.values()}):
        by_scene=defaultdict(list)
        for v in rows.values():
            if v['mode']==method:by_scene[v['case'][:7]].append(v)
        def avg(side,field):
            return fmean(fmean(v[side][field] for v in vs) for vs in by_scene.values())
        cells=[method,str(sum(map(len,by_scene.values())))]
        for field,scale in [('cd20_mm',1),('recall_1mm',100)]:
            cells += [f"{scale*avg(side,field):.4f}" for side in ('one','four')]
        lines.append('| '+' | '.join(cells)+' |')
    put(RUN/'clusters.json',data)
    save(RUN/'clusters.md','\n'.join(lines)+'\n')

def main():
    m=read(RUN/'manifest.json')
    assert m['development_only']
    assert digest(ROOT/'scripts/score_dtu_visible_mesh.py')==m['versions']['scripts/score_dtu_visible_mesh.py']
    score=scorer()
    target=RUN/'clusters.json'
    data=read(target) if target.exists() else dict(seed=SEED,rows={},errors={},diagnostic=True)
    def active():
        return any(subprocess.run(['systemctl','--user','is-active','--quiet',
                                 f'threeview-r18-matrix{i}-20261217.service']).returncode==0 for i in (0,1))
    while True:
        working=active()
        for c in m['cases']:
            modes=m['modes']+(m['controls'] if c in m['control_cases'] else [])
            jobs=[('r18_'+a,RUN/'validation_matrix'/c/a) for a in modes]
            jobs.extend(('r16_'+a,DEV/'validation_matrix'/c/a) for a in LEGACY)
            for mode,path in jobs:
                key=c+'/'+mode
                if key in data['rows'] or key in data['errors']:
                    continue
                if mode.startswith('r18_'):
                    f=path.with_suffix('.state.json')
                    if not f.is_file() or read(f)['status']!='scored': continue
                try:
                    entry=eval_one(c,mode,path,score)
                    data['rows'][key]=entry
                    print(key,entry['one']['cd20_mm'],entry['four']['cd20_mm'],flush=True)
                except Exception as exc:
                    data['errors'][key]=str(exc)
                    print(key,repr(exc),flush=True)
                publish(data)
        if not working:break
        time.sleep(60)
    publish(data)
    if data['errors'] or len(data['rows'])!=300:raise SystemExit(1)

if __name__=='__main__':
    with (RUN/'clusters.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
