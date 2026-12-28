"""Run in the R18 project, using its dpgs environment. No training or reference data."""
import os
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
from pathlib import Path
import hashlib
import itertools
import json
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
PROJECT = Path.cwd()
sys.path[:0] = [str(PROJECT/'scripts/r18'), str(PROJECT/'scripts')]
import numpy as np
import pycolmap
import prepare_dtu_dpgs_inputs as prep
import adjacency as adj

assert prep.ROOT == PROJECT
# First nine distinct IDs among the stored DTU rectified images in the Dec 18 archive.
NINE = {
    6: [1,18,21,25,27,30,37,39,42],
    10: [4,7,8,12,13,17,18,25,37],
    23: [1,6,18,20,24,25,27,39,47],
    33: [3,5,6,15,20,21,25,28,34],
    44: [5,21,25,29,30,31,37,40,44],
    50: [4,6,25,26,33,34,43,44,46],
    61: [1,7,24,25,29,30,39,40,43],
    74: [16,17,18,20,25,40,41,45,46],
}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def inspect(path, expected):
    t0 = time.perf_counter()
    m = pycolmap.Reconstruction(str(path/'sparse/0'))
    images = {Path(v.name).stem:v for v in m.images.values()}
    ids = sorted(images)
    assert [int(v) for v in ids] == sorted(expected)
    view = {k:adj._view(m,images[k],path) for k in ids}
    rays = {k:images[k].cam_from_world().matrix()[2,:3] for k in ids}
    choices = {k:[] for k in ids}
    pairs = []
    for a,b in itertools.combinations(ids,2):
        d = float(np.linalg.norm(view[a][0]-view[b][0]))
        angle = float(np.degrees(np.arccos(np.clip(rays[a]@rays[b],-1.,1.))))
        pair = adj._pair(m,a,b,view)
        pair.update(distance_m=d,axis_deg=angle)
        pairs.append(pair)
        if 0.01 < d < 3. and angle < 45.:
            choices[a].append((d,angle,b))
            choices[b].append((d,angle,a))
    # Upstream DP-GS, DTU settings, at most four neighbours, sorted by distance then angle.
    original = {a:[b for d,r,b in sorted(choices[a])[:4]] for a in ids}
    extra = {a:[] for a in ids}
    for pair in pairs:
        if pair['eligible']:
            a,b = pair['views']
            for i,j in ((a,b),(b,a)):
                if j not in original[i]:
                    extra[i].append((-pair['score'],j))
    expanded = {a:original[a]+[b for score,b in sorted(extra[a])] for a in ids}
    return dict(original=original,expanded=expanded,pairs=pairs,rule=adj.RULE,
                graph_seconds=time.perf_counter()-t0)

def run_case(name, views, builder):
    dest = HERE/'records'/(name+'.json')
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():
        saved = json.loads(dest.read_text())
        if saved['status']=='ok':
            assert saved['views']==views
            print('skip',name,flush=True)
            return
    info = dict(name=name,views=views,pycolmap=pycolmap.__version__,numpy=np.__version__,
                scripts={Path(x).name:sha(x) for x in [prep.__file__,adj.__file__,__file__]})
    try:
        src, meta = builder()
        info['initialization'] = meta
        if meta['points'] < 12:
            raise RuntimeError('Under 12 reconstructed points')
        info.update(inspect(src,views))
        info.update(status='ok')
    except Exception:
        info.update(status='failed',error=traceback.format_exc())
        print(info['error'],flush=True)
    prep.save(dest,info)
    print(name,info['status'],sum(map(len,info.get('original',{}).values())),
          sum(map(len,info.get('expanded',{}).values())),flush=True)

def build_dtu(scan,views):
    key,meta=prep.run(('multiview',scan,views,HERE/'work',False))
    return HERE/'work/multiview'/key,meta

if __name__ == '__main__':
    for scan,nine in NINE.items():
        for views in (nine[::2],nine):
            run_case(f'dtu_{scan:03d}_{len(views)}',views,lambda:build_dtu(scan,views))
