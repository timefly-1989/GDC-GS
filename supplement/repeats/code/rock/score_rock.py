"""Custom input-visible surface diagnostic. No alignment, no masks. Not the official benchmark."""
from prepare import *
import numpy as np
from score_dtu_visible_mesh import sample_mesh,visibility,summarize
from experiment import put
from pathlib import Path
import fcntl
case,name=sys.argv[1:]
assert case in [r['case'] for r in load(W/'plan.json')['panel']]
cache=W/'warm'/case
out=W/'scores'/case/name
ref=P/'data/martine/rock/gt/gt_pcd.npy'
score_cache=W/'evaluation'/case
score_cache.mkdir(parents=True,exist_ok=True)
with (score_cache/'reference.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    target=score_cache/'evaluation_only.npz'
    if not target.exists():
        t=np.load(ref,allow_pickle=False)
        assert t.shape==(9807572,3)
        cells=np.floor(t/.5).astype(np.int64)
        ids=cells[:,0]*2**40+cells[:,1]*2**20+cells[:,2]
        assert np.abs(cells).max()<2**19
        _,idx=np.unique(ids,return_index=True)
        gt=t[np.sort(idx)]
        vis=visibility(gt,cache)
        np.savez(target,truth=gt,visible=vis)
with np.load(target) as data:
    gt,vis=data['truth'],data['visible']
for mesh,key in [('fuse_post.ply','visible_score.json'),('fuse.ply','raw_score.json')]:
    path=out/'train/ours_10000'/mesh
    assert path.exists()
    pred=sample_mesh(path,20261216)
    counts=visibility(pred,cache)
    results=dict(case=case,arm=name,mesh=mesh,mesh_sha256=sha(path),reference_sha256=sha(ref),voxel_mm=.5,visibility_mm=2,mesh_seed=20261216,
        visible=summarize(pred[counts>0],gt[vis>0],vis[vis>0]),whole_object=summarize(pred,gt))
    put(out/key,results)
    print(case,name,mesh,results['visible']['cd20_mm'],results['visible']['recall_1mm'])
