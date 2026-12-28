"""Create reference-to-surface data for one fixed view of each new triplet."""
from prepare import *
from score_dtu_visible_mesh import sample_mesh,crop,visibility,reference_path,reference_cloud
from scipy.spatial import cKDTree
import numpy as np, time,zipfile
def run(root,c,rock):
    cache=root/'warm'/c
    f=W/'coverage'/(c+'.npz')
    if f.exists():return
    m=load(cache/'cache.json')
    names=[r['view'] for r in m['views']]
    which=sorted(names)[1]
    with np.load(cache/('view_%02d.npz'%names.index(which))) as z:
        t,k,(h,w)=z['world_to_camera'].astype('f8'),z['K'].astype('f8'),z['depth'].shape
    if rock:
        with np.load(root/'evaluation'/c/'evaluation_only.npz') as data:
            gt=data['truth'][data['visible']>0]
    else:
        ref=reference_path(int(c[4:7]))
        gt=reference_cloud(ref,voxel_mm=.5)
        gt=gt[visibility(gt,cache)>0]
    xyz=(gt/1000.)@t[:3,:3].T+t[:3,3]
    xy=xyz@k.T
    u,v=np.rint(xy[:,:2]/xy[:,2:]).astype('i8').T
    valid=np.flatnonzero((u>=0)&(u<w)&(v>=0)&(v<h)&(xyz[:,2]>0))
    pix=v[valid]*w+u[valid];z=xyz[:,2]
    depths=np.full(w*h,np.inf)
    np.minimum.at(depths,pix,z[valid])
    visible=valid[z[valid]==depths[pix]]
    arrays=dict(view=int(which))
    for arm in ['native','graph_native','complete','graph_corr']:
        q='graph_native' if arm=='complete' and c.startswith('scan097') else arm
        out=root/'scores'/c/(q+'_s1')
        path=out/'train/ours_10000/fuse_post.ply'
        meta=load(out/'visible_score.json')['visible']
        pred=sample_mesh(path,20261216)
        if not rock:pred=crop(pred,ref)
        pred=pred[visibility(pred,cache)>0]
        assert len(pred)==meta['prediction_points'] and len(gt)==meta['reference_points']
        err=np.minimum(cKDTree(pred).query(gt,distance_upper_bound=20,workers=2)[0],20.)
        assert abs(err.mean()-meta['completeness_cd20_mm'])<1e-7
        buf=np.full((h,w),65535,np.uint16)
        buf[v[visible],u[visible]]=np.rint(1000*err[visible]).astype('u2')
        arrays[arm]=buf
        print(c,which,arm,len(pred),len(gt),float(err.mean()),flush=True)
    np.savez_compressed(f,**arrays)
if __name__=='__main__':
    (W/'coverage').mkdir(exist_ok=True)
    for root,rock in [(W,False),(W.parent/'r20_rock_20261228',True)]:
        for item in load(root/'plan.json')['panel']:
            c=item['case']
            for _ in range(320):
                jobs=[root/'scores'/c/(k+'_s1.json') for k in ['native','graph_native','graph_corr']+([] if c.startswith('scan097') else ['complete'])]
                if all(p.exists() and load(p)['status']=='scored' for p in jobs):break
                time.sleep(15)
            else:raise RuntimeError(c)
            run(root,c,rock)
    with zipfile.ZipFile(W/'coverage.zip','w') as z:
        for f in sorted((W/'coverage').glob('*.npz')):z.write(f,f.name)
    print(sha(W/'coverage.zip'))
