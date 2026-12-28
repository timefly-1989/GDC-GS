"""Check sampled training patch centres against DTU reference projections after profiling."""
from prepare import *
import numpy as np
from fit_dtu_depth_intervals import front_depth
from dtu_r15_protocol import reference_cloud, reference_path
from experiment import put
def record_stats(case):
    cache=W/'warm'/case
    truth=reference_cloud(reference_path(int(case[4:7])),voxel_mm=None)
    views={}
    for i,v in enumerate(load(cache/'cache.json')['views']):
        with np.load(cache/f'view_{i:02d}.npz') as z:
            k,t,d=z['K'],z['world_to_camera'],z['depth']
            assert d.shape==(560,760)
            views[int(v['view'])]=(k.astype('f8'),t.astype('f8'),front_depth(truth,k,t,d.shape))
    del truth
    rows=[]
    for out in sorted((W/'probe'/case).glob('*_s[12]')):
        tr=load(out/'training_receipt.json')
        f=out/'sampled_anchors.npy'
        assert tr['event_sha256']==sha(f)
        arr=np.load(f,allow_pickle=False)
        assert len(arr)==tr['event_count']
        assert (arr[:,0]>=4001).all() and (arr[:,0]<=4100).all()
        for i,(k,t,z) in views.items():
            for j,(kj,tj,zj) in views.items():
                if i==j or ('%04d'%j) not in tr['graph']['%04d'%i]:continue
                sub=arr[(arr[:,1]==i)&(arr[:,2]==j)]
                x,y=sub[:,3:5].astype('i8').T
                rays=np.column_stack((x,y,np.ones(len(x))))@np.linalg.inv(k).T
                rt=tj@np.linalg.inv(t)
                ref=z[y,x]
                xyz=(rays*ref[:,None])@rt[:3,:3].T+rt[:3,3]
                p=xyz@kj.T
                uv=p[:,:2]/np.maximum(1e-12,p[:,2:])
                u,v=np.rint(uv).astype('i8').T
                keep=(ref>0)&(xyz[:,2]>0)&(u>=0)&(v>=0)&(u<760)&(v<560)
                zz=zj[v.clip(0,559),u.clip(0,759)]
                err=np.linalg.norm(uv-sub[:,5:],axis=1)
                row=dict(case=case,arm=tr['mode'],seed=tr['seed_after_safe_state'],source=int(i),target=int(j),anchors=len(x))
                for mm in [1,2,5]:
                    mask=keep&(zz>0)&(np.abs(zz-xyz[:,2])<=mm/1000.)
                    row['n%d'%mm]=int(mask.sum())
                    for px in [1,2,5]:
                        row['bad%dmm%dpx'%(mm,px)]=int(np.count_nonzero(mask&(err>px)))
                rows.append(row)
        assert sum(r['anchors'] for r in rows if r['arm']==tr['mode'] and r['seed']==tr['seed_after_safe_state'])==len(arr)
    put(W/'probe'/case/'posthoc.json',rows)
if __name__=='__main__':record_stats(sys.argv[1])
