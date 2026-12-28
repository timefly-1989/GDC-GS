"""Check fixed calibration, mask occupancy and sparse points on Martine Rock.

Requires the original Martine data, converters and the saved COLMAP sparse binaries.
Run at the R18 project root using NumPy and Pillow. No graph inputs are changed.
"""
import hashlib
from itertools import product
import struct
import numpy as np
from PIL import Image
from screen_rock import HERE,PROJECT,scene,select,SFM,PRESET
from martine_converters.camera import qvec_to_rotmat
from summarize import load,save

def check(p,ref):
    assert hashlib.sha256(p.read_bytes()).hexdigest()==ref

def read(f,fmt):
    fmt='<'+fmt
    return struct.unpack(fmt,f.read(struct.calcsize(fmt)))

def spatial_index():
    ref=np.load(PROJECT/'data/martine/rock/gt/gt_pcd.npy',mmap_mode='r')
    # 2 mm bins with 1 bin on each side. Exact distances for all thresholds <=2 mm.
    assert ref.shape==(9807572,3) and np.max(np.abs(ref))<120
    strides=np.array([1,128,128*128])
    ix=np.zeros(len(ref),dtype='i4')
    for k,s in enumerate(strides):
        ix+=np.floor(ref[:,k]/2).astype('i4')*s
    order=ix.argsort(kind='stable')
    sorted_ref=ref[order]
    labels=ix[order]
    keys,starts=np.unique(labels,return_index=True)
    spans=dict(zip(keys,zip(starts,[*starts[1:],len(order)])))
    offsets=np.asarray(list(product(range(-1,2),repeat=3)))@strides
    def distance(pt):
        if max(abs(pt))>122:
            return np.inf
        code=np.floor(pt/2).astype(int)@strides
        bins=[sorted_ref[slice(*spans[k])] for k in code+offsets if k in spans]
        if not bins:
            return np.inf
        delta=np.concatenate(bins)-pt
        return float(np.sqrt(np.min(np.einsum('ij,ij->i',delta,delta))))
    return distance

def parse(folder,r,near):
    init=r['initialization']
    check(SFM,init['sfm_sha256'])
    check(PRESET,init['preset_sha256'])
    intr={}
    with (folder/'cameras.bin').open('rb') as f:
        for _ in range(read(f,'Q')[0]):
            camera,kind,w,h,fx,fy,cx,cy=read(f,'iiQQdddd')
            assert kind==1 and (w,h)==(2392,1594)
            intr[camera]=np.array([[fx,0,cx],[0,fy,cy],[0,0,1]])
        assert f.read()==b''
    points={}
    with (folder/'points3D.bin').open('rb') as f:
        for _ in range(read(f,'Q')[0]):
            uid,x,y,z,_,_,_,err,n=read(f,'QdddBBBdQ')
            points[uid]=np.array([x,y,z])*1000.
            f.seek(8*n,1)
        assert f.read()==b''
    assert len(points)==init['points']
    hits={i:near(xyz) for i,xyz in points.items()}
    observed={}
    with (folder/'images.bin').open('rb') as f:
        for _ in range(read(f,'Q')[0]):
            info=read(f,'idddddddi')
            name=b''.join(iter(lambda:f.read(1),b'\0')).decode()
            v=name.split('.')[0]
            u=scene.unit(f'{int(v):03d}')
            check(u.image(),next(k for k in init['images'] if k['name']==name)['exr_sha256'])
            c=u.camera
            np.testing.assert_allclose(intr[info[-1]],c.K(0.5),rtol=0,atol=1e-7)
            np.testing.assert_allclose(qvec_to_rotmat(info[1:5]),c.R,rtol=0,atol=1e-7)
            np.testing.assert_allclose(info[5:8],c.t/1000,rtol=0,atol=1e-7)
            mask=np.asarray(Image.open(u.mask).convert('L'))>127
            assert mask.shape==(1594,2392)
            obs={}
            for _ in range(read(f,'Q')[0]):
                x,y,i=read(f,'ddq')
                if i<0 or not (4<=x<c.width-4 and 4<=y<c.height-4):
                    continue
                assert i in points
                if (points[i]@c.R[2]+c.t[2])>0:
                    obs[i]=bool(mask[int(y),int(x)])
            observed[v]=obs
        assert f.read()==b''
    assert len(intr)==len(observed)==len(r['views'])
    rows=[]
    for p in r['pairs']:
        a,b=p['views']
        shared=observed[a].keys()&observed[b].keys()
        assert len(shared)==p['shared_interior_tracks']
        fg=[i for i in shared if observed[a][i] and observed[b][i]]
        rows.append(dict(case=r['name'],a=a,b=b,eligible=int(p['eligible']),interior=len(shared),
                         both_masks=len(fg),near_05=sum(hits[i]<=.5 for i in shared),
                         near_1=sum(hits[i]<=1 for i in shared),near_2=sum(hits[i]<=2 for i in shared),
                         qualified=p['qualified_tracks'],min_cells=min(p['cells'])))
    return rows

def main():
    near=spatial_index()
    rows=[]
    for case in select():
        name=case['name']
        r=load(HERE/'records'/(name+'.json'))
        data=parse(HERE/'work/rock'/name/'sparse/0',r,near)
        print(name,len(data),[sum(t[k] for t in data) for k in ['interior','both_masks','near_05','near_1','near_2']],flush=True)
        rows+=data
    save('rock_audit.csv',rows)
    for eligible in (True,False):
        test=[r for r in rows if r['case'].startswith('rock_empty') and r['eligible']==eligible]
        print('empty panel',eligible,len(test),[sum(t[k] for t in test) for k in ['interior','both_masks','near_05','near_1','near_2','qualified']])
if __name__=='__main__':
    main()
