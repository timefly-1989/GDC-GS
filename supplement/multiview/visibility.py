"""Post hoc DTU pair visibility from the reference only. No graph or image inputs.

Run at the R18 project root, or the Dec 18 unpacked snapshot, with NumPy.
Every scene is checked against its three historical visibility records.
"""
from pathlib import Path
import csv
import itertools
import json
import struct
import zlib
import numpy as np

HERE=Path(__file__).resolve().parent
DATA=Path.cwd()/'data/dtu_r15'
PROJ=DATA/'projection_candidates/SampleSet/MVS Data/Calibration/cal18'
ARCHIVE=Path.cwd()/'results/r15_continuation/validation_reference_candidates'
DTU=(6,10,23,33,44,50,61,74)

def fields(buf):
    pos=0
    while pos < len(buf):
        code,size=struct.unpack_from('<II',buf,pos)
        if code>>16:
            yield code&65535,buf[pos+4:pos+4+(code>>16)]
            pos+=8
        else:
            yield code,buf[pos+8:pos+8+size]
            pos+=8+(size if code==15 else ((size+7)//8)*8)

def read_mat(path,keys):
    # Small reader limited to the real-valued compressed arrays in these MAT v5 files.
    types={1:'i1',2:'u1',3:'<i2',4:'<u2',5:'<i4',6:'<u4',7:'<f4',9:'<f8'}
    res={}
    raw=memoryview(path.read_bytes())
    assert raw[126:128].tobytes()==b'IM'
    for code,payload in fields(raw[128:]):
        assert code==15
        [(code,mat)]=fields(memoryview(zlib.decompress(payload)))
        assert code==14
        flags,dims,name,data=list(fields(mat))
        key=name[1].tobytes().decode()
        if key in keys:
            shape=tuple(np.frombuffer(dims[1],'<i4'))
            res[key]=np.frombuffer(data[1],types[data[0]]).reshape(shape,order='F')
    assert set(res)==set(keys)
    return res

def points(scan):
    ply=DATA/f'Points/stl/stl{scan:03d}_total.ply'
    with ply.open('rb') as f:
        assert f.readline().strip()==b'ply'
        assert f.readline().strip()==b'format binary_little_endian 1.0'
        n=int(f.readline().split()[-1])
        for prop in ['x','y','z','nx','ny','nz','red','green','blue']:
            assert f.readline().strip().endswith((' '+prop).encode())
        assert f.readline().strip()==b'end_header'
        assert f.tell()+n*27==ply.stat().st_size
        xyz=np.fromfile(f,dtype=[('xyz','<f4',3),('rest','u1',15)],count=n)['xyz'].copy()
    obs=read_mat(DATA/f'ObsMask/ObsMask{scan}_10.mat',{'BB','Res','ObsMask'})
    plane=read_mat(DATA/f'ObsMask/Plane{scan}.mat',{'P'})['P'].reshape(4).astype('f4')
    origin=obs['BB'][0].astype('f4')
    mask=obs['ObsMask']
    idx=np.rint((xyz-origin)/np.float32(obs['Res'].item())).astype('i4')
    good=np.all((idx>=0)&(idx<mask.shape),axis=1)
    xyz=xyz[good][mask[tuple(idx[good].T)].astype(bool)]
    xyz=xyz[xyz@plane[:3]+plane[3]>0]
    _,keep=np.unique(np.floor((xyz-origin)/2).astype('i4'),axis=0,return_index=True)
    return xyz[np.sort(keep)]

def visible(xyz,v):
    m=np.loadtxt(PROJ/f'pos_{v:03d}.txt').reshape(3,4).astype('f4')
    m=m/np.linalg.norm(m[2,:3])
    p=xyz@m[:,:3].T+m[:,3]
    idx=np.flatnonzero(p[:,2]>1e-3)
    uv=np.floor(p[idx,:2]/(2*p[idx,2:])).astype('i4')
    valid=np.all((uv>=0)&(uv<(800,600)),axis=1)
    idx=idx[valid]
    bins=uv[valid]@[1,800]
    z=p[idx,2]
    nearest=np.full(800*600,np.inf,dtype='f4')
    np.minimum.at(nearest,bins,z)
    return set(idx[z<=nearest[bins]+2])

def run():
    rows=[]
    for scan in DTU:
        old=json.loads((ARCHIVE/f'scan{scan}.json').read_text())
        pts=points(scan)
        assert len(pts)==old['sampled_reference_points']
        ids=sorted({int(imp.name.split('_')[1]) for imp in (DATA/f'Rectified/scan{scan}').glob('rect_*_3_r5000.png')})[:9]
        assert len(ids)==9
        used=set(ids)
        for tri in old['low']:
            used.update(tri['views_rectified_one_based'])
        seen={v:visible(pts,v) for v in sorted(used)}
        def jaccard(a,b):
            return len(seen[a]&seen[b])/len(seen[a]|seen[b])
        delta=[]
        for tri in old['low']:
            overlap=sum(jaccard(i,j) for i,j in itertools.combinations(tri['views_rectified_one_based'],2))/3
            delta.append(abs(tri['jaccard_mean']-overlap))
        print(scan,len(pts),max(delta),flush=True)
        # Per-platform BLAS rounding can change near-boundary raster cells.
        assert max(delta) < 0.0005
        for i,j in itertools.combinations(ids,2):
            rows.append(dict(scan=scan,left=i,right=j,visible_left=len(seen[i]),visible_right=len(seen[j]),
                             common=len(seen[i]&seen[j]),jaccard=jaccard(i,j),max_check_difference=max(delta)))
    with (HERE/'visibility.csv').open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

if __name__=='__main__':
    run()
