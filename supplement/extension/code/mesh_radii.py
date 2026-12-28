"""Re-evaluate primary surface distances using the original sampled points. CLI: script archive_root output_folder"""
import sys,hashlib,json,csv
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
root=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2]).resolve()
out.mkdir(exist_ok=True)
sys.path.insert(0,str(root/'scripts'))
from score_dtu_visible_mesh import sample_mesh,crop,visibility,reference_path,reference_cloud
matrix=root/'results/r18_development_20261217/validation_matrix'
radii=[0.5,1.,1.5,2.,3.,5.]
def errmap(points,errors,cam,file):
    pose,K,(h,w)=cam
    v=(points/1000.)@pose[:3,:3].T+pose[:3,3]
    px=v@K.T
    x,y=np.rint(px[:,:2]/px[:,2:]).astype(np.int32).T
    uid=np.flatnonzero((x>=0)&(x<w)&(y>=0)&(y<h)&(v[:,2]>0))
    p=y[uid]*w+x[uid]; z=v[:,2]
    buf=np.full(h*w,np.inf,np.float32)
    np.minimum.at(buf,p,z[uid])
    uid=uid[z[uid]==buf[p]]
    rgb=np.full((h,w,3),[245,247,249],np.uint8)
    stops=[0,.5,1,2,5,10,20]
    lut=np.array([[18,76,101],[25,168,153],[160,217,107],[247,211,84],[237,117,64],[194,52,60],[107,16,58]])
    rgb[y[uid],x[uid]]=np.stack([np.interp(errors[uid],stops,c) for c in lut.T],axis=1).astype(np.uint8)
    Image.fromarray(rgb).save(file)
def run(case):
    dst=out/(case.name+'.csv')
    if dst.exists():return
    cache=root/'results/r16_development/validation'/case.name
    info=json.loads((cache/'cache.json').read_bytes())
    names=[v['view'] for v in info['views']]
    vid={'scan061_24_29_39':'0024','scan050_04_43_46':'0043','scan033_06_15_21':'0015','scan023_01_06_47':'0001','scan006_01_18_21':'0018'}.get(case.name)
    if vid:
        with np.load(cache/('view_%02d.npz'%names.index(vid))) as ar:cam=ar['world_to_camera'],ar['K'],ar['depth'].shape
    paths=reference_path(int(case.name[4:7]))
    truth=reference_cloud(paths,voxel_mm=.5)
    truth=truth[visibility(truth,cache)>0]
    tree=cKDTree(truth)
    rows=[]
    for method in ['native','graph_native','graph_corr','uforecon','sparse2dgs']:
        work=case/method
        mesh=work/({'uforecon':'mesh_metres.ply','sparse2dgs':'pipeline/model/train/ours_30000/fuse_post.ply'}.get(method,'train/ours_10000/fuse_post.ply'))
        ref=json.loads((work/'visible_score.json').read_bytes())['visible']
        h=hashlib.sha256(mesh.read_bytes()).hexdigest()
        pred=crop(sample_mesh(mesh,20261216),paths)
        pred=pred[visibility(pred,cache)>0]
        f=np.minimum(tree.query(pred,distance_upper_bound=20,workers=3)[0],20)
        b=np.minimum(cKDTree(pred).query(truth,distance_upper_bound=20,workers=3)[0],20)
        cd=(f.mean()+b.mean())/2; diff=cd-ref['cd20_mm']
        if abs(diff)>1e-4:raise ValueError((case.name,method,diff))
        for r in radii:
            pr=np.mean(f<=r); re=np.mean(b<=r); f1=2*pr*re/max(1e-12,pr+re)
            rows.append(dict(triplet=case.name,method=method,threshold_mm=r,precision=pr,recall=re,f1=f1,cd_diff_mm=diff,mesh_sha256=h))
        if vid:
            errmap(pred,f,cam,out/(case.name+'_'+method+'_f.png'))
            errmap(truth,b,cam,out/(case.name+'_'+method+'_b.png'))
    with dst.open('w',newline='') as g:
        w=csv.DictWriter(g,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    print(case.name,'ok',flush=True)
for case in sorted(matrix.glob('scan*'))[int(sys.argv[3])::int(sys.argv[4])]:run(case)