"""Separate, exploratory Rock surface panel. No GT or scores in training."""
from pathlib import Path
import os,sys,json,shutil,hashlib,subprocess
W=Path(__file__).resolve().parent
P=W.parents[1]
R=P/'results/r18_development_20261217'
B=P/'results/r20_review_20261228'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
def write(p,obj):
    if p.exists():assert load(p)==obj,p
    else:p.write_text(json.dumps(obj,indent=2))
if __name__=='__main__':
    os.environ['OPENCV_IO_ENABLE_OPENEXR']='1'
    sys.path.insert(0,str(P/'repos/martine-dataset/converters'))
    import cv2, numpy as np
    from martine_converters import sfm,imageio
    import prepare_dtu_dpgs_inputs as prep
    from adjacency import _view,_pair
    import pycolmap,itertools
    scene=sfm.read_sfm(P/'data/martine/rock/mvs/d4/sfm.json',frame='gt')
    cv2.setNumThreads(1)
    m=load(R/'manifest.json')
    for p,h in m['versions'].items():assert sha(P/p)==h,p
    panel=[r for r in load(B/'multiview/records/rock_plan.json') if r['name'] in ['rock_empty_50_1','rock_empty_65_1']]
    assert [r['views'] for r in panel]==[[4,24,51],[3,21,64]]
    selection='First disjoint triple in each of the two Rock angle panels. Chosen after topology audit, before mesh fitting, no replacement. One object. Recompute graphs after crop. Retain failures.'
    protocol='Apply paper tone map. Recenter principal point and resample using 2/3 magnification to 1512x1008, COLMAP retriangulation, training 756x504. Unmodified volumetric fusion 2mm. Shared per-triplet warmup, continuation seed 1, independent source sampler. Four arms. Custom CD20 and F1/recall at 1mm on visible points with 0.5mm GT voxelization and no alignment, silhouette trimming or other spatial crop. Not official Martine evaluation.'
    arms=['native','graph_native','complete','graph_corr']
    write(W/'selection.json',dict(selection=selection,panel=panel,protocol=protocol,arms=arms))
    prep.WIDTH,prep.HEIGHT=1512,1008
    for r in panel:
        r['case']=case=r['name']
        dest=W/'input'/case
        if not (dest/'initialization.json').exists():
            (dest/'images').mkdir(exist_ok=True,parents=True)
            recs=[];cams={}
            for v in r['views']:
                unit=scene.unit(f'{v:03d}')
                c=unit.camera
                im=imageio.tonemap(imageio.read_exr(unit.image()),mode='paper')
                k=c.K(offset=0.)
                scale=2/3
                H=np.array([[scale,0.,756-scale*c.cx],[0.,scale,504-scale*c.cy],[0.,0.,1.]])
                assert np.min([c.cx-1134,2392-c.cx-1134,c.cy-756,1594-c.cy-756])>=1
                crop=cv2.warpAffine(im,H[:2],(1512,1008),flags=cv2.INTER_LINEAR)
                name=f'{v:04d}.png'
                imageio.write_image(dest/'images'/name,crop)
                kc=H@k
                assert np.allclose(kc[:2,2],[756,504])
                cams[name]=(kc,c.R,c.t/1000.)
                recs.append(dict(name=name,view=v,source_sha256=sha(unit.image()),image_sha256=sha(dest/'images'/name),transform=H.tolist(),K=kc.tolist()))
            meta=prep.initialize(dest,cams,recs,False)
            write(dest/'initialization.json',meta)
        model=pycolmap.Reconstruction(str(dest/'sparse/0'))
        views={Path(i.name).stem:_view(model,i,dest) for i in model.images.values()}
        pairs=[_pair(model,i,j,views) for i,j in itertools.combinations(sorted(views),2)]
        r.update(expanded=sum(1 for p in pairs if p['eligible']),pairs=pairs,points=load(dest/'initialization.json')['points'])
        print(case,r,flush=True)
    write(W/'plan.json',dict(panel=panel,selection=selection,protocol=protocol,arms=arms,seeds=[1],base=sha(R/'manifest.json')))

