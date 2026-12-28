"""Martine Rock camera selection and graph transfer. --plan uses cameras alone."""
from pathlib import Path
import itertools
import json
import os
import sys
from tempfile import mkdtemp

os.environ['OPENCV_IO_ENABLE_OPENEXR']='1'
import numpy as np

HERE=Path(__file__).resolve().parent
PROJECT=Path.cwd()
CONV=PROJECT/'repos/martine-dataset/converters'
SFM=PROJECT/'data/martine/rock/mvs/d4/sfm.json'
PRESET=CONV/'martine_converters/view_presets.json'
sys.path.insert(0,str(CONV))
from martine_converters import sfm, imageio
scene=sfm.read_sfm(SFM,frame='gt')

def select():
    """Use the two publisher presets, then six disjoint pose-only stress inputs."""
    fixed=json.loads(PRESET.read_text())['objects']['rock']
    pool=sorted(map(int,scene.names))
    assert pool==list(range(84))
    axes=np.stack([scene.unit(f'{v:03d}').camera.R[2] for v in pool])
    deg=np.degrees(np.arccos(np.clip(axes@axes.T,-1,1)))
    def angles(vs):
        return sorted(float(deg[i,j]) for i,j in itertools.combinations(vs,2))
    panel=[]
    used=set()
    for preset in ('front3','360_6'):
        ids=list(map(int,fixed[preset]['mvs']))
        panel.append(dict(name='rock_'+preset,views=ids,axis_deg=angles(ids),preset=preset))
        used.update(ids)
    choices=[(vs,angles(vs)) for vs in itertools.combinations(sorted(set(pool)-used),3)]
    for target in ([50,50,90],[65,65,110]):
        def score(p):
            return sum((x-y)**2 for x,y in zip(p[1],target)),p[0]
        rank=0
        for ids,aa in sorted(choices,key=score):
            if aa[0]<45 or used.intersection(ids):
                continue
            rank+=1
            panel.append(dict(name=f'rock_empty_{target[0]}_{rank}',views=list(ids),axis_deg=aa,target=target))
            used.update(ids)
            if rank==3:
                break
        assert rank==3
    return panel

def setup(case):
    name,views=case['name'],case['views']
    parent=HERE/'work/rock'
    parent.mkdir(parents=True,exist_ok=True)
    dest=parent/name
    receipt=dest/'initialization.json'
    if receipt.exists():
        meta=json.loads(receipt.read_text())
        assert meta['views']==views
        return dest,meta
    folder=Path(mkdtemp(prefix=name+'-',dir=parent))
    (folder/'images').mkdir()
    cameras={}
    records=[]
    for v in views:
        u=scene.unit(f'{v:03d}')
        c=u.camera
        fname=f'{v:04d}.png'
        rgb=imageio.tonemap(imageio.read_exr(u.image()),mode='paper')
        assert (c.width,c.height)==(2392,1594) and rgb.shape==(1594,2392,3)
        imageio.write_image(folder/'images'/fname,rgb)
        cameras[fname]=(c.K(offset=0.5),c.R,c.t/1000.)
        records.append(dict(name=fname,view=v,exr_sha256=sha(u.image())))
    prep.WIDTH,prep.HEIGHT=2392,1594
    meta=prep.initialize(folder,cameras,records,False)
    meta.update(name=name,views=views,sfm_sha256=sha(SFM),preset_sha256=sha(PRESET),converter_sha256=sha(sfm.__file__),
                tonemap_sha256=sha(imageio.__file__),script_sha256=sha(__file__))
    prep.save(folder/'initialization.json',meta)
    folder.rename(dest)
    return dest,meta

if __name__=='__main__':
    panel=select()
    if '--plan' in sys.argv:
        print(json.dumps(panel,indent=2))
    else:
        from screen_views import prep,sha,run_case
        prep.cv2.setNumThreads(1)
        prep.save(HERE/'records/rock_plan.json',panel)
        for case in panel:
            run_case(case['name'],case['views'],lambda:setup(case))
