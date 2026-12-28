from prepare import *
import csv,itertools
from adjacency import _view,_pair,RULE
import pycolmap
conf=dict(RULE)
d=load(W/'all_screen_details.json')
modes={'full':{},'remove_error':{'max_error_px':1e9},'remove_angle':{'angle_deg':[0.,180.]},'remove_texture':{'min_std_255':0.},'remove_grid':{'min_cells_per_image':0},'tracks6':{'min_tracks':6},'tracks24':{'min_tracks':24},'cells2':{'min_cells_per_image':2},'cells4':{'min_cells_per_image':4}}
rows=[]
for case,rec in d.items():
    src=P/'data/dpgs_r16_inputs/test'/case
    model=pycolmap.Reconstruction(str(src/'sparse/0'))
    views={Path(f.name).stem:_view(model,f,src) for f in model.images.values()}
    for x,y in itertools.combinations(sorted(views),2):
        if [x,y] in rec['original']:continue
        row=dict(case=case,left=x,right=y,count=int([x,y] in rec['count']))
        for mode,m in modes.items():
            RULE.update(conf);RULE.update(m)
            row[mode]=int(_pair(model,x,y,views)['eligible'])
        assert row['full']==int([x,y] in rec['expanded'])
        rows.append(row)
with open(W/'gates.csv','w',newline='') as f:
    z=csv.DictWriter(f,fieldnames=rows[0]);z.writeheader();z.writerows(rows)
print(len(rows))
for k in list(modes)+['count']:print(k,sum(r[k] for r in rows),sum(r[k]!=r['full'] for r in rows))