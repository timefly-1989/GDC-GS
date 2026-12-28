import csv,json,sys,statistics,hashlib
from pathlib import Path
base=Path(sys.argv[1])
target=Path(sys.argv[2])
rows=[]
for m in ('native','graph_native','graph_corr','sparse2dgs','uforecon'):
    ds=[]
    for case in sorted(base.glob('scan*')):
        f=case/(m+'.state.json')
        r=json.loads(f.read_bytes())
        assert r['status']=='scored' and r['mode']==m and abs(json.loads((case/m/'visible_score.json').read_bytes())['visible']['cd20_mm']-r['cd20'])<1e-8
        ds.append(float(r['elapsed']))
        rows.append(dict(triplet=case.name,method=m,worker_elapsed_s=r['elapsed'],sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
    print(m,len(ds),round(statistics.mean(ds),2),round(statistics.median(ds),2),round(min(ds),2),round(max(ds),2))
assert len(rows)==120
with target.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)