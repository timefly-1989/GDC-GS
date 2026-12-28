"""Recompute the exploratory graph partition and paired mesh contrasts with no dependencies."""
import csv
from pathlib import Path
from statistics import fmean
base=Path(__file__).resolve().parent
with (base/'triplet_scores.csv').open(encoding='utf-8-sig') as handle:
    scores={(r['triplet'],r['method']):r for r in csv.DictReader(handle) if r['round_id']=='R18'}
cases=sorted(t for t,m in scores if m=='native')
assert len(cases)==24
def group(case):
    r=scores[case,'native']
    i,j=int(r['original_edges']),int(r['expanded_edges'])
    assert 0<=i<=j<=3
    return 'empty' if i==0 else 'added' if i<j else 'unchanged'
def average(ids,method,key):
    return fmean(float(scores[i,method][key]) for i in ids)
out=[]
for name,n in [('empty',3),('added',9),('unchanged',12),('nonempty',21),('all',24)]:
    ids=[c for c in cases if group(c)==name or name=='nonempty' and group(c)!='empty' or name=='all']
    assert len(ids)==n
    row=dict(group=name,triplets=n)
    for method in ['native','graph_native','graph_corr']:
        row[method+'_mm']=average(ids,method,'cd20_mm')
        row[method+'_recall_pct']=average(ids,method,'recall_1mm')*100
    for tag,key in [('raw','raw_cd20_mm'),('primary','cd20_mm'),('four','four_cd20_mm')]:
        row[tag+'_reduction_mm']=average(ids,'native',key)-average(ids,'graph_corr',key)
    row['primary_wins']=sum(float(scores[i,'native']['cd20_mm'])>float(scores[i,'graph_corr']['cd20_mm']) for i in ids)
    row['contribution_mm']=row['primary_reduction_mm']*n/len(cases)
    out.append(row)
assert abs(sum(r['contribution_mm'] for r in out[:3])-out[-1]['primary_reduction_mm'])<1e-12
with (base/'graph_groups.csv').open('w',newline='',encoding='utf8') as fh:
    w=csv.DictWriter(fh,fieldnames=out[0].keys(),lineterminator='\n')
    w.writeheader()
    w.writerows(out)
print('Verified 24 triplets. The last two rows aggregate overlapping groups.')
