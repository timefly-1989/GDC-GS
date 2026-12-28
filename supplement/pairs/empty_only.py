"""Exploratory policy recombination, not new fits. Run after analyze.py."""
from pathlib import Path
import csv,itertools
from statistics import mean
root=Path(__file__).parent
raw={(r['case'],r['method']):r for r in csv.DictReader((root/'case_scores.csv').open())}
cases=sorted(set(c for c,m in raw))
empty=[c for c in cases if int(raw[c,'native']['original_edges'])==0]
assert len(cases)==24 and len(empty)==3
def save(name,rows):
    with (root/name).open('w',newline='',encoding='utf8') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
out=[];caselevel=[]
for m in ['native','graph_native','complete','graph_corr']:
    chosen=[raw[c,m if c in empty else 'native'] for c in cases]
    caselevel.extend(dict(rule=m,**r) for r in chosen)
    metrics=['cd20_mm','raw_cd20_mm','precision_1mm','recall_1mm','fscore_1mm']
    agg={k:mean(float(r[k]) for r in chosen) for k in metrics}
    effects=[mean(float(raw[r['case'],'native']['cd20_mm'])-float(r['cd20_mm']) for r in chosen[j:j+3]) for j in range(0,24,3)]
    p=mean(int(abs(sum(x*y for x,y in zip(effects,s)))>=abs(sum(effects))-1e-12) for s in itertools.product([-1,1],repeat=8))
    row=dict(empty_arm=m,switched=sum(r['method']!='native' for r in chosen),**agg,delta_mm=mean(effects),signflip_p=p)
    out.append(row)
    print(row)
save('empty_only.csv',out)
save('empty_only_cases.csv',caselevel)
