"""Verify camera-edge counts, fit diagnostics and event summaries with Python 3.10+."""
from pathlib import Path
from collections import Counter
import csv,json,math
from statistics import mean,median
D=Path(__file__).resolve().parent
def records(filename):
    with (D/filename).open(encoding='utf-8-sig') as h:
        return list(csv.DictReader(h))
def report():
    pairs=records('camera_pairs.csv')
    runs=records('training_runs.csv')
    fits=records('training_psnr.csv')
    scores=records('triplet_scores.csv')
    assert (len(pairs),len(runs),len(fits),len(scores))==(72,132,144,348)
    keys={d['triplet'] for d in pairs}
    assert len(keys)==24
    ol=[]; isolates=[0,0]; directed=[0,0]; empty=[]; changed=0
    for k in sorted(keys):
        group=[r for r in pairs if r['triplet']==k]
        s=next(r for r in scores if r['triplet']==k and r['method']=='native')
        assert len(group)==3
        assert len({r['triplet_overlap'] for r in group})==1
        ol.append(float(group[0]['triplet_overlap']))
        for p in group:
            valid=int(p['qualified_tracks'])>=12 and min(int(p['cells_i']),int(p['cells_j']))>=3
            assert valid==bool(int(p['eligible']))
            assert bool(int(p['final']))==(valid or bool(int(p['initial'])))
        for j,key in enumerate(['initial','final']):
            edges=[p for p in group if int(p[key])]
            assert len(edges)==int(s[['original_edges','expanded_edges'][j]])
            directed[j]+=2*len(edges)
            isolates[j]+=3-len({p[f] for p in edges for f in ['view_i','view_j']})
            if not edges and j==0:empty.append(k)
        changed+=s['original_edges']!=s['expanded_edges']
    assert isolates==[27,10] and directed==[50,92] and changed==12
    print('Original / expanded directed edges',directed,'isolated cameras',isolates)
    print('Triplet Jaccard mean (min, median, max)',min(ol),median(ol),max(ol))
    print('Initially edgeless',empty)
    for m in ['bounded','corr','graph_corr']:
        vals=[int(row['propagation_calls']) for row in runs if row['method']==m and row['triplet'] in empty]
        assert len(vals)==3 and (min(vals)>0 if m=='graph_corr' else max(vals)==0)
    for mid in ('native','graph_native','graph_corr'):
        rs=[r for r in runs if r['method']==mid]
        print(mid,'mean continuation seconds',mean(float(r['seconds']) for r in rs))
    for mid in ('native','graph_corr'):
        fit=[float(r['psnr_db']) for r in fits if r['method']==mid]
        assert len(fit)==72
        print(mid,'mean training PSNR (dB)',mean(fit))
    totals=Counter()
    for row in runs:
        if row['method']=='graph_corr':
            for k in ('available','sampled','corrected','gradient_sign_changed','limit_violations','sum_abs_mm'):
                totals[k]+=float(row[k])
    assert totals['corrected']==85358764 and totals['gradient_sign_changed']==40699453 and not totals['limit_violations']
    print('Training counts',dict(totals))
    print('Fraction corrected',totals['corrected']/totals['available'])
    print('Fraction changing signs',totals['gradient_sign_changed']/totals['available'])
    c=json.loads((D/'calibration_moments.json').read_bytes())
    for j,row in enumerate(c['bins']):
        A,B,C=row['Ep2'],row['Em2'],row['Epm']
        raw=(A-C)/(A+B-2*C)
        assert math.isclose(max(0,min(1,raw)),row['eta'])
        print('Bin',j,'accepted with reference',sum(r['n'] for r in row['per_scene'].values()),'unconstrained',raw,'applied',row['eta'])
    m=json.loads((D/'replay_metrics.json').read_bytes())
    print('Replay candidates',sum(x['accepted'] for x in m.values()))
    for field in ['mae_before','mae_after','all_labelled_mae_change']:
        print(field,mean(x['corr'][field] for x in m.values()))
if __name__=='__main__':report()
