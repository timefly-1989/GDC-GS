"""Four development policies, matched geometry and recorded continuation costs.

Python 3.10+, standard library. Run from any directory, with an optional path
to the root of the statistical supplement when this folder is stored separately.
"""
import csv
import json
import random
import sys
import itertools
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean, median

OUT = Path(__file__).resolve().parent
BASE = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT.parent


def read(path):
    with path.open('r', encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write(filename, rows):
    with (OUT / filename).open('w', encoding='utf-8', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sid(case):
    return int(case[4:7])


def interval(x):
    # Same seeded, 10,000-resample paired scene percentile convention as R18.
    assert len(x) == 8
    rng = random.Random(20261217)
    samples = sorted(sum(x[rng.randrange(8)] for i in range(8)) / 8 for _ in range(10000))

    def percentile(p):
        i = p * (len(samples) - 1)
        t = int(i)
        return samples[t] + (samples[t+1] - samples[t]) * (i - t)

    count = sum(abs(sum(s * v for v, s in zip(x, signs))) >= abs(sum(x)) - 1e-12
                for signs in itertools.product((-1, 1), repeat=8))
    return percentile(.025), percentile(.975), count / 256


methods = ['native', 'graph_native', 'complete', 'graph_corr']
scores = {(r['triplet'], r['method']): r for r in read(BASE / 'triplet_scores.csv')
          if r['round_id'] == 'R18' and r['arm_type'] == 'main' and r['method'] in methods}
scores.update({(r['case'], r['mode']): r for r in read(BASE / 'extension/r19_scores.csv')
               if r['mode'] == 'complete' and r['seed'] == '0'})
cases = sorted({c for c, m in scores})
assert len(scores) == 88 and len(cases) == 24
assert set(Counter(map(sid, cases)).values()) == {3}
plan = json.loads((BASE / 'extension/plan.json').read_bytes())
inputs = {r['triplet']: r for r in read(BASE / 'r18_inputs.csv')}
registry = {(r['triplet'], r['method']): r for r in read(BASE / 'training_runs.csv')}
edge_counts = {c: (int(scores[c, 'native']['original_edges']), int(scores[c, 'native']['expanded_edges']))
               for c in cases}
groups = {
    'all': cases,
    'different': [c for c in cases if edge_counts[c][1] < 3],
    'same': [c for c in cases if edge_counts[c][1] == 3],
    'empty': [c for c in cases if edge_counts[c][0] == 0],
    'nonempty': [c for c in cases if edge_counts[c][0] > 0],
    'different_nonempty': [c for c in cases if 0 < edge_counts[c][0] and edge_counts[c][1] < 3],
    'expanded_nonempty': [c for c in cases if 0 < edge_counts[c][0] < edge_counts[c][1]],
    'original_unchanged': [c for c in cases if edge_counts[c][0] == edge_counts[c][1]]
}
assert groups['empty'] == sorted(plan['dev_empty'])
assert groups['different'] == sorted(plan['dev_changed_by_all'])
assert set(scores) == {(c, m) for c in cases for m in methods if m != 'complete' or c in groups['different']}

# Worker time windows identify overlapping jobs on the same assigned device.
# They are not themselves the continuation times, nor are they GPU traces.
jobs = read(OUT / 'clock_records.csv')
assert Counter(j['batch'] for j in jobs) == {'R18': 180, 'R19': 88}
clocks = {}
for job in jobs:
    job['begin'] = datetime.fromisoformat(job['worker_start'])
    job['end'] = datetime.fromisoformat(job['worker_end'])
    assert job['begin'] < job['end']
for job in jobs:
    if not job['receipt_sha256']:
        continue
    case, method = job['case'], job['mode']
    r = scores[case, method]
    if method == 'complete':
        assert job['receipt_sha256'] == r['training_sha256']
        assert inputs[case]['checkpoint_sha256'] == r['warm_sha256']
        assert r['used_edges'] == '3' and r['seed'] == '0'
        assert job['calls'] == r['propagation_calls']
    else:
        log = registry[case, method]
        assert job['receipt_sha256'] == log['receipt_sha256']
        assert float(job['continuation_s']) == float(log['seconds']) == float(r['continuation_seconds'])
        assert job['calls'] == log['propagation_calls']
    job['overlap'] = int(any(
        j is not job and j['device'] == job['device'] and j['batch'] == job['batch']
        and j['begin'] < job['end'] and job['begin'] < j['end'] for j in jobs))
    clocks[case, method] = job
assert set(clocks) == set(scores)

mesh_metrics = ['cd20_mm', 'raw_cd20_mm', 'accuracy_cd20_mm', 'completeness_cd20_mm',
                'precision_1mm', 'recall_1mm', 'fscore_1mm', 'fscore_2mm']
metrics = mesh_metrics + ['continuation_s', 'peak_reserved_GiB']
obs = {}
for c in cases:
    for m in methods:
        use = 'graph_native' if m == 'complete' and c in groups['same'] else m
        r, job = scores[c, use], clocks[c, use]
        assert scores[c, 'native']['reference_points'] == r['reference_points']
        initial, selected = edge_counts[c]
        edges = initial if m == 'native' else 3 if m == 'complete' else selected
        row = dict(case=c, scene=sid(c), method=m, recorded_method=use, batch=job['batch'],
                   reused=int(use != m), original_edges=initial, selected_edges=selected, used_edges=edges,
                   **{k: float(r[k]) * (1 if k.endswith('_mm') else 100) for k in mesh_metrics},
                   continuation_s=float(job['continuation_s']),
                   peak_reserved_GiB=float(job['peak_reserved_bytes']) / (2**30),
                   propagation_calls=job['calls'], other_worker_overlap=job['overlap'])
        obs[c, m] = row
write('case_scores.csv', list(obs.values()))
summaries = []
comparisons = []
for label, cs in groups.items():
    scenes = sorted(set(map(sid, cs)))
    for m in methods:
        rows = [obs[c, m] for c in cs]
        summaries.append(dict(
            subset=label, method=m, inputs=len(cs), scenes=len(scenes),
            reused=sum(r['reused'] for r in rows), other_worker_overlap=sum(r['other_worker_overlap'] for r in rows),
            edges=sum(r['used_edges'] for r in rows),
            **{k: mean(r[k] for r in rows) for k in metrics},
            median_s=median(r['continuation_s'] for r in rows),
            calls=sum(int(r['propagation_calls']) for r in rows) if m != 'native' else ''))
    for a, b in [('graph_corr', 'complete'), ('graph_native', 'complete'),
                 ('graph_corr', 'graph_native'), ('graph_native', 'native'), ('graph_corr', 'native')]:
        for k in ['cd20_mm', 'raw_cd20_mm', 'precision_1mm', 'recall_1mm', 'fscore_1mm', 'continuation_s']:
            # Positive = lower error or elapsed seconds, or higher score for method a.
            increases = k in ('precision_1mm', 'recall_1mm', 'fscore_1mm')
            diff = {c: (obs[c, a][k] - obs[c, b][k]) * (1 if increases else -1) for c in cs}
            objects = [mean(v for c, v in diff.items() if sid(c) == scene) for scene in scenes]
            lo, hi, p = interval(objects) if label == 'all' and k != 'continuation_s' else ('', '', '')
            comparisons.append(dict(
                subset=label, method=a, reference=b, metric=k,
                unit='pp' if increases else 's' if k == 'continuation_s' else 'mm',
                input_mean=mean(diff.values()), input_median=median(diff.values()),
                wins=sum(v > 0 for v in diff.values()), ties=sum(v == 0 for v in diff.values()),
                losses=sum(v < 0 for v in diff.values()), inputs=len(cs),
                scene_mean=mean(objects), scene_wins=sum(v > 0 for v in objects), scenes=len(scenes),
                lo95=lo, hi95=hi, exact_sign_flip_p=p))
write('summary.csv', summaries)
write('contrasts.csv', comparisons)

# Counterfactual enumeration over cached pair-confidence maps at iteration 3,000.
directions = read(OUT / 'anchor_directions.csv')
pairs = {(r['triplet'], r['view_i'], r['view_j']): r for r in read(BASE / 'camera_pairs.csv')}
assert len(directions) == 144 and len(pairs) == 72
assert {(r['case'], r['source'], r['target']) for r in directions} == (
    set(pairs) | {(k, j, i) for k, i, j in pairs})
counts = [k for k in directions[0] if k not in ('case','source','target','initial','selected','source_cache_sha256')]
for r in directions:
    c = r['case']
    edge = pairs[c, *sorted((r['source'], r['target']))]
    assert (edge['initial'], edge['final']) == (r['initial'], r['selected'])
    assert r['source_cache_sha256'] in {inputs[c][f'view_{i:02d}_sha256'] for i in range(3)}
    for k in counts + ['initial', 'selected']:
        r[k] = int(r[k])
    assert 0 <= r['visible_1mm'] <= r['visible_2mm'] <= r['visible_5mm'] <= r['target_ref'] <= r['source_ref'] <= r['anchors']
    for t in (1, 2, 5):
        assert 0 <= r[f'bad_5px_{t}mm'] <= r[f'bad_2px_{t}mm'] <= r[f'bad_1px_{t}mm'] <= r[f'visible_{t}mm']


def pool(v):
    total = {key: sum(row[key] for row in v) for key in counts}
    rates = {f'over_{px}px_{mm}mm_pct':
             (100 * total[f'bad_{px}px_{mm}mm'] / total[f'visible_{mm}mm']
              if total[f'visible_{mm}mm'] else '')
             for mm in (1, 2, 5) for px in (1, 2, 5)}
    return dict(directions=len(v), **total, **rates)


strata = {
    'native': lambda r: r['initial'],
    'selected': lambda r: r['selected'],
    'complete': lambda r: True,
    'added': lambda r: r['selected'] and not r['initial'],
    'complete_only': lambda r: not r['selected'],
}
by_case, geometry = [], []
for name, keep in strata.items():
    arm = [r for r in directions if keep(r)]
    for c in cases:
        by_case.append(dict(case=c, edge_set=name, **pool([r for r in arm if r['case'] == c])))
    for label, cs in groups.items():
        v = [r for r in arm if r['case'] in cs]
        per_input = [r['over_2px_2mm_pct'] for r in by_case if r['case'] in cs
                     and r['edge_set'] == name and r['over_2px_2mm_pct'] != '']
        geometry.append(dict(subset=label, edge_set=name, inputs=len(cs), labeled_inputs=len(per_input),
                             input_mean_2px_2mm_pct=mean(per_input) if per_input else '', **pool(v)))
write('anchor_case.csv', by_case)
write('anchor_summary.csv', geometry)
g = {(r['case'], r['edge_set']): r for r in by_case}
anchor_pairs = []
for mm in (1, 2, 5):
    for px in (1, 2, 5):
        field = f'over_{px}px_{mm}mm_pct'
        differences = {c: g[c, 'complete'][field] - g[c, 'selected'][field] for c in cases}
        assert all(differences[c] == 0 for c in groups['same'])
        scene_values = [mean(differences[c] for c in cases if sid(c) == scene)
                        for scene in sorted(set(map(sid, cases)))]
        lo, hi, p = interval(scene_values)
        anchor_pairs.append(dict(visibility_mm=mm, threshold_px=px, cases=len(cases),
                                 selected_mean_pct=mean(g[c,'selected'][field] for c in cases),
                                 complete_mean_pct=mean(g[c,'complete'][field] for c in cases),
                                 reduction_pp=mean(scene_values), lo95=lo, hi95=hi,
                                 exact_sign_flip_p=p, wins=sum(x>0 for x in differences.values()),
                                 ties=sum(x==0 for x in differences.values()),
                                 losses=sum(x<0 for x in differences.values()),
                                 scenes=len(scene_values), scene_wins=sum(x>0 for x in scene_values)))
write('anchor_contrasts.csv', anchor_pairs)
print('Verified 88 distinct continuations, 96 policy entries and 144 directed frozen caches.')
for row in summaries:
    if row['subset'] in ('all', 'different', 'empty'):
        print(row['subset'], row['method'], *(round(row[k],4) for k in ['cd20_mm', 'fscore_1mm', 'continuation_s', 'median_s']), row['other_worker_overlap'])
for row in geometry:
    if row['subset'] == 'all':
        print(row['edge_set'], row['bad_2px_2mm'], row['visible_2mm'], round(row['over_2px_2mm_pct'],4))
