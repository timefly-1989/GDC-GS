"""Audit camera-graph decisions and reproduce the summary. Python 3.10+, standard library."""
import csv
import itertools
import json
import statistics
from pathlib import Path

HERE=Path(__file__).resolve().parent
REC=HERE/'records'
RULE=dict(max_error_px=2.,angle_deg=[2.,100.],patch_radius=4,min_std_255=4.,grid=4,min_cells_per_image=3,min_tracks=12)
mean=statistics.mean
def load(p):
    return json.loads(p.read_text(encoding='utf-8'))
def save(name,rows):
    cols=list(dict.fromkeys(k for r in rows for k in r))
    with (HERE/name).open('w',newline='',encoding='utf-8') as o:
        w=csv.DictWriter(o,fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
def reach(graph):
    # A weakly connected graph need not be strongly connected for 9 views.
    vertices=set(graph)
    touched=set()
    work=[min(vertices)]
    while work:
        i=work.pop()
        if i in touched:
            continue
        touched.add(i)
        work.extend(j for j in vertices-touched if j in graph[i] or i in graph[j])
    return int(touched==vertices)
def verify(r):
    init=r['initialization']
    assert init['unit']=='metre' and init['points']>=12 and not init['reference_used_for_initialization']
    assert [v['view'] for v in init['images']]==r['views']
    assert r['rule']==RULE
    ids=sorted(f'{v:04d}' for v in r['views'])
    assert [tuple(p['views']) for p in r['pairs']]==list(itertools.combinations(ids,2))
    for a in ids:
        base=[]
        good=[]
        for p in r['pairs']:
            if a not in p['views']:
                continue
            b=next(i for i in p['views'] if i!=a)
            d,h=p['distance_m'],p['axis_deg']
            if .01<d<3. and h<45.:
                base.append((d,h,b))
            assert 0<=p['qualified_tracks']<=p['shared_interior_tracks']
            assert 0<=min(p['cells'])<=max(p['cells'])<=16
            assert p['eligible']==(p['qualified_tracks']>=12 and min(p['cells'])>=3)
            if p['eligible']:
                good.append((-p['score'],b))
        pose=[i[-1] for i in sorted(base)[:4]]
        ext=pose+[b for _,b in sorted(good) if b not in pose]
        assert pose==r['original'][a] and ext==r['expanded'][a]

def audit_totals():
    with (HERE/'rock_audit.csv').open() as f:
        records=list(csv.DictReader(f))
    by_pair={(r['case'],r['a'],r['b']):r for r in records}
    assert len(records)==len(by_pair)==36
    for case in load(REC/'rock_plan.json'):
        rec=load(REC/(case['name']+'.json'))
        for pair in rec['pairs']:
            r=by_pair[(rec['name'],*pair['views'])]
            assert int(r['interior'])==pair['shared_interior_tracks']
            assert int(r['qualified'])==pair['qualified_tracks']
            assert int(r['min_cells'])==min(pair['cells'])
            assert int(r['eligible'])==int(pair['eligible'])
            assert 0<=int(r['near_05'])<=int(r['near_1'])<=int(r['near_2'])<=int(r['interior'])
            assert 0<=int(r['both_masks'])<=int(r['interior'])
    totals=[]
    for cls in ['1','0']:
        group=[r for r in records if r['case'].startswith('rock_empty_') and r['eligible']==cls]
        row=dict(eligible=cls,pairs=len(group),coverage_only_failure=sum(
            int(r['qualified'])>=12 and int(r['min_cells'])<3 for r in group))
        row.update({k:sum(int(r[k]) for r in group) for k in ['interior','both_masks','near_05','near_1','near_2','qualified']})
        totals.append(row)
        print('Rock empty',row)
    save('rock_empty_audit.csv',totals)

def main():
    inputs=[]
    links=[]
    with (HERE/'visibility.csv').open() as f:
        vis={(int(t['scan']),int(t['left']),int(t['right'])):float(t['jaccard']) for t in csv.DictReader(f)}
    assert len(vis)==288
    panel={v['name']:v for v in load(REC/'rock_plan.json')}
    assert len(panel)==8
    for scan in sorted(set(s[0] for s in vis)):
        ids=sorted({k for s,a,b in vis if s==scan for k in (a,b)})
        assert len(ids)==9
        for vs in (ids[::2],ids):
            panel[f'dtu_{scan:03d}_{len(vs)}']=dict(views=vs)
    assert len(panel)==24
    for name in sorted(panel):
        r=load(REC/(name+'.json'))
        assert r['name']==name and panel[name]['views']==r['views']
        n=len(r['views'])
        scan=int(name.split('_')[1]) if name.startswith('dtu') else None
        group=f'dtu_{n}' if scan else ('rock_empty' if name.startswith('rock_empty') else name)
        meta=dict(group=group,case=name,n=n,views=' '.join(map(str,r['views'])),status=r['status'])
        if r['status']!='ok':
            inputs.append(meta)
            continue
        verify(r)
        orig,expanded=r['original'],r['expanded']
        row=dict(**meta,points=r['initialization']['points'],all=n*(n-1),
                 pose=sum(map(len,orig.values())),expanded=sum(map(len,expanded.values())),
                 isolated_pose=sum(not v for v in orig.values()),isolated_expanded=sum(not v for v in expanded.values()),
                 connected_pose=reach(orig),connected_expanded=reach(expanded),graph_s=r['graph_seconds'])
        if not scan:
            assert max(abs(a-b) for a,b in zip(sorted(p['axis_deg'] for p in r['pairs']),panel[name]['axis_deg']))<1e-5
        for p in r['pairs']:
            a,b=p['views']
            for i,j in [(a,b),(b,a)]:
                category='pose' if j in orig[i] else ('added' if j in expanded[i] else 'excluded')
                links.append(dict(group=group,case=name,source=i,target=j,category=category,
                                  axis_deg=p['axis_deg'],distance_m=p['distance_m'],
                                  interior=p['shared_interior_tracks'],qualified=p['qualified_tracks'],
                                  min_cells=min(p['cells']),jaccard=vis[scan,int(a),int(b)] if scan else ''))
        if scan:
            for tag,classes in dict(all=['pose','added','excluded'],kept=['pose','added'],pose=['pose'],
                                    added=['added'],excluded=['excluded']).items():
                vals=[l['jaccard'] for l in links if l['case']==name and l['category'] in classes]
                row['J_'+tag]=mean(vals) if vals else ''
        inputs.append(row)
    summary=[]
    for group in sorted({r['group'] for r in inputs}):
        attempted=[r for r in inputs if r['group']==group]
        ok=[r for r in attempted if r['status']=='ok']
        line=dict(group=group,attempted=len(attempted),initialized=len(ok))
        if ok:
            line.update({k:sum(r[k] for r in ok) for k in ['n','all','pose','expanded','isolated_pose','isolated_expanded','connected_pose','connected_expanded']})
            line.update(nonempty_pose=sum(r['pose']>0 for r in ok),nonempty_expanded=sum(r['expanded']>0 for r in ok),
                        excluded_fraction=1-line['expanded']/line['all'],mean_graph_s=mean(r['graph_s'] for r in ok))
            if group.startswith('dtu'):
                paired=[r for r in ok if r['J_excluded']!='' and r['J_added']!='']
                line.update(J_all=mean(r['J_all'] for r in ok),J_kept=mean(r['J_kept'] for r in ok),
                            J_positive=sum(r['J_kept']>r['J_all']+1e-12 for r in ok),
                            J_same=sum(abs(r['J_kept']-r['J_all'])<=1e-12 for r in ok),paired_n=len(paired))
                if paired:
                    line.update(J_added_paired=mean(r['J_added'] for r in paired),
                                J_excluded_paired=mean(r['J_excluded'] for r in paired))
        summary.append(line)
        print(group,line)
    save('cases.csv',inputs)
    save('directions.csv',links)
    save('summary.csv',summary)
    audit_totals()

if __name__=='__main__':
    main()
