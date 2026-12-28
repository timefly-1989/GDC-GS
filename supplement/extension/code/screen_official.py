from prepare import *
from itertools import combinations
import numpy as np,pycolmap,csv
from adjacency import _view,_pair
def edges(a):
    return {tuple(sorted((i,j))) for i,v in a.items() for j in v}
def calc(src):
    m=pycolmap.Reconstruction(str(src/'sparse/0'))
    imgs={Path(f.name).stem:f for f in m.images.values()}
    assert len(imgs)==3
    v={k:_view(m,f,src) for k,f in imgs.items()}
    orig=set(); ps=[]
    for a,b in combinations(sorted(v),2):
        d=np.linalg.norm(v[a][0]-v[b][0])
        rays=[np.asarray(imgs[x].cam_from_world().matrix())[2,:3] for x in (a,b)]
        angle=np.degrees(np.arccos(np.clip(rays[0]@rays[1],-1,1)))
        if .01<d<3. and angle<45:orig.add((a,b))
        ps.append(dict(_pair(m,a,b,v),axis=float(angle),dist=float(d)))
    full=orig|{tuple(p['views']) for p in ps if p['eligible']}
    cnt=orig|{tuple(p['views']) for p in ps if p['shared_interior_tracks']>=12}
    return orig,full,cnt,ps
def screen():
    a=load(R/'adjacency.json')
    for c in load(R/'manifest.json')['cases']:
        o,g,n,ps=calc(P/'data/dpgs_r16_inputs/validation'/c)
        assert o==edges(a[c]['original']) and g==edges(a[c]['neighbors'])
    rows=[];detail={};eligible=[];excluded=[]
    for s in load(P/'results/r15_continuation/test_official_camera_candidates/triplets.json')['scenes']:
        n=s['scan']
        for level in ['low','high']:
            for rank,t in enumerate(s[level],1):
                c=key(n,t)
                src=P/'data/dpgs_r16_inputs/test'/c
                f=src/'initialization.json'
                basic=dict(case=c,level=level,scan=n,rank=rank,overlap=t['jaccard_mean'])
                if not f.is_file() or load(f)['points']<12:
                    excluded.append(basic|dict(reason='no_initialization' if not f.is_file() else 'under_12'))
                    continue
                o,g,count,ps=calc(src)
                if (W/'warm'/c/'graph.json').is_file():
                    adj=load(W/'warm'/c/'graph.json')
                    assert o==edges(adj['original']) and g==edges(adj['neighbors'])
                row=basic|dict(points=load(f)['points'],original=len(o),expanded=len(g),count=len(count),changed=int(o!=g),different=int(g!=count),removed=len(count-g),isolated_before=3-len(set().union(*o)),isolated_after=3-len(set().union(*g)))
                rows.append(row)
                detail[c]=dict(pairs=ps,original=sorted(o),expanded=sorted(g),count=sorted(count))
                if level=='low' and not o and n not in [24,37,40,55] and len(eligible)<3 and n not in [r['scan'] for r in eligible]:
                    eligible.append(row)
        print(n,len(rows),len(excluded))
    for name,data in [('all_screen.csv',rows),('all_screen_excluded.csv',excluded)]:
        with open(W/name,'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
    write(W/'all_screen_details.json',detail)
    write(W/'stress_plan.json',dict(selection='First available initially empty low triplet per object from the next three distinct objects in registered order (after excluding 24,37,40,55), >=12 initialized points irrespective of expansion or score.',panel=eligible,arms=['native','graph_native','graph_corr']))
    print(eligible)
if __name__=='__main__':screen()