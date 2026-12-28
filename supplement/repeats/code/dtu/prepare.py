from pathlib import Path
import os,sys,json,shutil,hashlib,csv,subprocess
W=Path(__file__).resolve().parent
P=W.parents[1]
R=P/'results/r18_development_20261217'
B=P/'results/r19_extra_20261222'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
def write(p,obj):
    if p.exists():assert load(p)==obj,p
    else:p.write_text(json.dumps(obj,indent=2))
if __name__=='__main__':
    m=load(R/'manifest.json')
    for p,h in m['versions'].items():assert sha(P/p)==h,p
    excluded={int(x[4:7]) for x in m['cases']}|set(load(R/'calibration.json')['scenes'])|{24}|{int(x.name[4:7]) for x in (B/'scores').glob('scan*')}
    candidates={}
    for row in csv.DictReader((B/'all_screen.csv').open()):
        n=int(row['scan'])
        if n in excluded or row['original']!='0' or row['level']!='low':continue
        if n not in candidates or int(row['rank'])<int(candidates[n]['rank']): candidates[n]=row
    assert sorted(candidates)==[97,105,114],candidates
    panel=[candidates[n] for n in sorted(candidates)]
    for row in panel:
        case=row['case']
        src=P/'data/dpgs_r16_inputs/test'/case
        f=src/'initialization.json'
        assert load(f)['points']==int(row['points'])>=12
        row['init_sha']=sha(f)
        dest=W/'input'/case
        dest.mkdir(exist_ok=True,parents=True)
        for fn in ('images','sparse','dense','initialization.json'):
            if (src/fn).is_dir():shutil.copytree(src/fn,dest/fn,dirs_exist_ok=True)
            else:shutil.copy2(src/fn,dest/fn)
    plan=dict(panel=panel,excluded_objects=sorted(excluded),selection='All remaining DTU objects with an initially empty graph, prior topology screen allowed. Exclude calibration, development, engineering scan 24 and all R19 reconstructed objects. Lowest recorded rank per eligible object. No outcome or recovery filter.',base=sha(R/'manifest.json'),screen=sha(B/'all_screen.csv'),seeds=[1,2,3],arms=['native','graph_native','complete','graph_corr'],duplicate_rule='reuse graph_native if expanded equals complete, including order',protocol='Fixed shared warmup per triplet. Independent Python source generator per seed for all arms, reseed after safe_state. 3000->10000. Score visible CD20 (lower), precision, recall, F1 at 1 mm. Mean seeds within each object then equal objects. Primary comparison graph_native against native. Record both mesh versions and all failures.')
    write(W/'plan.json',plan)
    print(plan,flush=True)
    subprocess.run([sys.executable,'scripts/prepare_metric3d_normals.py','--repo','repos/DP-GS/Metric3D','--checkpoint','weights/metric_depth_vit_large_800k.pth','--input',W/'input','--cache',W/'normals','--receipt',W/'normals.json'],check=True)

