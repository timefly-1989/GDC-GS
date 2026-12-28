"""Verify a copy of the R18 snapshot with Python 3.10+, using the standard library."""
from collections import Counter
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import diagnostics

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def audit(run):
    manifest=read(run/'manifest.json')
    queue=read(run/'queue.json')
    assert manifest['development_only'] and queue['development_only']
    assert len(set(manifest['cases']))==24
    assert set(manifest['control_cases'])<=set(manifest['cases'])
    jobs=[tuple(j) for shard in queue['jobs'] for j in shard]
    counts=Counter(m for _,m in jobs)
    assert len(jobs)==len(set(jobs))==180
    assert Counter({m:24 for m in manifest['modes']+manifest['external']})+Counter({m:6 for m in manifest['controls']})==counts
    scripts=Path(__file__).resolve().parents[1]
    for name,h in {**manifest['versions'],**queue['hashes']}.items():
        if name.startswith('scripts/'):
            assert sha(scripts/Path(name).relative_to('scripts'))==h, name
        if name.startswith('results/'):
            assert sha(run/Path(name).name)==h,name
    report=read(run/'report.json')
    assert not report['decision']['test_authorized'] and not report['test_authorized']
    assert sha(run/'manifest.json')==report['manifest_sha256']
    for name,h in report['output_sha256'].items():
        assert sha(run/name)==h,name
    diag=diagnostics.inspect(run,manifest)
    assert not diag['errors'],diag['errors']
    assert report['queue']['scored']<=diag['verified']
    assert all(report['arms'][m]['scored']==24 for m in report['groups']['r16'])
    with (run/'pairs.csv').open(encoding='utf-8-sig',newline='') as stream:
        pairs=list(csv.DictReader(stream))
    matched=0
    for row in pairs:
        if row['paired']!='1': continue
        for name in ('cd20_mm','recall_1mm','single_view_recall_1mm','fscore_1mm'):
            x,y,delta=(row[key+name] for key in ('ref_','method_','delta_'))
            if not x or not y:
                assert not delta
                continue
            assert abs(float(y)-float(x)-float(delta))<1e-10
        matched+=1
    if (run/'clusters.json').is_file():
        clusters=read(run/'clusters.json')
        assert not clusters['errors'],clusters['errors']
        for k,d in clusters['rows'].items():
            assert d['registered_mesh_verified'] and 0<=d['four']['cd20_mm']<=20,k
    print('verified',diag['verified'],'reported',report['queue']['scored'],
          'legacy',168,'paired rows',matched,'test authorized',False)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    audit(parser.parse_args().run.resolve())
