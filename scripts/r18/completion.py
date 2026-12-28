"""Create a dated closeout from R18 scores. Leave test authorization unchanged."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from uuid import uuid4

CD = 'cd20_mm'
R = 'recall_1mm'
S = 'single_view_recall_1mm'

def read(path):
    return json.loads(path.read_text('utf-8-sig'))

def save(path, body):
    tmp = path.with_name('.'+path.name+uuid4().hex)
    tmp.write_text(body,encoding='utf-8')
    os.replace(tmp,path)

def summarize(run):
    r=read(run/'report.json')
    audit=read(run/'post_audit.json')
    diagnostics=read(run/'diagnostics.json')
    files=['report.md','pairs.csv','report.json','manifest.json','queue.json','environment.json',
           'calibration.json','offline_validation.json','adjacency.json','post_audit.json',
           'post_audit.md','diagnostics.json','diagnostics.md','matcher_test.log']
    hashes={p:hashlib.sha256((run/p).read_bytes()).hexdigest() for p in files}
    assert all(hashes[p]==sha for p,sha in r['output_sha256'].items())
    assert r['manifest_sha256']==audit['manifest_sha256']==hashes['manifest.json']
    assert not r['test_authorized'] and not r['decision']['test_authorized']
    q=r['queue']
    issues={arm:{k:v for k,v in a['status'].items() if v not in ('scored','empty_penalty')}
            for arm,a in r['arms'].items() if not arm.startswith('r16_')}
    issues={k:v for k,v in issues.items() if v}
    raw={k:v['paired'] for k,v in audit['arms'].items()}
    complete=(not issues and q['complete'] and q['scored']==180 and diagnostics['verified']==180
              and not diagnostics['errors'] and all(t['expected']==t['paired'] for t in audit['arms'].values())
              and all(r['arms'][k]['scored']==24 for k in r['groups']['r16']))
    main=r['comparisons']['graph_corr_vs_native']
    verdict={None:'主矩阵未齐，暂无准入判断。',True:'达到开发集几何条件，仍需复核完整度、稳定性与成本。',
             False:'未达到开发集几何条件，保留原基线。'}[r['decision']['passes_geometry']]
    sign='已齐' if complete else '未齐'
    stamp=datetime.now(timezone.utc).isoformat()
    lines=['# R18 开发验证检查记录','',f"生成时间为 {stamp}。本次检查的评分和原始网格复评{sign}。请以最新的[配对报告](report.md)为准。",'',
           f"已评 {q['scored']}/{q['expected']}，原始网格复评包含 R16 的 {sum(v for k,v in raw.items() if k.startswith('r16_'))}/168 项、R18 的 {sum(v for k,v in raw.items() if k.startswith('r18_'))}/132 项。训练或外部协议记录异常 {len(diagnostics['errors'])} 项。",
           '',verdict+'本轮不启动正式测试。','','## 组合方法相对各对照的变化','',
           '每行只使用双方都有评分的三图组合，差值为 graph_corr 减去对照。CD20 与 P90 单位为 mm，召回差用百分点。覆盖不全时各行样本可能不同。','',
           '| 对照 | 已配对 | 胜出场景 | CD20 差 | P90 差 | 总体 R1 差 | 单视 R1 差 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for t in r['comparisons'].values():
        if t['method']!='graph_corr':
            continue
        def diff(k,scale):
            v=t['metrics'].get(k,{})
            return '—' if not v else f"{scale*v['difference']:+.4f}"
        row=[t['reference'],f"{t['paired_cases']}/{t['expected']}",f"{t['scene_wins']}/{t['paired_scenes']}",
             diff(CD,1),diff('p90_cd20_mm',1),diff(R,100),diff(S,100)]
        lines.append('| '+' | '.join(row)+' |')
    lines+=['','## 原始网格与重复训练','']
    combo=audit['comparisons']['r18_graph_corr']
    if combo['cases']:
        d=combo['method_minus_reference']
        lines.append(f"原始和后处理网格均齐全的 {len(combo['cases'])} 组中，组合方法相对同期原始 DP-GS 的 CD20 差在处理前为 {d['raw'][CD]:+.4f} mm，处理后为 {d['post'][CD]:+.4f} mm。")
        if d['raw'][CD]*d['post'][CD]<0:
            lines.append('两种网格上的差值方向相反，需先核查连通分量筛选。')
    cases=sorted(set(main['cases']) & set(r['comparisons']['native_repeat_vs_native']['cases']))
    variability=[]
    for case in cases:
        def cd(name):
            return read(run/'validation_matrix'/case/name/'visible_score.json')['visible'][CD]
        baseline=cd('native')
        variability.append(dict(case=case,gain=baseline-cd('graph_corr'),repeat_abs=abs(cd('native_repeat')-baseline)))
    if cases:
        wins=sum(x['gain']>x['repeat_abs'] for x in variability)
        lines.append(f"有重复基线的 {len(cases)} 组中，{wins} 组的 CD20 改善超过同组两次基线的绝对差。一次重复差只能作波动提示。")
    pairs=[(diagnostics['rows'][case+'/graph_corr']['seconds'], diagnostics['rows'][case+'/native']['seconds'])
           for case in main['cases']]
    if pairs:
        lines.append(f"同组续训时间比值的中位数为 {median(a/b for a,b in pairs):.3f}。正式端到端计时另做。")
    lines+=['','逐组差值与置信区间见 [report.json](report.json) 和 [pairs.csv](pairs.csv)。缺项及文件校验值见 [completion.json](completion.json)。']
    body=dict(utc=stamp,complete=complete,queue=q,decision=r['decision'],missing_or_invalid=issues,
              receipt_errors=diagnostics['errors'],raw_paired=raw,repeat_pairs=variability,sha256=hashes)
    save(run/'completion.md','\n'.join(lines)+'\n')
    save(run/'completion.json',json.dumps(body,indent=2,ensure_ascii=False)+'\n')
    print(stamp, q['scored'], 'complete',complete)
    return complete

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--final',action='store_true')
    args=parser.parse_args()
    if not summarize(args.run.resolve()) and args.final:
        raise SystemExit('Incomplete R18 queue or audit. See completion.json for details.')
