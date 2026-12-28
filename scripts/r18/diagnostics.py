"""Audit R18 training receipts and separate a changed graph from a changed target."""
from collections import Counter
import hashlib
import json
from pathlib import PurePosixPath
from statistics import fmean
import os
import uuid

def read(path):
    return json.loads(path.read_text('utf-8-sig'))

def check(condition, message):
    if not condition:
        raise ValueError(message)

def artifact(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def inspect(run, manifest):
    q = read(run/'queue.json')
    adj = read(run/'adjacency.json')
    cal = read(run/'calibration.json')
    replay = read(run/'offline_validation.json')
    root = run/'validation_matrix'
    rows, errors = {}, {}
    check(replay['calibration_hash']==artifact(run/'calibration.json'), 'Calibration changed since replay')
    check(cal['matcher']==q['hashes']['scripts/r18/matcher.py'], 'Matcher changed')
    check(set(cal['scenes']).isdisjoint(int(c[4:7]) for c in manifest['cases']), 'Calibration overlap')
    for part in q['jobs']:
        for case, mode in part:
            tag=case+'/'+mode
            log = root/case/(mode+'.state.json')
            out = root/case/mode
            if not log.is_file():
                continue
            state = read(log)
            if state.get('status') != 'scored':
                continue
            try:
                check((state['case'],state['mode'])==(case,mode), 'state')
                score = read(out/'visible_score.json')['visible']
                check(state['cd20']==score['cd20_mm'] and state['recall']==score['recall_1mm'], 'score')
                if mode in manifest['external']:
                    p = read(out/'protocol.json')
                    check((p['case'],p['mode'])==(case,mode) and p['scope']=='validation_only', 'protocol')
                    check(p['images_sha256']==q['images'][case], 'images')
                    check(p['scorer_sha256']==manifest['versions']['scripts/score_dtu_visible_mesh.py'], 'scorer')
                    rows[tag]=dict(external=True,listed_for_training=p['listed_for_training'])
                    continue
                t = read(out/'training_receipt.json')
                check(t['iterations']==manifest['total_steps'] and t['seed']==manifest['seed_argument'], 'steps/seed')
                check(t['warmup']==str(PurePosixPath(manifest['legacy']).parent/'validation'/case), 'warmup')
                check(t['mode']==('native' if mode=='native_repeat' else mode), 'wrong arm or interrupted receipt')
                row = dict(seconds=t['training_seconds'],peak_bytes=t['peak_reserved_bytes'])
                if mode not in ('native','native_repeat'):
                    graph = adj[case]['neighbors' if mode.startswith('graph_') else 'original']
                    check(t['graph']==read(out/'used_graph.json')==graph, 'adjacency')
                    check(t['matcher_sha256']==cal['matcher'] and t['underlying_loss']=='native', 'matcher/loss')
                    row['calls']=t['propagation_calls']
                    if mode != 'graph_native':
                        check(t['calibration_sha256']==replay['calibration_hash'], 'calibration')
                        expected=[.5,.5] if mode=='bounded' else cal['weights']
                        check(t['gains']==expected,'gains')
                        counts=t['totals']
                        check(counts['limit_violations']==0,'step bound')
                        check(0<=counts['gradient_sign_changed']<=counts['corrected']<=counts['matched']
                              <=counts['sampled']<=counts['available'],'counts')
                        if mode=='zero':
                            check(counts['corrected']==counts['sum_abs_mm']==0,'zero arm')
                        row['counts']=counts
                rows[tag]=row
            except (OSError,ValueError,KeyError,TypeError) as exc:
                errors[tag]=str(exc)
    by_mode={}
    for name in manifest['modes']+manifest['controls']:
        current=[row for tag,row in rows.items() if tag.endswith('/'+name)]
        if not current:
            continue
        counts=Counter()
        for row in current:
            counts.update(row.get('counts',{}))
        by_mode[name]=dict(n=len(current),mean_seconds=fmean(d['seconds'] for d in current),
                           peak_bytes=max(d['peak_bytes'] for d in current),counts=dict(counts))
    changes={}
    for case in manifest['cases']:
        g=adj[case]
        edges=lambda key:len({tuple(sorted((a,b))) for a,bs in g[key].items() for b in bs})
        changes[case]=[edges('original'),edges('neighbors')]
    offline={}
    metrics=replay['metrics']
    for arm in ('bounded','corr'):
        offline[arm]={key:fmean(scene[arm][key] for scene in metrics.values()) for key in next(iter(metrics.values()))[arm]}
    return dict(verified=len(rows),errors=errors,train=by_mode,rows=rows,edges=changes,
                offline=offline,weights=cal['weights'],
                counts={k:sum(t[k] for t in metrics.values()) for k in ('sampled','matched','with_ref','accepted')})

def markdown(d):
    lines=['# R18 训练与校正核查','',
           f"已核对 {d['verified']} 份评分收据，发现 {len(d['errors'])} 项异常。运行中任务不进入统计。",'']
    lines.extend('- '+name+'　'+why for name,why in d['errors'].items())
    lines+=['','## 预热时点的深度候选','',
            '统计单位为有向相机对内抽取的候选，同一像素可能重复。只用校准物体拟合，以下误差在验证场景分别计算后等权平均。单位为 mm，平方误差用 mm²。','',
            '| 更新 | 接受点原 MAE | 接受点新 MAE | 接受点 MSE 变化 | 全部有参考点 MAE 变化 |',
            '|---|---:|---:|---:|---:|']
    for name,t in d['offline'].items():
        lines.append(f"| {name} | {t['mae_before']:.5f} | {t['mae_after']:.5f} | {t['mse_change']:+.5f} | {t['all_labelled_mae_change']:+.5f} |")
    lines+=['','## 已评分配置的训练记录','',
            '候选次数跨步骤累加。梯度翻转指传播项对深度的绝对值损失导数符号改变，包含零值拐点。它不能直接度量所有模型参数的梯度。时间仅计续训，不含预热、提取、评分和外部方法。','',
            '| 配置 | 组数 | 平均续训秒 | 可用候选 | 抽取 | 匹配 | 校正 | 梯度翻转 | 翻转 / 可用 | 平均绝对步长 mm |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,arm in d['train'].items():
        c=arm['counts']
        cells=[name,str(arm['n']),f"{arm['mean_seconds']:.1f}"]
        cells += [str(int(c[k])) if k in c else '—' for k in ('available','sampled','matched','corrected','gradient_sign_changed')]
        cells += [f"{100*c['gradient_sign_changed']/c['available']:.4f}%" if c.get('available') else '—',
                  f"{c['sum_abs_mm']/c['corrected']:.4f}" if c.get('corrected') else '—']
        lines.append('| '+' | '.join(cells)+' |')
    lines+=['','## 验证组相机邻接','',
            '| 无向边数 | 原图组数 | 扩展后组数 |','|---|---:|---:|']
    for n in range(4):
        lines.append('| '+str(n)+' | '+' | '.join(str(sum(v[i]==n for v in d['edges'].values())) for i in (0,1))+' |')
    return '\n'.join(lines)+'\n'

def save(run,d):
    for name, content in [('diagnostics.md',markdown(d)),('diagnostics.json',json.dumps(d,ensure_ascii=False,indent=2)+'\n')]:
        tmp=run/('.'+name+uuid.uuid4().hex)
        tmp.write_text(content,encoding='utf-8')
        os.replace(tmp,run/name)
