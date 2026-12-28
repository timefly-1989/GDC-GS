"""Validation-only, read-only score aggregation. Usage: python report.py --run PATH."""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import tempfile
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import fmean


LEGACY = ("native", "reduced", "fixed_filter", "fixed_route", "calibrated",
          "calibrated_space", "conservative")
SCANS = (6, 10, 23, 33, 44, 50, 61, 74)
CD, R, S = "cd20_mm", "recall_1mm", "single_view_recall_1mm"
P90, TAIL = "p90_cd20_mm", "cvar90_cd20_mm"
LOCAL, RISK = "mean_scene_cvar90_cd20_mm", "mean_tail_mm"
FIELDS = (CD, R, S, "fscore_1mm", "precision_1mm", "coview_recall_1mm",
          "accuracy_cd20_mm", "completeness_cd20_mm", "precision_2mm",
          "recall_2mm", "fscore_2mm")
INTERVALS = (CD, P90, TAIL, LOCAL, RISK, R, S, "fscore_1mm")
SEED, DRAWS = 20261217, 10000


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def scan(case):
    return int(case[4:7])


def quantile(ordered, p):
    """Linear interpolation, matching the existing DTU scorer's np.quantile."""
    i = p * (len(ordered) - 1)
    lo, hi = math.floor(i), math.ceil(i)
    return ordered[lo] + (i - lo) * (ordered[hi] - ordered[lo])


def interval(values):
    ordered = sorted(values)
    return [quantile(ordered, p) for p in (.025, .975)]


def tail90(descending, counts):
    """Integrate the upper 10% exactly, splitting the last atom if necessary.

    Each tuple contains (loss, scene index, conditional probability in scene).
    counts[i] is the number of times scene i was drawn in this bootstrap.
    """
    mass = left = sum(counts) * .1
    total = 0.
    for value, index, weight in descending:
        take = min(left, counts[index] * weight)
        total += value * take
        left -= take
        if left <= 0:
            break
    return total / mass


@lru_cache(maxsize=None)
def draws(n):
    rng = random.Random(SEED)
    result = []
    for _ in range(DRAWS):
        counts = [0] * n
        for _ in range(n):
            counts[rng.randrange(n)] += 1
        result.append(tuple(counts))
    return result


def load_score(root, case, mode):
    """Ignore in-flight writes. A scored empty mesh carries the protocol penalty."""
    folder = root / case / mode
    state = folder.with_suffix(".state.json")
    try:
        if state.is_file():
            status = read(state)["status"]
            if status not in ("running", "failed", "scored"):
                return None, "invalid_state"
            if status != "scored":
                return None, status
        data = read(folder / "visible_score.json")
        if (data.get("scan", scan(case)) != scan(case)
                or data.get("metric", "truncated_symmetric_cd20") != "truncated_symmetric_cd20"
                or data.get("voxel_mm", .5) != .5 or data.get("visibility_tolerance_mm", 2) != 2):
            return None, "protocol_mismatch"
        raw = data["visible"]
        if not data.get("mesh_available", True) or raw.get("prediction_points") == 0:
            return {k: 20. if k.endswith("cd20_mm") else 0. for k in FIELDS}, "empty_penalty"
        row = {}
        for key in FIELDS:
            v = raw.get(key)
            limit = 20 if key.endswith("cd20_mm") else 1
            if v is not None and (type(v) not in (float, int) or not 0 <= v <= limit):
                return None, "invalid_" + key
            row[key] = v
        if row[CD] is None:
            return None, "missing_cd20"
        return row, "scored"
    except FileNotFoundError:
        return None, "missing"
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None, "unreadable"


def summarize(rows, cases, resample=False):
    """Summarize the same set of cases on each side of a contrast.

    Null submetrics remain unavailable rather than silently changing the population.
    """
    by_scene = defaultdict(list)
    for case in cases:
        by_scene[scan(case)].append(rows[case])
    scenes, atoms = {}, []
    for i, (scene, items) in enumerate(sorted(by_scene.items())):
        distances = sorted(x[CD] for x in items)
        atoms.extend((d, i, 1 / len(items)) for d in distances)
        local = [(d, 0, 1 / len(items)) for d in reversed(distances)]
        scenes[scene] = {
            "cases": len(items), P90: quantile(distances, .9), LOCAL: tail90(local, [1]),
            **{key: fmean(r[key] for r in items) for key in FIELDS
               if all(r[key] is not None for r in items)}
        }
    n = len(scenes)
    if not n:
        return {}, {}, {}
    atoms.sort(reverse=True)
    cols = {key: [s[key] for s in scenes.values()] for key in (*FIELDS, P90, LOCAL)
            if all(key in s for s in scenes.values())}
    values = {key: fmean(col) for key, col in cols.items()}
    values[TAIL] = tail90(atoms, [1] * n)
    values[RISK] = (values[CD] + values[TAIL]) / 2
    samples = {}
    if resample and n > 1:
        weights = draws(n)
        for key in INTERVALS:
            if key in cols:
                col = cols[key]
                samples[key] = [sum(a * b for a, b in zip(col, w)) / n for w in weights]
        samples[TAIL] = [tail90(atoms, w) for w in weights]
        samples[RISK] = [(a + b) / 2 for a, b in zip(samples[CD], samples[TAIL])]
    return values, scenes, samples


def compare(a, b, cases):
    ref, ref_scene, sa = a
    arm, arm_scene, sb = b
    differences = {}
    for key in ref.keys() & arm.keys():
        d = {"reference": ref[key], "method": arm[key], "difference": arm[key] - ref[key]}
        if key in sa and key in sb:
            d["difference95"] = interval(y - x for x, y in zip(sa[key], sb[key]))
        if key in (CD, P90, TAIL) and ref[key] > 0:
            d["relative_reduction"] = 1 - arm[key] / ref[key]
            if key in sa and min(sa[key]) > 0:
                d["relative_reduction95"] = interval(1 - y / x for x, y in zip(sa[key], sb[key]))
        differences[key] = d
    scenes = {i: {k: arm_scene[i][k] - r[k] for k in r.keys() & arm_scene[i].keys()
                  if k != "cases"} for i, r in ref_scene.items()}
    return {"paired_cases": len(cases), "paired_scenes": len(scenes), "cases": cases,
            "scene_wins": sum(d[CD] < 0 for d in scenes.values()),
            "per_scene_difference": scenes, "metrics": differences}


def geometry(result):
    """Original validation criterion, never a test authorization."""
    metrics = result["metrics"]
    if (Counter(map(scan, result["cases"])) != Counter({s: 3 for s in SCANS})
            or R not in metrics or S not in metrics):
        return None
    return (result["scene_wins"] >= 6 and metrics[R]["difference"] >= -.01 - 1e-12
            and metrics[S]["difference"] >= -.01 - 1e-12)


def build(run, manifest, receipts=None):
    cases = manifest["cases"]
    modes = manifest["modes"]
    primary = manifest.get("primary", "graph_corr")
    controls, small = manifest.get("controls", []), manifest.get("control_cases", [])
    external = manifest.get("external", [])
    old = ["r16_" + arm for arm in LEGACY]
    groups = {"r18": modes, "r16": old, "controls": controls, "external": external}
    names = sum(groups.values(), [])
    if (not cases or len(cases) != len(set(cases)) or len(small) != len(set(small))
            or not set(small) <= set(cases) or len(set(names)) != len(names)
            or any(not re.fullmatch(r"scan[0-9]{3}(?:_[0-9]{2}){3}", x)
                   or scan(x) not in SCANS for x in cases)
            or any(not re.fullmatch(r"[a-z][a-z0-9_]*", x) for x in names)
            or "native" not in modes or primary not in modes or primary == "native"):
        raise ValueError("Invalid R18 validation manifest")
    data, details, status = {}, {}, {}
    matrix, legacy = run / "validation_matrix", run / Path(manifest["legacy"])
    expected = {k: small if k in controls else cases for k in names}
    for name in names:
        rows, states, overlap = {}, {}, {}
        root, mode = (legacy, name[4:]) if name in old else (matrix, name)
        for case in expected[name]:
            row, states[case] = load_score(root, case, mode)
            if (row is not None and receipts is not None and name not in old
                    and case+'/'+mode not in receipts['rows']):
                row, states[case] = None, "receipt_unverified"
            if row is not None:
                rows[case] = row
                if name in external:
                    try:
                        overlap[case] = read(root / case / mode / "protocol.json")["listed_for_training"]
                    except (OSError, ValueError, KeyError, TypeError):
                        overlap[case] = None
        data[name], status[name] = rows, states
        metrics, scenes, _ = summarize(rows, sorted(rows))
        details[name] = {"expected": len(expected[name]), "scored": len(rows),
                         "counts": dict(Counter(states.values())), "status": states,
                         "metrics": metrics, "scenes": scenes}
        if name in external:
            details[name]["listed_for_training"] = overlap

    # Cache on arm and case set, so that both sides always use identical scene draws.
    @lru_cache(maxsize=None)
    def stats(name, ids):
        return summarize(data[name], ids, resample=True)

    ready = (Counter(map(scan, cases)) == Counter({s: 3 for s in SCANS})
             and all(len(data[k]) == len(cases) and {R, S} <= details[k]["metrics"].keys()
                     for k in modes))

    def progress(arms):
        planned = sum(details[k]["expected"] for k in arms)
        scored = sum(details[k]["scored"] for k in arms)
        return {"expected": planned, "scored": scored, "complete": scored == planned}

    # Count requested R18 reconstructions once, not the number of paired comparisons.
    queue = progress(modes + controls + external)
    queue.update(main=progress(modes), controls=progress(controls), external=progress(external))
    comparisons, csv_rows = {}, []

    def contrast(method, reference, category):
        tag = method + "_vs_" + reference
        if method == reference or tag in comparisons or method not in data or reference not in data:
            return
        targets = sorted(set(expected[method]) & set(expected[reference]))
        matched = tuple(sorted(data[method].keys() & data[reference].keys()))
        result = compare(stats(reference, matched), stats(method, matched), matched)
        result.update(method=method, reference=reference, category=category, expected=len(targets))
        if category in ("r18", "r16"):
            result["passes_geometry"] = geometry(result) if category == "r16" or ready else None
        if category == "controls" and matched:
            result["max_abs_cd20_delta_mm"] = max(
                abs(data[method][c][CD] - data[reference][c][CD]) for c in matched)
        comparisons[tag] = result
        for case in targets:
            item = [category, method, reference, case, scan(case), status[method][case],
                    status[reference][case], int(case in matched)]
            for key in FIELDS:
                x, y = (data[k].get(case, {}).get(key) for k in (reference, method))
                item.extend([x, y, None if x is None or y is None else y - x])
            csv_rows.append(item)

    for name in modes:
        contrast(name, "native", "r18")
    for reference in ("graph_native", "corr", "bounded"):
        contrast(primary, reference, "ablation")
    contrast("corr", "bounded", "ablation")
    for name in old[1:]:
        contrast(name, "r16_native", "r16")
    for name in ("native", primary):
        contrast(name, "r16_native", "cross_run")
    for reference in old[1:]:
        contrast("graph_corr", reference, "cross_run")
    for name in controls:
        contrast(name, "native", "controls")
    contrast("zero", "native_repeat", "controls")
    for name in external:
        contrast(name, "native", "external")
        contrast(primary, name, "external")

    main = comparisons[primary + "_vs_native"]
    decision = {"primary": primary, "matrix_complete": ready, "test_authorized": False,
                "passes_geometry": main["passes_geometry"] if ready else None,
                "status": "validation_summary_only" if ready else "incomplete_no_conclusion",
                "auxiliary_order": sorted(modes, key=lambda k: details[k]["metrics"][RISK]) if ready else []}
    return {"groups": groups, "arms": details, "comparisons": comparisons, "decision": decision,
            "queue": queue,
            "scope": "development_only", "test_authorized": False,
            "bootstrap": {"unit": "paired_scene", "draws": DRAWS, "seed": SEED,
                          "interval": "percentile_95", "preserve_all_triplets": True},
            "tail": {"alpha": .9, "scene_mass": "1/S", "case_mass": "1/(S*n_scene)",
                     "auxiliary": "0.5 * mean + 0.5 * cvar90_cd20_mm"}}, csv_rows


def markdown(report):
    def fmt(x, multiplier=1):
        return "—" if x is None else f"{x * multiplier:.3f}"

    def diff(result, key, scale=1):
        m = result["metrics"].get(key, {})
        point = fmt(m.get("difference"), scale)
        ci = m.get("difference95")
        return point + (f" [{fmt(ci[0], scale)}, {fmt(ci[1], scale)}]" if ci else "")

    decision = report["decision"]
    queue = report["queue"]

    def progress_text(group):
        if not group["expected"]:
            return "未安排"
        state = "齐全" if group["complete"] else "未齐"
        return f"{group['scored']}/{group['expected']}（{state}）"

    verdict = {None: "主矩阵尚未完整，当前数据仅供监控，不能作准入或排序结论。",
               True: "主方法通过开发集几何条件，仍需独立复核。",
               False: "主方法未通过开发集几何条件。"}
    lines = ["# R18 低重叠三视图验证汇总", "",
             f"R18 全队列已评分 {progress_text(queue)}，其中主矩阵 {progress_text(queue['main'])}，"
             f"外部方法 {progress_text(queue['external'])}，小样本控制 {progress_text(queue['controls'])}。"
             "队列按登记任务统计，不含 R16 历史结果。外部与控制任务的进度不影响主矩阵几何判定。",
             "",
             f"主比较为 {decision['primary']} 相对 native。{verdict[decision['passes_geometry']]}本报告不授权测试，也不冻结配置。",
             "", "原几何条件要求 8 个场景各有 3 组配对，至少 6 个场景的平均 CD20 下降，同时总体与单视可见 1 mm 召回率各下降不超过 1 个百分点。",
             "", "逐组训练收据、实际校正次数及梯度符号变化见[训练核查](diagnostics.md)。运行中、收据未核实或评分失败的组不参与配对。",
             "", "## 统计口径", "",
             "先按场景内组合等权计算均值和线性插值 P90，再对场景等权平均。召回率和 F1 以百分数展示，距离均为毫米。每个方法仅汇总已评分组合，比较只取双方共有组合。空网格计 20 mm 和零召回，计算失败或缺失单列。缺测的子指标以横线标记。",
             "", "整体 CVaR90 对每个场景分配相同概率，再在场景内平分给各组，按误差从大到小累积最差 10% 概率质量，末组取所需比例。24 组齐备时等于最差两组与第三差组的 0.4 倍之和除以 2.4。场景内 CVaR90 再平均另列，每场景三组时等于各场景最大误差的均值。",
             "", "辅助分为平均 CD20 与整体 CVaR90 的算术平均，越低越好。该权重用于探索，不能替代原准入要求。每场景仅三组，尾部估计易受单组影响。"]
    if decision["auxiliary_order"]:
        lines += ["", "开发集辅助分从低到高依次为 " + "、".join(decision["auxiliary_order"]) + "。"]
    for key, title in (("r18", "R18 主矩阵"), ("r16", "R16 历史矩阵"),
                       ("controls", "小样本零干预和重复运行"), ("external", "外部适配方法")):
        if not report["groups"][key]:
            continue
        lines += ["", "## " + title, "",
                  "| 方法 | 已评分/计划 | 场景数 | 均值 | P90 | 整体 CVaR90 | 场景内 CVaR90 均值 | 辅助分 | 总体召回 % | 单视召回 % | F1 % |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for name in report["groups"][key]:
            info = report["arms"][name]
            v = info["metrics"]
            nums = [fmt(v.get(k)) for k in (CD, P90, TAIL, LOCAL, RISK)]
            nums += [fmt(v.get(k), 100) for k in (R, S, "fscore_1mm")]
            lines.append(f"| {name} | {info['scored']}/{info['expected']} | {len(info['scenes'])} | "
                         + " | ".join(nums) + " |")
        if key == "controls":
            lines += ["", "小样本仅用于检查零干预与重复运行偏差，不参与准入或选型。"]
        if key == "external":
            lines += ["", "外部结果仅用于开发集端到端对照。训练清单不能单独证明权重未见过某场景。"]
            for name in report["groups"][key]:
                flags = report["arms"][name]["listed_for_training"]
                listed = sorted({scan(c) for c, flag in flags.items() if flag is True})
                lines += ["", f"{name} 已评分组合中，训练清单重合场景为 {listed}，"
                          f"另有 {sum(v is None for v in flags.values())} 组未核实。"]
    lines += ["", "## 配对差值", "",
              "差值按方法减参照计算，距离下降为改善，召回率差值单位为百分点。方括号为按场景配对重抽样 10,000 次的 95% 百分位区间，保留各场景内全部配对并重新计算尾部风险。仅一个场景时不估计区间。部分样本和跨轮次比较只作诊断。区间未作多重比较校正。",
              "", "| 方法 | 参照 | 配对/计划 | 胜场/场景 | 平均差 | P90 差 | 整体 CVaR90 差 | 总体召回差 | 单视召回差 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for result in report["comparisons"].values():
        vals = [diff(result, k) for k in (CD, P90, TAIL)] + [diff(result, k, 100) for k in (R, S)]
        lines.append(f"| {result['method']} | {result['reference']} | {result['paired_cases']}/{result['expected']} | "
                     f"{result['scene_wins']}/{result['paired_scenes']} | " + " | ".join(vals) + " |")
    lines += ["", "## 运行状态", ""]
    for name, info in report["arms"].items():
        lines.append(f"- {name} " + "，".join(f"{k} {v}" for k, v in sorted(info["counts"].items())))
    return "\n".join(lines) + "\n"


def publish(run):
    # Serialize local report writers on the immutable manifest without a lock file.
    with (run / "manifest.json").open("rb") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(1 << 28)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            handle.seek(0)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX)
        manifest = handle.read()
        meta = json.loads(manifest.decode("utf-8-sig"))
        receipts = None
        if (run/"queue.json").is_file():
            import diagnostics
            receipts = diagnostics.inspect(run, meta)
            diagnostics.save(run, receipts)
        result, rows = build(run, meta, receipts)
        if receipts is not None:
            result["receipt_errors"] = receipts["errors"]
        result["manifest_sha256"] = hashlib.sha256(manifest).hexdigest()
        with tempfile.TemporaryDirectory(dir=run, prefix=".report-") as tmp:
            folder = Path(tmp)
            with (folder / "pairs.csv").open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["category", "method", "reference", "case", "scan", "method_state",
                                 "reference_state", "paired"] + [p + k for k in FIELDS
                                                               for p in ("ref_", "method_", "delta_")])
                writer.writerows(rows)
            (folder / "report.md").write_text(markdown(result), encoding="utf-8")
            outputs = ("pairs.csv", "report.md")
            result["output_sha256"] = {p: hashlib.sha256((folder / p).read_bytes()).hexdigest()
                                       for p in outputs}
            (folder / "report.json").write_text(json.dumps(
                result, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            # Publish the JSON with hashes last so readers can verify a consistent generation.
            for name in (*outputs, "report.json"):
                os.replace(folder / name, run / name)
    print(json.dumps(result["decision"], ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    publish(parser.parse_args().run.resolve())
