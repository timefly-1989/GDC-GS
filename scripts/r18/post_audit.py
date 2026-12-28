"""Paired pre/post mesh audit for DTU validation. The registered score is unchanged."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import fmean
import sys
from uuid import uuid4


SCRIPTS = Path(__file__).resolve().parents[1]
SCORER = SCRIPTS / "score_dtu_visible_mesh.py"
LEGACY = ("native", "reduced", "fixed_filter", "fixed_route", "calibrated",
          "calibrated_space", "conservative")
SCANS = (6, 10, 23, 33, 44, 50, 61, 74)
SEED = 20261216
CD, R = "cd20_mm", "recall_1mm"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + "." + uuid4().hex)
    if not isinstance(data, str):
        data = json.dumps(data, allow_nan=False, ensure_ascii=False, indent=2) + "\n"
    tmp.write_text(data, encoding="utf-8")
    tmp.replace(path)


def scan(case):
    return int(case[4:7])


def validate(manifest):
    cases = manifest["cases"]
    controls = manifest.get("control_cases", [])
    modes = manifest["modes"] + manifest.get("controls", [])
    if (not manifest.get("development_only") or len(set(cases)) != 24
            or any(not re.fullmatch(r"scan\d{3}(?:_\d{2}){3}", c) for c in cases)
            or Counter(map(scan, cases)) != Counter({s: 3 for s in SCANS})
            or not set(controls) <= set(cases) or len(set(controls)) != len(controls)
            or not all(re.fullmatch(r"[a-z][a-z0-9_]*", m) for m in modes)
            or "native" not in manifest["modes"] or len(set(modes)) != len(modes)):
        raise ValueError("Expected a registered R18 validation matrix")


def metrics(data, case):
    if (data["scan"] != scan(case) or data["metric"] != "truncated_symmetric_cd20"
            or data["voxel_mm"] != .5 or data["visibility_tolerance_mm"] != 2):
        raise ValueError("Wrong scan or score protocol")
    visible = data["visible"]
    empty = not data["mesh_available"] or visible["prediction_points"] == 0
    if (visible["reference_points"] <= 0 or visible["prediction_points"] < 0
            or not 0 <= visible[CD] <= 20 or not 0 <= visible[R] <= 1
            or (empty and (visible[CD] != 20 or visible[R] != 0))):
        raise ValueError("Invalid score or empty-geometry penalty")
    return {CD: visible[CD], R: visible[R], "empty": empty,
            "mesh_available": data["mesh_available"],
            "visible_points": visible["prediction_points"],
            "reference_points": visible["reference_points"]}


def scorer():
    # The shared scorer explicitly requests two cKDTree workers. Override only
    # its thread count, keeping the mesh sampling, metric and visibility intact.
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.nice(10)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(SCRIPTS))
    import score_dtu_visible_mesh as common

    class SerialTree(common.cKDTree):
        def query(self, *args, **kwargs):
            kwargs["workers"] = 1
            return super().query(*args, **kwargs)

    common.cKDTree = SerialTree
    common.reference_cloud = lru_cache(maxsize=1)(common.reference_cloud)
    return common.score


def score_legacy(run, manifest, legacy, limit):
    import fcntl
    base = run / "legacy_raw"
    base.mkdir(exist_ok=True)
    with (base / ".worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        version = digest(SCORER)
        if version != manifest["versions"]["scripts/score_dtu_visible_mesh.py"]:
            raise ValueError("Frozen scoring script has changed")
        score = scorer()
        attempted, failed = 0, 0
        for case in sorted(manifest["cases"]):
            cache = legacy.parent / "validation" / case
            inputs = [cache / "cache.json", *sorted(cache.glob("view_*.npz"))]
            hashes = {p.name: digest(p) for p in inputs}
            if len(hashes) != 4 or any(manifest["input_sha256"][case][k] != v
                                       for k, v in hashes.items()):
                raise ValueError(f"Validation cache changed for {case}")
            for arm in LEGACY:
                mesh = legacy / case / arm / "train/ours_10000/fuse.ply"
                target = base / case / arm / "raw_score.json"
                if limit is not None and attempted >= limit:
                    return failed
                try:
                    receipt = {"case": case, "arm": arm, "seed": SEED, "mesh_sha256": digest(mesh),
                               "scorer_sha256": version, "cache_sha256": hashes}
                    if target.is_file():
                        try:
                            old = read(target)
                            metrics(old, case)
                            if old.get("audit") == receipt:
                                continue
                        except (OSError, TypeError, ValueError, KeyError):
                            pass
                    attempted += 1
                    data = score(mesh, cache, scan(case), SEED)
                    metrics(data, case)
                    if not data["mesh_available"]:
                        raise FileNotFoundError(mesh)
                    save(target, {**data, "audit": receipt})
                    print("scored", case, arm, data["visible"][CD], flush=True)
                except Exception as error:
                    failed += 1
                    # Keep the error distinct from a scoreable empty mesh. A
                    # later invocation retries entries with no valid receipt.
                    save(target, {"audit_error": f"{type(error).__name__}: {error}"})
                    print("unscored", case, arm, str(error), flush=True)
    return failed


def pair(run, legacy, case, mode, old):
    directory = (legacy if old else run / "validation_matrix") / case / mode
    raw = (run / "legacy_raw" / case / mode if old else directory) / "raw_score.json"
    try:
        if not old:
            state = directory.with_suffix(".state.json")
            status = read(state)["status"] if state.is_file() else "not_started"
            if status != "scored":
                return {"status": status}
        data = read(raw)
        if "audit_error" in data:
            return {"status": "audit_error", "reason": data["audit_error"]}
        if old and (data["audit"]["case"], data["audit"]["arm"], data["audit"]["seed"]) != (case, mode, SEED):
            raise ValueError("Wrong cached mesh identity")
        before = metrics(data, case)
        after = metrics(read(directory / "visible_score.json"), case)
        if before["reference_points"] != after["reference_points"]:
            raise ValueError("Reference region differs within pair")
        return {"status": "paired", "raw": before, "post": after,
                "post_minus_raw": {k: after[k] - before[k] for k in (CD, R)}}
    except FileNotFoundError as exc:
        return {"status": "missing", "reason": str(exc)}
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return {"status": "invalid", "reason": str(exc)}


def describe(items):
    """Weight each scene equally and preserve the complete paired case set."""
    scenes = defaultdict(list)
    for case, row in items.items():
        if row["status"] == "paired":
            scenes[scan(case)].append(row)
    pairs = [row for group in scenes.values() for row in group]
    result = {"expected": len(items), "paired": len(pairs), "scenes": len(scenes),
              "counts": dict(Counter(r["status"] for r in items.values()))}
    for stage in ("raw", "post", "post_minus_raw"):
        result[stage] = {k: fmean(fmean(r[stage][k] for r in group) for group in scenes.values())
                         if pairs else None for k in (CD, R)}
    for stage in ("raw", "post"):
        result[stage]["failures"] = sum(r[stage]["empty"] for r in pairs)
    result["loss_after_filter"] = sum(not r["raw"]["empty"] and r["post"]["empty"] for r in pairs)
    result["recovery_after_filter"] = sum(r["raw"]["empty"] and not r["post"]["empty"] for r in pairs)
    return result


def build(run, manifest, legacy):
    rows, arms = {}, {}
    for version, modes in (("r16", LEGACY), ("r18", manifest["modes"] + manifest.get("controls", []))):
        for mode in modes:
            name = version + "_" + mode
            cases = (manifest["control_cases"] if version == "r18" and mode in manifest.get("controls", [])
                     else manifest["cases"])
            rows[name] = {c: pair(run, legacy, c, mode, version == "r16") for c in cases}
            arms[name] = describe(rows[name])
    # Each method and its reference must have all four scores on a case.
    contrasts = {}
    for name, items in rows.items():
        baseline = "r16_native" if name.startswith("r16_") or name == "r18_native" else "r18_native"
        if baseline == name:
            continue
        refs = rows[baseline]
        common = sorted(k for k, r in items.items() if r["status"] == refs[k]["status"] == "paired")
        a, b = [describe({k: arm[k] for k in common}) for arm in (items, refs)]
        deltas = {stage: {key: a[stage][key] - b[stage][key] if common else None for key in (CD, R)}
                  for stage in ("raw", "post", "post_minus_raw")}
        contrasts[name] = {"reference": baseline, "cases": common, "scenes": a["scenes"],
                           "method_minus_reference": deltas}
    return {"generated_utc": datetime.now(timezone.utc).isoformat(), "scope": "validation_only",
            "official_score": "visible_score.json", "raw_diagnostic_only": True, "seed": SEED,
            "excluded_external": manifest.get("external", []), "arms": arms, "comparisons": contrasts,
            "rows": rows, "legacy_complete": all(arms["r16_" + m]["paired"] == 24 for m in LEGACY)}


def markdown(report):
    def val(x, scale=1):
        return "—" if x is None else f"{x * scale:.3f}"

    lines = ["# DTU 验证集网格后处理复评", "", f"汇总时间 {report['generated_utc']}。",
             "原始网格只用于诊断。登记分数始终取后处理网格，不根据结果选择网格。"
             "各行只统计同时具备前后评分的输入，先按场景求均值，再跨场景等权平均。"
             "运行中、缺失或执行失败的项单列。可评分但无可见预测点的结果计 20 mm 和零召回。"
             "外部方法的网格流程不同，未纳入本表。", "",
             "| 配置 | 配对/计划 | 场景 | 原始 CD20 mm | 后处理 CD20 mm | 差 mm | 原始 R1 % | 后处理 R1 % | 差（百分点） | 原始失效 | 后处理失效 | 新增失效 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, arm in report["arms"].items():
        a, b, d = (arm[k] for k in ("raw", "post", "post_minus_raw"))
        values = [name, f"{arm['paired']}/{arm['expected']}", arm["scenes"],
                  val(a[CD]), val(b[CD]), val(d[CD]), val(a[R], 100), val(b[R], 100), val(d[R], 100),
                  a["failures"], b["failures"], arm["loss_after_filter"]]
        lines.append("| " + " | ".join(map(str, values)) + " |")
    lines += ["", "## 配对方法差值", "",
              "方法减参照。前后均使用四个分数齐全的同一批输入。"
              "后处理差值减去原始差值衡量两种方法对后处理的敏感性差异。", "",
              "| 方法 | 参照 | 配对 | 原始 CD20 差 mm | 后处理 CD20 差 mm | 差的变化 mm | 原始 R1 差（百分点） | 后处理 R1 差（百分点） |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, contrast in report["comparisons"].items():
        d = contrast["method_minus_reference"]
        values = [name, contrast["reference"], len(contrast["cases"]), val(d["raw"][CD]),
                  val(d["post"][CD]), val(d["post_minus_raw"][CD]), val(d["raw"][R], 100),
                  val(d["post"][R], 100)]
        lines.append("| " + " | ".join(map(str, values)) + " |")
    lines += ["", "## 覆盖与失效", ""]
    for name, arm in report["arms"].items():
        missing = [f"{k} {v}" for k, v in arm["counts"].items() if k != "paired"]
        failed = [f"{c}（{'、'.join(s for s in ('raw', 'post') if row[s]['empty'])}）"
                  for c, row in report["rows"][name].items()
                  if row["status"] == "paired" and (row["raw"]["empty"] or row["post"]["empty"])]
        if missing or failed:
            lines.append("- " + name + "　" + "，".join(missing + failed))
    if lines[-1] == "":
        lines.append("本次汇总没有缺项或可评分的失效项。")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--limit", type=int, help="Maximum number of uncached meshes to score")
    args = parser.parse_args()
    run = args.run.resolve()
    manifest = read(run / "manifest.json")
    validate(manifest)
    legacy = (run / manifest["legacy"]).resolve()
    if not legacy.is_dir() and not args.summary_only:
        raise FileNotFoundError(legacy)
    failures = 0 if args.summary_only else score_legacy(run, manifest, legacy, args.limit)
    report = build(run, manifest, legacy)
    report["manifest_sha256"] = digest(run / "manifest.json")
    save(run / "post_audit.md", markdown(report))
    save(run / "post_audit.json", report)
    print("paired", {name: arm["paired"] for name, arm in report["arms"].items()}, flush=True)
    if failures or (not args.summary_only and args.limit is None and not report["legacy_complete"]):
        raise SystemExit("Some R16 meshes remain unpaired. See post_audit.json and resume the audit.")


if __name__ == "__main__":
    main()
