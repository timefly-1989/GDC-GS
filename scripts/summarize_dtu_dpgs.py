"""Report paired DTU quality estimates and scene bootstrap intervals."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from dtu_dpgs_batch import read, registered_cases
from dtu_r15_protocol import save


FIELDS = ("cd20_mm", "p90_cd20_mm", "recall_1mm", "single_view_recall_1mm", "fscore_1mm")
FAILED_GEOMETRY = {"cd20_mm": 20., "recall_1mm": 0., "single_view_recall_1mm": 0., "fscore_1mm": 0.}


def bootstrap(rows, field, draws):
    pairs = np.array([result[field] for result in rows])
    aggregate = pairs.mean(0)
    samples = pairs[draws, :].mean(1)
    diffs = samples[:, 1] - samples[:, 0]
    value = {"native": float(aggregate[0]), "method": float(aggregate[1]),
             "method_minus_native": float(aggregate[1] - aggregate[0]),
             "difference95": np.quantile(diffs, [.025, .975]).tolist()}
    if field.endswith("cd20_mm") and np.all(samples[:, 0] > 0):
        value["relative_reduction"] = float(1 - aggregate[1] / aggregate[0])
        value["relative_reduction95"] = np.quantile(1 - samples[:, 1] / samples[:, 0], [.025, .975]).tolist()
    return value


def summarize(by_scene):
    scenes = {}
    for scan, cases in by_scene.items():
        fields = {}
        for field in FIELDS:
            raw_field = "cd20_mm" if field == "p90_cd20_mm" else field
            rows = [[a[raw_field], b[raw_field]] for a, b in cases
                    if a[raw_field] is not None and b[raw_field] is not None]
            if rows:
                values = np.quantile(rows, .9, axis=0) if field == "p90_cd20_mm" else np.mean(rows, axis=0)
                fields[field] = values.tolist()
        scenes[scan] = {"pairs": len(cases), **fields}
    aggregates = {}
    generator = np.random.default_rng(20261216)
    for field in FIELDS:
        rows = [value for value in scenes.values() if field in value]
        if rows:
            aggregates[field] = bootstrap(rows, field, generator.integers(0, len(rows), (10000, len(rows))))
    return {"paired_scenes": len(scenes), "scene_rows": scenes, "metrics": aggregates}


def thresholds(results):
    low, high = [results[key]["metrics"] for key in ("low", "high")]
    mean_metric = low.get("cd20_mm", {})
    tail_metric = low.get("p90_cd20_mm", {})
    recall_all = low.get("recall_1mm", {}).get("difference95", [None])[0]
    recall_single = low.get("single_view_recall_1mm", {}).get("difference95", [None])[0]
    high_fscore = high.get("fscore_1mm", {}).get("difference95", [None])[0]
    return {
        "mean_cd20": mean_metric.get("relative_reduction", 0.) >= .08
        and mean_metric.get("relative_reduction95", [0.])[0] > 0,
        "p90_cd20": tail_metric.get("relative_reduction", 0.) >= .10
        and tail_metric.get("relative_reduction95", [0.])[0] > 0,
        "geometry_completeness": all(value is not None and value > -.01
                                     for value in (recall_all, recall_single, high_fscore)),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("freeze", "run", "output"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument("--initialization", type=Path, default=Path("results/r15_stage2/test_colmap_retry.json"))
    args = p.parse_args()
    freeze = read(args.freeze)
    method = freeze["method"]
    cases = list(registered_cases(Path(freeze["test_manifest"])))
    experiments = {key: defaultdict(list) for key in ("low", "high")}
    invalid, absent = [], []
    missing_shared = []
    successful = read(args.initialization)["complete"] if args.initialization.is_file() else None
    for id_, scan, stratum in cases:
        folders = [args.run / id_ / mode for mode in ("native", method)]
        paths = [folder / "visible_score.json" for folder in folders]
        if not all(path.is_file() for path in paths):
            absent.append({"case": id_, "stratum": stratum, "missing": [p.parent.name for p in paths if not p.is_file()]})
            if successful is not None and id_ not in successful and not any(path.is_file() for path in paths):
                missing_shared.append((id_, scan, stratum))
            continue
        reports = [read(path) for path in paths]
        if any(not report["mesh_available"] or not report["visible"]["prediction_points"] for report in reports):
            invalid.append({"case": id_, "stratum": stratum, "mesh_ok": [report["mesh_available"] for report in reports]})
        experiments[stratum][scan].append(tuple(report["visible"] for report in reports))
    results = {key: summarize(values) for key, values in experiments.items()}
    for _, scan, stratum in missing_shared:
        experiments[stratum][scan].append((FAILED_GEOMETRY, FAILED_GEOMETRY))
    sensitivity = {key: summarize(values) for key, values in experiments.items()}
    save(args.output, {"status": "all_pairs_scored" if not absent else "subset_with_missing_pairs",
                       "method": method, "registered_pairs": len(cases), "matched_pairs": len(cases) - len(absent),
                       "failed_reconstruction_penalties_included": invalid, "missing_or_infrastructure_failed": absent,
                       "shared_initialization_failures": [case for case, _, _ in missing_shared],
                       "stratified_with_shared_initialization_failure_penalty": sensitivity,
                       "matched_geometry_thresholds": thresholds(results),
                       "penalized_geometry_thresholds": thresholds(sensitivity),
                       "bootstrap_unit": "scene", "bootstrap_draws": 10000, "stratified_results": results})


if __name__ == "__main__":
    main()
