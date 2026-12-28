"""Fit scene-weighted depth intervals from frozen DP-GS caches and official DTU references."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from dtu_r15_protocol import reference_cloud, reference_path, save


ALPHA_EDGES = (.6, .9)
CONFIDENCE_EDGES = (.15, .35, .6)
ATTRIBUTES = ("alpha", "confidence", "residual")


def front_depth(points_mm, k, pose, shape):
    height, width = shape
    points = points_mm * np.float32(.001)
    camera = points @ pose[:3, :3].T + pose[:3, 3]
    camera = camera[camera[:, 2] > 0]
    projected = camera @ k.T
    xy = np.rint(projected[:, :2] / projected[:, 2:]).astype(np.int32)
    valid = ((xy >= 0) & (xy < [width, height])).all(1)
    position = xy[valid, 0] + width * xy[valid, 1]
    raster = np.full(height * width, np.inf, dtype=np.float32)
    np.minimum.at(raster, position, camera[valid, 2])
    raster[~np.isfinite(raster)] = 0
    return raster.reshape(shape)


def collect(scene_and_caches):
    scan, cases = scene_and_caches
    references = reference_cloud(reference_path(scan), voxel_mm=None)
    output = []
    per_case = []
    for path in cases:
        summary = []
        for file in sorted(path.glob("view_*.npz")):
            with np.load(file, allow_pickle=False) as data:
                depth, alpha, confidence = [data[k] for k in ("depth", "opacity", "confidence")]
                truth = front_depth(references, data["K"], data["world_to_camera"], depth.shape)
                valid = (truth > 0) & (depth > 0) & np.isfinite(depth) & np.isfinite(alpha) & np.isfinite(confidence)
                samples = np.stack((alpha[valid], confidence[valid], (truth[valid] - depth[valid]) / depth[valid]), axis=1)
                output.append(samples)
                summary.append({"view": file.name, "reference_rays": int((truth > 0).sum()),
                                "matched_rays": len(samples), "median_reference_depth_m": float(np.median(truth[valid]))})
        per_case.append({"case": path.name, "views": summary})
    values = np.concatenate(output)
    if not np.isfinite(values).all() or len(values) < 50:
        raise ValueError(f"scan{scan} has insufficient matched calibration rays")
    return scan, values, per_case


def estimate(vectors):
    values = np.concatenate(vectors).astype(np.float64)
    weight = np.concatenate([np.full(len(v), 1 / (len(vectors) * len(v))) for v in vectors])
    order = values.argsort()
    endpoints = np.searchsorted(np.cumsum(weight[order]), (.05, .95)).clip(0, len(order) - 1)
    lower, upper = values[order[endpoints]]
    if not -1 < lower <= upper:
        raise ValueError("Calibrated depth interval has invalid endpoints")
    return [float(lower), float(upper)]


def fit(samples, mode):
    alphas = ALPHA_EDGES if mode == "joint" else ()
    confidences = CONFIDENCE_EDGES if mode != "global" else ()
    data = [(s, array[:, 2], np.digitize(array[:, 0], alphas), np.digitize(array[:, 1], confidences))
            for s, array in samples.items()]
    groups = []
    for a in range(len(alphas) + 1):
        for c in range(len(confidences) + 1):
            ranges = [(a, d) for d in sorted(range(len(confidences) + 1), key=lambda j: (abs(j - c), j))]
            selected = []
            for index in range(1, len(ranges) + 1):
                indices = [y for _, y in ranges[:index]]
                selected = [(s, values[(av == a) & np.isin(cv, indices)]) for s, values, av, cv in data]
                selected = [(s, v) for s, v in selected if len(v)]
                if len(selected) >= 4:
                    break
            fallback = len(selected) < 4
            if fallback:
                selected = [(s, values) for s, values, _, _ in data]
            groups.append({"alpha_bin": a, "confidence_bin": c, "pooled_global": fallback,
                           "used_confidence_bins": indices if not fallback else None,
                           "scenes": [s for s, _ in selected],
                           "rays": sum(len(v) for _, v in selected),
                           "interval": estimate([v for _, v in selected])})
    return {"alpha_edges": list(alphas), "confidence_edges": list(confidences), "bins": groups}


def validate(samples, config, relative_cutoff_margin=.002):
    alphas, confidence = config["alpha_edges"], config["confidence_edges"]
    bounds = np.asarray([r["interval"] for r in config["bins"]]).reshape(len(alphas) + 1, len(confidence) + 1, 2)
    result = []
    for s, array in samples.items():
        lo, hi = bounds[np.digitize(array[:, 0], alphas), np.digitize(array[:, 1], confidence)].T
        e = array[:, 2]
        result.append({"scene": s, "rays": len(e), "coverage": float(np.mean((e >= lo) & (e <= hi))),
                       "lower_violation": float(np.mean(e < lo)),
                       "cutoff_violation_all_reference_rays": float(np.mean(e < lo - relative_cutoff_margin)),
                       "median_relative_width": float(np.median(hi - lo))})
    means = {k: float(np.mean([row[k] for row in result])) for k in result[0] if k not in ("scene", "rays")}
    return {"scene_mean": means, "per_scene": result}


def sensitivity(calibration, validation, manifest):
    # Use reference-derived view overlap already computed during split registration.
    # Allocation is independent of fitted residuals and validation scores.
    info = json.loads(manifest.read_text(encoding="utf-8"))
    ranked = sorted((row for row in info["scenes"] if row["scan"] in calibration),
                    key=lambda row: np.mean([x["jaccard_mean"] for x in row["low"]]))
    strata = np.array_split([row["scan"] for row in ranked], 3)
    results = []
    for seed in (20261216, 20261217, 20261218):
        generator = np.random.default_rng(seed)
        ordering = [generator.permutation(groups) for groups in strata]
        for size in (6, 9, 12):
            chosen = [int(group[i]) for group in ordering for i in range(size // 3)]
            fitted = fit({scan: calibration[scan] for scan in chosen}, "joint")
            results.append({"seed": seed, "scenes": chosen, "scene_count": size,
                            "heldout": validate(validation, fitted)})
    widths = []
    for factor in (.75, 1, 1.25):
        config = fit(calibration, "joint")
        for row in config["bins"]:
            lower, upper = row["interval"]
            center, half = (upper + lower) / 2, factor * (upper - lower) / 2
            row["interval"] = [center - half, center + half]
        widths.append({"interval_width_factor": factor,
                       "by_cutoff_margin": {str(margin): validate(validation, config, margin)
                                            for margin in (.001, .002, .004)}})
    return {"overlap_strata": [group.tolist() for group in strata],
            "calibration_size": results, "interval_width_and_cutoff": widths}


def jobs(root, expected, per_scene):
    selected = {scan: [] for scan in expected}
    for p in sorted(root.glob("scan*")):
        scan = int(p.name.split('_')[0][4:])
        if scan in selected and (p / "cache.json").is_file():
            selected[scan].append(p)
    missing = [s for s, paths in selected.items() if len(paths) < per_scene]
    if missing:
        raise ValueError(f"Missing {per_scene} warm-up caches for registered scenes {missing}")
    return [(scan, paths[:per_scene]) for scan, paths in selected.items()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--eligibility", type=Path, required=True)
    p.add_argument("--validation-manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--calibration-count", type=int, default=1)
    p.add_argument("--validation-count", type=int, default=3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--sensitivity-manifest", type=Path)
    args = p.parse_args()
    eligibility = json.loads(args.eligibility.read_text(encoding="utf-8"))
    validation = json.loads(args.validation_manifest.read_text(encoding="utf-8"))
    cal_scenes = eligibility["selected"]
    val_scenes = [row["scan"] for row in validation["scenes"]]
    assert not set(cal_scenes).intersection(val_scenes)
    output = {"status": "development_interval_diagnostics", "calibration_scenes": cal_scenes,
              "validation_scenes": val_scenes, "calibration_triplets_per_scene": args.calibration_count,
              "validation_triplets_per_scene": args.validation_count,
              "bounds_levels": [.05, .95], "models": {}}
    suites = [jobs(args.calibration, cal_scenes, args.calibration_count),
              jobs(args.validation, val_scenes, args.validation_count)]
    with ProcessPoolExecutor(args.workers) as pool:
        calibration, observed = [list(pool.map(collect, suite)) for suite in suites]
    output["reference_coverage_receipts"] = {"calibration": {s: rec for s, _, rec in calibration},
                                             "validation": {s: rec for s, _, rec in observed}}
    cal = {s: a for s, a, _ in calibration}
    val = {s: a for s, a, _ in observed}
    for label in ("global", "confidence", "joint"):
        model = fit(cal, label)
        output["models"][label] = {"calibration": model, "heldout_coverage": validate(val, model)}
    if args.sensitivity_manifest:
        output["sensitivity"] = sensitivity(cal, val, args.sensitivity_manifest)
    save(args.output, output)
    print(json.dumps({k: r["heldout_coverage"]["scene_mean"] for k, r in output["models"].items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
