"""Apply the registered DTU development guardrails before opening test runs."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import math
from pathlib import Path
from statistics import mean
import subprocess
import sys

from dtu_dpgs_batch import read, registered_cases
from dtu_r15_protocol import reference_path, save


GEOMETRY = ("cd20_mm", "recall_1mm", "single_view_recall_1mm")
METHODS = ("native", "reduced", "fixed_filter", "fixed_route",
           "calibrated", "calibrated_space", "conservative")


def summarize(data, cases, candidate):
    deltas = defaultdict(list)
    for id_, scan, _ in cases:
        delta = {}
        for key in GEOMETRY:
            a, b = [data[id_, method][key] for method in ("native", candidate)]
            if a is None or b is None or not math.isfinite(a) or not math.isfinite(b):
                raise ValueError(f"Invalid paired {key} for {id_}/{candidate}")
            delta[key] = b - a
        deltas[scan].append(delta)
    scenes = {scan: {key: mean(row[key] for row in rows) for key in GEOMETRY}
              for scan, rows in deltas.items()}
    change = {key: mean(row[key] for row in scenes.values()) for key in GEOMETRY}
    wins = sum(row["cd20_mm"] < 0 for row in scenes.values())
    return {"scene_wins": wins, "per_scene_difference": scenes, "scene_equal_difference": change,
            "passes_geometry": wins >= 6 and change["recall_1mm"] >= -.01
            and change["single_view_recall_1mm"] >= -.01}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("validation", "matrix", "safety", "intervals", "test-manifest", "output"):
        p.add_argument(f"--{field}", type=lambda path: Path(path).resolve(), required=True)
    args = p.parse_args()
    safety = read(args.safety)
    cases = list(registered_cases(args.validation))
    if len(cases) != 24 or len({x[1] for x in cases}) != 8:
        raise ValueError("The geometry gate requires 24 triplets from 8 validation scenes")
    paths = {(name, method): args.matrix / name / method / "visible_score.json"
             for name, _, _ in cases for method in METHODS}
    missing = [f"{key[0]}/{key[1]}" for key, path in paths.items() if not path.is_file()]
    if missing:
        save(args.output, {"status": "incomplete_validation_pairs", "missing": missing})
        return
    global_scripts = Path(__file__).resolve().parent
    realized_path = args.matrix.parent / "realized_route_safety.json"
    subprocess.run([sys.executable, str(global_scripts / "audit_dtu_r16_routes.py"),
                    "--repo", str(global_scripts.parent / "repos/DP-GS"),
                    "--validation", str(args.matrix.parent / "validation"),
                    "--matrix", str(args.matrix), "--intervals", str(args.intervals),
                    "--output", str(realized_path)], check=True)
    realized_safety = read(realized_path)
    values = {key: read(path)["visible"] for key, path in paths.items()}
    diagnostics = {arm: summarize(values, cases, arm) for arm in METHODS if arm != "native"}
    space_safe = (all(safety[key]["passes"] for key in ("free_space_cutoff", "false_occlusion_rejection"))
                  and realized_safety["free_space_cutoff"]["passes"])
    diagnostics["calibrated_space"]["passes_ray_safety"] = space_safe
    proposed = "calibrated_space" if space_safe and diagnostics["calibrated_space"]["passes_geometry"] else "conservative"
    report = {"status": "validation_geometry_gate_failed", "method": proposed, "validation": diagnostics,
              "space_safety_passes": space_safe}
    if not diagnostics[proposed]["passes_geometry"]:
        save(args.output, report)
        return
    simple = diagnostics["fixed_filter"]
    if (simple["passes_geometry"] and simple["scene_equal_difference"]["cd20_mm"]
            <= diagnostics[proposed]["scene_equal_difference"]["cd20_mm"]):
        proposed = "fixed_filter"
    # Keep the registered test triplets and count initialization failures.
    # Validate the existing shared-point threshold and references without opening predictions.
    test_cases = list(registered_cases(args.test_manifest))
    test = read(args.test_manifest)
    minimum = test["min_common_provisional"]
    valid = len(test_cases) == 270 and len({name for name, _, _ in test_cases}) == 270
    for scene in test["scenes"]:
        refs = reference_path(scene["scan"])
        valid &= all(path.is_file() for path in refs)
        valid &= len(scene["low"]) == 12 and len(scene["high"]) == 6
        for row in scene["low"] + scene["high"]:
            valid &= sum(x >= minimum for x in row["shared_points_ab_ac_bc"]) >= 2
    if not valid:
        save(args.output, {**report, "status": "invalid_test_manifest_or_missing_reference"})
        return
    artifacts = [args.test_manifest, args.validation, args.intervals, args.safety, realized_path,
                 *[global_scripts / f for f in ("dtu_dpgs_batch.py", "freeze_dtu_dpgs.py",
                                                "run_dpgs_r16_variant.py", "score_dtu_visible_mesh.py",
                                                "dpgs_r16_warmup.py", "geometry_core.py",
                                                "audit_dtu_r16_routes.py")]]
    save(args.output, {**report, "status": "frozen_for_dtu_test", "method": proposed,
                       "utc": datetime.now(timezone.utc).isoformat(), "test_manifest": str(args.test_manifest),
                       "test_triplets": len(test_cases), "min_common": minimum,
                       "shared_initialization": "official DTU poses with sparse fixed-pose COLMAP points",
                       "seed": 22, "warmup": 3000, "steps": 10000, "weak": .2, "space_weight": .02,
                       "sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in artifacts}})


if __name__ == "__main__":
    main()
