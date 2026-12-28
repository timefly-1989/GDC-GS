"""Run the arbitrary-view UFORecon checkpoint on the locked DTU intersection."""

import argparse
from pathlib import Path
import subprocess
import time

import trimesh

from dtu_dpgs_batch import process, read, registered_cases
from dtu_r15_protocol import save
from summarize_dtu_dpgs import summarize


def run_uforecon(root, case_dir, id_, case_log):
    repo = root / "repos/UFORecon"
    scripts = root / "scripts"
    env = {"PYTHONPATH": ":".join(map(str, (root / "tools/ufo-python", root / "tools/r16-python", repo)))}
    mesh = case_dir / "prediction/mesh/scan.ply"
    if not mesh.is_file():
        process(root, case_log, [scripts / "run_uforecon_triplet.py", "--repo", repo,
                                 "--inputs", root / "data/dpgs_r16_inputs/test" / id_,
                                 "--output", case_dir], env)
    normalized = case_dir / "mesh_metres.ply"
    surface = trimesh.load(mesh, force="mesh", process=False)
    surface.apply_scale(.001)
    surface.export(normalized)
    return normalized


def run(args, run_baseline=run_uforecon):
    frozen = read(args.freeze)
    if frozen["status"] != "frozen_for_dtu_test":
        raise SystemExit("No frozen DTU test")
    cases = list(registered_cases(Path(frozen["test_manifest"])))
    out = args.external.resolve()
    root = Path.cwd()
    scripts = root / "scripts"
    rows = {}
    out.mkdir(parents=True, exist_ok=True)
    for id_, scan, stratum in cases[args.shard::2]:
        started = time.monotonic()
        case_dir = out / id_
        cache = args.test_dir / "warmup" / id_
        native_score = args.test_dir / "test_matrix" / id_ / "native/visible_score.json"
        case_score = case_dir / "visible_score.json"
        if not native_score.is_file() or not (cache / "cache.json").is_file():
            rows[id_] = {"status": "outside_complete_dpgs_intersection", "stratum": stratum}
        elif case_score.is_file():
            rows[id_] = {"status": "already_scored", "stratum": stratum}
        else:
            try:
                mesh = run_baseline(root, case_dir, id_, out / f"{id_}.log")
                process(root, out / f"{id_}.log", [scripts / "score_dtu_visible_mesh.py", "--mesh", mesh,
                                                  "--cache", cache, "--scan", scan, "--output", case_score])
                rows[id_] = {"status": "scored", "stratum": stratum, "seconds": time.monotonic() - started}
            except (ValueError, OSError, subprocess.SubprocessError) as error:
                rows[id_] = {"status": "failed", "stratum": stratum, "error": str(error)}
        save(out / f"shard_{args.shard}.json", rows)


def aggregate(args, baseline="UFORecon",
              scope="author arbitrary-view checkpoint and TSDF fusion, before author-specific silhouette cleaning"):
    decision = read(args.freeze)
    cases = list(registered_cases(Path(decision["test_manifest"])))
    comparisons = {key: {} for key in ("low", "high")}
    absent = []
    for id_, scan, stratum in cases:
        ufo_score = args.external / id_ / "visible_score.json"
        own_score = args.test_dir / "test_matrix" / id_ / decision["method"] / "visible_score.json"
        if not ufo_score.is_file() or not own_score.is_file():
            absent.append(id_)
            continue
        comparisons[stratum].setdefault(scan, []).append((read(ufo_score)["visible"], read(own_score)["visible"]))
    save(args.external / f"paired_with_{baseline.lower()}.json", {
        "baseline": baseline, "implementation_scope": scope,
        "first_arm_label_in_metric_records": f"native denotes {baseline} in this comparison",
        "frozen_method": decision["method"], "missing": absent, "scored_pairs": len(cases) - len(absent),
        "stratified_results": {key: summarize(items) for key, items in comparisons.items()},
        "mesh_metric_scope": "common visible DTU region"})


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("freeze", "test-dir", "external"):
        p.add_argument(f"--{key}", type=lambda value: Path(value).resolve(), required=True)
    p.add_argument("--shard", type=int, choices=(0, 1))
    return p.parse_args()


def main():
    args = arguments()
    if args.shard is None:
        aggregate(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
