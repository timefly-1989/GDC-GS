"""Run and record paired DTU reconstructions under a fixed input manifest."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from dtu_r15_protocol import save


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def registered_cases(manifest):
    for scene in read(manifest)["scenes"]:
        for stratum in ("low", "high"):
            for triplet in scene[stratum]:
                scan = scene["scan"]
                id_ = f"scan{scan:03d}_" + "_".join(f"{v:02d}" for v in triplet["views_rectified_one_based"])
                yield id_, scan, stratum


def process(cwd, log, command, extra_env=None):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    env.update(extra_env or {})
    with log.open("ab") as handle:
        handle.write(("\n$ " + " ".join(map(str, command)) + "\n").encode())
        subprocess.run([sys.executable, "-u", *map(str, command)], cwd=cwd, env=env,
                       stdout=handle, stderr=subprocess.STDOUT, timeout=4500, check=True)


def cache_ready(cache):
    return (cache / "cache.json").is_file() and (cache / "chkpnt3000.pth").is_file()


def backup(folder):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder.rename(folder.with_name(folder.name + ".incomplete-" + stamp))


def arm(args, id_, scan, mode, cache):
    out = args.output / id_ / mode
    score = out / "visible_score.json"
    if score.is_file():
        return "already_scored"
    case_log = out.parent / f"{mode}.log"
    case_log.parent.mkdir(parents=True, exist_ok=True)
    if args.pilot and id_ == "scan006_01_18_21":
        pilot = args.pilot / id_ / mode
        if (pilot / score.name).is_file():
            out.symlink_to(pilot, target_is_directory=True)
            return "verified_native_pilot"
    repo, scripts = args.root / "repos/DP-GS", args.root / "scripts"
    if not cache_ready(cache):
        source = args.inputs / id_
        if not (source / "initialization.json").is_file():
            raise FileNotFoundError(f"No successful shared initialization for {id_}")
        if cache.exists():
            backup(cache)
        process(args.root, out.parent / "warmup.log", [
            scripts / "dpgs_r16_warmup.py", "--repo", repo, "--scene", source,
            "--output", cache, "--warmup", "3000"])
    if not (out / "training_receipt.json").is_file():
        if out.exists():
            backup(out)
        env = {"PYTHONPATH": str(args.root / "tools/r16-raster")} if mode == "calibrated_space" else {}
        train = [scripts / "run_dpgs_r16_variant.py", "--repo", repo, "--cache", cache, "--output", out,
                 "--mode", mode, "--seed", "22"]
        if mode in {"calibrated", "calibrated_space", "conservative"}:
            train += ["--intervals", args.intervals]
        if mode == "fixed_filter":
            threshold = read(args.safety)["fixed_filter"]["threshold"]
            if threshold is None:
                raise ValueError("No reference-free coverage-matching threshold was fitted")
            train += ["--filter-threshold", threshold]
        process(args.root, case_log, train, env)
    mesh = out / "train/ours_10000/fuse_post.ply"
    if not mesh.is_file():
        process(repo, case_log, [repo / "render_and_mesh_extract.py", "--model_path", out,
                                 "--dataset_name", "DTU", "--iteration", "10000", "--skip_test", "--skip_train",
                                 "--num_cluster", "1", "--voxel_size", ".002"])
    process(args.root, case_log, [scripts / "score_dtu_visible_mesh.py", "--mesh", mesh, "--cache", cache,
                                  "--scan", scan, "--output", score])
    return "scored"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd())
    for key in ("manifest", "inputs", "cache", "output", "intervals", "safety", "receipt", "pilot", "frozen"):
        p.add_argument(f"--{key}", type=lambda path: Path(path).resolve(), required=key in {
            "manifest", "inputs", "cache", "output", "intervals", "safety", "receipt"})
    p.add_argument("--modes", nargs="+", choices=("native", "reduced", "fixed_route", "fixed_filter",
                                                  "calibrated", "calibrated_space", "conservative"))
    p.add_argument("--shard", type=int, choices=(0, 1), required=True)
    args = p.parse_args()
    args.root = args.root.resolve()
    if args.frozen:
        freeze = read(args.frozen)
        if freeze["status"] != "frozen_for_dtu_test":
            raise SystemExit("Validation did not authorize opening the DTU test.")
        if freeze["test_manifest"] != str(args.manifest):
            raise SystemExit("The supplied manifest does not match the validation freeze.")
        for filename, expected in freeze["sha256"].items():
            if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != expected:
                raise SystemExit(f"Frozen artifact changed: {filename}")
        args.modes = ["native", freeze["method"]]
    elif not args.modes:
        p.error("Supply --modes for development, or --frozen for formal testing")
    cases = list(registered_cases(args.manifest))
    if len({row[0] for row in cases}) != len(cases):
        raise SystemExit("Duplicate inputs in the registered manifest")
    cases = cases[args.shard::2]
    result = {"shard": args.shard, "modes": args.modes, "cases": {}}
    for id_, scan, stratum in cases:
        for mode in args.modes:
            name = f"{id_}/{mode}"
            print(f"Starting {name}", flush=True)
            try:
                status = arm(args, id_, scan, mode, args.cache / id_)
                row = {"status": status}
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                row = {"status": "failed", "error": str(error)}
            result["cases"][name] = {"scan": scan, "stratum": stratum, **row}
            save(args.receipt, result)
            print(name, row, flush=True)
    if any(row["status"] == "failed" for row in result["cases"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
