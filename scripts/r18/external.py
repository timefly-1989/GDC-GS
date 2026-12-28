"""Score one external baseline on a registered R18 development triplet."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import uuid


SCRIPTS = Path(__file__).resolve().parents[1]
ROOT = SCRIPTS.parent
SCORER = SCRIPTS / "score_dtu_visible_mesh.py"
VALIDATION = {6, 10, 23, 33, 44, 50, 61, 74}
MODELS = {
    "uforecon": ("UFORecon", "pretrained/uforecon_random.ckpt",
                 "66bbb173777b30cb5be900dd4fde170626a7bfa398267bfff8756d82979f003c",
                 "code1/dataset/dtu/lists/train.txt"),
    "sparse2dgs": ("Sparse2DGS", "MVS/CLMVSNet/pretrained_model/model.ckpt",
                  "95ef8daa75aa78272aef69fc0060ee04b29d12eaef05c667dbd6cfaa45990108",
                  "MVS/CLMVSNet/datasets/lists/dtu/train.txt"),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def inputs(run, case, mode):
    manifest = read(run / "manifest.json")
    if not manifest["development_only"] or case not in manifest["cases"] or mode not in manifest["external"]:
        raise ValueError("External baselines require a registered development input")
    scan = int(case[4:7])
    views = [int(i) for i in case.split("_")[1:]]
    if scan not in VALIDATION or len(set(views)) != 3 or case != f"scan{scan:03d}_" + "_".join(f"{i:02d}" for i in views):
        raise ValueError("Invalid validation case")
    source = ROOT / "data/dpgs_r16_inputs/validation" / case
    cache = ROOT / "results/r16_development/validation" / case
    init = read(source / "initialization.json")
    images = sorted((source / "images").glob("*.png"))
    if (init["split"] != "validation" or init["scene"] != scan or init["views"] != views
            or sorted(views) != [int(i.stem) for i in images] or init["reference_used_for_initialization"]
            or Path(read(cache / "cache.json")["source"]) != source):
        raise ValueError("Input, registration and visibility cameras disagree")
    expected = manifest["input_sha256"][case]
    checks = [source / "initialization.json", cache / "cache.json", *sorted(cache.glob("view_*.npz"))]
    if len(checks) != 5 or any(digest(p) != expected[p.name] for p in checks):
        raise ValueError("The shared validation input has changed")
    if digest(SCORER) != manifest["versions"][str(SCORER.relative_to(ROOT))]:
        raise ValueError("The common scorer has changed")
    return source, cache, scan, {i.name: digest(i) for i in images}


def present(path):
    return path.is_file() and path.stat().st_size > 0


def archive_partial(path):
    if path.exists():
        path.rename(path.with_name(path.name + ".incomplete-" + uuid.uuid4().hex[:10]))


def launch(cmd, out, env, locks):
    command = [sys.executable, "-u", *map(str, cmd)]
    with (out / "execution.log").open("ab") as log:
        log.write(("\n" + time.strftime("%Y-%m-%d %H:%M:%S") + " " + " ".join(command) + "\n").encode())
        log.flush()
        subprocess.run(command, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT, check=True,
                       pass_fds=tuple(lock.fileno() for lock in locks))


def reconstruct(run, out, mode, source, repo, entry, env, lock):
    work = out / "pipeline"
    if mode == "sparse2dgs":
        # Request an unused loopback port even when CUDA_VISIBLE_DEVICES contains a UUID.
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        cmd = [entry, "--repo", repo, "--source", source, "--output", work,
               "--iterations", "30000", "--port", port]
        for phase, target in [("train", work / "model/point_cloud/iteration_30000/point_cloud.ply"),
                              ("mesh", work / "model/train/ours_30000/fuse_post.ply")]:
            done = out / (phase + ".json")
            if done.is_file() and present(target) and digest(target) == read(done)["sha256"]:
                continue
            if phase == "train":
                archive_partial(work)
            launch([*cmd, "--phase", phase], out, env, [lock])
            if not present(target):
                raise FileNotFoundError(target)
            save(done, {"phase": phase, "iterations": 30000, "sha256": digest(target)})
        return target

    # The existing UFORecon adapter runs CPU TSDF immediately after inference.
    # Serialize these calls across both GPU workers to bound host memory use.
    mesh = work / "prediction/mesh/scan.ply"
    cmd = [entry, "--repo", repo, "--inputs", source, "--output", work]
    predictions = [work / "prediction" / folder / "scan" / f"{view:08d}.{ext}"
                   for folder, ext in (("depth", "npy"), ("rgb", "jpg")) for view in range(3)]
    done = out / "fusion.json"
    if not (done.is_file() and present(mesh) and digest(mesh) == read(done)["sha256"]):
        if all(map(present, predictions)) and (work / "recipe.json").is_file():
            cmd.append("--mesh-only")
        else:
            archive_partial(work)
        with (run / "uforecon-tsdf.lock").open("a") as fusion:
            fcntl.flock(fusion, fcntl.LOCK_EX)
            launch(cmd, out, env, [lock, fusion])
        if not present(mesh):
            raise FileNotFoundError(mesh)
        save(done, {"sha256": digest(mesh), "mesh_only_retry": "--mesh-only" in cmd})
    import trimesh
    surface = trimesh.load(mesh, force="mesh", process=False)
    surface.apply_scale(0.001)
    normalized = out / "mesh_metres.ply"
    surface.export(normalized)
    return normalized


def evaluate(run, case, mode):
    source, cache, scan, images = inputs(run, case, mode)
    name, weights, expected, training = MODELS[mode]
    repo = ROOT / "repos" / name
    entry = SCRIPTS / f"run_{mode}_triplet.py"
    if digest(repo / weights) != expected:
        raise ValueError(f"Checkpoint differs from the registered {name} weights")
    train_ids = {int(s.removeprefix("scan")) for s in (repo / training).read_text().split()}
    protocol = dict(case=case, mode=mode, scope="validation_only", pilot_reused=False,
                    images_sha256=images, checkpoint_sha256=expected, adapter_sha256=digest(entry),
                    scorer_sha256=digest(SCORER), repository_training_list=training,
                    training_list_sha256=digest(repo / training), listed_for_training=scan in train_ids,
                    training_overlap_validation=sorted(VALIDATION & train_ids),
                    holdout="Training lists alone cannot establish checkpoint holdout.",
                    reconstruction=("random-view checkpoint, CPU TSDF 1.5 mm, before silhouette cleaning"
                                    if mode == "uforecon" else "CLMVSNet, 30000 steps, postprocessed mesh"))
    out = run / "validation_matrix" / case / mode
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMBA_NUM_THREADS="2",
               PYTHONDONTWRITEBYTECODE="1")
    tools = ROOT / "tools"
    model_lib = "ufo-python" if mode == "uforecon" else "sparse2dgs-python"
    model_env = dict(env, PYTHONPATH=os.pathsep.join(map(str, (tools / model_lib, tools / "r16-python", repo))))
    with (out / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt = out / "protocol.json"
        if receipt.exists() and read(receipt) != protocol:
            raise ValueError("Cannot resume with changed data or protocol")
        save(receipt, protocol)
        result = out / "visible_score.json"
        if result.is_file():
            return
        mesh = reconstruct(run, out, mode, source, repo, entry, model_env, lock)
        pending = out / "pending_score.json"
        launch([SCORER, "--mesh", mesh, "--cache", cache, "--scan", scan, "--output", pending],
               out, env, [lock])
        score = read(pending)
        if score["scan"] != scan or not score["mesh_available"] or not 0 <= score["visible"]["cd20_mm"] <= 20:
            raise ValueError("Invalid common visibility score")
        pending.replace(result)
        print(case, mode, score["visible"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--mode", choices=MODELS, required=True)
    args = parser.parse_args()
    evaluate(args.run.resolve(), args.case, args.mode)
