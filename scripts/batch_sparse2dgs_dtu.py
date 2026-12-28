"""Evaluate Sparse2DGS on the locked DTU intersection with its full budget."""

import os

from batch_uforecon_dtu import aggregate, arguments, run
from dtu_dpgs_batch import process


def reconstruct(root, case, triplet, log):
    repo = root / "repos/Sparse2DGS"
    source = root / "data/dpgs_r16_inputs/test" / triplet
    env = {"PYTHONPATH": ":".join(map(str, (root / "tools/sparse2dgs-python", root / "tools/r16-python", repo)))}
    port = str(56102 + int(os.environ.get("CUDA_VISIBLE_DEVICES", "0")))
    command = [root / "scripts/run_sparse2dgs_triplet.py", "--repo", repo, "--source", source,
               "--output", case, "--iterations", "30000", "--port", port]
    model = case / "model/point_cloud/iteration_30000/point_cloud.ply"
    mesh = case / "model/train/ours_30000/fuse_post.ply"
    if not model.is_file():
        process(root, log, [*command, "--phase", "train"], env)
    if not mesh.is_file():
        process(root, log, [*command, "--phase", "mesh"], env)
    return mesh


def main():
    args = arguments()
    if args.shard is None:
        aggregate(args, "Sparse2DGS", "author CLMVSNet and 30,000 steps with the registered three-image inputs")
    else:
        run(args, reconstruct)


if __name__ == "__main__":
    main()
