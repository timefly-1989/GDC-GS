"""Exercise routed DP-GS gradients from a shared warm-up; engineering checks only."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from dpgs_r16_replay import compare_target
from dpgs_r16_warmup import replace_once
from geometry_core import aggregate, propagated_loss


class RoutedProbe:
    def __init__(self, cache):
        self.views = {}
        self.statistics = []
        metadata = json.loads((cache / "cache.json").read_text(encoding="utf-8"))
        for index, row in enumerate(metadata["views"]):
            with np.load(cache / f"view_{index:02d}.npz", allow_pickle=False) as data:
                keys = ("depth", "opacity", "confidence", "K", "world_to_camera")
                self.views[row["view"]] = {key: torch.from_numpy(data[key]).cuda() for key in keys}

    def loss(self, image_name, depth, proposed, mask, iteration):
        depth = depth.squeeze()
        proposed = proposed.squeeze()
        mask = mask.squeeze().bool() & torch.isfinite(proposed) & (proposed > 0)
        y, x = torch.nonzero(mask, as_tuple=True)
        if len(x) == 0:
            return depth.sum() * 0
        with torch.no_grad():
            source = self.views[image_name]
            pixels = torch.stack((x, y), dim=1).to(depth.dtype)
            result = [compare_target(source, target, pixels, proposed[y, x], (-.02, .02))
                      for name, target in self.views.items() if name != image_name]
            allow_conflicts = min(row[2] for row in result) >= .05
            weights, _ = aggregate(torch.stack([row[0] for row in result], dim=1), .2, allow_conflicts)
            weak_clip = .02 * float(source["depth"][y, x].median().clamp_min(1e-6))
        loss = propagated_loss(depth[y, x], proposed[y, x], weights, weak_clip)
        if not loss.requires_grad or not torch.isfinite(loss):
            raise RuntimeError("Routed loss is non-finite or detached")
        self.statistics.append({"iteration": iteration, "view": image_name, "candidates": len(x),
                                "normal": int((weights == 1).sum()), "weak": int((weights == .2).sum()),
                                "rejected": int((weights == 0).sum()), "loss": float(loss.detach())})
        return loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=15)
    args = parser.parse_args()
    repo, cache, out = args.repo.resolve(), args.cache.resolve(), args.output.resolve()
    meta = json.loads((cache / "cache.json").read_text(encoding="utf-8"))
    start = int(meta["warmup_iteration"])
    end = start + args.steps
    if args.steps <= 0 or end >= 10000:
        parser.error("The probe must fit within the native DP-GS learning schedule")
    checkpoint = cache / f"chkpnt{start}.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    routed = RoutedProbe(cache)
    path = repo / "train.py"
    train = path.read_text(encoding="utf-8")
    train = replace_once(train, "app_model.load_weights(scene.model_path)",
                         "app_model.load_weights(str(r16_source), r16_start)")
    train = replace_once(train,
                         "torch.sum(torch.abs(depth - depth_pred) * depth_mask_tmp) / torch.sum(depth_mask_tmp)",
                         "r16_router.loss(viewpoint_cam.image_name, depth, depth_pred, depth_mask_tmp, iteration)")
    ending = "\n    app_model.save_weights(scene.model_path, opt.iterations)"
    train = replace_once(train, ending, "\n            if iteration == r16_end:\n                return\n" + ending)
    sys.argv = [str(path), "-s", meta["source"], "-m", str(out), "--dataset_name", "DTU", "--resolution", "2",
                "--iterations", "10000", "--sfm_type", "colmap_sfm", "--opacity_decay", "--depth_smooth_weight", "0.03",
                "--depth_propagation_iters", "10", "--normal_guided_start_iter", str(start),
                "--start_checkpoint", str(checkpoint), "--checkpoint_iterations", str(end)]
    namespace = {"__name__": "__main__", "__file__": str(path), "r16_end": end,
                 "r16_router": routed, "r16_source": cache, "r16_start": start}
    exec(compile(train, str(path), "exec"), namespace)
    assert routed.statistics and (out / f"chkpnt{end}.pth").is_file(), "No routed update/checkpoint"
    result = {"scope": "engineering-only finite-gradient training probe; fixed uncalibrated limits; no reference score",
              "gradient_steps": args.steps, "source_checkpoint": str(checkpoint), "routed_steps": routed.statistics}
    (out / "training_probe.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
