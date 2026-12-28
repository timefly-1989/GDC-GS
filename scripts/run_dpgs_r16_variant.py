"""Train a paired validation or test variant from a frozen DP-GS warm-up."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from dpgs_r16_warmup import replace_once
from geometry_core import CONFLICT, SUPPORTED, classify, project, propagated_loss


MODES = ("native", "reduced", "fixed_filter", "fixed_route", "calibrated", "calibrated_space", "conservative")


class Router:
    def __init__(self, cache, mode, interval_file, weak, space_weight, filter_threshold=None):
        self.mode, self.weak, self.space_weight = mode, weak, space_weight
        self.meta = json.loads((cache / "cache.json").read_text(encoding="utf-8"))
        self.cache = cache
        self.views = {}
        self.stats = []
        self.penalty_rays = {}
        self.constraint_seen = {}
        self.filter_threshold = filter_threshold
        self.interval = None if interval_file is None else json.loads(interval_file.read_text(encoding="utf-8"))["models"]["joint"]["calibration"]
        if mode in ("calibrated", "calibrated_space", "conservative") and self.interval is None:
            raise ValueError("A calibrated variant requires the fitted development interval file")
        if mode == "fixed_filter" and filter_threshold is None:
            raise ValueError("A fixed filter requires the frozen validation threshold")

    def load(self):
        for i, row in enumerate(self.meta["views"]):
            with np.load(self.cache / f"view_{i:02d}.npz", allow_pickle=False) as file:
                target = {k: torch.from_numpy(file[k]).cuda() for k in ("depth", "opacity", "confidence", "K", "world_to_camera")}
            d = target["depth"]
            if self.interval is None or self.mode == "fixed_route":
                lower, upper = d * .99, d * 1.01
            else:
                a, c = [d.new_tensor(self.interval[key]) for key in ("alpha_edges", "confidence_edges")]
                fitted = d.new_tensor([v["interval"] for v in self.interval["bins"]]).reshape(len(a)+1, len(c)+1, 2)
                limits = fitted[torch.bucketize(target["opacity"], a, right=True),
                                torch.bucketize(target["confidence"], c, right=True)]
                lower, upper = (d[..., None] * (1 + limits)).unbind(-1)
            pad = torch.nn.functional.pad(d[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
            terms = torch.stack([pad[y:y+d.shape[0], x:x+d.shape[1]] for y in range(3) for x in range(3)])
            boundary = ((terms.min(0).values > 0) & (terms.max(0).values - terms.min(0).values <= .015 * d))
            target.update({"lower": lower, "upper": upper, "cutoff": lower - .002*d,
                           "trusted": boundary & (target["opacity"] >= .6) & ((upper-lower) <= .15*d),
                           "inverse_pose": torch.linalg.inv(target["world_to_camera"])})
            self.views[row["view"]] = target

    def against(self, source, target, xy, depth):
        projected, z, valid = project(xy, depth, source["K"], source["world_to_camera"],
                                      target["K"], target["world_to_camera"])
        h, w = target["depth"].shape
        x, y = projected.nan_to_num().round().to(torch.long).T
        in_frame = valid & (x >= 0) & (y >= 0) & (x < w) & (y < h)
        safe_x, safe_y = x.clamp(0, w-1), y.clamp(0, h-1)
        target_pixel = torch.stack([safe_x, safe_y], dim=1).float()
        ref_d = target["depth"][safe_y, safe_x]
        valid = in_frame & (x >= 2) & (y >= 2) & (x < w-2) & (y < h-2)
        valid &= target["trusted"][safe_y, safe_x]
        back, _, back_valid = project(target_pixel, ref_d, target["K"], target["world_to_camera"],
                                      source["K"], source["world_to_camera"])
        rays = torch.linalg.solve(source["K"], torch.cat((xy, torch.ones_like(depth[:, None])), dim=1).T).T
        pose = source["inverse_pose"]
        wp = (rays * depth[:, None]) @ pose[:3, :3].T + pose[:3, 3]
        a = torch.nn.functional.normalize(wp - pose[:3, 3], dim=1)
        b = torch.nn.functional.normalize(wp - target["inverse_pose"][:3, 3], dim=1)
        valid = valid & ((a*b).sum(1) < .99939)
        supported = back_valid & ((back-xy).norm(dim=1) < .0035*min(h, w))
        state = classify(z, target["lower"][safe_y, safe_x], target["upper"][safe_y, safe_x],
                         .002*ref_d, valid, supported, valid)
        return state, safe_y * w + safe_x, in_frame, valid

    def vote(self, source_name, pixels, depths):
        source = self.views[source_name]
        targets = [name for name in self.views if name != source_name]
        hits = [self.against(source, self.views[name], pixels, depths) for name in targets]
        states = torch.stack([item[0] for item in hits], dim=1)
        trusted = sum(torch.unique(ids[valid]).numel() for _, ids, _, valid in hits)
        total = sum(torch.unique(ids[in_frame]).numel() for _, ids, in_frame, _ in hits)
        usable = total > 0 and trusted / total >= .05
        return targets, hits, states, trusted, total, usable

    def loss(self, name, depth, proposed, mask, iteration):
        self.penalty_rays = {}
        if self.mode in ("native", "reduced"):
            return ((depth - proposed).abs() * mask).sum() / mask.sum().clamp_min(1) * (1. if self.mode == "native" else .5)
        depth, proposed = depth.squeeze(), proposed.squeeze()
        masked = mask.squeeze().bool() & torch.isfinite(proposed) & (proposed > 0)
        y, x = torch.nonzero(masked, as_tuple=True)
        if not len(y):
            return depth.sum() * 0
        if not self.views:
            self.load()
        src = self.views[name]
        if self.mode == "fixed_filter":
            with torch.no_grad():
                residual = ((proposed[y, x] - src["depth"][y, x]).abs()
                            / src["depth"][y, x].clamp_min(1e-6))
                kept = (src["depth"][y, x] > 0) & (residual <= self.filter_threshold)
                weights = kept.to(depth.dtype)
                if iteration % 100 == 1 or len(self.stats) < 3:
                    self.stats.append({"step": iteration, "candidates": len(y),
                                       "rejected": int((~kept).sum()), "effective_weight": int(kept.sum())})
            return ((depth[y, x] - proposed[y, x]).abs() * weights).mean()
        with torch.no_grad():
            pixels = torch.stack((x, y), dim=1).to(depth.dtype)
            targets, hit, states, trusted, total, usable = self.vote(name, pixels, proposed[y, x])
            conflict = (states == CONFLICT).any(dim=1)
            supports = (states == SUPPORTED).any(dim=1)
            reject = conflict & ~supports & usable & (self.mode != "conservative")
            weights = torch.full_like(depth[y, x], self.weak)
            weights[supports & ~conflict] = 1.
            weights[reject] = 0.
            if usable and self.mode == "calibrated_space":
                for (view, (labels, ids, _, _)) in zip(targets, hit):
                    unique = torch.unique(ids[(labels == CONFLICT) & reject])
                    if len(unique):
                        self.penalty_rays[view] = unique
                        if view not in self.constraint_seen:
                            self.constraint_seen[view] = torch.zeros_like(self.views[view]["cutoff"],
                                                                          dtype=torch.bool).flatten()
                        self.constraint_seen[view][unique] = True
            clip = float(src["depth"][y, x].median().clamp_min(1e-6)) * .02
            if iteration % 100 == 1 or len(self.stats) < 3:
                self.stats.append({"step": iteration, "candidates": len(y), "rejected": int(reject.sum()),
                                   "effective_weight": float(weights.sum()), "usable_rays": trusted,
                                   "received_rays": total, "constraint_rays": sum(len(x) for x in self.penalty_rays.values())})
        return propagated_loss(depth[y, x], proposed[y, x], weights, clip)

    def free_space(self, scene, gaussians, pipe, bg):
        if not self.penalty_rays:
            return 0.
        from gaussian_renderer import render
        total = 0.
        for view in scene.getTrainCameras():
            indices = self.penalty_rays.get(view.image_name)
            if indices is None:
                continue
            cutoff = self.views[view.image_name]["cutoff"]
            raster = torch.zeros_like(cutoff)
            raster.flatten()[indices] = cutoff.flatten()[indices]
            front = render(view, gaussians, pipe, bg, return_depth_normal=False, ray_cutoff=raster)["front_contribution"]
            total = total + front.flatten()[indices].sum()
        return self.space_weight * total / sum(len(ids) for ids in self.penalty_rays.values())


def patch_renderer(repo):
    import gaussian_renderer
    path = repo / "gaussian_renderer/__init__.py"
    source = path.read_text(encoding="utf-8")
    source = replace_once(source, "return_depth_normal = True):", "return_depth_normal = True, ray_cutoff=None):")
    setup = "    input_all_map[:, 4] = local_distance\n"
    source = replace_once(source, setup, setup + "    if ray_cutoff is not None:\n"
                          "        input_all_map[:, 3] = depth_z\n"
                          "        input_all_map = torch.cat((input_all_map.flatten(),\n"
                          "                                   depth_z.new_tensor([.002]), ray_cutoff.detach().flatten()))\n")
    key = '"plane_depth": plane_depth,'
    source = replace_once(source, key, key + ' "front_contribution": rendered_alpha,')
    exec(compile(source, str(path), "exec"), gaussian_renderer.__dict__)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--intervals", type=Path)
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--iterations", type=int, default=10000)
    p.add_argument("--seed", type=int, default=22)
    p.add_argument("--weak", type=float, default=.2)
    p.add_argument("--space-weight", type=float, default=.02)
    p.add_argument("--filter-threshold", type=float)
    a = p.parse_args()
    repo, cache, out = a.repo.resolve(), a.cache.resolve(), a.output.resolve()
    intervals = None if a.intervals is None else a.intervals.resolve()
    router = Router(cache, a.mode, intervals, a.weak, a.space_weight, a.filter_threshold)
    start = router.meta["warmup_iteration"]
    if a.iterations < start + 1 or not (cache / f"chkpnt{start}.pth").is_file():
        raise ValueError("Training requires a completed common warm-up")
    out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    if a.mode == "calibrated_space":
        patch_renderer(repo)
    path = repo / "train.py"
    source = path.read_text(encoding="utf-8")
    source = replace_once(source, "app_model.load_weights(scene.model_path)",
                          "app_model.load_weights(str(shared_cache), warmup_start)")
    source = replace_once(source, "setup_seed(22)", f"setup_seed({a.seed})")
    original = "torch.sum(torch.abs(depth - depth_pred) * depth_mask_tmp) / torch.sum(depth_mask_tmp)"
    source = replace_once(source, original, "routing.loss(viewpoint_cam.image_name, depth, depth_pred, depth_mask_tmp, iteration)")
    tag = "                loss += normal_guided_depth_loss"
    source = replace_once(source, tag, tag + "\n                loss += routing.free_space(scene, gaussians, pipe, background)")
    sys.argv = [str(path), "-s", router.meta["source"], "-m", str(out), "--dataset_name", "DTU", "--resolution", "2",
                "--iterations", str(a.iterations), "--sfm_type", "colmap_sfm", "--opacity_decay",
                "--depth_smooth_weight", "0.03", "--depth_propagation_iters", "10", "--test_iterations", str(a.iterations),
                "--save_iterations", str(a.iterations), "--start_checkpoint", str(cache / f"chkpnt{start}.pth")]
    code = {"__name__": "__main__", "__file__": str(path), "shared_cache": cache, "warmup_start": start, "routing": router}
    began = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    exec(compile(source, str(path), "exec"), code)
    torch.cuda.synchronize()
    if a.mode == "calibrated_space":
        np.savez_compressed(out / "realized_constraint_rays.npz",
                            **{name: torch.nonzero(mask, as_tuple=True)[0].cpu().numpy()
                               for name, mask in router.constraint_seen.items()})
    receipt = {"mode": a.mode, "warmup": str(cache), "seed": a.seed, "weak": a.weak, "space_weight": a.space_weight,
               "filter_threshold": a.filter_threshold,
               "interval_file": None if intervals is None else str(intervals),
               "iterations": a.iterations, "training_seconds": time.perf_counter() - began,
               "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "sampled_routing": router.stats}
    (out / "training_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
