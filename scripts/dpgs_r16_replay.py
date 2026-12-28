"""Replay native depth propagation and candidate routing on a frozen ray cache."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

from geometry_core import CONFLICT, OCCLUDED, SUPPORTED, UNKNOWN, aggregate, classify, intervals, project


def native_map(view, iterations):
    from utils.graphics_utils import get_depth_candidate_weights, get_pos

    depth = view["depth"][None]
    _, height, width = depth.shape
    initial = (view["confidence"] > .6).to(depth.dtype)[None]
    normal = view["normal_prior"].permute(2, 0, 1)[None]
    positions = get_pos(intrins=view["K"], W=width, H=height)[None]
    local = get_depth_candidate_weights(normal_prior=normal, pos_arctan=positions,
                                        patch_size=5, pad=2, center_idx=12)

    def neighbors(value):
        padded = F.pad(value[None], (2, 2, 2, 2), mode="replicate")
        return F.unfold(padded, (5, 5)).reshape(1, 25, height, width)

    predicted, mask = depth, initial
    edge = view["normal_edge"].reshape(1, 1, height, width)
    for _ in range(iterations):
        source = neighbors(predicted * mask)
        mask_weight = local * neighbors(mask)
        predicted = (local * source).sum(1) / ((mask_weight > 0).sum(1) + 1e-6)
        mask = ((mask_weight * edge).mean(1) > .01).to(depth.dtype)
    return predicted.squeeze(0), mask.squeeze(0).bool(), initial.sum().item()


def compare_target(source, target, xy, depth, residuals):
    target_xy, candidate_depth, inside = project(xy, depth, source["K"], source["world_to_camera"],
                                                  target["K"], target["world_to_camera"])
    h, w = target["depth"].shape
    rounded = target_xy.nan_to_num().round().to(torch.long)
    x, y = rounded.T
    inside = inside & torch.isfinite(target_xy).all(dim=1) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    px, py = x.clamp(0, w - 1), y.clamp(0, h - 1)
    target_depth = target["depth"]
    picked = target_depth[py, px]
    offsets = [-1, 0, 1]
    neighborhood = torch.stack([target_depth[(py + oy).clamp(0, h - 1), (px + ox).clamp(0, w - 1)]
                                for oy in offsets for ox in offsets], dim=1)
    trust = inside & (x >= 2) & (x < w - 2) & (y >= 2) & (y < h - 2)
    trust &= (target["opacity"][py, px] >= .6) & (target["confidence"][py, px] > 0)
    trust &= (neighborhood.min(dim=1).values > 0)
    trust &= neighborhood.max(dim=1).values - neighborhood.min(dim=1).values <= .015 * picked
    lower, upper = intervals(picked, residuals)
    epsilon = .002 * picked
    back, _, back_valid = project(rounded.to(dtype=depth.dtype), picked, target["K"], target["world_to_camera"],
                                  source["K"], source["world_to_camera"])
    pose_source = torch.linalg.inv(source["world_to_camera"])
    pose_target = torch.linalg.inv(target["world_to_camera"])
    rays = torch.linalg.solve(source["K"], torch.cat((xy, torch.ones_like(depth[:, None])), dim=1).T).T
    world_point = (rays * depth[:, None]) @ pose_source[:3, :3].T + pose_source[:3, 3]
    ray_from_source = F.normalize(world_point - pose_source[:3, 3], dim=1)
    ray_from_target = F.normalize(world_point - pose_target[:3, 3], dim=1)
    angle = (ray_from_source * ray_from_target).sum(1) < .99939  # Two degrees; engineering setting.
    reprojection = back_valid & ((back - xy).norm(dim=1) < .0035 * min(h, w)) & angle
    state = classify(candidate_depth, lower, upper, epsilon, trust & angle, reprojection, trust)
    unique = torch.unique((y * w + x)[inside])
    valid_unique = torch.unique((y * w + x)[trust & angle])
    fraction = valid_unique.numel() / max(1, unique.numel())
    return state, (y * w + x), fraction


def replay(view_index, views, residuals, iterations):
    source = views[view_index]
    predicted, mask, seeds = native_map(source, iterations)
    y, x = torch.nonzero(mask & (predicted > 0), as_tuple=True)
    pixel = torch.stack((x, y), dim=1).to(dtype=predicted.dtype)
    depths = predicted[y, x]
    result = [compare_target(source, t, pixel, depths, residuals) for j, t in enumerate(views) if j != view_index]
    states = torch.stack([x[0] for x in result], dim=1)
    # Engineering demonstration only. The actual fallback threshold is chosen on validation.
    apply_space = min((x[2] for x in result), default=0.0) >= .05
    weights, eligible = aggregate(states, weak_weight=.2, free_space_enabled=apply_space)
    raw_counts = {name: int((states == value).sum()) for name, value in
                  (("unknown", UNKNOWN), ("support", SUPPORTED), ("occlusion", OCCLUDED), ("conflict", CONFLICT))}
    assert sum(raw_counts.values()) == 2 * len(depths)
    return {"view_index": view_index, "confidence_seed_pixels": int(seeds), "propagated_candidates": len(depths),
            "state_counts_across_target_views": raw_counts,
            "valid_target_ray_fractions": [row[2] for row in result], "free_space_enabled": apply_space,
            "normal_candidates": int((weights == 1).sum()), "weak_candidates": int((weights == .2).sum()),
            "rejected_candidates": int((weights == 0).sum()),
            "unique_penalty_rays_by_target": [int(torch.unique(r[1][eligible[:, j]]).numel())
                                               for j, r in enumerate(result)]}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    views = []
    for path in sorted(args.cache.glob("view_*.npz")):
        with np.load(path, allow_pickle=False) as data:
            views.append({name: torch.from_numpy(data[name]).cuda() for name in data.files})
    if len(views) != 3:
        raise ValueError(f"Expected three frozen views, found {len(views)}")
    bounds = (-.02, .02)
    output = {"scope": "engineering-only input data and synthetic fixed residual limits; no reference scan or reconstruction scores",
              "bounds": bounds, "source": str(args.cache), "iterations": args.iterations,
              "views": [replay(i, views, bounds, args.iterations) for i in range(len(views))]}
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
