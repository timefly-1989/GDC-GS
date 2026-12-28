"""Score calibrated routing and free-space eligibility on validation reference rays."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

from dpgs_r16_replay import native_map
from dtu_r15_protocol import reference_cloud, reference_path, save
from fit_dtu_depth_intervals import front_depth
from geometry_core import CONFLICT, SUPPORTED, UNKNOWN, project
from run_dpgs_r16_variant import Router


def audit_case(folder, points, config, residual_samples):
    route = Router(folder, "calibrated_space", config, .2, .02)
    route.load()
    targets = list(route.views)
    gt_depth, gt_interior = {}, {}
    for name, view in route.views.items():
        g = front_depth(points, view["K"].cpu().numpy(), view["world_to_camera"].cpu().numpy(), view["depth"].shape)
        gt_depth[name] = torch.from_numpy(g).cuda()
        depth = gt_depth[name]
        padded = torch.nn.functional.pad(depth[None, None], (1, 1, 1, 1))[0, 0]
        h, w = depth.shape
        local = torch.stack([padded[y:y+h, x:x+w] for y in range(3) for x in range(3)])
        near = torch.where(local > 0, local, torch.inf).amin(0)
        gt_interior[name] = (depth > 0) & ((local > 0).sum(0) >= 3) & (local.amax(0) - near <= .002)
    counters = defaultdict(int)
    for i, name in enumerate(targets):
        source = route.views[name]
        with np.load(folder / f"view_{i:02d}.npz", allow_pickle=False) as arrays:
            frozen = {k: torch.from_numpy(arrays[k]).cuda() for k in ("depth", "K", "normal_prior", "normal_edge", "pair_confidence")}
        # State labels never affect the cached DP-GS propagation seed. Use a
        # single actual neighbor as the native training loop does.
        frozen["confidence"] = frozen.pop("pair_confidence")[0]
        proposals, proposal_mask, _ = native_map(frozen, 10)
        sy, sx = torch.nonzero(proposal_mask & (proposals > 0) & torch.isfinite(proposals), as_tuple=True)
        xy = torch.stack((sx, sy), dim=1).float()
        z = proposals[sy, sx]
        src_gt = gt_depth[name][sy, sx]
        src_credible = (src_gt > 0) & ((src_gt-z).abs() <= .001)
        labels, eligible, rays = [], [], []
        for t in targets:
            if t == name:
                continue
            dest = route.views[t]
            lab, ids, in_frame, trusted = route.against(source, dest, xy, z)
            labels.append(lab)
            rays.append((t, ids, in_frame, trusted))
            _, target_z, _ = project(xy, z, source["K"], source["world_to_camera"],
                                     dest["K"], dest["world_to_camera"])
            target_gt = gt_depth[t].flatten()[ids]
            labeled = in_frame & gt_interior[t].flatten()[ids]
            true_conflict = labeled & (target_z < target_gt - .001)
            predicted_conflict = lab == CONFLICT
            eligible.append(src_credible & labeled & (target_z > target_gt + .001))
            counters["reference_labeled_relations"] += int(labeled.sum())
            counters["reference_uncertain_relations"] += int((in_frame & ~labeled).sum())
            counters["true_conflicts"] += int(true_conflict.sum())
            counters["predicted_conflicts_with_labels"] += int((predicted_conflict & labeled).sum())
            counters["conflict_true_positives"] += int((predicted_conflict & true_conflict).sum())
            counters["unknown_relations"] += int((lab == UNKNOWN).sum())
            counters["relations"] += len(lab)
        labels = torch.stack(labels, dim=1)
        qualifies = sum(torch.unique(ids[ok]).numel() for _, ids, _, ok in rays)
        n_rays = sum(torch.unique(ids[inside]).numel() for _, ids, inside, _ in rays)
        use = n_rays > 0 and qualifies / n_rays >= .05
        reject = use & (labels == CONFLICT).any(1) & ~(labels == SUPPORTED).any(1)
        original = source["depth"][sy, sx]
        residual = torch.where(original > 0, (z - original).abs() / original.clamp_min(1e-6), torch.inf)
        residual_samples.append(residual.cpu().numpy())
        counters["kept_candidates"] += len(z) - int(reject.sum())
        should_keep = torch.stack(eligible, dim=1).any(1)
        counters["occluded_candidates"] += int(should_keep.sum())
        counters["occluded_wrongly_discarded"] += int((should_keep & reject).sum())
        counters["proposals"] += len(z)
        counters["total_sources"] += 1
        counters["fallback_sources"] += int(not use)
        for idx, (t, ids, _, _) in enumerate(rays):
            picked = torch.unique(ids[(labels[:, idx] == CONFLICT) & reject])
            actual = gt_depth[t].flatten()[picked]
            reference = actual > 0
            cutoff = route.views[t]["cutoff"].flatten()[picked]
            counters["triggered_rays"] += len(actual)
            counters["verified_triggered_rays"] += int(reference.sum())
            counters["unsafe_triggered_rays"] += int((reference & (actual < cutoff)).sum())
    return counters


def gate(records, denom, statistic):
    eligible = [r for r in records if r.get(denom, 0) >= 50]
    rates = np.array([r.get(statistic, 0)/r[denom] for r in eligible])
    average = float(rates.mean()) if len(rates) else None
    draws = np.random.default_rng(20261216).choice(rates, (10000, len(rates)), replace=True).mean(1) if len(rates) else None
    return {"eligible_scenes": len(eligible), "scene_equal_rate": average,
            "scene_bootstrap_95": None if draws is None else np.quantile(draws, [.025, .975]).tolist(),
            "passes": len(eligible) >= 6 and average <= .05}


def realized_case(folder, output, points, config):
    trace = output / "calibrated_space/realized_constraint_rays.npz"
    if not trace.is_file():
        return {"missing_trace": 1}
    route = Router(folder, "calibrated_space", config, .2, .02)
    route.load()
    count = defaultdict(int)
    with np.load(trace, allow_pickle=False) as record:
        for name in record.files:
            view = route.views[name]
            raster = front_depth(points, view["K"].cpu().numpy(), view["world_to_camera"].cpu().numpy(),
                                 view["depth"].shape)
            indices = record[name]
            depth = raster.reshape(-1)[indices]
            cutoff = view["cutoff"].flatten().cpu().numpy()[indices]
            labeled = depth > 0
            count["triggered_rays"] += len(depth)
            count["verified_triggered_rays"] += int(labeled.sum())
            count["unsafe_triggered_rays"] += int(np.sum(labeled & (depth < cutoff)))
    return count


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--intervals", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--per-scene", type=int, default=3)
    p.add_argument("--matrix", type=Path, help="Measure cutoff risk on rays actually used during training")
    args = p.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    by_scene = defaultdict(list)
    for folder in sorted(args.validation.glob("scan*")):
        if (folder / "cache.json").is_file():
            by_scene[int(folder.name.split('_')[0][4:])].append(folder)
    if len(by_scene) != 8 or any(len(v) < args.per_scene for v in by_scene.values()):
        raise ValueError("The registered validation scenes do not all have the requested caches")
    rows, residual_samples = [], []
    for scan, folders in sorted(by_scene.items()):
        points = reference_cloud(reference_path(scan), voxel_mm=None)
        items = defaultdict(int)
        for folder in folders[:args.per_scene]:
            if args.matrix:
                measurements = realized_case(folder, args.matrix / folder.name, points, args.intervals)
            else:
                measurements = audit_case(folder, points, args.intervals, residual_samples)
            for key, value in measurements.items():
                items[key] += value
        rows.append({"scene": scan, **items})
        if not args.matrix:
            for rate, numerator, denominator in (
                    ("unknown_fraction", "unknown_relations", "relations"),
                    ("conflict_precision", "conflict_true_positives", "predicted_conflicts_with_labels"),
                    ("conflict_recall", "conflict_true_positives", "true_conflicts")):
                rows[-1][rate] = items[numerator] / items[denominator] if items[denominator] else None
        print(rows[-1], flush=True)
    if args.matrix:
        result = gate(rows, "verified_triggered_rays", "unsafe_triggered_rays")
        missing = sum(row.get("missing_trace", 0) for row in rows)
        result["passes"] = result["passes"] and missing == 0
        save(args.output, {"status": "realized_training_constraint_rays", "rows": rows,
                           "missing_traces": missing, "free_space_cutoff": result})
        return
    if residual_samples and any(len(values) for values in residual_samples):
        residuals = np.concatenate(residual_samples)
        finite = np.sort(residuals[np.isfinite(residuals)])
        retained = sum(row["kept_candidates"] for row in rows)
        threshold = float(finite[min(retained, len(finite)) - 1]) if retained and len(finite) else 0.
        matching = {"threshold": threshold, "target_retained_fraction": retained / len(residuals),
                    "replay_retained_fraction": float(np.mean(residuals <= threshold))}
    else:
        matching = {"threshold": None, "target_retained_fraction": None, "replay_retained_fraction": None}
    averages = {}
    for rate in ("unknown_fraction", "conflict_precision", "conflict_recall"):
        values = [row[rate] for row in rows if row[rate] is not None]
        averages[rate] = {"scenes": len(values), "scene_mean": float(np.mean(values)) if values else None}
    save(args.output, {"status": "development_reference_ray_validation", "per_scene": args.per_scene,
                       "scene_equal_routing_rates": averages,
                       "fixed_filter": matching,
                       "rows": rows,
                       "free_space_cutoff": gate(rows, "verified_triggered_rays", "unsafe_triggered_rays"),
                       "false_occlusion_rejection": gate(rows, "occluded_candidates", "occluded_wrongly_discarded")})


if __name__ == "__main__":
    main()
