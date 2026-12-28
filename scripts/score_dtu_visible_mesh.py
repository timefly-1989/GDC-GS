"""Score a DP-GS mesh with visible-region CD20 and 1/2 mm completeness guards."""

import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.spatial import cKDTree
import trimesh

from dtu_r15_protocol import reference_cloud, reference_path, save
from fit_dtu_depth_intervals import front_depth


VOXEL_MM = .5
VISIBLE_TOLERANCE_M = .002


def sample_mesh(path, seed):
    if not path.is_file():
        return np.empty((0, 3), dtype=np.float32)
    mesh = trimesh.load(path, force="mesh", process=False)
    faces = np.asarray(mesh.triangles, dtype=np.float64) * 1000.
    area = np.asarray(mesh.area_faces, dtype=np.float64) * 1_000_000.
    total = area.sum()
    if not len(faces) or total <= 0:
        return np.empty((0, 3), dtype=np.float32)
    rng = np.random.default_rng(seed)
    n = min(1_500_000, max(1, int(total / (VOXEL_MM ** 2))))
    index = rng.choice(len(faces), size=n, p=area/total)
    uv = rng.random((n, 2))
    uv[uv.sum(axis=1) > 1] = 1 - uv[uv.sum(axis=1) > 1]
    tri = faces[index]
    return (tri[:, 0] + uv[:, :1] * (tri[:, 1] - tri[:, 0]) + uv[:, 1:] * (tri[:, 2] - tri[:, 0])).astype(np.float32)


def crop(points, reference):
    if not len(points):
        return points
    obs = loadmat(reference[1], variable_names=["BB", "Res", "ObsMask"])
    grid = np.rint((points - obs["BB"][0]) / obs["Res"].item()).astype(np.int32)
    inside = ((grid >= 0) & (grid < np.array(obs["ObsMask"].shape))).all(1)
    return points[inside][obs["ObsMask"][tuple(grid[inside].T)].astype(bool)]


def visibility(points, cache):
    counts = np.zeros(len(points), dtype=np.int8)
    for path in sorted(cache.glob("view_*.npz")):
        with np.load(path, allow_pickle=False) as data:
            pose, k, shape = data["world_to_camera"], data["K"], data["depth"].shape
            depths = front_depth(points, k, pose, shape)
        camera = (points / 1000.) @ pose[:3, :3].T + pose[:3, 3]
        positive = np.flatnonzero(camera[:, 2] > 0)
        image = camera[positive] @ k.T
        coords = np.rint(image[:, :2] / image[:, 2:]).astype(np.int32)
        valid = ((coords >= 0) & (coords < [shape[1], shape[0]])).all(1)
        ids = positive[valid]
        x, y = coords[valid].T
        counts[ids] += camera[ids, 2] - depths[y, x] <= VISIBLE_TOLERANCE_M
    return counts


def summarize(pred, truth, truth_counts=None):
    if len(pred) and len(truth):
        forward = cKDTree(truth).query(pred, distance_upper_bound=20, workers=2)[0]
        backward = cKDTree(pred).query(truth, distance_upper_bound=20, workers=2)[0]
    else:
        forward, backward = np.full(max(1, len(pred)), np.inf), np.full(max(1, len(truth)), np.inf)
    out = {"prediction_points": len(pred), "reference_points": len(truth),
           "accuracy_cd20_mm": float(np.minimum(forward, 20).mean()),
           "completeness_cd20_mm": float(np.minimum(backward, 20).mean())}
    out["cd20_mm"] = .5 * (out["accuracy_cd20_mm"] + out["completeness_cd20_mm"])
    for radius in (1, 2):
        precision = float(np.mean(forward <= radius))
        recall = float(np.mean(backward <= radius))
        out[f"precision_{radius}mm"], out[f"recall_{radius}mm"] = precision, recall
        out[f"fscore_{radius}mm"] = 2 * precision * recall / max(1e-12, precision + recall)
    if truth_counts is not None:
        single, shared = truth_counts == 1, truth_counts >= 2
        out["single_view_reference_points"] = int(single.sum())
        out["coview_reference_points"] = int(shared.sum())
        out["single_view_recall_1mm"] = float(np.mean(backward[single] <= 1)) if single.any() else None
        out["coview_recall_1mm"] = float(np.mean(backward[shared] <= 1)) if shared.any() else None
    return out


def score(mesh, cache, scan, seed):
    reference = reference_path(scan)
    truth = reference_cloud(reference, voxel_mm=VOXEL_MM)
    pred = crop(sample_mesh(mesh, seed), reference)
    truth_visibility = visibility(truth, cache)
    pred_visibility = visibility(pred, cache)
    roi = truth_visibility > 0
    return {"scan": scan, "mesh_available": mesh.is_file(), "metric": "truncated_symmetric_cd20",
            "voxel_mm": VOXEL_MM, "visibility_tolerance_mm": VISIBLE_TOLERANCE_M * 1000,
            "visible": summarize(pred[pred_visibility > 0], truth[roi], truth_visibility[roi]),
            "official_observation_region_cd20": summarize(pred, truth)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mesh", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--scan", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261216)
    args = p.parse_args()
    result = score(args.mesh, args.cache, args.scan, args.seed)
    save(args.output, result)
    print(f"scan{args.scan}: visible CD20 {result['visible']['cd20_mm']:.3f} mm", flush=True)


if __name__ == "__main__":
    main()
