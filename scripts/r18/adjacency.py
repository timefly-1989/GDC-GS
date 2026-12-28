"""Augment DP-GS camera neighbors using only fixed-pose, three-image COLMAP tracks."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from PIL import Image


RULE = {
    "max_error_px": 2.0, "angle_deg": [2.0, 100.0],
    "patch_radius": 4, "min_std_255": 4.0,
    "grid": 4, "min_cells_per_image": 3, "min_tracks": 12,
}


def _original(cache_dir):
    metadata = json.loads((cache_dir / "cache.json").read_text(encoding="utf-8"))
    names = {str(row["view"]) for row in metadata["views"]}
    graph = {}
    # DP-GS writes one JSON object per line, not a JSON array.
    for line in (cache_dir / "multi_view.json").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key, neighbors = row["ref_name"], list(row["nearest_name"])
        if key in graph or key in neighbors or not set(neighbors) <= names:
            raise ValueError(f"Invalid adjacency for {key} in {cache_dir}")
        graph[key] = neighbors
    if len(names) != 3 or set(graph) != names:
        raise ValueError(f"Expected the same three views in both cache files at {cache_dir}")
    return graph


def _view(model, frame, scene_dir):
    camera = model.cameras[frame.camera_id]
    model_name = getattr(camera, "model_name", None)
    if model_name is None:
        model_name = camera.model.name
    if model_name != "PINHOLE":
        raise ValueError("This experiment requires undistorted PINHOLE images")
    fx, fy, cx, cy = camera.params
    pose = np.asarray(frame.cam_from_world().matrix())
    rotation, translation = pose[:, :3], pose[:, 3]
    center = -rotation.T @ translation
    with Image.open(scene_dir / "images" / frame.name) as image:
        if image.size != (camera.width, camera.height):
            raise ValueError(f"COLMAP image size mismatch for {frame.name}")
        gray = np.asarray(image.convert("L"), dtype=np.float32)
    shape = np.array([camera.width, camera.height])
    observed = {int(p.point3D_id): np.asarray(p.xy).copy()
                for p in frame.points2D if p.has_point3D()}
    if not observed:
        return center, {}
    ids = sorted(observed)
    uv = np.stack([observed[k] for k in ids])
    world = np.stack([model.points3D[k].xyz for k in ids])
    xyz = world @ rotation.T + translation
    radius = RULE["patch_radius"]
    # COLMAP uses (0.5, 0.5) as the center of the upper-left pixel.
    keep = ((xyz[:, 2] > 0) & np.isfinite(xyz).all(axis=1)
            & ((uv >= radius) & (uv < shape - radius)).all(axis=1))
    indices = np.flatnonzero(keep)
    if not len(indices):
        return center, {}
    uv, xyz = uv[indices], xyz[indices]
    projection = xyz[:, :2] / xyz[:, 2:] * [fx, fy] + [cx, cy]
    error = np.linalg.norm(projection - uv, axis=1)
    x, y = np.floor(uv).astype(np.int64).T
    offset = np.arange(-radius, radius + 1)
    patches = gray[y[:, None, None] + offset[None, :, None],
                   x[:, None, None] + offset[None, None, :]]
    texture = patches.std(axis=(1, 2))
    grid = RULE["grid"]
    cells = np.floor(uv * grid / shape).astype(int) @ [1, grid]
    return center, {ids[i]: (error[j], texture[j], cells[j])
                    for j, i in enumerate(indices)}


def _pair(model, a, b, views):
    ca, left = views[a]
    cb, right = views[b]
    ids = sorted(left.keys() & right.keys())
    stats = {"views": [a, b], "shared_interior_tracks": len(ids),
             "qualified_tracks": 0, "cells": [0, 0], "score": 0.0,
             "median_error_px": None, "median_angle_deg": None,
             "median_std_255": None, "eligible": False}
    if not ids:
        return stats
    world = np.stack([model.points3D[k].xyz for k in ids])
    u, v = world - ca, world - cb
    angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), (u * v).sum(1)))
    la, lb = [np.array([obs[k] for k in ids]) for obs in (left, right)]
    error = np.maximum(la[:, 0], lb[:, 0])
    texture = np.minimum(la[:, 1], lb[:, 1])
    lo, hi = RULE["angle_deg"]
    good = ((error <= RULE["max_error_px"]) & (texture >= RULE["min_std_255"])
            & (angle >= lo) & (angle <= hi))
    n = int(good.sum())
    if not n:
        return stats
    cells = [len(np.unique(observations[good, 2])) for observations in (la, lb)]
    # Summed evidence downweights shallow angles, weak texture and large errors.
    # Hard gates determine eligibility. The score orders only the new edges.
    quality = (np.minimum(1.0, np.sin(np.radians(angle[good])) / np.sin(np.radians(15.0)))
               * np.minimum(1.0, texture[good] / 16.0)
               * np.exp(-0.5 * (error[good] / 1.5) ** 2))
    stats.update(qualified_tracks=n, cells=cells,
                 score=float(quality.sum() * min(cells) / RULE["grid"] ** 2),
                 median_error_px=float(np.median(error[good])),
                 median_angle_deg=float(np.median(angle[good])),
                 median_std_255=float(np.median(texture[good])),
                 eligible=n >= RULE["min_tracks"] and min(cells) >= RULE["min_cells_per_image"])
    return stats


def build_graph(scene_dir: Path, cache_dir: Path) -> dict:
    """Keep original directed lists, appending each missing, well-supported link."""
    import pycolmap

    scene_dir, cache_dir = Path(scene_dir), Path(cache_dir)
    original = _original(cache_dir)
    model = pycolmap.Reconstruction(str(scene_dir / "sparse" / "0"))
    images = {Path(frame.name).stem: frame for frame in model.images.values()}
    if len(model.images) != 3 or set(images) != set(original):
        raise ValueError(f"Input images and warm-up views disagree in {scene_dir}")
    views = {k: _view(model, v, scene_dir) for k, v in images.items()}
    additions = {k: [] for k in original}
    pairs = []
    for a, b in combinations(sorted(views), 2):
        pair = _pair(model, a, b, views)
        pair["added"] = []
        for source, target in ((a, b), (b, a)):
            if pair["eligible"] and target not in original[source]:
                additions[source].append((-pair["score"], target))
                pair["added"].append([source, target])
        pairs.append(pair)
    graph = {k: original[k] + [name for _, name in sorted(additions[k])] for k in sorted(original)}
    return {"neighbors": graph, "pairs": pairs, "original": original, "rule": dict(RULE)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_graph(args.scene, args.cache), indent=2, allow_nan=False))
