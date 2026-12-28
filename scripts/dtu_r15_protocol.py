"""R15 scene registration and reference-only DTU visibility sampling."""

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parents[1]
SPLITS = {
    "calibration": (1, 4, 8, 12, 17, 26, 30, 42, 46, 51, 60, 75),
    "reserve": (5, 18, 47, 64),
    "validation": (6, 10, 23, 33, 44, 50, 61, 74),
    "test": (24, 37, 40, 55, 63, 65, 69, 83, 97, 105, 106, 110, 114, 118, 122),
}
SPARSERECON_TEST = (21, 24, 34, 37, 38, 40, 82, 106, 110, 114, 118)
ROTATIONS = ((55, 58), (65, 68), (69, 73), (106, 109), (110, 113), (114, 117), (118, 121), (122, 125))
RANDOM_SEED = 20261209
NATIVE_SIZE = (1600, 1200)
VOXEL_MM = 2.0
DEPTH_TOLERANCE_MM = 2.0


def digest(path):
    checksum = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def save(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def object_id(scan):
    for first, last in ROTATIONS:
        if first <= scan <= last:
            return f"rotation_{first}_{last}"
    return f"scan_{scan}"


def register_scenes():
    ufo_test = ROOT / "repos/UFORecon/code1/dataset/dtu/lists/test.txt"
    ufo_train = ufo_test.with_name("train.txt")

    def parse(path):
        return tuple(int(line.strip().removeprefix("scan")) for line in path.read_text().splitlines() if line.strip())

    baseline_ids = {"sparserecon_test": SPARSERECON_TEST, "uforecon_test": parse(ufo_test),
                    "uforecon_repository_train": parse(ufo_train)}
    excluded = {object_id(s) for split in (SPLITS["test"], SPARSERECON_TEST, baseline_ids["uforecon_test"])
                for s in split}
    groups = {part: [object_id(s) for s in scans] for part, scans in SPLITS.items()}
    allocated = [g for ids in groups.values() for g in ids]
    assert len(allocated) == len(set(allocated)), allocated
    assert not excluded.intersection(groups["calibration"] + groups["reserve"] + groups["validation"])
    return {"status": "candidate_splits_registered", "seed": RANDOM_SEED,
            "splits": SPLITS, "known_object_groups": groups, "documented_rotation_ranges": ROTATIONS,
            "baseline_scan_lists": baseline_ids, "uforecon_list_sha256": {"test": digest(ufo_test), "train": digest(ufo_train)},
            "sparserecon_common_test": sorted(set(SPLITS["test"]).intersection(SPARSERECON_TEST)),
            "uforecon_test_in_repository_train": sorted(set(SPLITS["test"]).intersection(baseline_ids["uforecon_repository_train"])),
            "remaining_before_freeze": ["Check object identity and material labels from official RGB thumbnails.",
                                         "Verify camera index and image availability against official archives.",
                                         "Lock the common-visible threshold on validation data.",
                                         "Record training provenance for each public checkpoint."]}


def reference_path(scan):
    for folder in ("dtu_official_gt", "dtu_r15"):
        base = ROOT / "data" / folder
        paths = (base / "Points/stl" / f"stl{scan:03d}_total.ply", base / "ObsMask" / f"ObsMask{scan}_10.mat",
                 base / "ObsMask" / f"Plane{scan}.mat")
        if all(p.is_file() for p in paths):
            return paths
    raise FileNotFoundError(f"DTU official reference/mask/plane missing for scan{scan}")


def reference_cloud(paths, voxel_mm=VOXEL_MM):
    vertices = PlyData.read(paths[0], mmap=True)["vertex"].data
    points = np.column_stack([vertices[k] for k in "xyz"]).astype(np.float32, copy=False)
    obs = loadmat(paths[1], variable_names=["BB", "Res", "ObsMask"])
    origin = obs["BB"].reshape(2, 3)[0].astype(np.float32)
    idx = np.rint((points - origin) / np.float32(obs["Res"].item())).astype(np.int32)
    valid = ((idx >= 0) & (idx < np.array(obs["ObsMask"].shape))).all(axis=1)
    idx = idx[valid]
    points = points[valid][obs["ObsMask"][tuple(idx.T)].astype(bool)]
    plane = loadmat(paths[2], variable_names=["P"])["P"].reshape(4).astype(np.float32)
    points = points[points @ plane[:3] + plane[3] > 0]
    del obs, idx
    if voxel_mm is None:
        return points
    cells = np.floor((points - origin) / voxel_mm).astype(np.int32)
    _, selection = np.unique(cells, axis=0, return_index=True)
    return points[np.sort(selection)]


def projections(scan, camera_root=None, image_index=None):
    if camera_root:
        views = image_index[str(scan)]
        paths = [camera_root / f"pos_{view:03d}.txt" for view in views]
        if views != list(range(1, len(views) + 1)) or len(views) not in (49, 64):
            raise ValueError(f"Invalid image index for scan{scan}")
        return [np.loadtxt(p).reshape(3, 4).astype(np.float32) for p in paths]
    scene = ROOT / "data/dpgs_author/small_overlap" / f"scan{scan}" / "cameras.npz"
    with np.load(scene, allow_pickle=False) as archive:
        return [archive[k][:3, :].astype(np.float32) for k in sorted(
            (k for k in archive.files if k.startswith("world_mat_") and k.removeprefix("world_mat_").isdigit()),
            key=lambda k: int(k.removeprefix("world_mat_")))]


def visible(points, projection, size, tolerance):
    # world_mat is in millimetres with the camera-space z coefficient normalized.
    projection = projection / np.linalg.norm(projection[2, :3])
    proj = points @ projection[:, :3].T + projection[:, 3]
    safe = np.flatnonzero(proj[:, 2] > 1e-3)
    if not len(safe):
        return np.empty(0, dtype=np.int32)
    coords = np.floor(proj[safe, :2] / (2 * proj[safe, 2:])).astype(np.int32)
    width, height = (size[0] // 2, size[1] // 2)
    valid = ((coords >= 0) & (coords < (width, height))).all(axis=1)
    safe = safe[valid]
    x, y = coords[valid].T
    pixel = y * width + x
    z = proj[safe, 2]
    buffer = np.full(width * height, np.inf, dtype=np.float32)
    np.minimum.at(buffer, pixel, z)
    return safe[z <= buffer[pixel] + tolerance]


def build_catalog(points, mats, min_common):
    per_view = [visible(points, p, NATIVE_SIZE, DEPTH_TOLERANCE_MM) for p in mats]
    mask = np.zeros((len(per_view), len(points)), dtype=np.bool_)
    for i, ids in enumerate(per_view):
        mask[i, ids] = True
    counts = mask.sum(axis=1)
    jaccard = np.zeros((len(mats), len(mats)))
    shared = np.zeros_like(jaccard, dtype=np.int32)
    for a, b in combinations(range(len(mats)), 2):
        intersect = np.count_nonzero(mask[a] & mask[b])
        shared[a, b] = shared[b, a] = intersect
        jaccard[a, b] = jaccard[b, a] = intersect / max(1, counts[a] + counts[b] - intersect)
    rows = []
    for views in combinations(range(len(mats)), 3):
        a, b, c = views
        edges = ((a, b), (a, c), (b, c))
        if sum(shared[x, y] >= min_common for x, y in edges) < 2:
            continue
        rows.append((float(sum(jaccard[x, y] for x, y in edges) / 3), views))
    return sorted(rows), mask, shared


def choose(rows, mask, shared, centers, centroid, seed, nlow, nhigh, n_pairs):
    rng = np.random.default_rng(seed)
    quarter = len(rows) // 4
    if quarter < max(nlow, nhigh):
        raise ValueError("Too few connected triplets in a quartile")
    low, high = rows[:quarter], rows[-quarter:]
    # Match single-view replacements using only reference geometry and a fixed seed.
    # Coverage is computed lazily for candidate pairs touched by this search.
    cover = {}

    def union(views):
        a, b, c = views
        return mask[a] | mask[b] | mask[c]

    def coverage(views):
        if views not in cover:
            cover[views] = int(np.count_nonzero(union(views)))
        return cover[views]

    same_views = {}
    score_by_views = dict((vs, score) for score, vs in low)
    for _, views in low:
        for fixed in combinations(views, 2):
            same_views.setdefault(fixed, []).append(views)

    picked = []
    used = set()
    if n_pairs:
        for index in rng.permutation(len(low)):
            score, views = low[index]
            if views in used:
                continue
            options = []
            c0 = coverage(views)
            for fixed in combinations(views, 2):
                for alt in same_views[fixed]:
                    if alt == views or alt in used:
                        continue
                    overlap_difference = abs(score - score_by_views[alt])
                    coverage_difference = abs(c0 - coverage(alt)) / max(c0, 1)
                    if overlap_difference <= 0.02 and coverage_difference <= 0.05:
                        options.append((overlap_difference + coverage_difference, alt, overlap_difference, coverage_difference))
            if options:
                _, alt, delta, cover_delta = min(options)
                used.update((views, alt))
                common_surface = union(views) & union(alt)
                evaluation_views = (i for i in range(len(mask)) if i not in set(views) | set(alt))
                common_count, holdout = max((int(np.count_nonzero(mask[i] & common_surface)), -i)
                                            for i in evaluation_views)
                picked.append({"a": views, "b": alt, "overlap_difference": delta,
                               "relative_union_difference": cover_delta,
                               "held_out_view_zero_based": -holdout,
                               "held_out_rectified_one_based": 1 - holdout,
                               "held_out_visible_reference_points": common_count})
            if len(picked) == n_pairs:
                break
    low_views = sorted(used)
    for index in rng.permutation(len(low)):
        views = low[index][1]
        if len(low_views) == nlow:
            break
        if views not in used:
            low_views.append(views)
    high_views = [high[i][1] for i in rng.choice(len(high), nhigh, replace=False)] if nhigh else []
    scores = dict((vs, score) for score, vs in rows)

    def data(views):
        rays = centers[list(views)] - centroid
        rays = rays / np.linalg.norm(rays, axis=1, keepdims=True)
        angles = [float(np.degrees(np.arccos(np.clip(rays[i] @ rays[j], -1, 1))))
                  for i, j in combinations(range(len(views)), 2)]
        return {"views_zero_based": views, "views_rectified_one_based": [i + 1 for i in views],
                "jaccard_mean": scores[views], "union_points": coverage(views),
                "centroid_triangulation_angles_deg": angles,
                "shared_points_ab_ac_bc": [int(shared[a, b]) for a, b in combinations(views, 2)]}

    return {"low": [data(v) for v in low_views], "high": [data(v) for v in high_views],
            "replacement_pairs_zero_based": picked,
            "missing_replacement_pairs": n_pairs - len(picked)}


def main():
    from concurrent.futures import ProcessPoolExecutor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=(*SPLITS, "register"), default="register")
    parser.add_argument("--min-common", type=int, default=256)
    parser.add_argument("--camera-root", type=Path)
    parser.add_argument("--image-index", type=Path)
    parser.add_argument("--scans", type=int, nargs="+")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    registration = register_scenes()
    if args.split == "register":
        save(args.output, registration)
        return
    if args.split != "test" and args.camera_root is None:
        parser.error("Supply official projection matrices for development scans")
    if (args.camera_root is None) != (args.image_index is None):
        parser.error("Supply both the camera root and the official image index")
    image_index = None
    if args.image_index:
        image_index = json.loads(args.image_index.read_text(encoding="utf-8"))["views_light3_by_scan"]
    scans = SPLITS[args.split] if args.scans is None else tuple(args.scans)
    if len(scans) != len(set(scans)) or not set(scans).issubset(SPLITS[args.split]):
        parser.error("Requested scans must be unique and part of the registered split")
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [(scan, args.split, args.min_common, args.camera_root, image_index, args.output)
            for scan in scans]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        scenes = list(pool.map(process_scene, jobs))
    catalog = {"status": "provisional_reference_only", "split": args.split,
               "voxel_mm": VOXEL_MM, "raster": [v // 2 for v in NATIVE_SIZE],
               "depth_buffer_tolerance_mm": DEPTH_TOLERANCE_MM, "min_common_provisional": args.min_common,
               "seed": RANDOM_SEED, "camera_source": "archive projections" if args.camera_root else "DP-GS world_mat",
               "scenes": scenes}
    save(args.output / "triplets.json", catalog)


def process_scene(job):
    scan, split, min_common, cameras, image_index, out = job
    paths = reference_path(scan)
    points = reference_cloud(paths)
    matrices = projections(scan, cameras, image_index)
    catalog, mask, shared = build_catalog(points, matrices, min_common)
    centers = np.asarray([-np.linalg.solve(p[:, :3], p[:, 3]) for p in matrices])
    selection = (12, 6, 3) if split == "test" else (3, 0, 0)
    result = choose(catalog, mask, shared, centers, points.mean(axis=0), RANDOM_SEED + scan, *selection)
    result.update({"scan": scan, "cameras": len(matrices), "sampled_reference_points": len(points),
                   "connected_triplets": len(catalog), "reference_sha256": [digest(p) for p in paths]})
    save(out / f"scan{scan}.json", result)
    print(f"scan{scan}: {len(points)} reference points, {len(catalog)} connected triplets", flush=True)
    return result


if __name__ == "__main__":
    main()
