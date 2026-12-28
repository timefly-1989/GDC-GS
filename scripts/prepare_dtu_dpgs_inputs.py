"""Prepare three-image DP-GS inputs by fixed-pose COLMAP sparse triangulation."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from tempfile import mkdtemp

import cv2
import numpy as np
import pycolmap as colmap
from scipy.spatial.transform import Rotation

from dtu_r15_protocol import ROOT, digest, save


DATA = ROOT / "data/dtu_r15"
PROJECTIONS = DATA / "projection_candidates/SampleSet/MVS Data/Calibration/cal18"
WIDTH, HEIGHT = 1520, 1120


def camera(view):
    path = PROJECTIONS / f"pos_{view:03d}.txt"
    matrix = np.loadtxt(path)
    k, r, center, *_ = cv2.decomposeProjectionMatrix(matrix)
    k /= k[2, 2]
    center = center[:3, 0] / center[3, 0]
    t = -r @ center / 1000.0
    return k, r, t, path


def crop(scan, view, target):
    source = DATA / "Rectified" / f"scan{scan}" / f"rect_{view:03d}_3_r5000.png"
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (1200, 1600):
        raise RuntimeError(f"Official image absent or wrong shape: {source}")
    k, r, t, path = camera(view)
    cx, cy = k[0, 2], k[1, 2]
    left, top = cx - WIDTH / 2, cy - HEIGHT / 2
    if not (left >= 0 and top >= 0 and left + WIDTH <= 1600 and top + HEIGHT <= 1200):
        raise ValueError("Centered crop falls outside the official image")
    offset = np.array([[1., 0., -left], [0., 1., -top]])
    crop = cv2.warpAffine(image, offset, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR)
    if not cv2.imwrite(str(target), crop, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
        raise IOError(target)
    k[0, 2], k[1, 2] = WIDTH / 2, HEIGHT / 2
    return k, r, t, {"view": view, "png_sha256": digest(source), "projection_sha256": digest(path),
                     "crop_offset_pixels": [left, top], "name": target.name}


def initialize(destination, views, records, sparse_retry=False):
    images = destination / "images"
    database = destination / "colmap.db"
    known = destination / "colmap_known"
    known.mkdir()
    sparse = destination / "sparse/0"
    sparse.mkdir(parents=True)
    (destination / "dense").mkdir()
    options = colmap.SiftExtractionOptions(num_threads=2, max_num_features=8192)
    minimum_matches = 8 if sparse_retry else 15
    if sparse_retry:
        options.peak_threshold = .004
    colmap.extract_features(str(database), str(images), sorted(views), camera_mode=colmap.CameraMode.PER_IMAGE,
                            camera_model="PINHOLE", sift_options=options, device=colmap.Device.cpu)
    camera_rows, image_rows = [], []
    db = colmap.Database()
    db.open(str(database))
    try:
        for photo in sorted(db.read_all_images(), key=lambda image: image.image_id):
            k, rotation, t = views[photo.name]
            intrinsics = db.read_camera(photo.camera_id)
            intrinsics.params = np.array([k[0, 0], k[1, 1], k[0, 2], k[1, 2]])
            intrinsics.has_prior_focal_length = True
            db.update_camera(intrinsics)
            camera_rows.append(f"{photo.camera_id} PINHOLE {WIDTH} {HEIGHT} " + ' '.join(map(str, intrinsics.params)))
            q = Rotation.from_matrix(rotation).as_quat()
            qwxyz = [q[3], *q[:3]]
            image_rows.append(f"{photo.image_id} " + ' '.join(map(str, (*qwxyz, *t))) +
                              f" {photo.camera_id} {photo.name}\n")
    finally:
        db.close()
    (known / "cameras.txt").write_text('\n'.join(camera_rows) + '\n', encoding="ascii")
    (known / "images.txt").write_text('\n'.join(image_rows) + '\n', encoding="ascii")
    (known / "points3D.txt").write_text('', encoding="ascii")
    verification = colmap.TwoViewGeometryOptions(min_num_inliers=minimum_matches)
    colmap.match_exhaustive(str(database), sift_options=colmap.SiftMatchingOptions(num_threads=2),
                            verification_options=verification, device=colmap.Device.cpu)
    original = colmap.Reconstruction(str(known))
    opts = colmap.IncrementalPipelineOptions(num_threads=2, fix_existing_frames=True, min_num_matches=minimum_matches,
                                           ba_refine_sensor_from_rig=False, ba_refine_focal_length=False,
                                           ba_refine_principal_point=False, ba_refine_extra_params=False)
    opts.triangulation.ignore_two_view_tracks = False
    model = colmap.triangulate_points(original, str(database), str(images), str(sparse),
                                     options=opts, refine_intrinsics=False)
    points = model.num_points3D()
    if points < 10:
        raise RuntimeError(f"Only {points} geometrically verified COLMAP points")
    for photo in model.images.values():
        source = views[photo.name]
        matrix = photo.cam_from_world().matrix()
        if not np.allclose(matrix, np.column_stack(source[1:]), rtol=1e-6, atol=1e-7):
            raise ValueError(f"COLMAP changed a fixed camera pose: {photo.name}")
    model.write_binary(sparse)
    # The unchanged DTU reader locates its input cloud at dense/fused.ply.
    # This receipt explicitly distinguishes sparse triangulation from dense PatchMatch.
    model.export_PLY(destination / "dense/fused.ply")
    return {"points": points, "colmap_version": colmap.__version__, "initialization": "fixed_pose_colmap_sparse",
            "minimum_verified_matches": minimum_matches, "sparse_retry": sparse_retry,
            "reference_used_for_initialization": False, "unit": "metre", "images": records}


def run(job):
    split, scan, views, root, sparse_retry = job
    cv2.setNumThreads(1)
    key = f"scan{scan:03d}_" + '_'.join(f"{v:02d}" for v in views)
    output = root / split / key
    receipt = output / "initialization.json"
    if receipt.is_file():
        return key, json.loads(receipt.read_text(encoding="utf-8"))
    output.parent.mkdir(parents=True, exist_ok=True)
    # Preserve diagnostic output on initialization failure for later inspection.
    partial = Path(mkdtemp(prefix=f"{key}.initializing-", dir=output.parent))
    images = partial / "images"
    images.mkdir()
    inputs, records = {}, []
    for view in views:
        name = f"{view:04d}.png"
        k, r, t, record = crop(scan, view, images / name)
        inputs[name] = (k, r, t)
        records.append(record)
    result = {"scene": scan, "views": views, "split": split, **initialize(partial, inputs, records, sparse_retry)}
    save(partial / "initialization.json", result)
    partial.rename(output)
    return key, result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--split", choices=("calibration", "validation", "test"), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--receipt", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int)
    p.add_argument("--sparse-retry", action="store_true", help="Retry absent initializations with eight verified matches")
    args = p.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    tasks = [(args.split, scene["scan"], triplet["views_rectified_one_based"], args.output, args.sparse_retry)
             for scene in manifest["scenes"] for key in ("low", "high") for triplet in scene.get(key, [])]
    if args.limit is not None:
        tasks = tasks[:args.limit]
    receipts = {"jobs": len(tasks), "complete": {}, "failed": {}}
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(run, task): task for task in tasks}
        for future in as_completed(futures):
            _, scan, views, _, _ = futures[future]
            try:
                key, row = future.result()
                receipts["complete"][key] = row
                print(f"{key}: {row['points']} COLMAP points", flush=True)
            except Exception as e:
                receipts["failed"][f"{scan}/{views}"] = f"{type(e).__name__}: {e}"
                print(f"scan{scan}/{views}: {e}", flush=True)
            save(args.receipt, receipts)
    if receipts["failed"]:
        raise RuntimeError(f"{len(receipts['failed'])} triplets failed initialization")


if __name__ == "__main__":
    main()
