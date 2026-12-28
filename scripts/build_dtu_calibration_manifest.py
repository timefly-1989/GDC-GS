"""Register eligible calibration scenes before rendering any reconstruction."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from dtu_r15_protocol import ROOT, SPLITS, object_id, process_scene, save


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    source = ROOT / "results/r15_continuation"
    masks = json.loads((source / "SampleSet_assets.json").read_text(encoding="utf-8"))
    clouds = json.loads((source / "Points_assets.json").read_text(encoding="utf-8"))
    images = json.loads((source / "Rectified_assets.json").read_text(encoding="utf-8"))
    if not all(r.get("complete") for r in (masks, clouds, images)):
        raise ValueError("The official asset archive receipts have not completed")
    absent = {Path(item).name for item in masks.get("missing_archive_members", [])}
    kept, reasons = [], {}
    for scan in (*SPLITS["calibration"], *SPLITS["reserve"]):
        expected = (f"ObsMask{scan}_10.mat", f"Plane{scan}.mat")
        missing = [name for name in expected if f"ObsMask/{name}" not in masks["files"]]
        if missing:
            if not set(missing).issubset(absent):
                raise ValueError(f"scan{scan} is missing downloaded members without official-archive evidence: {missing}")
            reasons[str(scan)] = missing
            continue
        if f"Points/stl/stl{scan:03d}_total.ply" not in clouds["files"]:
            raise ValueError(f"scan{scan} reference point cloud is unverified")
        kept.append(scan)
        if len(kept) == len(SPLITS["calibration"]):
            break
    if len(kept) != len(SPLITS["calibration"]):
        raise ValueError("The registered reserve cannot fill the missing calibration positions")
    held_out = {object_id(s) for s in (*SPLITS["validation"], *SPLITS["test"])}
    groups = {object_id(s) for s in kept}
    assert not groups.intersection(held_out) and len(groups) == len(kept)
    cameras = ROOT / "data/dtu_r15/projection_candidates/SampleSet/MVS Data/Calibration/cal18"
    index = images["views_light3_by_scan"]
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "reference_only_before_reconstruction",
                "registered_original": SPLITS["calibration"], "selected": kept,
                "missing_official_archive_files": reasons, "registered_reserve_order": SPLITS["reserve"],
                "substitutions": [scan for scan in kept if scan not in SPLITS["calibration"]],
                "object_ids": sorted(groups), "min_common_provisional": 256}
    save(args.output / "eligibility.json", manifest)
    print("Calibration eligibility", json.dumps(manifest, ensure_ascii=False), flush=True)
    jobs = [(s, "calibration", 256, cameras, index, args.output) for s in kept]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        manifest["scenes"] = list(pool.map(process_scene, jobs))
    save(args.output / "triplets.json", manifest)


if __name__ == "__main__":
    main()
