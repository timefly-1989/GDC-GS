"""Generate provisional validation triplets as independently verified DTU assets arrive."""

import json
from pathlib import Path
import time

from dtu_r15_protocol import ROOT, SPLITS, process_scene, save


BASE = ROOT / "results/r15_continuation"
OUTPUT = BASE / "validation_reference_candidates"
CAMERAS = ROOT / "data/dtu_r15/projection_candidates/SampleSet/MVS Data/Calibration/cal18"
ASSET_STATUS = BASE / "threeview-r15-assets-20261209.exit"


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def work():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pending = set(SPLITS["validation"])
    results = {}
    started = time.monotonic()
    while pending:
        points = read(BASE / "Points_assets.json").get("files", {})
        masks = read(BASE / "SampleSet_assets.json").get("files", {})
        indexed = read(BASE / "Rectified_assets.json").get("views_light3_by_scan", {})
        if indexed and all((CAMERAS / f"pos_{i:03d}.txt").is_file() for i in range(1, 65)):
            for scan in sorted(pending):
                if (f"Points/stl/stl{scan:03d}_total.ply" not in points
                        or f"ObsMask/ObsMask{scan}_10.mat" not in masks
                        or f"ObsMask/Plane{scan}.mat" not in masks):
                    continue
                results[scan] = process_scene((scan, "validation", 256, CAMERAS, indexed, OUTPUT))
                pending.remove(scan)
                save(OUTPUT / "triplets.json", {"status": "provisional_reference_only", "scenes": list(results.values()),
                                               "pending": sorted(pending), "min_common_provisional": 256})
        if not pending:
            return
        if ASSET_STATUS.exists() and ASSET_STATUS.read_text().strip() != "0":
            raise RuntimeError(f"Official asset job failed with validation candidates still missing: {sorted(pending)}")
        if time.monotonic() - started > 16 * 3600:
            raise TimeoutError(f"Official asset verification still pending for scans {sorted(pending)}")
        time.sleep(45)


if __name__ == "__main__":
    work()
