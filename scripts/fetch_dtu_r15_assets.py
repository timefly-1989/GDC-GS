"""Stage checksummed public DTU assets for the registered R15 scene candidates."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import re
from pathlib import PurePosixPath
import time
import zipfile

import dtu_range
from dtu_r15_protocol import ROOT, SPLITS, save


DEVELOPMENT = SPLITS["validation"] + SPLITS["calibration"] + SPLITS["reserve"]


def get_member(z, name, output):
    # dtu_range.prepare validates the published member CRC even on resumed runs.
    return dtu_range.prepare(z, z.getinfo(name), output)


def stage_archive(archive, probe_only):
    target = ROOT / "data/dtu_r15"
    receipt = ROOT / "results/r15_continuation" / f"{archive.removesuffix('.zip')}_{'probe' if probe_only else 'assets'}.json"
    canon = dtu_range.BASE + archive
    with dtu_range.RemoteZip(canon) as remote, zipfile.ZipFile(remote) as z:
        members = {obj.filename for obj in z.infolist() if not obj.is_dir()}
        result = {"source": canon, "content_length": remote.length, "members": len(members), "files": {}}
        print(f"{archive}: read public ZIP directory ({len(members)} entries)", flush=True)

        def stage(name, path):
            result["files"][str(path.relative_to(target))] = get_member(z, name, path)
            save(receipt, result)

        if archive == "SampleSet.zip":
            readmes = sorted(n for n in members if re.search(r"(?i)(^|/)read[ _-]?me(?:[ ._-]|$)", n)
                             and n.count("/") < 4)
            cameras = sorted(n for n in members if re.search(r"(?i)(^|/)(pos[_-]?\d+|p\d+)\.txt$", n))
            result["camera_candidate_members"] = cameras
            result["readme_members"] = readmes
            save(receipt, result)
            for name in readmes:
                rel = PurePosixPath(name)
                if rel.is_absolute() or ".." in rel.parts:
                    raise ValueError(name)
                stage(name, target.joinpath("documentation", *rel.parts))
            for name in cameras:
                rel = PurePosixPath(name)
                if rel.is_absolute() or ".." in rel.parts:
                    raise ValueError(name)
                stage(name, target.joinpath("projection_candidates", *rel.parts))
            if not probe_only:
                result["missing_archive_members"] = []
                for scan in DEVELOPMENT:
                    for filename in (f"ObsMask{scan}_10.mat", f"Plane{scan}.mat"):
                        member = f"SampleSet/MVS Data/ObsMask/{filename}"
                        if member not in members:
                            result["missing_archive_members"].append(member)
                            print(f"{archive}: no official entry {member}", flush=True)
                            save(receipt, result)
                            continue
                        stage(member, target / "ObsMask" / filename)
        elif archive == "Points.zip":
            pending = DEVELOPMENT[:1] if probe_only else DEVELOPMENT
            for scan in pending:
                filename = f"stl{scan:03d}_total.ply"
                stage(f"Points/stl/{filename}", target / "Points/stl" / filename)
        else:
            pending = DEVELOPMENT[:1] if probe_only else DEVELOPMENT
            result["views_light3_by_scan"] = {}
            for scan in (SPLITS["test"] + DEVELOPMENT):
                pattern = re.compile(rf"^Rectified/scan{scan}/rect_(\d+)_3_r5000\.png$", re.IGNORECASE)
                ids = sorted(int(m[1]) for n in members if (m := pattern.match(n)))
                if ids != list(range(1, len(ids) + 1)) or len(ids) not in (49, 64):
                    raise ValueError(f"scan{scan} contained unexpected rectified view IDs")
                result["views_light3_by_scan"][str(scan)] = ids
            save(receipt, result)
            for scan in pending:
                filename = "rect_025_3_r5000.png"
                relative = f"Rectified/scan{scan}/{filename}"
                stage(relative, target / relative)
        result["complete"] = True
        save(receipt, result)


def retry(archive, probe_only):
    for attempt in range(1, 4):
        try:
            stage_archive(archive, probe_only)
            return
        except (OSError, TimeoutError) as err:
            if attempt == 3:
                raise
            print(f"{archive} attempt {attempt}: {err}; retrying", flush=True)
            time.sleep(4 * attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--archive", action="append", choices=dtu_range.ARCHIVES)
    args = parser.parse_args()
    # The previous scan24 loader amortizes small requests through a bounded
    # in-process block cache. Larger blocks reduce requests for point clouds.
    dtu_range.CHUNK = 4 * 1024**2
    archives = tuple(dict.fromkeys(args.archive or dtu_range.ARCHIVES))
    with ThreadPoolExecutor(max_workers=len(archives)) as pool:
        jobs = [pool.submit(retry, archive, args.probe) for archive in archives]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
