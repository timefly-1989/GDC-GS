"""Fetch the public DP-GS DTU archive and extract its original low-overlap scenes."""
import argparse
import json
import os
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/dpgs_author"
URL = ("https://drive.usercontent.google.com/download?"
       "id=11NBPiVAnjB7HxMIE56rl_2Zk1it0IkWp&export=download&confirm=t")
SCENES = {f"scan{i}" for i in (24,37,40,55,63,65,69,83,97,105,106,110,114,118,122)}


def relevant(name, overlap):
    parts = PurePosixPath(name).parts
    if overlap not in parts:
        return None
    parts = parts[parts.index(overlap):]
    if len(parts) < 3 or parts[1] not in SCENES or any(x in ("..", "/", "") for x in parts):
        return None
    return Path(*parts)


def install(source, dest, expected_size):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".partial")
    with source, tmp.open("wb") as out:
        shutil.copyfileobj(source, out, length=1024 ** 2)
    if tmp.stat().st_size != expected_size:
        raise ValueError(f"Archive member length mismatch: {dest}")
    os.replace(tmp, dest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--overlap", choices=("small_overlap", "large_overlap"), default="small_overlap")
    overlap = parser.parse_args().overlap
    DEST.mkdir(parents=True, exist_ok=True)
    receipt = DEST / ("official_download.json" if overlap == "small_overlap" else "official_download_large_overlap.json")
    if receipt.is_file():
        return
    archive = DEST / "upstream.archive"
    if not archive.is_file():
        partial = archive.with_suffix(".partial")
        download = subprocess.run(
            ["curl", "--fail", "--silent", "--show-error", "--location", "--connect-timeout", "10",
             "--max-time", "1500", "--speed-limit", "4096", "--speed-time", "45",
             "--continue-at", "-", "--output", str(partial), "--write-out", "%{content_type}", URL],
            stdout=subprocess.PIPE, text=True, check=True,
        ).stdout.strip()
        if "text/html" in download or partial.stat().st_size < 1024 ** 2:
            partial.unlink(missing_ok=True)
            raise ValueError(f"Upstream returned a web page instead of the archive ({download})")
        os.replace(partial, archive)

    installed = set()
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                path = relevant(member.filename, overlap)
                if path and not member.is_dir():
                    install(z.open(member), DEST / path, member.file_size)
                    installed.add(path.parts[1])
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive, "r|*") as t:
            for member in t:
                path = relevant(member.name, overlap)
                if path and member.isfile():
                    install(t.extractfile(member), DEST / path, member.size)
                    installed.add(path.parts[1])
    else:
        raise ValueError("Unsupported DP-GS dataset archive format")
    if installed != SCENES:
        raise ValueError(f"Author archive is missing scenes {sorted(SCENES - installed)}")
    tmp = receipt.with_suffix(".partial")
    tmp.write_text(json.dumps({"source": URL, "archive_bytes": archive.stat().st_size,
                               "overlap": overlap, "scenes": sorted(installed)}, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, receipt)
    print(f"Prepared {len(installed)} official DP-GS author {overlap} scenes", flush=True)


if __name__ == "__main__":
    main()