"""Fetch and verify the exact light-3 images listed in DTU triplet manifests."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import struct
import time
import zlib
import zipfile

import requests

from dtu_range import BASE
from dtu_r15_protocol import ROOT, save


URL = BASE + "Rectified.zip"
INDEX = ROOT / "results/r15_stage2/rectified_index.json"
TARGET = ROOT / "data/dtu_r15"
BLOCK = 768 * 1024


def byte_range(start, size, length=None):
    end = start + size - 1
    for attempt in range(4):
        try:
            with requests.get(URL, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
                              timeout=(12, 35), stream=True) as response:
                header = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                if response.status_code != 206 or not header or (int(header[1]), int(header[2])) != (start, end):
                    raise IOError(f"Rectified server did not honor bytes {start}-{end}")
                total = int(header[3])
                if length is not None and length != total:
                    raise IOError("Rectified archive changed length during staging")
                data = response.content
                if len(data) != size:
                    raise IOError(f"Truncated Rectified range {start}-{end}")
                return data, total
        except (OSError, requests.RequestException):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


class DirectoryReader(io.RawIOBase):
    def __init__(self, pool):
        self.pool = pool
        self.pos = 0
        _, self.length = byte_range(0, 1)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.length)[whence] + offset
        return self.pos

    def read(self, size=-1):
        end = self.length if size < 0 else min(self.length, self.pos + size)
        jobs = [self.pool.submit(byte_range, offset, min(BLOCK, end - offset), self.length)
                for offset in range(self.pos, end, BLOCK)]
        content = b"".join(job.result()[0] for job in jobs)
        self.pos = end
        return content


def index_entries():
    if INDEX.is_file():
        index = json.loads(INDEX.read_text(encoding="utf-8"))
        if index["url"] == URL:
            return index
    pattern = re.compile(r"Rectified/scan\d+/rect_\d+_3_r5000\.png", re.IGNORECASE)
    with ThreadPoolExecutor(max_workers=6) as pool, DirectoryReader(pool) as src, zipfile.ZipFile(src) as archive:
        entries = {item.filename: [item.header_offset, item.compress_size, item.file_size, item.CRC, item.compress_type]
                   for item in archive.infolist() if pattern.fullmatch(item.filename)}
        index = {"url": URL, "length": src.length, "entries": entries}
    save(INDEX, index)
    print(f"Indexed {len(entries)} light-3 images", flush=True)
    return index


def image_paths(manifests):
    paths = set()
    for path in manifests:
        r = json.loads(path.read_text(encoding="utf-8"))
        for scene in r["scenes"]:
            views = {id for key in ("low", "high") for triple in scene.get(key, [])
                     for id in triple["views_rectified_one_based"]}
            paths.update(f"Rectified/scan{scene['scan']}/rect_{i:03d}_3_r5000.png" for i in views)
    return sorted(paths)


def stage(relative, entry, length):
    offset, compressed_size, size, crc, method = entry
    dest = TARGET / relative
    data = dest.read_bytes() if dest.is_file() and dest.stat().st_size == size else b""
    if len(data) != size or zlib.crc32(data) != crc:
        local, _ = byte_range(offset, 30, length)
        fields = struct.unpack("<4s5H3L2H", local)
        if fields[0] != b"PK\x03\x04" or fields[2] & 1 or fields[3] != method:
            raise ValueError(f"Invalid local ZIP header for {relative}")
        start = offset + 30 + fields[-2] + fields[-1]
        raw, _ = byte_range(start, compressed_size, length)
        data = zlib.decompress(raw, -15) if method == zipfile.ZIP_DEFLATED else raw
        if len(data) != size or zlib.crc32(data) != crc or not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"CRC or image signature mismatch for {relative}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".staging")
        tmp.write_bytes(data)
        tmp.replace(dest)
    return {"bytes": size, "crc32": f"{crc:08x}", "sha256": sha256(data).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, action="append")
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    index = index_entries()
    paths = image_paths(args.manifest)
    if not paths:
        raise ValueError("No triplet images listed")
    missing = set(paths) - set(index["entries"])
    if missing:
        raise ValueError(f"Images absent from official archive: {sorted(missing)}")
    result = {"source": URL, "requested": len(paths), "files": {}}
    save(args.receipt, result)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(stage, path, index["entries"][path], index["length"]): path for path in paths}
        failures = {}
        for job in as_completed(jobs):
            path = jobs[job]
            try:
                result["files"][path] = job.result()
            except Exception as error:
                failures[path] = str(error)
                print(f"Failed {path}: {error}", flush=True)
            else:
                print(f"Verified {len(result['files'])}/{len(paths)} {path}", flush=True)
                save(args.receipt, result)
    result["complete"] = not failures
    result["failures"] = failures
    save(args.receipt, result)
    if failures:
        raise RuntimeError(f"{len(failures)} official images still need staging")


if __name__ == "__main__":
    main()
