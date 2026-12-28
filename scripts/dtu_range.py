"""Read official DTU zip archives by byte range and stage a small scan24 input."""
import argparse
import hashlib
import io
import json
import re
import urllib.request
import zipfile
from collections import OrderedDict
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://roboimagedata2.compute.dtu.dk/data/MVS/"
ARCHIVES = ("Rectified.zip", "SampleSet.zip", "Points.zip")
CHUNK = 2**20


class RemoteZip(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        self.pos = 0
        self.cache = OrderedDict()
        self.length = None
        self._fetch(0, 0)

    def _fetch(self, start, end):
        headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        with urllib.request.urlopen(urllib.request.Request(self.url, headers=headers),timeout=45) as f:
            got = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", f.headers.get("Content-Range", ""))
            if f.status != 206 or not got or (int(got[1]),int(got[2])) != (start,end):
                raise IOError(f"DTU archive did not honor bytes {start}-{end}")
            size=int(got[3])
            if self.length is not None and size != self.length:
                raise IOError("DTU archive size changed during the run")
            self.length=size
            out=f.read(end-start+1)
            if len(out)!=end-start+1:
                raise IOError("Short DTU archive range")
            return out

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, offset, whence=0):
        origins = {0:0,1:self.pos,2:self.length}
        self.pos = origins[whence]+offset
        if self.pos < 0:
            raise OSError("Negative DTU archive position")
        return self.pos

    def read(self, size=-1):
        remaining = max(0,self.length-self.pos)
        size = remaining if size<0 else min(size,remaining)
        output=[]
        final=self.pos+size
        while self.pos<final:
            offset=self.pos//CHUNK*CHUNK
            block=self.cache.get(offset)
            if block is None:
                block=self._fetch(offset,min(offset+CHUNK,self.length)-1)
                self.cache[offset]=block
                if len(self.cache)>24:
                    self.cache.popitem(last=False)
            else:
                self.cache.move_to_end(offset)
            length=min(len(block)-(self.pos-offset),final-self.pos)
            output.append(block[self.pos-offset:self.pos-offset+length])
            self.pos += length
        return b"".join(output)


def select(name, archive, views, light=3):
    low=name.lower()
    if archive=="Rectified.zip":
        found=re.search(r"/scan24(?:_train)?/rect_(\d+)_(\d+)_r5000\.png$",low)
        return bool(found and int(found[1]) in views and int(found[2])==light)
    if archive=="Points.zip":
        return bool(re.search(r"(^|/)stl024_(total|[a-z0-9]+)\.ply$", low))
    return (bool(re.search(r"(?:^|/)(?:obsmask24_10|planescene24)[.]mat$",low))
            or ("calib" in low and any(re.search(rf"(?:pos|position)[_-]?0*{v}[.]txt$",low) for v in views))
            or bool(re.search(r"(?:^|/)(?:cameras|calib[^/]*)/(?:pos_)?\d+([.]txt|[.]mat)$",low)))


def official_ground_truth():
    scans = (24, 37, 40, 55, 63, 65, 69, 83, 97, 105, 106, 110, 114, 118, 122)
    base = ROOT / "data/dtu_official_gt"
    items = {}
    with RemoteZip(BASE + "SampleSet.zip") as remote, zipfile.ZipFile(remote) as z:
        for scan in scans:
            for name in (f"ObsMask{scan}_10.mat", f"Plane{scan}.mat"):
                member = z.getinfo(f"SampleSet/MVS Data/ObsMask/{name}")
                items[f"ObsMask/{name}"] = prepare(z, member, base / "ObsMask" / name)
    with RemoteZip(BASE + "Points.zip") as remote, zipfile.ZipFile(remote) as z:
        for scan in scans:
            name = f"stl{scan:03}_total.ply"
            member = z.getinfo(f"Points/stl/{name}")
            # The scan24 input was already verified against the same archive.
            dst = base / "Points/stl" / name
            cached = ROOT / "data/dtu_official_scan24/Points/Points/stl" / name
            if not dst.exists() and cached.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.hardlink_to(cached)
            items[f"Points/stl/{name}"] = prepare(z, member, dst)
    receipt = ROOT / "results/preflight/dtu_official_gt.json"
    temp = receipt.with_suffix(".partial")
    temp.write_text(json.dumps({"scenes": scans, "files": items}, indent=2) + "\n", encoding="utf-8")
    temp.replace(receipt)


def prepare(z, member, path):
    import zlib
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or path.stat().st_size != member.file_size:
        tmp = path.with_suffix(".partial")
        with z.open(member) as read, tmp.open("wb") as write:
            while fragment := read.read(2 ** 20):
                write.write(fragment)
        tmp.replace(path)
    crc = 0
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while fragment := f.read(2 ** 20):
            crc = zlib.crc32(fragment, crc)
            digest.update(fragment)
    if crc != member.CRC:
        raise ValueError(f"DTU archive CRC mismatch for {path}")
    print("verified", path.relative_to(ROOT), flush=True)
    return {"sha256": digest.hexdigest(), "bytes": member.file_size, "zip_crc32": f"{crc:08x}"}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--inventory",action="store_true")
    p.add_argument("--ground-truth",action="store_true")
    a=p.parse_args()
    if a.ground_truth:
        official_ground_truth()
        return
    result={}
    for archive in ARCHIVES:
        with RemoteZip(BASE+archive) as source, zipfile.ZipFile(source) as z:
            rows=[x for x in z.infolist() if not x.is_dir()]
            concrete=[x for x in rows if select(x.filename,archive,{1,16,36})]
            samples=[x.filename for x in rows if "scan24" in x.filename.lower()
                     or "stl024" in x.filename.lower() or "calib" in x.filename.lower()][:14]
            print(archive,len(rows),len(concrete),samples,flush=True)
            record={"url":BASE+archive,"archive_bytes":source.length,"entry_count":len(rows),
                    "sample_paths":samples,"extracted":[]}
            if not a.inventory:
                target=ROOT/"data/dtu_official_scan24"/archive.removesuffix(".zip")
                for x in concrete:
                    y=PurePosixPath(x.filename.replace("\\","/"))
                    if y.is_absolute() or ".." in y.parts:
                        raise ValueError("Unsafe DTU archive member")
                    dst=target.joinpath(*y.parts)
                    dst.parent.mkdir(parents=True,exist_ok=True)
                    if not dst.is_file() or dst.stat().st_size!=x.file_size:
                        tmp=dst.with_suffix(dst.suffix+".part")
                        with z.open(x) as read, tmp.open("wb") as write:
                            while fragment:=read.read(2**20):
                                write.write(fragment)
                        tmp.replace(dst)
                    with dst.open("rb") as f:
                        record["extracted"].append({"path":dst.relative_to(ROOT).as_posix(),
                                                    "bytes":x.file_size,"zip_crc32":f"{x.CRC:08x}",
                                                    "sha256":hashlib.file_digest(f,"sha256").hexdigest()})
            result[archive]=record
    if not a.inventory:
        if len(result["Rectified.zip"]["extracted"])!=3 or not result["Points.zip"]["extracted"]:
            raise RuntimeError("DTU scan24 images or reference cloud could not be discovered")
        out=ROOT/"results/preflight/dtu_scan24_assets.json"
        out.parent.mkdir(parents=True,exist_ok=True)
        out.write_text(json.dumps({"native_view_numbers":[1,16,36],"light":3,
               "scope":"Official DTU raw inputs for an engineering check; independent of author-preprocessed DP-GS.", "archives":result},
               indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
