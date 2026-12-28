"""Check the distributed files and reproduce all nine analyses in a fresh directory."""

import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "supplement"
RESULTS = ROOT / "results"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def check_files():
    names = set()
    for line in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = ROOT / name
        require(name not in names and path.is_file(), f"Missing or duplicate file: {name}")
        require(sha256(path.read_bytes()) == digest, f"File changed: {name}")
        names.add(name)
    software = json.loads((RESULTS / "software.json").read_bytes())
    for name, digest in software["recorded_script_sha256"].items():
        require(sha256((ROOT / name).read_bytes()) == digest, f"Script mismatch: {name}")
    for npz in (DATA / "repeats/coverage").glob("*.npz"):
        with ZipFile(npz) as z:
            require(z.testzip() is None, f"Invalid array archive: {npz.name}")
    print(f"Verified {len(names)} files and all recorded R18 script hashes.", flush=True)
    return names


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def score_key(row):
    if "round_id" in row:
        method = row["method"].removeprefix("r16_")
        return f"{row['round_id']}/{row['triplet']}/{method}"
    return f"R19/{row['case']}/{row['mode']}_s{row['seed']}"


def check_scores():
    main = read_table(DATA / "triplet_scores.csv")
    extra = read_table(DATA / "extension/r19_scores.csv")
    require((len(main), len(extra)) == (348, 88), "Unexpected score table size")
    expected = set()
    with ZipFile(RESULTS / "score_records.zip") as z:
        for row in main + extra:
            key = score_key(row)
            name = f"{key}/visible_score.json"
            data = z.read(name)
            require(sha256(data) == row["score_sha256"], f"Score digest mismatch: {key}")
            expected.add(name)
            score = json.loads(data)
            for field, value in score["visible"].items():
                if field in row:
                    require(float(row[field]) == value, f"{key}: {field} differs")
            if row["raw_cd20_mm"]:
                name = f"{key}/raw_score.json"
                raw = json.loads(z.read(name))["visible"]
                expected.add(name)
                for field in ("cd20_mm", "recall_1mm"):
                    require(float(row["raw_" + field]) == raw[field], f"{key}: raw {field} differs")
        require(len(z.namelist()) == len(expected) == 824 and set(z.namelist()) == expected,
                "Unexpected entries in the score archive")
    print("Verified 436 primary scores and 388 pre-filtering diagnostics.", flush=True)


def reproduce(names):
    commands = [
        ("reproduce.py", "--verify-report", str(RESULTS / "report.json")),
        ("check_mechanism.py",),
        ("graph_groups.py",),
        ("graph_check.py",),
        ("extension/summarize.py",),
        ("pairs/analyze.py",),
        ("pairs/empty_only.py",),
        ("multiview/summarize.py",),
        ("repeats/analyze.py",),
    ]
    with TemporaryDirectory(prefix="gdc-gs-") as temp:
        for name in sorted(names):
            if name.startswith("supplement/"):
                dest = Path(temp) / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, dest)
        for command in commands:
            print(f"Running {command[0]}", flush=True)
            subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", *command],
                           cwd=Path(temp) / "supplement", check=True)
        changed = [n for n in sorted(names) if n.startswith("supplement/")
                   and (Path(temp) / n).read_bytes() != (ROOT / n).read_bytes()]
        if changed:
            print("Recomputed files that differ in bytes (inspect floating-point rounding):")
            for name in changed:
                print(name)
            return 1
    print("All nine analyses passed. Recomputed files match the distributed copies byte for byte.")
    return 0


if __name__ == "__main__":
    if sys.version_info < (3, 10):
        raise SystemExit("Use Python 3.10 or later.")
    files = check_files()
    check_scores()
    sys.exit(reproduce(files))
