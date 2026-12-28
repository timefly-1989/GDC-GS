"""Optional source audit. Run against a locally retained R18 validation snapshot."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from math import isclose
from pathlib import Path

from reproduce import HERE, METRICS, METHODS, save, require


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def edges(mapping):
    require(all(node in mapping[j] and j != node for node, linked in mapping.items()
                for j in linked), "Asymmetric adjacency or self-link")
    return {tuple(sorted((node, j))) for node, linked in mapping.items() for j in linked}


def provenance(root):
    """Export the archived input identities and the scan 050 component ranking."""
    manifest = read(root / "manifest.json")
    inputs = []
    for case in sorted(manifest["cases"]):
        keys = manifest["input_sha256"][case]
        inputs.append(dict(
            triplet=case, seed_argument=manifest["seed_argument"],
            seed_after_safe_state=manifest["seed_after_safe_state"],
            warmup_step=manifest["shared_warmup"], final_step=manifest["total_steps"],
            initialization_sha256=keys["initialization.json"],
            checkpoint_sha256=keys["chkpnt3000.pth"], cache_sha256=keys["cache.json"],
            **{f"view_{i:02d}_sha256": keys[f"view_{i:02d}.npz"] for i in range(3)}
        ))
    require(len(inputs) == len({r["triplet"] for r in inputs}) == 24, "Input coverage")

    source = root / "clusters.json"
    clusters = read(source)["rows"]
    source_hash = sha(source)
    components = []
    case = "scan050_04_43_46"
    for method in ("native", "graph_corr"):
        r = clusters[f"{case}/r18_{method}"]
        counts = [part["triangles"] for part in r["largest"]]
        require(r["registered_mesh_verified"] and len(counts) == 4 and
                counts == sorted(counts, reverse=True) and
                r["threshold"] == max(50, counts[3]), "Invalid component ranking")
        for rank, part in enumerate(r["largest"], start=1):
            components.append(dict(
                triplet=case, method=method, rank=rank, triangles=part["triangles"],
                area_m2=part["area_m2"], raw_components=r["components"],
                raw_area_m2=r["area_m2"], primary_threshold_triangles=max(50, counts[0]),
                four_threshold_triangles=r["threshold"], four_retained=r["retained"],
                raw_mesh_sha256=r["input_sha256"], clusters_json_sha256=source_hash
            ))
    return inputs, components


def extract(root, evidence):
    snapshot = read(root / "completion.json")
    require(snapshot["complete"] and not snapshot["missing_or_invalid"], "Incomplete snapshot")
    for name, expected in snapshot["sha256"].items():
        require(sha(root / name) == expected, f"Changed source file {name}")
    manifest = read(root / "manifest.json")
    report = read(root / "report.json")
    require(manifest["development_only"] and manifest["primary"] == "graph_corr"
            and not report["test_authorized"], "Unexpected experiment scope")
    require(report["bootstrap"]["unit"] == "paired_scene", "Unpaired resampling")
    require(set(METHODS) == set(report["arms"]), "Unexpected set of methods")
    original = read(evidence)
    audit = read(root / "post_audit.json")["rows"]
    clusters = read(root / "clusters.json")["rows"]
    adjacency = read(root / "adjacency.json")
    train = read(root / "diagnostics.json")["rows"]
    require(len(train) == 180 and len(clusters) == 300, "Incomplete training or mesh audit")
    require(read(root / "calibration.json")["weights"] == [1.0, 1.0], "Changed correction weights")
    data = {}
    for case in sorted(manifest["cases"]):
        scan, *views = case.split("_")
        sid = int(scan[4:])
        raw_graph = edges(adjacency[case]["original"])
        plus_graph = edges(adjacency[case]["neighbors"])
        require(raw_graph <= plus_graph, "An original edge was removed")
        for method in METHODS:
            if method in manifest["controls"] and case not in manifest["control_cases"]:
                continue
            historical = method.startswith("r16_")
            external = method in manifest["external"]
            if historical:
                key = ("results/r16_development/validation_matrix/"
                       f"{case}/{method[4:]}/visible_score.json")
                score, checksum = original["files"][key], original["sha256"][key]
            else:
                path = root / "validation_matrix" / case / method
                require(read(path.with_suffix(".state.json"))["status"] == "scored", case + method)
                score = read(path / "visible_score.json")
                checksum = sha(path / "visible_score.json")
            require(score["scan"] == sid and score["metric"] == "truncated_symmetric_cd20"
                    and score["voxel_mm"] == 0.5 and score["visibility_tolerance_mm"] == 2,
                    "Protocol mismatch at " + case + method)
            visible = score["visible"]
            penalty = not score["mesh_available"] or not visible["prediction_points"]
            record = dict(scene=sid, triplet=case, camera_1=int(views[0]), camera_2=int(views[1]),
                          camera_3=int(views[2]), round_id="R16" if historical else "R18",
                          method=method, arm_type=METHODS[method],
                          state="empty_penalty" if penalty else "scored",
                          original_edges=len(raw_graph), expanded_edges=len(plus_graph),
                          external_training_list_overlap="", score_sha256=checksum)
            for name in ("prediction_points", "reference_points", "single_view_reference_points",
                         "coview_reference_points", *METRICS):
                record[name] = visible[name]
            record["full_region_cd20_mm"] = score["official_observation_region_cd20"]["cd20_mm"]
            for name in ("raw_cd20_mm", "raw_recall_1mm", "four_cd20_mm", "four_recall_1mm",
                         "continuation_seconds", "peak_reserved_bytes"):
                record[name] = ""
            if external:
                protocol = read(path / "protocol.json")
                require(protocol["scope"] == "validation_only" and protocol["case"] == case, case)
                record["external_training_list_overlap"] = int(protocol["listed_for_training"])
            else:
                mode = method if historical else "r18_" + method
                entry = audit[mode][case]
                check = clusters[case + "/" + mode]
                require(entry["status"] == "paired" and check["registered_mesh_verified"], case + mode)
                for field in ("cd20_mm", "recall_1mm"):
                    require(isclose(visible[field], entry["post"][field], abs_tol=1e-10)
                            and isclose(visible[field], check["one"][field], abs_tol=1e-10),
                            f"Registered mesh score mismatch: {case}, {mode}, {field}")
                    record["raw_" + field] = entry["raw"][field]
                    record["four_" + field] = check["four"][field]
                if not historical:
                    timing = train[case + "/" + method]
                    record["continuation_seconds"] = timing["seconds"]
                    record["peak_reserved_bytes"] = timing["peak_bytes"]
            data[case, method] = record

    # The report contains several contrasts per triplet. Repeated values must agree
    # with the individual score JSON, and must not contribute duplicate observations.
    seen = set()
    with (root / "pairs.csv").open(encoding="utf-8-sig", newline="") as fh:
        for pair in csv.DictReader(fh):
            require(pair["paired"] == "1", "Incomplete pair")
            for key, prefix in (("method", "method_"), ("reference", "ref_")):
                ident = (pair["case"], pair[key])
                row = data[ident]
                seen.add(ident)
                require(row["state"] == pair[key + "_state"], str(ident))
                for name in METRICS:
                    require(row[name] == float(pair[prefix + name]), str((ident, name)))
    require(seen == set(data) and len(seen) == 348, "Score coverage mismatch")
    require(Counter(row["round_id"] for row in data.values()) == {"R16": 168, "R18": 180},
            "Unexpected task count")
    return list(data.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, help="Directory containing the completed R18 report")
    parser.add_argument("--evidence", type=Path, help="Earlier run's consolidated JSON evidence")
    args = parser.parse_args()
    root = args.snapshot or next(HERE.parents[1].glob("*/*/R18_20261217"))
    evidence = args.evidence or next(root.parent.glob("*/r16_r17_evidence.json"))
    scores = extract(root, evidence)
    inputs, components = provenance(root)
    save("triplet_scores.csv", scores)
    save("r18_inputs.csv", inputs)
    save("scan050_components.csv", components)
    print(f"Verified {len(scores)} unique method-triplet records against both runs and the paired report.")

