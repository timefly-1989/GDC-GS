"""Audit the R18 graph rules, propagation records and extraction costs offline."""
import csv
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import fmean, median, stdev

HERE = Path(__file__).resolve().parent
MAIN = ("native", "graph_native", "corr", "graph_corr", "bounded")
RULES = (("interior_tracks", 12, 0), ("qualified_tracks", 12, 0),
         ("qualified_tracks", 6, 3), ("qualified_tracks", 12, 3),
         ("qualified_tracks", 24, 3), ("qualified_tracks", 12, 2),
         ("qualified_tracks", 12, 4), ("qualified_tracks", 0, 0))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def pair_table(cases):
    pairs = defaultdict(dict)
    for row in read("camera_pairs.csv"):
        case = row["triplet"]
        key = tuple(sorted((int(row["view_i"]), int(row["view_j"]))))
        check(key not in pairs[case], f"Duplicate pair {case} {key}")
        check(row["initial"] in {"0", "1"} and row["final"] in {"0", "1"}
              and row["initial"] <= row["final"], f"Invalid graph membership {case}")
        check(0 <= int(row["qualified_tracks"]) <= int(row["interior_tracks"]), case)
        check(all(0 <= int(row[f]) <= min(16, int(row["qualified_tracks"]))
                  for f in ("cells_i", "cells_j")), f"Invalid occupancy {case}")
        pairs[case][key] = row
    check(pairs.keys() == cases, "Unpaired camera records")
    for case, group in pairs.items():
        cameras = sorted(map(int, case.split("_")[1:]))
        check(len(set(cameras)) == 3 and set(combinations(cameras, 2)) == group.keys(), case)
        check(len({r["triplet_overlap"] for r in group.values()}) == 1, case)
    return pairs


def screen(pairs):
    # Every rule retains all original pairs. Compare only their proposed additions.
    pool = {(c, k): r for c, group in pairs.items() for k, r in group.items()
            if r["initial"] == "0"}
    recorded = {key for key, r in pool.items() if r["final"] == "1"}
    rows = []
    for field, count, cells in RULES:
        selected = {key for key, r in pool.items() if int(r[field]) >= count
                    and min(int(r["cells_i"]), int(r["cells_j"])) >= cells}
        if (field, count, cells) == ("qualified_tracks", 12, 3):
            check(selected == recorded, "The default rule differs from the archived graph")
        changed = sorted({case for case, key in selected ^ recorded})
        rows.append(dict(count_field=field, threshold=count, min_cells=cells,
                         missing_pairs=len(pool), admitted=len(selected),
                         extra_pairs=len(selected - recorded), removed_pairs=len(recorded - selected),
                         changed_triplets=len(changed), triplets=" ".join(changed)))
        print(field, count, cells, "added pairs", len(selected), "changed triplets", len(changed),
              "changed scenes", len({case.split("_")[0] for case in changed}))
    return rows


def strata(pairs, scores, runs):
    groups = {label: [] for label in ("empty_recovered", "empty_unrecovered",
                                      "nonempty_added", "nonempty_unchanged")}
    for case, group in pairs.items():
        original, expanded = (sum(int(r[k]) for r in group.values()) for k in ("initial", "final"))
        for method in MAIN:
            row = scores[case, method]
            check((original, expanded) == (int(row["original_edges"]), int(row["expanded_edges"])),
                  f"Edge count mismatch {case} {method}")
        if original == 0:
            name = "empty_recovered" if expanded else "empty_unrecovered"
        else:
            name = "nonempty_added" if expanded > original else "nonempty_unchanged"
        groups[name].append(case)
    rows = []
    for group, ids in groups.items():
        overlap = [float(next(iter(pairs[c].values()))["triplet_overlap"]) for c in ids]
        row = dict(group=group, triplets=len(ids), scenes=len({c.split("_")[0] for c in ids}),
                   min_overlap=min(overlap, default=""), median_overlap=median(overlap) if ids else "",
                   max_overlap=max(overlap, default=""))
        for key in ("initial", "final"):
            edges = [[k for k, r in pairs[c].items() if r[key] == "1"] for c in ids]
            row[key + "_pairs"] = sum(map(len, edges))
            row[key + "_isolates"] = sum(3 - len({v for pair in g for v in pair}) for g in edges)
        for method in ("corr", "graph_native", "graph_corr"):
            data = [runs[c, method] for c in ids]
            row[method + "_runs_with_calls"] = sum(int(r["propagation_calls"]) > 0 for r in data)
            if method != "graph_native":  # This run type has no target counts.
                row[method + "_runs_with_targets"] = sum(float(r["available"]) > 0 for r in data)
        for method in ("native", "graph_native", "graph_corr"):
            row[method + "_mm"] = fmean(float(scores[c, method]["cd20_mm"]) for c in ids) if ids else ""
            row[method + "_recall_pct"] = 100 * fmean(
                float(scores[c, method]["recall_1mm"]) for c in ids) if ids else ""
        row["triplet_ids"] = " ".join(sorted(ids))
        rows.append(row)
    return rows


def costs(cases, scores, runs):
    rows = []
    for method in MAIN:
        data = [scores[c, method] for c in sorted(cases)]
        for s in data:
            r = runs[s["triplet"], method]
            check(float(r["seconds"]) == float(s["continuation_seconds"]) and
                  int(r["peak_reserved_bytes"]) == int(s["peak_reserved_bytes"]), "Cost mismatch")
        times = [float(s["continuation_seconds"]) for s in data]
        memory = [int(s["peak_reserved_bytes"]) / 2**30 for s in data]
        rows.append(dict(method=method, triplets=len(data),
                         empty_penalties=sum(s["state"] == "empty_penalty" for s in data),
                         raw_mm=fmean(float(s["raw_cd20_mm"]) for s in data),
                         primary_mm=fmean(float(s["cd20_mm"]) for s in data),
                         four_mm=fmean(float(s["four_cd20_mm"]) for s in data),
                         mean_seconds=fmean(times), sd_seconds=stdev(times),
                         mean_peak_gib=fmean(memory), sd_peak_gib=stdev(memory), max_peak_gib=max(memory)))
    return rows


def main():
    cases = {r["triplet"] for r in read("r18_inputs.csv")}
    check(len(cases) == 24, "Expected 24 R18 triplets")
    tables = []
    for source in ("triplet_scores.csv", "training_runs.csv"):
        data = [r for r in read(source) if r["method"] in MAIN]
        table = {(r["triplet"], r["method"]): r for r in data}
        check(len(data) == len(table) and table.keys() == {(c, m) for c in cases for m in MAIN},
              f"Incomplete or duplicate records in {source}")
        tables.append(table)
    scores, runs = tables
    pairs = pair_table(cases)
    rules = screen(pairs)
    groups = strata(pairs, scores, runs)
    timing = costs(cases, scores, runs)
    save("R18_graph_check.csv", rules)
    save("graph_strata.csv", groups)
    save("extraction_cost.csv", timing)


if __name__ == "__main__":
    main()
