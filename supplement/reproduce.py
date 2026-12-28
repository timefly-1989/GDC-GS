"""Regenerate the supplementary analyses using only triplet_scores.csv and Python 3.10+."""
import argparse
from collections import Counter
import csv
from functools import lru_cache
from itertools import product
import json
import math
from pathlib import Path
import random
from statistics import fmean, median

HERE = Path(__file__).resolve().parent
SEED, DRAWS = 20261217, 10000
SCENES = (6, 10, 23, 33, 44, 50, 61, 74)
CD, P90, TAIL = "cd20_mm", "p90_cd20_mm", "cvar90_cd20_mm"
R, S, F = "recall_1mm", "single_view_recall_1mm", "fscore_1mm"
METRICS = (CD, "accuracy_cd20_mm", "completeness_cd20_mm", "precision_1mm", R, S,
           "coview_recall_1mm", F, "precision_2mm", "recall_2mm", "fscore_2mm")
FOCUS = ("native", "graph_native", "graph_corr")
PRIMARY, ABLATION, GRAPH = (("graph_corr", "native"), ("graph_corr", "graph_native"),
                            ("graph_native", "native"))
OMIT_SCENE = (PRIMARY, ABLATION, GRAPH, ("corr", "native"), ("bounded", "native"),
              ("graph_corr", "corr"))
MAIN = ("native", "bounded", "corr", "graph_native", "graph_corr")
HISTORY = ("r16_native", "r16_reduced", "r16_fixed_filter", "r16_fixed_route",
           "r16_calibrated", "r16_calibrated_space", "r16_conservative")
CONTROLS = ("zero", "native_repeat")
EXTERNAL = ("uforecon", "sparse2dgs")
METHODS = {m: role for group, role in [(MAIN, "main"), (HISTORY, "historical"),
                                      (CONTROLS, "control"), (EXTERNAL, "external")]
           for m in group}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def save(name, rows):
    with (HERE / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_scores():
    with (HERE / "triplet_scores.csv").open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    scores = {m: {} for m in METHODS}
    checks = {}
    for r in records:
        m, triplet = r["method"], r["triplet"]
        require(triplet not in scores[m], f"Duplicate score {triplet} {m}")
        for key in ("scene", "camera_1", "camera_2", "camera_3", "original_edges", "expanded_edges",
                    "reference_points", "single_view_reference_points", "coview_reference_points",
                    "prediction_points"):
            r[key] = int(r[key])
        require(r["scene"] in SCENES and r["arm_type"] == METHODS[m], triplet)
        require(triplet == "scan{scene:03d}_{camera_1:02d}_{camera_2:02d}_{camera_3:02d}".format(**r),
                "Triplet identity changed")
        require(r["single_view_reference_points"] + r["coview_reference_points"] ==
                r["reference_points"] > 0, "Inconsistent reference support")
        provenance = tuple(r[k] for k in ("reference_points", "single_view_reference_points",
                                         "coview_reference_points", "original_edges", "expanded_edges"))
        require(checks.setdefault(triplet, provenance) == provenance, "Unpaired reference set")
        for k in METRICS:
            r[k] = float(r[k])
            require(0 <= r[k] <= (20 if is_distance(k) else 1), "Score out of range")
        require(math.isclose(2*r[CD], r["accuracy_cd20_mm"] + r["completeness_cd20_mm"],
                             abs_tol=1e-12), "Directional error mismatch")
        if r["state"] == "empty_penalty":
            require(r["prediction_points"] == 0 and r[CD] == 20 and r[R] == 0, "Incorrect penalty")
        else:
            require(r["state"] == "scored" and r["prediction_points"] > 0, "Incomplete score")
        scores[m][triplet] = r
    require(len(records) == 348 and sum(r["state"] == "empty_penalty" for r in records) == 2,
            "Unexpected completion count")
    for m, cases in scores.items():
        if m in CONTROLS:
            require(len(cases) == 6 and cases.keys() == scores["zero"].keys(), "Control mismatch")
        else:
            require(cases.keys() == scores["native"].keys() and
                    Counter(r["scene"] for r in cases.values()) == {s: 3 for s in SCENES},
                    f"Unbalanced arm {m}")
    return scores


def is_distance(metric):
    return metric.endswith("_mm")


def quantile(ordered, probability):
    index = probability * (len(ordered) - 1)
    k = math.floor(index)
    return ordered[k] + (index - k) * (ordered[math.ceil(index)] - ordered[k])


def ci(sample):
    ordered = sorted(sample)
    return quantile(ordered, .025), quantile(ordered, .975)


@lru_cache(maxsize=None)
def draws(n):
    # Use the same ascending scene order, draws and seed for both arms in every pair.
    rng = random.Random(SEED)
    return [tuple(rng.randrange(n) for _ in range(n)) for _ in range(DRAWS)]


def upper_tail(values_by_scene):
    # Empirical upper 10% conditional mean with fractional mass at the boundary.
    atoms = [(v, 1/len(group)) for group in values_by_scene for v in group]
    target = len(values_by_scene) * .1
    left, total = target, 0.0
    for value, mass in sorted(atoms, reverse=True):
        take = min(left, mass)
        total += take * value
        left -= take
        if left <= 0:
            break
    return total / target


def summarize(rows, bootstrap=True):
    groups = {}
    for row in rows:
        groups.setdefault(row["scene"], []).append(row)
    scenes = sorted(groups)
    n = len(scenes)
    values = {k: [fmean(x[k] for x in groups[s]) for s in scenes] for k in METRICS}
    within = [sorted(x[CD] for x in groups[s]) for s in scenes]
    values[P90] = [quantile(group, .9) for group in within]
    estimates = {k: fmean(col) for k, col in values.items()}
    estimates[TAIL] = upper_tail(within)
    samples = {}
    if bootstrap:
        indices = draws(n)
        for k, col in values.items():
            samples[k] = [sum(col[i] for i in ix) / n for ix in indices]
        samples[TAIL] = [upper_tail([within[i] for i in ix]) for ix in indices]
    return estimates, values, samples


def exact(d, lower_better):
    # Nonzero paired effects enter the sign test. The signed-mean test enumerates
    # all scene-level sign vectors and counts ties in both tails.
    nonzero = [x for x in d if x != 0]
    n = len(nonzero)
    wins = sum(x < 0 if lower_better else x > 0 for x in nonzero)
    sign = min(1., 2 * sum(math.comb(n, j) for j in range(min(wins,n-wins)+1)) / (2**n))
    observed = abs(math.fsum(d))
    threshold = observed - 1e-12
    extreme = sum(abs(math.fsum(s*x for s, x in zip(signs,d))) >= threshold
                  for signs in product((-1,1), repeat=len(d)))
    return wins, len(d) - n, sign, extreme / (2**len(d))


def contrasts():
    # All directed contrasts represented in the archived report.
    yield "designated_development", *PRIMARY
    for m in MAIN[1:-1]:
        yield "secondary", m, "native"
    for ref in ("graph_native", "corr", "bounded"):
        yield "secondary", "graph_corr", ref
    yield "secondary", "corr", "bounded"
    for m in HISTORY[1:]:
        yield "historical", m, "r16_native"
    for ref in HISTORY:
        yield "cross_run", "graph_corr", ref
    yield "cross_run", "native", "r16_native"
    for m in EXTERNAL:
        yield "external", m, "native"
        yield "external", "graph_corr", m
    for m in CONTROLS:
        yield "control", m, "native"
    yield "control", "zero", "native_repeat"


def paired(scores):
    @lru_cache(maxsize=None)
    def estimate(m, ids):
        return summarize([scores[m][c] for c in ids])

    summaries = []
    for m in METHODS:
        ids = tuple(sorted(scores[m]))
        y, fields, _ = estimate(m, ids)
        summaries.append(dict(method=m, arm_type=METHODS[m], n_scenes=len(fields[CD]),
                              n_triplets=len(ids), n_penalties=sum(row["state"] == "empty_penalty"
                              for row in scores[m].values()), **y))
    effects, omissions = [], []
    for role, m, ref in contrasts():
        ids = tuple(sorted(scores[m].keys() & scores[ref].keys()))
        a, av, ad = estimate(m, ids)
        b, bv, bd = estimate(ref, ids)
        scenes = sorted({scores[m][c]["scene"] for c in ids})
        for k in a:
            unit = "mm" if is_distance(k) else "percentage_points"
            scale = 1 if is_distance(k) else 100
            deltas = [(x-y)*scale for x,y in zip(ad[k], bd[k])]
            low, high = ci(deltas)
            wins = ties = sign = flip = ""
            if k != TAIL:
                diff = [x-y for x,y in zip(av[k],bv[k])]
                wins, ties, sign, flip = exact(diff, is_distance(k))
            red = rlow = rhigh = ""
            if k in (CD, P90, TAIL) and min(bd[k]) > 0:
                red = (1-a[k]/b[k])*100
                rlow, rhigh = ci((1-x/y)*100 for x,y in zip(ad[k], bd[k]))
            pairwins = sum(scores[m][c][k] < scores[ref][c][k] if is_distance(k)
                           else scores[m][c][k] > scores[ref][c][k] for c in ids) if k in METRICS else ""
            effects.append(dict(role=role, method=m, reference=ref, n_scenes=len(scenes), n_triplets=len(ids),
                                metric=k, difference_unit=unit, method_mean=a[k], reference_mean=b[k],
                                difference=(a[k]-b[k])*scale, ci_low=low, ci_high=high,
                                relative_reduction_pct=red, reduction_ci_low_pct=rlow, reduction_ci_high_pct=rhigh,
                                improved_triplets=pairwins, improved_scenes=wins, tied_scenes=ties,
                                p_sign_two_sided=sign, p_sign_flip_two_sided=flip))
        if (m, ref) in OMIT_SCENE:
            for skip in scenes:
                keep = [c for c in ids if scores[m][c]["scene"] != skip]
                ma, rb = [summarize([scores[method][c] for c in keep], False)[0] for method in (m,ref)]
                row = dict(method=m, reference=ref, omitted_scene=skip, n_scenes=len(scenes)-1,
                           n_triplets=len(keep), relative_cd20_reduction_pct=(1-ma[CD]/rb[CD])*100)
                for k in (CD, P90, TAIL, R, S, F):
                    row["delta_" + k + ("" if is_distance(k) else "_pp")] = (
                        (ma[k]-rb[k]) * (1 if is_distance(k) else 100))
                omissions.append(row)
    return summaries, effects, omissions


def scene_effects(scores):
    rows = []
    for scene in SCENES:
        row = dict(scene=scene, n_triplets=3)
        z = {m: summarize([r for r in scores[m].values() if r["scene"] == scene], False)[0]
             for m in MAIN}
        for k in (CD, P90, R, S, F):
            for m in (*FOCUS, "corr", "bounded"):
                row[f"{m}_{k}"] = z[m][k]
            for m, ref in OMIT_SCENE:
                row[f"{m}_minus_{ref}_{k}" + ("" if is_distance(k) else "_pp")] = (
                    (z[m][k] - z[ref][k]) * (1 if is_distance(k) else 100))
        rows.append(row)
    return rows


def interaction(scores):
    """Compare the correction effect under expanded and original camera adjacency."""
    arms = ("graph_corr", "graph_native", "corr", "native")
    fields = {m: summarize(list(scores[m].values()), False)[1] for m in arms}
    rows = []
    for k in (*METRICS, P90):
        scale = 1 if is_distance(k) else 100
        expanded = [scale*(x-y) for x,y in zip(fields["graph_corr"][k], fields["graph_native"][k])]
        original = [scale*(x-y) for x,y in zip(fields["corr"][k], fields["native"][k])]
        diff = [x-y for x,y in zip(expanded, original)]
        lo, hi = ci(fmean(diff[i] for i in ix) for ix in draws(len(diff)))
        wins, ties, sign, flip = exact(diff, is_distance(k))
        rows.append(dict(metric=k, difference_unit="mm" if is_distance(k) else "percentage_points",
                         expanded_correction_effect=fmean(expanded), original_correction_effect=fmean(original),
                         interaction=fmean(diff), ci_low=lo, ci_high=hi, improved_scenes=wins,
                         tied_scenes=ties, p_sign_two_sided=sign, p_sign_flip_two_sided=flip))
    return rows


def diagnostics(scores):
    out = []
    selectors = {
        "all": lambda r: True,
        "no_original_edges": lambda r: r["original_edges"] == 0,
        "nonempty_original_graph": lambda r: r["original_edges"] > 0,
        "expanded_nonempty_graph": lambda r: r["expanded_edges"] > r["original_edges"] > 0,
        "unchanged_graph": lambda r: r["expanded_edges"] == r["original_edges"],
    }
    for name, select in selectors.items():
        ids = [i for i,r in scores["native"].items() if select(r)]
        for prefix in ("", "raw_", "four_"):
            for m in FOCUS:
                z = [scores[m][i] for i in ids]
                out.append(dict(subset=name, mesh=prefix[:-1] or "registered", method=m,
                                n_triplets=len(ids), n_scenes=len({x["scene"] for x in z}),
                                cd20_mm=fmean(float(r[prefix+CD]) for r in z),
                                recall_1mm=fmean(float(r[prefix+R]) for r in z),
                                wins_vs_native=sum(float(scores[m][i][prefix+CD]) <
                                                   float(scores["native"][i][prefix+CD]) for i in ids)
                                if m != "native" else ""))
    return out


def verify(summaries, effects, report_path):
    report = json.loads(report_path.read_text(encoding="utf-8-sig"))
    for record in summaries:
        saved = report["arms"][record["method"]]
        for k in (*METRICS,P90,TAIL):
            require(math.isclose(record[k],saved["metrics"][k],abs_tol=1e-10), str((record["method"],k)))
    require(len(effects) == len(report["comparisons"]) * (len(METRICS)+2), "Contrast count")
    for record in effects:
        key = record["method"] + "_vs_" + record["reference"]
        saved = report["comparisons"][key]["metrics"][record["metric"]]
        scale = 1 if record["difference_unit"] == "mm" else 100
        tests = [(record["difference"], saved["difference"]*scale)]
        if "difference95" in saved:
            tests.extend(zip([record["ci_low"], record["ci_high"]], [x*scale for x in saved["difference95"]]))
        if "relative_reduction95" in saved:
            tests.extend(zip([record["reduction_ci_low_pct"], record["reduction_ci_high_pct"]],
                             [x*100 for x in saved["relative_reduction95"]]))
        for x,y in tests:
            require(math.isclose(x,y,abs_tol=1e-9), str((key,record["metric"],x,y)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-report", type=Path, help="Optional archived report.json")
    args = parser.parse_args()
    scores = load_scores()
    means, effects, omissions = paired(scores)
    if args.verify_report:
        verify(means, effects, args.verify_report)
        print("Original estimates and all archived intervals reproduced.")
    save("method_summary.csv", means)
    save("scene_effects.csv", scene_effects(scores))
    save("paired_effects.csv", effects)
    save("interaction.csv", interaction(scores))
    save("leave_one_scene_out.csv", omissions)
    save("diagnostics.csv", diagnostics(scores))
    for row in effects:
        if (row["method"],row["reference"]) in (PRIMARY,ABLATION) and row["metric"] in (CD,P90,R,S,F):
            print("{method} - {reference}, {metric}: {difference:+.6f} [{ci_low:+.6f}, "
                  "{ci_high:+.6f}], sign p={p_sign_two_sided}, sign-flip p={p_sign_flip_two_sided}".format(**row))
    ids = sorted(scores["native"])
    print("Median paired continuation-time ratio:",
          median(float(scores["graph_corr"][i]["continuation_seconds"]) /
                 float(scores["native"][i]["continuation_seconds"]) for i in ids))


if __name__ == "__main__":
    main()

