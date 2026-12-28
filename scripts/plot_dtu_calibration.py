"""Render the empirical DTU interval coverage and width by held-out scene."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--intervals", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    data = json.loads(a.intervals.read_text(encoding="utf-8"))
    joint = data["models"]["joint"]["heldout_coverage"]["per_scene"]
    ids = [row["scene"] for row in joint]
    indices = np.arange(len(ids))
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 3.6), layout="constrained", sharex=True)
    for key, label, color in (("global", "Global", "#65778F"), ("confidence", "Confidence", "#A46827"),
                              ("joint", "Confidence and opacity", "#126B64")):
        scene = {row["scene"]: row for row in data["models"][key]["heldout_coverage"]["per_scene"]}
        values = [scene[i] for i in ids]
        for axis, metric in zip(axes, ("coverage", "median_relative_width")):
            axis.plot(indices, [100 * row[metric] for row in values], color=color,
                      marker="o", markersize=4, linewidth=1.5, label=label)
    axes[0].axhline(90, color="#475569", linestyle="--", linewidth=1, label="90% target")
    axes[0].set_ylabel("Empirical coverage (%)")
    axes[0].set_ylim(0, 102)
    axes[1].set_ylabel("Median relative interval width (%)")
    axes[1].set_ylim(bottom=0)
    for axis in axes:
        axis.set_xticks(indices, [f"{i:02d}" for i in ids])
        axis.set_xlabel("Held-out DTU scene")
        axis.grid(axis="y", color="#E2E8F0")
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="lower left", frameon=False, fontsize=8)
    axes[1].legend(loc="lower left", frameon=False, fontsize=8)
    count = data["validation_triplets_per_scene"]
    fig.suptitle(f"DTU depth calibration · {count} validation triplet{'s' if count != 1 else ''} per scene")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.output, dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()
