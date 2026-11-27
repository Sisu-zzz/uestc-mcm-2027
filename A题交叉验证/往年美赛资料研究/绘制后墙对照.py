"""Draw the paper example from the published row-2 holdout scores."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


HERE = Path(__file__).resolve().parent
SCORES = HERE.parents[1] / "A题实跑" / "问题二" / "结果" / "image_metrics.csv"
SELECTED = (0.25, "soft_cf", "fitted")
WIDE_GAIN = (0.8, "das", "fitted")
NARROW_GAIN = (0.25, "das", "fitted")
FULL = (0.8, "cf", "fitted")
TEAL, RUST, GREY = "#177478", "#A94D2B", "#647787"


def main():
    with SCORES.open(encoding="utf-8-sig", newline="") as stream:
        scores = {
            (float(row["angular_width"]), row["beam"], row["gain"]): row
            for row in csv.DictReader(stream)
            if row["row"] == "2" and row["split"] == "holdout"
        }

    fig, (stages, coverage) = plt.subplots(1, 2, figsize=(10, 3.85), layout="constrained")
    for ax in (stages, coverage):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#82929A")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DCE2E4", linewidth=0.7)
        ax.tick_params(length=3, color="#82929A", labelsize=9)
        ax.set_ylim(0, 13)
        ax.set_yticks(range(0, 13, 2))
        ax.set_ylabel("Rear-wall / competing peak (dB)", fontsize=10)

    stages.set_title("A   Contrast by processing step", loc="left", fontsize=12, pad=10)
    steps = [(0.8, "das", "none"), WIDE_GAIN, NARROW_GAIN, SELECTED]
    heights = [float(scores[key]["rear_rival_db"]) for key in steps]
    bars = stages.bar(range(4), heights, color=["#A7B2B9", "#8799A4", GREY, TEAL], width=0.57)
    stages.bar_label(bars, fmt="%.2f", padding=4, fontsize=10)
    stages.set_xticks(
        range(4), ["Baseline", "+ Range\ngain", "+ Narrow\naperture", "+ Soft\nweighting"]
    )

    coverage.set_title("B   Contrast and lateral support", loc="left", fontsize=12, pad=10)
    coverage.set_xlim(23, 66)
    coverage.set_xticks([30, 40, 50, 60])
    coverage.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    coverage.set_xlabel("Lateral grid columns supporting the rear wall", fontsize=10)

    cases = [
        (WIDE_GAIN, "No coherence weight, wide", GREY, "s", (-7, -6), "right", "top"),
        (FULL, "Full weighting, wide", RUST, "^", (6, 6), "left", "bottom"),
        (SELECTED, "Soft weighting, narrow", TEAL, "o", (7, -4), "left", "top"),
    ]
    for key, label, color, marker, offset, align, valign in cases:
        row = scores[key]
        x = 100 * float(row["rear_support"])
        y = float(row["rear_rival_db"])
        coverage.scatter(x, y, color=color, marker=marker, s=61, zorder=3)
        coverage.annotate(
            f"{label}\n{x:.1f}%, {y:.2f} dB", (x, y), xytext=offset,
            textcoords="offset points", ha=align, va=valign, fontsize=9,
        )

    fig.savefig(HERE / "后墙对比度与可见范围.png", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
