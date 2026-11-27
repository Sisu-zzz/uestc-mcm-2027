"""Paper-ready view of equal-size sampling masks, global peak ranks, and recovered heights."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
with (HERE / "目标归属与排名.csv").open() as f:
    selected = {
        (r["group"], r["target"]): r
        for r in csv.DictReader(f)
        if r["domain"] == "official" and r["method"] == "soft"
    }
references = json.loads(
    (ROOT / "A题实跑/问题三/结果/metal_coordinates.json").read_text()
)
rows = [
    ("interlace1", "Interlaced A", np.arange(0, 27, 3)),
    ("interlace2", "Interlaced B", np.arange(1, 27, 3)),
    ("interlace3", "Interlaced C", np.arange(2, 27, 3)),
    ("left9", "Contiguous left", np.arange(9)),
    ("middle9", "Contiguous middle", np.arange(9, 18)),
    ("right9", "Contiguous right", np.arange(18, 27)),
]
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.labelcolor": "#29353a",
        "xtick.color": "#40505a",
        "ytick.color": "#29353a",
        "savefig.dpi": 190,
    }
)
fig, axes = plt.subplots(
    1, 3, figsize=(10.0, 4.2), gridspec_kw={"width_ratios": [1.65, 1, 1]}, sharey=True
)
fig.subplots_adjust(left=0.15, right=0.985, bottom=0.2, top=0.79, wspace=0.2)
for ax in axes:
    ax.axhspan(2.52, 5.5, color="#f4f5f2", zorder=0)
    ax.set_ylim(5.55, -0.6)
    ax.spines["bottom"].set_color("#b4bfbb")
    ax.tick_params(axis="both", length=0, pad=5)
axes[0].set_yticks(range(6), labels=[a[1] for a in rows])
for idx, (_, _, stations) in enumerate(rows):
    xs = 5 * stations
    axes[0].plot([0, 130], [idx, idx], color="#dbe1df", lw=0.8)
    axes[0].scatter(xs, np.full(9, idx), s=23, color="#425c66")
axes[0].set_xlim(-4, 134)
axes[0].set_xticks([0, 30, 60, 90, 130])
axes[0].set_xlabel("Station x (cm)", labelpad=8)
axes[0].set_title(
    "Nine stations per reconstruction",
    loc="left",
    fontsize=11,
    fontweight="bold",
    pad=10,
)
for ax, target, alias, title, color in zip(
    axes[1:],
    ["spade", "column"],
    ["near", "middle"],
    ["Metal spade", "Metal column"],
    ["#a8542e", "#287980"],
):
    ax.set_xlim(18, 82)
    ax.set_xticks([20, 40, 60, 80])
    ax.set_xlabel("Height z (cm)", labelpad=8)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=10)
    ax.axvline(references[alias]["all"][2], ls=(0, (2, 2)), color="#acb4b0", lw=1)
    for idx, (name, _, _) in enumerate(rows):
        record = selected[name, target]
        if int(record["within_top3"]):
            z = float(record["z"])
            ax.scatter(
                z, idx, s=37, color=color, zorder=3, edgecolor="white", linewidth=0.5
            )
            ax.annotate(
                f"#{record['best_depth_rank_in_top8']}",
                (z, idx),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=color,
            )
        else:
            rank = record["best_depth_rank_in_top8"]
            msg = f"outside top 3 (#{rank})" if rank else "absent from top 8"
            ax.text(
                0.04,
                idx,
                msg,
                fontsize=8,
                color="#554e47",
                va="center",
                transform=ax.get_yaxis_transform(),
                bbox={"facecolor": "#f4f5f2", "edgecolor": "none", "pad": 1.4},
            )
fig.text(
    0.15,
    0.935,
    "Equal station count, different aperture coverage",
    fontsize=15,
    fontweight="bold",
    color="#243a43",
)
fig.text(
    0.15,
    0.065,
    "Ranks refer to the entire competition volume. Dotted lines mark the 27-station scattering-center heights.",
    fontsize=9,
    color="#455551",
)
fig.savefig(HERE / "九站覆盖与高度.png")
