"""Summarize two distinct experiments without mixing their units or datasets."""

import csv
from pathlib import Path
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "结果"


def rows(name):
    with (OUT / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.7), layout="constrained")
data = rows("二维界面评分.csv")
colors = ["#828b93", "#246e8c", "#147c6e", "#ae6431", "#83442c"]
groups = [
    ("const_Q2soft025", "Constant-speed soft CF"),
    ("eikonal_Q2soft025", "Variable-speed soft CF"),
    ("eikonal_DAS08", "Variable-speed DAS"),
    ("published_CC_RTM", "Published CC-RTM"),
    ("local_source_normalized_RTM", "Illumination-normalized RTM"),
]
ax = axes[0]
for (key, label), color, style in zip(groups, colors, ["--", "-", "-", "--", ":"]):
    s = [r for r in data if r["block"] == "all" and r["method"] == key]
    ax.plot(
        [float(r["tolerance_cm"]) for r in s],
        [float(r["average_precision"]) for r in s],
        marker="o",
        color=color,
        linestyle=style,
        label=label,
        lw=2,
    )
ax.set(
    title="Synthetic geological interfaces",
    xlabel="Vertical tolerance (cm)",
    ylabel="Average precision",
    xticks=[2, 4, 6],
    ylim=(0.45, 0.99),
)
ax.legend(frameon=False, fontsize=8, loc="lower right")
ax = axes[1]
corner = rows("三维角顶点评分.csv") + rows("三维三次反射追加试验.csv")
methods = ["TR_MUSIC_rank1", "full_CF", "soft_CF", "DAS", "trihedral_three_reflections"]
labs = ["Rank-one TR-MUSIC", "Full CF", "Soft CF", "DAS", "Three reflections*"]
for y, (m, lab) in enumerate(zip(methods, labs)):
    r = {v["split"]: float(v["error_mm"]) for v in corner if v["method"] == m}
    ax.plot(
        [r["tx_even_index"], r["tx_odd_index"]], [y, y], lw=3, color="#aeb5ba", zorder=1
    )
    ax.scatter(
        [r["tx_even_index"], r["tx_odd_index"]], [y, y], marker="|", color="#7a858d"
    )
    ax.scatter(r["all"], y, color="#147c6e" if y == 4 else "#246e8c", s=44, zorder=3)
    ax.annotate(
        f"{r['all']:.1f}",
        (r["all"], y),
        xytext=(0, 9),
        textcoords="offset points",
        ha="center",
        fontsize=8,
    )
ax.set(
    title="One measured calibration reflector",
    xlabel="Distance to registered vertex (mm)",
    yticks=range(5),
    yticklabels=labs,
    xlim=(0, 166),
    ylim=(4.8, -0.8),
)
ax.text(
    0.02,
    0.02,
    "Dot: full aperture.  Ticks: transmitter halves.\n* Geometry-specific, post-hoc model.",
    fontsize=8,
    transform=ax.transAxes,
)
for ax in axes:
    ax.grid(True, axis="x", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig(OUT / "公开基准实测.png", dpi=170)
