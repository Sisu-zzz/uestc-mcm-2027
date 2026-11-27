"""Generate the figure from the recorded distance matrix and paired comparisons."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
import numpy as np


HERE = Path(__file__).resolve().parent
BRANCH = HERE / "采集结构"
pairing = json.loads((BRANCH / "波形配对结果.json").read_text())
with (BRANCH / "27个配对比较.csv").open(newline="") as f:
    scores = list(csv.DictReader(f))

matrix = np.full((10, 10), np.nan)
for pair, distance in pairing["waveform_distances"].items():
    i, j = (int(v) - 1 for v in pair.split("-"))
    matrix[i, j] = matrix[j, i] = distance

fig, (heat, effect) = plt.subplots(1, 2, figsize=(9.3, 4.3), width_ratios=(1, 1.32),
                                   layout="constrained")
cmap = plt.colormaps["viridis"].copy()
cmap.set_bad("#eff1f1")
im = heat.imshow(matrix, norm=LogNorm(1e-8, 1e-1), cmap=cmap, interpolation="nearest")
for a, b in pairing["true_pairs"]:
    for row, col in ((a, b), (b, a)):
        heat.add_patch(Rectangle((col - 1.46, row - 1.46), .92, .92,
                                 fill=False, edgecolor="white", linewidth=1.4))
heat.set(xticks=range(10), xticklabels=range(1, 11), yticks=range(10), yticklabels=range(1, 11),
         xlabel="Empty acquisition", ylabel="Empty acquisition")
heat.tick_params(length=0, labelsize=8)
heat.set_title("A   Waveform distances", loc="left", fontsize=12, fontweight="bold", pad=10)
bar = fig.colorbar(im, ax=heat, location="bottom", pad=.08, shrink=.89, aspect=26,
                   ticks=[1e-7, 1e-5, 1e-3, 1e-1])
bar.set_label("Normalized shape distance", fontsize=9)

groups = sorted({int(v["empty_group"]) for v in scores})
direct, snr = [], []
for group in groups:
    sub = [r for r in scores if int(r["empty_group"]) == group]
    assert len(sub) == 3
    direct.append(float(sub[0]["twin_minus_control_residual_blank_direct_db"]))
    snr.append(-np.median([float(r["twin_minus_control_recovery_snr_db"]) for r in sub]))
effect.axhline(0, color="#45545a", linewidth=1)
effect.scatter(np.array(groups)-.1, direct, label="Increase in direct-window residual",
               s=45, color="#1c6571", zorder=3)
effect.scatter(np.array(groups)+.1, snr, label="Loss of weak-echo SNR", marker="D",
               s=28, color="#aa501c", zorder=3)
effect.legend(loc="upper right", frameon=False, fontsize=9)
effect.set(xlabel="Held-out empty acquisition", ylabel="Change versus equal-size control (dB)",
           xticks=groups, yticks=range(0, 15, 2), ylim=(-.65, 14.8), xlim=(1.4, 10.6))
effect.grid(axis="y", color="#dde3e3", lw=.7)
effect.set_axisbelow(True)
effect.spines[["right", "top"]].set_visible(False)
effect.set_title("B   Cost of removing the temporal neighbor", loc="left",
                 fontsize=12, fontweight="bold", pad=10)
fig.savefig(HERE / "空场配对与留出效应.png", dpi=200, facecolor="white")
