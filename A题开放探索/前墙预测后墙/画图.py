import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from 前墙训练 import HERE, score_front


def read(name):
    with (HERE / name).open() as f:
        return list(csv.DictReader(f))


model = json.loads((HERE / "冻结前墙.json").read_text())["model"]
train = [{k: float(v) for k, v in r.items()} for r in read("训练前墙观测.csv")]
train = score_front(train, model, "train")
test = [
    {k: float(v) for k, v in r.items() if k != "fold"}
    for r in read("前墙留出逐通道.csv")
]
ref = np.median([r["front_db"] for r in train])
allrows = train + test
xs = np.array(sorted({r["tx_x_cm"] for r in allrows}))
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 185,
    }
)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw={"width_ratios": [1.15, 1]})
fig.subplots_adjust(left=0.085, right=0.985, top=0.83, bottom=0.20, wspace=0.43)
for name, rows, filled in [
    ("Calibration stations", train, True),
    ("Held-out stations", test, False),
]:
    x = np.array(sorted({r["tx_x_cm"] for r in rows}))
    y = [np.median([r["front_db"] for r in rows if r["tx_x_cm"] == t]) - ref for t in x]
    ax[0].scatter(
        x,
        y,
        s=25,
        facecolors="#263b42" if filled else "white",
        edgecolors="#263b42",
        label=name,
        zorder=4,
    )
for key, label, color in [
    ("interval", "Finite interval", "#b36c3e"),
    ("quadratic", "Smooth quadratic", "#277784"),
]:
    y = [np.median([r[key] for r in allrows if r["tx_x_cm"] == t]) - ref for t in xs]
    ax[0].plot(xs, y, color=color, lw=1.65, label=label)
ax[0].set(
    xlabel="Array station x (cm)",
    ylabel="Front echo level (dB, relative)",
    title="Front returns across stations",
)
ax[0].legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.19), ncols=2, frameon=False, fontsize=8
)
cols = read("后墙逐列预测.csv")
x = np.array([float(r["x_cm"]) for r in cols])
for idx, (key, label, color) in enumerate(
    [
        ("weak", "Observed gap", "#263b42"),
        ("front_ray", "Learned edge, rays", "#b36c3e"),
        ("front_projection", "Learned edge, projection", "#b36c3e"),
        ("diagram_ray", "Diagram, rays", "#277784"),
        ("diagram_projection", "Diagram, projection", "#277784"),
    ]
):
    mask = np.array([float(r[key]) >= 0.5 for r in cols])
    xx = x[mask]
    ax[1].plot(
        [xx.min(), xx.max()], [idx, idx], color=color, lw=5, solid_capstyle="butt"
    )
ax[1].set_yticks(
    range(5),
    labels=[
        "Observed gap",
        "Learned edge, rays",
        "Learned edge, projection",
        "Diagram, rays",
        "Diagram, projection",
    ],
)
ax[1].set_ylim(4.6, -0.6)
ax[1].set(
    xlabel="Rear-wall image column x (cm)", title="Predicted and observed rear-wall gap"
)
for a in ax:
    a.set_xlim(-22, 142)
    a.set_xticks([-20, 20, 60, 100, 140])
    a.tick_params(length=3)
    a.spines["bottom"].set_color("#9baba9")
ax[1].spines["left"].set_visible(False)
ax[1].tick_params(axis="y", length=0, pad=5)
fig.savefig(HERE / "前墙波形与后墙缺口.png", bbox_inches="tight", pad_inches=0.13)
