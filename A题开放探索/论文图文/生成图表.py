"""Render the paper figures from frozen wall masks and the aspect experiments."""

import csv
from itertools import groupby
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parent
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
    }
)
TEAL, RUST, GREY = "#006c6b", "#ad461e", "#606d79"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def ranges(x, mask):
    result = []
    for valid, sequence in groupby(zip(x, mask), key=lambda v: v[1]):
        values = [v for v, _ in sequence]
        if valid:
            result.append(f"{values[0]:g}..{values[-1]:g}")
    return "|".join(result)


def wall():
    folder = EXP / "墙体遮挡"
    rows = read(folder / "逐列投影.csv")
    fraction = np.array([float(r["diagram_blocked_fraction"]) for r in rows])
    with np.load(ROOT / "A题实跑/墙体与晚到回波复核/结果/二维主行成像.npz") as data:
        x, y = data["x"], data["y"]
        assert np.array_equal(x, [float(r["x_cm"]) for r in rows])
        assert np.array_equal(
            ~data["holdout_released_rear"], [bool(int(r["holdout_gap"])) for r in rows]
        )
        methods = {
            "diagram front edge": (x >= 25) & (x <= 106),
            "diagram rays": fraction >= 0.5,
            "training gap": np.array([bool(int(r["train_gap"])) for r in rows]),
        }
        forward = read(EXP / "前墙预测后墙/后墙逐列预测.csv")
        assert np.array_equal(x, [float(r["x_cm"]) for r in forward])
        for key in (
            "front_ray",
            "front_projection",
            "center_equal_width",
            "center_third",
        ):
            methods[key] = np.array([float(r[key]) for r in forward]) >= 0.5
        results = []
        for version in ("released", "half_DAX"):
            gap = ~data[f"holdout_{version}_rear"]
            for method, prediction in methods.items():
                both = np.count_nonzero(gap & prediction)
                union = np.count_nonzero(gap | prediction)
                results.append(
                    dict(
                        image=version,
                        model=method,
                        gap_cm=ranges(x, gap),
                        predicted_cm=ranges(x, prediction),
                        intersection=both,
                        union=union,
                        iou=both / union,
                    )
                )
        level = 20 * np.log10(
            np.maximum(data["holdout_half_DAX"] / data["holdout_released"].max(), 1e-10)
        )
        visible = data["holdout_half_DAX_rear"]
    with (HERE / "主图缺口评分.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    fig = plt.figure(figsize=(7.15, 4.35), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.15], height_ratios=[2.6, 1])
    ax = fig.add_subplot(grid[0, 0])
    bx = fig.add_subplot(grid[0, 1])
    im = ax.pcolormesh(x, y, level.T, rasterized=True, cmap="magma", vmin=-35, vmax=0)
    ax.plot(
        x[visible],
        np.full(visible.sum(), 216),
        linestyle="none",
        marker=".",
        ms=2,
        color="#55dcce",
    )
    ax.text(58, 222, "Rear-wall support", ha="center", color="#68ded2", fontsize=8)
    ax.set(
        xlabel="Scan position, x (cm)",
        ylabel="Air-equivalent depth, y (cm)",
        xlim=(-20, 140),
        ylim=(0, 250),
        title="Held-out wall image",
        xticks=[-20, 20, 60, 100, 140],
    )
    fig.colorbar(
        im,
        ax=ax,
        location="bottom",
        shrink=0.83,
        pad=0.05,
        aspect=30,
        label="Relative amplitude (dB)",
    )
    channels = [
        r
        for r in read(folder / "同阵位对照.csv")
        if r["geometry"] == "nominal" and r["split"] == "holdout"
    ]
    for row, color, shift, marker in ((2, TEAL, -0.07, "o"), (6, RUST, 0.07, "D")):
        records = sorted(
            [r for r in channels if int(r["row"]) == row],
            key=lambda r: float(r["tx_x_cm"]),
        )
        bx.scatter(
            np.arange(4) + shift,
            [float(r["contrast_diff_db"]) for r in records],
            color=color,
            label=f"Receiver row {row}",
            marker=marker,
            s=40,
            zorder=3,
        )
    bx.axhline(0, color=GREY, lw=0.9)
    bx.set(
        xticks=range(4),
        xticklabels=["5", "20", "110", "125"],
        ylim=(-3, 16),
        xlim=(-0.4, 3.4),
        xlabel="Transmitter position, x (cm)",
        ylabel="Clear minus intersecting (dB)",
        title="Contrast within a station",
    )
    bx.grid(axis="y", color="#d9dfe4", lw=0.6)
    bx.legend(frameon=False, loc="upper left")
    gap_ax = fig.add_subplot(grid[1, :])
    intervals = [
        ("Measured gap", ~visible, "#22313c"),
        ("Diagram edge", methods["diagram front edge"], TEAL),
        ("Diagram rays", methods["diagram rays"], TEAL),
        ("Echo-fitted rays", methods["front_ray"], RUST),
    ]
    for index, (_, mask, color) in enumerate(intervals):
        cols = x[mask]
        assert np.all(np.diff(cols) == 1)
        gap_ax.plot(
            [cols[0], cols[-1]],
            [index, index],
            lw=3.2,
            color=color,
            solid_capstyle="butt",
            marker="|",
            markersize=6,
        )
    gap_ax.set(
        yticks=range(len(intervals)),
        yticklabels=[row[0] for row in intervals],
        ylim=(3.6, -0.6),
        xlim=(-20, 140),
        xticks=range(-20, 141, 20),
        xlabel="Scan position, x (cm)",
        title="Missing rear-wall return",
    )
    gap_ax.grid(axis="x", color="#d9dfe4", lw=0.6)
    fig.savefig(HERE / "wall.pdf", bbox_inches="tight")
    plt.close(fig)


def height():
    rows = read(EXP / "分视角检验/高度曲线.csv")
    cases = (
        ("left9", "local", "Left 9, measured", RUST, "-"),
        ("middle9", "local", "Middle 9, measured", TEAL, "-"),
        ("right9", "local", "Right 9, measured", "#366891", "-"),
        ("left9", "ideal_noise", "Left 9, simulated points", GREY, "--"),
    )
    fig, (ax, bx) = plt.subplots(
        1,
        2,
        figsize=(7.25, 2.95),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.22]},
    )
    layout = read(EXP / "孔径覆盖复核/目标归属与排名.csv")
    for index, target in enumerate(("spade", "column")):
        for names, disp, color, marker in (
            (("left9", "middle9", "right9"), -0.13, RUST, "D"),
            (("interlace1", "interlace2", "interlace3"), 0.13, TEAL, "o"),
        ):
            entries = [
                r
                for r in layout
                if r["group"] in names
                and r["domain"] == "official"
                and r["method"] == "soft"
                and r["target"] == target
            ]
            assert len(entries) == 3 and all(int(r["within_top3"]) for r in entries), (
                names,
                target,
            )
            values = np.array([float(r["z"]) for r in entries])
            loc = index + disp
            ax.plot([loc, loc], [min(values), max(values)], color=color, lw=0.8)
            ax.scatter(
                loc + np.array([-0.032, 0, 0.032]),
                values,
                color=color,
                marker=marker,
                s=24,
                label=("Contiguous" if names[0] == "left9" else "Interleaved")
                if index == 0
                else None,
            )
    ax.set(
        xlim=(-0.46, 1.5),
        ylim=(23, 54),
        xticks=(0, 1),
        xticklabels=("Spade", "Column"),
        ylabel="Height of the strongest return (cm)",
        title="Three subsets of nine stations",
    )
    ax.grid(axis="y", lw=0.6, color="#d9dfe4")
    ax.legend(frameon=False, loc="lower right")
    for window, treatment, label, color, ls in cases:
        part = [
            r for r in rows if r["window"] == window and r["treatment"] == treatment
        ]
        bx.plot(
            [float(r["z_cm"]) for r in part],
            [float(r["profile_db"]) for r in part],
            color=color,
            lw=1.5,
            ls=ls,
            label=label,
        )
    bx.axhline(-3, color="#7a8086", lw=0.7, ls=":")
    bx.set(
        xlim=(20, 80),
        ylim=(-15, 0.8),
        xlabel="Trial height, z (cm)",
        ylabel="Normalized amplitude (dB)",
        title="Vertical response near the spade",
    )
    bx.legend(frameon=False, loc="lower center", fontsize=7)
    fig.savefig(HERE / "height.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    wall()
    height()
