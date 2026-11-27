"""Visual comparison on the six fixed validation schemes."""

import argparse
from pathlib import Path
import numpy as np
from figures import read, setup, diagnostic_charts
import matplotlib.pyplot as plt


def draw(out):
    setup()
    diagnostic_charts(out)
    rows = read(out / "benchmark.csv")
    rows = {(r["split"], r["method"]): float(r["mae_cm"]) for r in rows if r["material"] == "all"}
    names = ["奇校偶测", "偶校奇测", "连续编号五折", "相同距离留出", "近距校准测远距", "远距校准测近距"]
    keys = ["odd_to_even", "even_to_odd", "group_block", "hold_distance", "near_to_far", "far_to_near"]
    fig, axs = plt.subplots(1, 2, figsize=(12.8, 4.9), layout="constrained")
    xs = np.arange(6)
    teal = "#08786d"
    grey = "#a1abae"
    blue = "#315c8c"
    for method, lab, color, off in [
        ("previous_cm", "上一版", grey, -0.18),
        ("improved_cm", "改进版", teal, 0.18),
    ]:
        val = [rows[k, method] for k in keys]
        axs[0].barh(xs + off, val, height=0.33, color=color, label=lab)
        for i, v in enumerate(val):
            axs[0].text(v + 0.005, i + off, f"{v:.3f}", va="center", fontsize=9)
    axs[0].set(
        yticks=xs, yticklabels=names, xlim=(0, 0.45), xlabel="平均绝对误差（cm）", title="六种分组检验"
    )
    axs[0].invert_yaxis()
    axs[0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0, -0.28), ncols=2)
    tests = read(out / "held_out_ranges.csv")
    for i, r in enumerate(tests):
        old = float(r["previous_cm"]) - float(r["label_cm"])
        new = float(r["signed_error_cm"])
        axs[1].plot([i, i], [old, new], color="#aab8b6", lw=1)
        axs[1].scatter(i, old, color=grey, marker="x", s=33, label="上一版" if i == 0 else None)
        axs[1].scatter(
            i,
            new,
            color=teal if i < 10 else blue,
            marker="o" if i < 10 else "s",
            s=32,
            label="墙体" if i == 0 else "金属板" if i == 10 else None,
        )
    axs[1].axhline(0, color=grey, lw=0.8)
    axs[1].axvline(9.5, color=grey, lw=0.7)
    axs[1].set(
        xticks=np.arange(20),
        xticklabels=[r["group"] for r in tests],
        ylim=(-0.85, 0.85),
        xlabel="采集组编号（左半为墙体，右半为金属板）",
        ylabel="预测减标注（cm）",
        title="主划分各组的有符号误差",
    )
    axs[1].tick_params(axis="x", labelsize=8)
    axs[1].legend(frameon=False, ncols=3, loc="lower left", bbox_to_anchor=(0, -0.28))
    fig.savefig(out / "六种划分与逐组误差.png")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    args = p.parse_args()
    draw(args.out)
