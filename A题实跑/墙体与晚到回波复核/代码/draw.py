"""Shared physical scales for row-2 images and paired held-out path comparisons."""

import csv
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT = Path(__file__).resolve().parents[1] / "结果"
fonts = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update(
    {
        "font.family": next(
            (
                s
                for s in (
                    "PingFang SC",
                    "Heiti SC",
                    "Noto Sans CJK SC",
                    "Microsoft YaHei",
                    "SimHei",
                )
                if s in fonts
            ),
            "sans-serif",
        ),
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)


def rows(name):
    with (OUT / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def walls():
    z = np.load(OUT / "二维主行成像.npz")
    data = rows("二维留出与删段.csv")
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(11, 4.9),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1, 1.15]},
    )
    ref = z["holdout_released"].max()
    for ax, k, title in zip(
        axes[:2], ["released", "half_DAX"], ["原相干加权", "半强度双孔径互相关"]
    ):
        level = 20 * np.log10(np.maximum(z["holdout_" + k].T / ref, 1e-10))
        im = ax.pcolormesh(
            z["x"],
            z["y"],
            level,
            shading="nearest",
            cmap="magma",
            vmin=-35,
            vmax=0,
            rasterized=True,
        )
        ax.set(
            xlim=(-20, 140),
            ylim=(0, 250),
            xlabel="扫描方向 x（cm）",
            title=title,
            aspect="equal",
        )
    axes[0].set_ylabel("纵深 y（cm）")
    fig.colorbar(
        im,
        ax=axes[:2],
        location="bottom",
        label="相对同一幅度参考（dB）",
        shrink=0.83,
        aspect=36,
    )
    ax = axes[2]
    for index in range(1, 9):
        rs = {
            r["method"]: float(r["rear_rival_db"])
            for r in data
            if int(r["row"]) == index and r["split"] == "holdout"
        }
        ax.plot([rs["released"], rs["half_DAX"]], [index, index], color="#99a2a6", lw=2)
        ax.scatter(
            rs["released"],
            index,
            color="#878e96",
            s=26,
            label="原版" if index == 1 else None,
        )
        ax.scatter(
            rs["half_DAX"],
            index,
            color="#146b62",
            s=29,
            label="半强度" if index == 1 else None,
        )
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    ax.set(
        yticks=range(1, 9),
        ylim=(8.7, 0.3),
        xlim=(2.5, 16),
        xlabel="后墙对最强竞争峰（dB）",
        ylabel="接收天线行号",
        title="同一批 11 个留出阵位",
    )
    ax.grid(axis="x", alpha=0.2)
    fig.savefig(OUT / "二维增强实测.png", dpi=165)
    plt.close(fig)


def late():
    r = [v for v in rows("三维波形预测.csv") if v["train_static"] == "1"]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10.6, 4),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.1, 1.35]},
    )
    models = [
        "plane",
        "plane+delayed_pillar",
        "plane+folded",
        "plane+point",
        "plane+folded+point",
    ]
    names = [
        "平面",
        "平面＋固定延时柱",
        "平面＋等权折返",
        "平面＋局部点",
        "平面＋折返＋局部点",
    ]
    ax = axes[0]
    vals = [
        float(
            next(
                v["relative_mse"]
                for v in r
                if v["model"] == k and v["input"] == "real" and v["group"] == "all"
            )
        )
        for k in models
    ]
    ax.barh(
        np.arange(len(vals)),
        vals,
        color=["#9ea6aa", "#9ea6aa", "#b37748", "#246c89", "#187666"],
    )
    for i, value in enumerate(vals):
        ax.text(value + 0.008, i, f"{value:.3f}", va="center")
    ax.set(
        yticks=np.arange(len(vals)),
        yticklabels=names,
        xlim=(0, 0.71),
        ylim=(4.7, -0.7),
        xlabel="归一化均方误差（越低越好）",
        title="9 个留出阵位的复波形预测",
    )
    ax = axes[1]
    for k, label, color in [
        ("plane+folded", "等权折返", "#b37748"),
        ("plane+point", "局部点", "#246c89"),
    ]:
        v = [
            x
            for x in r
            if x["input"] == "real"
            and x["model"] == k
            and x["group"].startswith("station_")
        ]
        ax.plot(
            [int(x["group"].split("_")[1]) for x in v],
            [float(x["relative_mse"]) for x in v],
            marker="o",
            ms=4,
            color=color,
            label=label,
        )
    ax.legend(frameon=False)
    ax.set(
        xlabel="留出阵位编号",
        ylabel="归一化均方误差",
        title="相同参数量，逐阵位比较",
        xticks=range(3, 28, 3),
    )
    ax.grid(alpha=0.2)
    fig.savefig(OUT / "三维晚到回波预测.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    walls()
    late()
