"""Static scientific figures on a common amplitude scale."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def style():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update(
        {
            "font.family": next(
                (
                    s
                    for s in [
                        "Arial Unicode MS",
                        "PingFang SC",
                        "Microsoft YaHei",
                        "Noto Sans CJK SC",
                    ]
                    if s in fonts
                ),
                "sans-serif",
            ),
            "axes.unicode_minus": False,
            "font.size": 10,
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 170,
        }
    )


def draw(out):
    style()
    s = json.loads((out / "summary.json").read_text())
    d = np.load(out / "sections.npz")
    x = d["x"]
    y = d["y"]
    cf = "#117467"
    blue = "#365c89"
    rust = "#ad5a37"
    panels = [
        ("all_before", "校准与相干叠加"),
        ("all_gain_only", "仅加距离增益"),
        ("all_after", "距离增益与窄孔径相干加权"),
    ]
    ref = max(d[k].max() for k, _ in panels)
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 5.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.07, right=0.91, top=0.92, bottom=0.15, wspace=0.16)
    for ax, (key, label) in zip(axes, panels):
        im = ax.pcolormesh(
            x,
            y,
            20 * np.log10(np.maximum(d[key].T / ref, 1e-10)),
            shading="nearest",
            cmap="magma",
            vmin=-35,
            vmax=0,
        )
        ax.set(
            xlabel="扫描方向 x（cm）",
            xlim=(-20, 140),
            ylim=(0, 250),
            aspect="equal",
            title=label,
        )
    axes[0].set_ylabel("纵深 y（cm）")
    fig.colorbar(im, ax=axes, label="相对公共幅度参考（dB）", shrink=0.82)
    fig.savefig(out / "同色标增益对照.png", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    support = records(out / "spatial_support.csv")
    fig, axs = plt.subplots(
        1,
        2,
        figsize=(10.6, 5.4),
        layout="constrained",
        gridspec_kw={"width_ratios": [0.98, 1.45]},
    )
    val = d["holdout_after"]
    axs[0].pcolormesh(
        x,
        y,
        20 * np.log10(np.maximum(val.T / ref, 1e-10)),
        shading="nearest",
        cmap="magma",
        vmin=-35,
        vmax=0,
    )
    for label, key, col in [("A", "front", "#7de7c5"), ("B", "rear", "#75cdff")]:
        v = np.array(
            [
                int(r["supported"])
                for r in support
                if r["row"] == "2" and r["split"] == "holdout" and r["wall"] == label
            ],
            bool,
        )
        yy = s[key]["y_at_60_cm"] + s[key]["slope"] * (x - 60)
        axs[0].plot(
            x, np.where(v, yy, np.nan), color=col, lw=2, label=label + " 有回波支持"
        )
    axs[0].set(
        xlim=(-20, 140),
        ylim=(0, 250),
        xlabel="扫描方向 x（cm）",
        ylabel="纵深 y（cm）",
        title="11 个留出阵位独立成像",
        aspect="equal",
    )
    axs[0].legend(framealpha=0.8, fontsize=8, loc="upper right")
    for k, c, label in [
        ("holdout_before", blue, "无增益"),
        ("holdout_gain_only", rust, "仅距离增益"),
        ("holdout_after", cf, "距离增益与窄孔径相干加权"),
    ]:
        v = d[k].mean(axis=0)
        axs[1].plot(
            y, 20 * np.log10(np.maximum(v / ref, 1e-10)), c=c, label=label, lw=1.6
        )
    for k, n in [("front", "A"), ("rear", "B")]:
        v = s[k]["y_at_60_cm"]
        axs[1].axvline(v, color="#708480", ls=":", lw=0.8)
        axs[1].text(v + 2, -49, n, fontsize=11)
    axs[1].set(
        xlim=(10, 245),
        ylim=(-52, -1),
        xlabel="纵深 y（cm）",
        ylabel="横向平均幅度 / 公共参考（dB）",
        title="留出剖面的深度响应",
    )
    axs[1].grid(axis="y", alpha=0.15)
    axs[1].legend(frameon=False, fontsize=9)
    fig.savefig(out / "留出阵位与深度响应.png")
    plt.close(fig)
    d.close()
    traces = records(out / "plane_scan_support.csv")
    fig, axs = plt.subplots(
        1,
        2,
        figsize=(10.2, 5.05),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.45]},
    )
    for label, key, clr in [("A", "front", cf), ("B", "rear", blue)]:
        mask = np.array(
            [
                int(r["supported"])
                for r in support
                if r["row"] == "2" and r["split"] == "holdout" and r["wall"] == label
            ],
            bool,
        )
        yy = s[key]["y_at_60_cm"] + s[key]["slope"] * (x - 60)
        axs[0].plot(
            x,
            np.where(mask, yy, np.nan),
            lw=3,
            color=clr,
            label=label + " 留出回波支持区",
        )
    axs[0].plot([25, 106], [37, 56], "k--", lw=0.9, label="题面图 5 前表面")
    axs[0].plot([-20, 140], [200, 200], "k--", lw=0.9)
    axs[0].set(
        xlim=(-20, 140),
        ylim=(0, 250),
        aspect="equal",
        xlabel="扫描方向 x（cm）",
        ylabel="纵深 y（cm）",
        title="回波定位与题面参照",
    )
    axs[0].legend(frameon=False, fontsize=8, loc="upper right")
    ref = max(float(r["amplitude"]) for r in traces)
    for k, lab, clr in [
        ("front", "前墙 A", cf),
        ("rear", "后墙 B", blue),
        ("far_competitor", "约 165 cm 的竞争反射", rust),
    ]:
        arr = [r for r in traces if r["candidate"] == k]
        pos = np.array([float(r["x_cm"]) for r in arr])
        v = 20 * np.log10(np.maximum([float(r["amplitude"]) / ref for r in arr], 1e-10))
        axs[1].plot(pos, v, color=clr, label=lab, lw=1.6)
        mask = np.array([r["split"] == "holdout" for r in arr])
        axs[1].scatter(pos[mask], v[mask], s=20, color=clr)
    axs[1].set(
        xlim=(-20, 140),
        xlabel="发射天线所在阵位 x（cm）",
        ylabel="相对全图公共峰值（dB）",
        title="同一候选墙面在各阵位的反射强度",
    )
    axs[1].legend(frameon=False, fontsize=9)
    axs[1].grid(axis="y", alpha=0.18)
    fig.savefig(out / "墙位与阵位证据.png")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    draw(p.parse_args().out)
