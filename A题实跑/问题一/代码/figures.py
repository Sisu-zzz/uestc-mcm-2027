"""Regenerate the Q1 comparison figures and the primary group-level result table."""

import argparse
import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from evaluate import write_csv


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def setup():
    available = {f.name for f in font_manager.fontManager.ttflist}
    candidates = ["Arial Unicode MS", "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", "SimHei"]
    plt.rcParams.update(
        {
            "font.family": next((f for f in candidates if f in available), "sans-serif"),
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.unicode_minus": False,
            "axes.titlesize": 13,
            "axes.titlelocation": "left",
            "figure.facecolor": "#fbfcfb",
            "axes.facecolor": "#fbfcfb",
            "savefig.dpi": 170,
        }
    )


def db(v):
    return 20 * np.log10(np.maximum(abs(v), 1e-10))


def charts(out, base):
    setup()
    teal, blue, grey = "#117367", "#315c8c", "#86969a"
    pred = read(out / "fold_predictions.csv")
    test = [r for r in pred if r["split"] == "odd_to_even"]
    legacy = {
        ("wall" if r["material"] == "墙体数据" else "plate", int(r["group"])): float(r["equalized_cm"])
        for r in read(base)
    }
    packets = read(out / "packet_repeatability.csv")
    scores = read(out / "benchmark.csv")
    rows = []
    for r in (v for v in test if v["method"] == "qips_phase"):
        mat, g = r["material"], int(r["group"])
        p = {
            v["method"]: float(v["predicted_cm"])
            for v in test
            if v["material"] == mat and int(v["group"]) == g
        }
        per = [
            float(v["qips_phase_cm"]) for v in packets if v["material"] == mat and int(v["group"]) == g
        ]
        rows.append(
            dict(
                material=mat,
                group=g,
                label_cm=float(r["truth_cm"]),
                estimated_cm=p["qips_phase"],
                signed_error_cm=float(r["error_cm"]),
                abs_error_cm=abs(float(r["error_cm"])),
                joint_phase_cm=p["carrier"],
                legacy_cm=legacy[mat, g],
                n_packets=len(per),
                packet_span_cm=np.ptp(per),
            )
        )
    write_csv(out / "held_out_ranges.csv", rows)
    fig, ax = plt.subplots(
        1, 2, figsize=(12.8, 5.3), gridspec_kw={"width_ratios": [1.05, 1.27]}, layout="constrained"
    )
    labels = ["上一版", "三点插值", "QIPS 幅度插值", "双频段相位", "全阵列联合相位", "逐通道 QIPS + 相位"]
    keys = ["quadratic", "upstream_qips", "two_band", "carrier", "qips_phase"]
    vals = [np.mean([abs(r["legacy_cm"] - r["label_cm"]) for r in rows])] + [
        next(
            float(v["mae_cm"])
            for v in scores
            if v["split"] == "odd_to_even" and v["material"] == "all" and v["method"] == k
        )
        for k in keys
    ]
    ax[0].barh(labels, vals, color=[grey, grey, grey, blue, blue, teal], height=0.59)
    ax[0].invert_yaxis()
    for i, a in enumerate(vals):
        ax[0].text(a + 0.014, i, f"{a:.3f}", va="center")
    ax[0].set(xlim=(0, max(vals) * 1.24), xlabel="平均绝对误差（cm）", title="同一批 20 组测距数据")
    ix = np.arange(len(rows))
    for i, r in enumerate(rows):
        e = r["signed_error_cm"]
        old = r["legacy_cm"] - r["label_cm"]
        ax[1].plot([i, i], [e, old], color="#c7d0ce", lw=1, zorder=1)
        ax[1].scatter(i, old, marker="x", s=31, color=grey, label="上一版" if i == 0 else None)
        ax[1].scatter(
            i,
            e,
            s=35,
            color=teal if r["material"] == "wall" else blue,
            marker="o" if i < 10 else "s",
            label="墙体" if i == 0 else "金属板" if i == 10 else None,
            zorder=3,
        )
    ax[1].axhspan(-1, 1, color=teal, alpha=0.055, zorder=0)
    ax[1].axhline(0, color="#879593", lw=0.9)
    ax[1].axvline(9.5, color="#b6c2bf", lw=1)
    ax[1].set(
        xticks=ix,
        xticklabels=[str(r["group"]) for r in rows],
        xlabel="采集组编号（左半为墙体，右半为金属板）",
        ylabel="预测距离减标注距离（cm）",
        title="每组误差与上一版的变化",
    )
    ax[1].tick_params(axis="x", labelsize=8)
    ax[1].legend(frameon=False, ncols=3, loc="lower left", fontsize=10)
    fig.savefig(out / "测距对照.png")
    plt.close(fig)

    diagnostic_charts(out)


def diagnostic_charts(out):
    setup()
    teal, blue, orange, grey = "#117367", "#315c8c", "#b55e37", "#86969a"
    with np.load(out / "representative.npz") as f:
        d = dict(f)
    band = d["band"]
    u = d["u"]
    rf = (4 - d["frequencies"][band])[::-1]
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.3), layout="constrained")
    for row, key in enumerate(["before_spectra", "after_spectra"]):
        spectra = d[key]
        selected = np.where(band, spectra, 0)
        time = np.fft.ifft(selected)
        norm = max(abs(time[0]))
        freq_norm = max(abs(spectra[0, band]))
        for i, (tag, c) in enumerate(zip(["参考 R4-E5", "R3-E2", "R8-E1"], [grey, teal, orange])):
            axs[row, 0].plot(0.25 * u, time[i].real / norm, color=c, label=tag, lw=1.5)
            axs[row, 1].plot(rf, db(spectra[i, band][::-1] / freq_norm), color=c, lw=1.5)
            ratio = spectra[i, band] / spectra[0, band]
            phase = np.angle(ratio[::-1], deg=True)
            # Preserve wrapped phase without drawing vertical lines across the branch cut.
            phase[1:] = np.where(abs(np.diff(phase)) > 180, np.nan, phase[1:])
            axs[row, 2].plot(rf, phase, color=c, lw=1.4)
        label = "校正前" if row == 0 else "校正后"
        axs[row, 0].set(
            xlim=(-3, 4),
            ylim=(-1.5, 1.5),
            xlabel="扣除几何延迟后的时间（ns）",
            ylabel="相对参考峰值",
            title=label + " · 时域实部",
        )
        axs[row, 1].set(
            ylim=(-36, 10), xlabel="射频（GHz）", ylabel="相对幅度（dB）", title=label + " · 幅度谱"
        )
        axs[row, 2].set(
            ylim=(-185, 185), xlabel="射频（GHz）", ylabel="相对参考通道（度）", title=label + " · 相位差"
        )
        for col in (1, 2):
            axs[row, col].axvspan(2.55, 3.45, color=teal, alpha=0.048)
    axs[0, 0].legend(frameon=False, fontsize=9)
    fig.savefig(out / "校准波形与频谱.png")
    plt.close(fig)

    sup = read(out / "suppression_validation.csv")
    ix = np.arange(len(sup))
    fig, axs = plt.subplots(1, 2, figsize=(12.8, 4.85), layout="constrained")
    a, b = abs(d["with_direct"][0]), abs(d["after_subtraction"][0])
    axs[0].plot(0.25 * u, db(a / a.max()), color=orange, label="减背景前")
    axs[0].plot(0.25 * u, db(b / a.max()), color=teal, label="减背景后")
    gate = 0.25 * u[d["gate"][0]]
    axs[0].axvspan(-0.75, 0.75, color=grey, alpha=0.15, label="直达窗")
    axs[0].axvspan(gate.min(), gate.max(), color=teal, alpha=0.12, label="前表面回波窗")
    axs[0].set(
        xlim=(-3, 12),
        ylim=(-66, 4),
        xlabel="相对空场直达峰的时间（ns）",
        ylabel="相对直达峰幅度（dB）",
        title="金属板 data2 · 参考通道",
    )
    axs[0].legend(frameon=False, fontsize=9, ncols=2)
    axs[1].plot(ix, [float(v["direct_db"]) for v in sup], "o-", color=blue, label="直达窗")
    axs[1].plot(ix, [float(v["echo_gate_db"]) for v in sup], "s-", color=teal, label="前表面回波窗")
    axs[1].axvline(9.5, color=grey, lw=0.8)
    axs[1].set(
        xticks=ix,
        xticklabels=[r["group"] for r in sup],
        ylabel="处理后 / 处理前（dB）",
        xlabel="采集组编号（左半为墙体，右半为金属板）",
        title="20 组实测的两处能量变化",
    )
    axs[1].tick_params(axis="x", labelsize=8)
    axs[1].legend(frameon=False)
    fig.savefig(out / "直达与反射.png")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument(
        "--legacy", type=Path, default=Path(__file__).resolve().parents[1] / "参考/上一版逐组测距.csv"
    )
    a = p.parse_args()
    charts(a.out, a.legacy)
