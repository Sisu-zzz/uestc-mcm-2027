"""从测距模型和一组原始数据重建逐通道垂距，并画出该组的理想反射路径。"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import fft

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
RESULTS = ROOT / "A题实跑/问题一/结果/改进验证"
sys.path.insert(0, str(ROOT / "A题实跑/问题一/代码"))
from capture import RX, SEP, ROW, COL, align_one, chirp_filter, subtract_templates, synchronized
from estimators import BAND, qips_channel_ranges
from refinement import measure_aperture, register_packets, support_weight


def replay():
    folder = next((ROOT / "竞赛题目").glob("A*/附件/附件2-测距数据/金属板数据/data2-*"))
    _, packets, _ = synchronized(folder)
    filt = chirp_filter(1)
    with np.load(RESULTS / "calibration_model.npz") as model:
        aligned = np.stack(
            [align_one(packet, filt, model["anchor"], model["registration_centers"].reshape(8, 8))
             for packet in packets]
        )
        aligned, _ = register_packets(aligned, model["fractional_reference"])
        echoes, _ = subtract_templates(aligned, model["empty_templates"], "gated")
        trace = echoes.mean(axis=0)
        spectrum = fft.fft(trace) * model["window_equalizer"] * model["plate_template"].conj()
        spectrum[:, ~BAND] = 0
        envelope, refined = qips_channel_ranges(spectrum[RX])
        model_parts = (model["offset_samples"], model["response"], model["window_equalizer"],
                       {"plate": model["plate_template"]})
        center, features = measure_aperture(trace, "plate", model_parts)
        estimate = center + support_weight(center, model["plate_span"]) * float(features @ model["aperture_coeff"])
    with (RESULTS / "fold_predictions.csv").open(encoding="utf-8-sig") as f:
        published = next(row for row in csv.DictReader(f)
                         if (row["split"], row["material"], row["group"]) == ("odd_to_even", "plate", "2"))
    np.testing.assert_allclose([np.median(refined), estimate],
                               [float(published["registration_only_cm"]), float(published["improved_cm"])],
                               rtol=0, atol=1e-8)
    with (OUT / "金属板第2组逐通道测距.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["阵列行", "行内阵元序号", "收发间距_cm", "仅包络垂距_cm", "相位细化垂距_cm"])
        for channel, coarse, fine in zip(RX, envelope, refined):
            writer.writerow([ROW[channel] + 1, COL[channel] + 1, f"{SEP[channel]:.6f}",
                             f"{coarse:.6f}", f"{fine:.6f}"])
    print(f"63 路中位数 {center:.6f} cm，修正后 {estimate:.6f} cm。")


def geometry():
    # 示意截面取过发射、接收两点且垂直于目标的平面。仅此演算用题给标称距离。
    distance, spacing = 48.0, float(SEP[56])
    assert spacing == 35.0
    tx, rx = (0, -spacing / 2), (0, spacing / 2)
    point, mirror = (distance, 0), (2 * distance, spacing / 2)
    blue, grey, brown, ink = "#216180", "#75838a", "#9b693d", "#202e35"
    plt.rcParams.update({"font.family": ["PingFang SC", "DejaVu Sans"], "font.size": 11.5})
    fig, ax = plt.subplots(figsize=(7.8, 3.50), layout="constrained")
    ax.axis("off")
    ax.set(xlim=(-25, 109), ylim=(-33, 27), aspect="equal")
    ax.plot([0, 0], [-21.5, 21], color=grey, lw=1.2)
    ax.plot([distance, distance], [-21.5, 21], color=grey, lw=2)
    ax.text(0, 23, "阵列平面", ha="center", color=ink)
    ax.text(distance, 23, "金属板前表面", ha="center", color=ink)
    ax.plot([tx[0], point[0], rx[0]], [tx[1], point[1], rx[1]], color=blue, lw=2.2)
    for start, end in [(tx, point), (point, rx)]:
        a, b = np.array(start), np.array(end)
        ax.annotate("", xy=a + .58 * (b - a), xytext=a + .46 * (b - a),
                    arrowprops={"arrowstyle":"-|>", "color":blue, "lw":1.6})
    ax.plot([point[0], mirror[0]], [point[1], mirror[1]], "--", color=blue, lw=1.5)
    ax.text(74, 6, "展开后的路径", color=blue, ha="center", va="top")
    ax.annotate("", xy=(0, 13), xytext=(0, -12),
                arrowprops={"arrowstyle":"-|>", "color":brown, "lw":2})
    ax.text(2.2, .1, "直达波", color=brown, va="center")
    ax.scatter([tx[0], rx[0], point[0]], [tx[1], rx[1], point[1]], s=24, color=ink, zorder=4)
    ax.scatter(*mirror, s=30, facecolor="white", edgecolor=blue, zorder=4)
    ax.text(-1.5, tx[1], "发射", ha="right", va="center", color=ink)
    ax.text(-1.5, rx[1], "接收", ha="right", va="center", color=ink)
    ax.text(mirror[0], mirror[1]+2.8, "接收点的镜像", ha="center", color=blue)
    ax.text(23, -13, "目标反射", ha="center", color=blue)
    for x in (0, distance):
        ax.plot([x, x], [-24, -28], color=grey, lw=.8)
    ax.annotate("", xy=(0,-26), xytext=(distance,-26),
                arrowprops={"arrowstyle":"<->", "color":grey, "lw":1})
    ax.text(distance/2, -28, "阵面垂距  d = 48 cm", ha="center", va="top", color=ink)
    ax.annotate("", xy=(-14,rx[1]), xytext=(-14,tx[1]),
                arrowprops={"arrowstyle":"<->", "color":grey, "lw":1})
    ax.text(-16, 0, "收发间距\n35 cm", ha="right", va="center", color=ink)
    fig.savefig(OUT / "平板反射与镜像路程.png", dpi=230, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    replay()
    geometry()
