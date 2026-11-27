"""从题面图 1 与校准通道清单重建阵面图，坐标单位为 cm。"""
import csv
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from PIL import Image

PAPER = Path(__file__).resolve().parents[1]
PROJECT = PAPER.parents[1]
FIGURE = PAPER / "图版/array_geometry.pdf"
DELAYS = PROJECT / "A题实跑/问题一/结果/改进验证/channel_delays.csv"
TEAL, INK, GRAY, COPPER = "#176f75", "#1c343e", "#667b80", "#ac5834"


def official_photo():
    problem, = (PROJECT / "竞赛题目").glob("A 题*/*.pdf")
    with TemporaryDirectory() as temp:
        prefix = Path(temp) / "image"
        subprocess.run(["pdfimages", "-png", "-f", "3", "-l", "3",
                        str(problem), str(prefix)], check=True)
        image, = prefix.parent.glob("image-*.png")
        with Image.open(image) as im:
            return im.convert("RGB")


def center(row, column):
    # 第 4 行第 8 列发射点处为局部横向原点。列号向右增加，扫描方向向左。
    return (8 - column) * 3.5, 75.5 - (row - 1) * 7


def draw():
    with DELAYS.open(encoding="utf-8-sig") as stream:
        receivers = [(int(r["row"]), int(r["array_column"])) for r in csv.DictReader(stream)]
    tx, reference = (4, 8), (4, 10)
    layout = {(r, c) for r in range(1, 9) for c in range(1, 17) if (r-c) % 2 == 0}
    assert len(receivers) == 63 and set(receivers) == layout - {tx} and reference in receivers

    plt.rcParams.update({"font.family": ["PingFang SC", "DejaVu Sans"], "pdf.fonttype": 42,
                         "font.size": 8, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": GRAY, "ytick.color": GRAY, "axes.unicode_minus": False})
    fig = plt.figure(figsize=(7.30, 2.60), facecolor="white")
    for x, letter, title in [(.025, "A", "实验阵列"), (.403, "B", "阵元中心与接收行")]:
        fig.text(x, .933, letter, color=COPPER, size=11.6, weight="bold")
        fig.text(x + .027, .934, title, color=INK, size=10.3, weight="semibold")
    photo = fig.add_axes([.017, .038, .350, .845]); photo.set_axis_off()
    photo.imshow(official_photo(), interpolation="lanczos")

    ax = fig.add_axes([.425, .185, .319, .687])
    ax.set(xlim=(28, -31.5), ylim=(23.0, 79.0), aspect="equal")
    ax.axhspan(66.15, 70.85, color="#deefed", lw=0)
    for row in range(1, 9):
        coords = [center(r, c) for r, c in receivers if r == row and (r, c) != reference]
        ax.scatter(*zip(*coords), s=17 if row == 2 else 13,
                   marker="o", color=TEAL if row == 2 else "#879999", lw=0, zorder=3)
    ax.scatter(*center(*tx), s=43, marker="D", color=COPPER, lw=.45, ec="white", zorder=4)
    ax.scatter(*center(*reference), s=37, marker="s", color="white", lw=1.35, ec=INK, zorder=4)
    ax.set_yticks([26.5, 54.5, 68.5, 75.5])
    ax.set_xticks([21, 0, -14, -28])
    ax.set_ylabel("高度 $z$（cm）", labelpad=1.6, fontsize=7.5)
    ax.set_xlabel("相对发射点的 $x$（cm）", labelpad=1.1, fontsize=7.5)
    ax.tick_params(length=2.2, width=.65, labelsize=6.8, pad=2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#aab5b5"); ax.spines[side].set_linewidth(.65)

    legend = fig.add_axes([.758, .098, .235, .770]); legend.set_axis_off()
    legend.set(xlim=(0, 1), ylim=(0, 1))
    entries = [
        (.88, "o", TEAL, TEAL, "第 2 接收行", "8 路用于墙面剖面"),
        (.64, "D", COPPER, COPPER, "发射天线", "第 4 行 · 第 8 列"),
        (.40, "s", "white", INK, "校准参考天线", "第 4 行 · 第 10 列\n该行第 5 个阵元"),
    ]
    for y, marker, fill, edge, title, note in entries:
        legend.scatter(.055, y, s=29, marker=marker, fc=fill, ec=edge, lw=1)
        legend.text(.16, y, title, size=8, weight="semibold", va="center")
        legend.text(.16, y-.064, note, size=6.9, color=GRAY, va="top", linespacing=1.38)
    legend.add_patch(FancyArrowPatch((.44, .07), (.02, .07), arrowstyle="-|>",
                                     mutation_scale=9, lw=1.0, color=TEAL))
    legend.text(.48, .07, "扫描 $+x$", color=TEAL, size=7.3, va="center")
    fig.savefig(FIGURE, facecolor="white", dpi=320)
    plt.close(fig)


if __name__ == "__main__":
    draw()
