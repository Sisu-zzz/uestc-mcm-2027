"""读取定稿的测距和成像结果，绘制总框架中的三个输出缩图。"""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
RESULTS = ROOT / "A题实跑"
DEST = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "框架图素材"
DEST.mkdir(parents=True, exist_ok=True)
BLUE, RUST = "#27577c", "#a25035"
plt.rcParams.update({"font.family": ["Arial"], "font.size": 7, "axes.linewidth": .5,
                     "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42})


def distance():
    with (RESULTS / "问题一/结果/改进验证/held_out_ranges.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 20
    fig = plt.figure(figsize=(1.24, .76))
    ax = fig.add_axes([.18, .18, .76, .78])
    ax.plot([42, 125], [42, 125], ls="--", lw=.6, color="#a6adb4")
    for mat, color, mark in (("wall", BLUE, "o"), ("plate", RUST, "^")):
        records = [r for r in rows if r["material"] == mat]
        assert len(records) == 10
        ax.scatter([float(r["label_cm"]) for r in records],
                   [float(r["estimated_cm"]) for r in records], c=color, s=7.0, marker=mark, linewidth=0)
    ax.set(xlim=(42,125),ylim=(42,125),xticks=[50,100],yticks=[50,100])
    ax.tick_params(labelsize=5.5,length=1.5,pad=1)
    ax.spines[["top","right"]].set_visible(False)
    fig.savefig(DEST/"range.pdf",facecolor="white")
    plt.close(fig)


def intensity():
    inputs = [("wall", RESULTS/"墙体与晚到回波复核/结果/二维主行成像.npz", "holdout_half_DAX", -35),
              ("metal", RESULTS/"问题三/结果/metal_primary.npz", "holdout_soft", -30)]
    for scene, path, key, floor in inputs:
        with np.load(path) as d:
            image = d[key]
            if scene == "metal":
                image = image.max(axis=2)
            x, y = d["x"], d["y"]
            fig = plt.figure(figsize=(1.19,.68))
            ax = fig.add_axes([.009,.009,.982,.982])
            db = 20*np.log10(np.maximum(np.abs(image)/np.abs(image).max(),1e-12))
            ax.pcolormesh(x,y,db.T,shading="nearest",vmin=floor,vmax=0,cmap="cividis",rasterized=True)
            ax.set(xlim=(x[0],x[-1]),ylim=(y[0],y[-1]))
            ax.set_axis_off()
            fig.savefig(DEST/f"{scene}.pdf",dpi=300,facecolor="white")
            plt.close(fig)


if __name__ == "__main__":
    distance()
    intensity()
