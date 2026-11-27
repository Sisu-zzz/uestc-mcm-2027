from pathlib import Path
import argparse
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def read(folder, name):
    with (folder / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def draw(folder):
    plt.rcParams.update({"font.family": "DejaVu Sans",
                         "axes.unicode_minus": False, "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios":[1.57, 1]}, layout="constrained")
    items = read(folder, "剖面预测比较.csv")
    vals = {r["method"]: r for r in items}
    series = [("Held-out image", "ray_majority", "observed_gap_cm", "#252d38"),
              ("Bistatic rays", "ray_majority", "predicted_gap_cm", "#207e82"),
              ("Front-edge footprint", "footprint_front_edge", "predicted_gap_cm", "#8c5e35"),
              ("Training image", "copy_train_support", "predicted_gap_cm", "#8995a0")]
    for idx, (_, method, field, color) in enumerate(series):
        start, end = [int(q) for q in vals[method][field].split("..")]
        ax.barh(idx,end-start,left=start,color=color,height=0.27)
        ax.text(start-2,idx,str(start),ha="right",va="center",color=color)
        ax.text(end+2,idx,str(end),ha="left",va="center",color=color)
    ax.set_yticks(range(len(series)), [s[0] for s in series])
    ax.invert_yaxis()
    ax.set(xlim=(-20,140),xticks=[-20,0,25,50,75,100,125,140],xlabel="Rear-wall position, x (cm)")
    ax.set_title("(a) Lateral extent of the rear-wall gap",loc="left")
    ax.grid(axis="x",alpha=0.15)
    points = [r for r in read(folder,"同阵位对照.csv") if r["geometry"] == "nominal" and r["split"] == "holdout"]
    for i, (row, color) in enumerate([("2","#207e82"),("6","#a45c31")]):
        rows = [r for r in points if r["row"]==row]
        y = [float(r["contrast_diff_db"]) for r in rows]
        loc = np.arange(len(y)) + (i-.5)*.3
        bx.bar(loc, y, width=.27, color=color,label=f"Row {row}")
    bx.axhline(0,color="#333",linewidth=.8)
    bx.set(xticks=range(4),xticklabels=["5","20","110","125"],xlabel="Transmitter position, x (cm)",ylabel="Clear minus blocked contrast (dB)",ylim=(-3,16))
    bx.set_title("(b) Within-station receiver contrast",loc="left")
    bx.legend(frameon=False,loc="upper left")
    bx.grid(axis="y",alpha=.15)
    fig.savefig(folder/"前墙预测与实测.png",dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=HERE)
    draw(parser.parse_args().out)
