"""Result figures for the static classroom scans."""

import csv
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D


def draw(out):
    fam = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update(
        {
            "font.family": next(
                (
                    f
                    for f in [
                        "Arial Unicode MS",
                        "PingFang SC",
                        "Microsoft YaHei",
                        "Noto Sans CJK SC",
                    ]
                    if f in fam
                ),
                "sans-serif",
            ),
            "font.size": 9.5,
            "axes.unicode_minus": False,
            "axes.titlelocation": "left",
            "savefig.dpi": 170,
        }
    )
    teal = "#167B77"
    blue = "#386596"
    orange = "#BA653D"
    gray = "#626776"
    wall = json.loads((out / "wall_model.json").read_text())
    support = np.load(out / "wall_support.npz")
    x, z = support["x"], support["z"]
    fig = plt.figure(figsize=(11.4, 5.4), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.18, 1])
    ax = fig.add_subplot(gs[:, 0], projection="3d")
    for n, key, col in [(0, "A", teal), (1, "B", blue)]:
        inds = np.where(support[key + "_agreement"])
        xx = x[inds[0]]
        zz = z[inds[1]]
        b, a, c = wall[key]
        yy = b + a * (xx - 60) + c * (zz - 54.5)
        ax.scatter(xx, yy, zz, s=4.5, color=col, alpha=0.78, depthshade=False)
        h = fig.add_subplot(gs[n, 1])
        m1 = support[key + "_train"]
        m2 = support[key + "_holdout"]
        from matplotlib.colors import ListedColormap

        v = (m1 | m2).astype(int) + (m1 & m2).astype(int)
        h.pcolormesh(
            x,
            z,
            v.T,
            cmap=ListedColormap(["#F5F5F2", "#C7CDCA", col]),
            vmin=0,
            vmax=2,
            shading="nearest",
        )
        h.set(
            xlim=(-20, 140),
            ylim=(20, 80),
            ylabel="高度 z（cm）",
            title="前墙 A" if n == 0 else "后墙 B",
        )
        if n == 1:
            h.set_xlabel("横向 x（cm）")
    ax.set(
        xlim=(-20, 140),
        ylim=(0, 250),
        zlim=(20, 80),
        xlabel="横向 x（cm）",
        ylabel="纵深 y（cm）",
        zlabel="高度 z（cm）",
        title="两组阵位共同支持的墙面",
    )
    ax.view_init(elev=24, azim=-59)
    ax.set_box_aspect((1.6, 2.5, 0.70))
    fig.suptitle(
        "墙体三维重建    深色为建模与留出阵位均可见的区域，灰色为仅一组可见",
        fontsize=12,
    )
    fig.savefig(out / "墙体三维重建.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    d = np.load(out / "metal_primary.npz")
    x, y, z = [d[k] for k in "xyz"]
    co = json.loads((out / "metal_coordinates.json").read_text())
    pp = [np.array(co[k]["all"]) for k in ("near", "middle", "late")]
    tags = ["金属铲", "金属柱", "待归属反射"]
    cols = [orange, teal, gray]
    im = d["all_soft"]
    db = 20 * np.log10(np.maximum(im / im.max(), 1e-10))
    fig = plt.figure(figsize=(12.6, 5.25), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.16, 0.83, 1.06])
    ax = fig.add_subplot(gs[0], projection="3d")
    ij = np.where(db >= -12)
    ax.scatter(
        x[ij[0]],
        y[ij[1]],
        z[ij[2]],
        c=db[ij],
        cmap="viridis",
        s=3,
        alpha=0.40,
        depthshade=False,
        vmin=-12,
        vmax=0,
    )
    ax.set(
        xlim=(0, 130),
        ylim=(0, 250),
        zlim=(20, 80),
        xlabel="x（cm）",
        ylabel="y（cm）",
        zlabel="z（cm）",
        title="全阵位三维反射（−12 dB 以上）",
    )
    ax.view_init(elev=23, azim=-60)
    ax.set_box_aspect((1.3, 2.5, 0.7))
    h = fig.add_subplot(gs[1])
    hold = d["holdout_soft"]
    proj = 20 * np.log10(np.maximum(hold.max(axis=2) / hold.max(), 1e-10))
    h.pcolormesh(x, y, proj.T, shading="nearest", cmap="magma", vmin=-27, vmax=0)
    h.set(
        xlim=(0, 130),
        ylim=(0, 250),
        xlabel="横向 x（cm）",
        ylabel="纵深 y（cm）",
        aspect="equal",
        title="留出 9 个阵位的俯视投影",
    )
    for label, p, clr, offset in zip(tags, pp, cols, [(-43, 14), (9, -15), (8, 12)]):
        ax.scatter(*p, s=25, c=clr)
        h.plot(*p[:2], marker="o", mfc="none", mec="white", ms=7)
        h.annotate(
            label,
            xy=p[:2],
            xytext=offset,
            textcoords="offset points",
            color="white",
            fontsize=8.5,
        )
    ax = fig.add_subplot(gs[2])
    with (out / "metal_vertical_psf.csv").open(encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    for k, label, col in zip(("near", "middle", "late"), tags, cols):
        rr = [r for r in rows if r["candidate"] == k]
        zz = [float(r["z_cm"]) for r in rr]
        ax.plot(
            zz, [float(r["measured_db"]) for r in rr], color=col, label=label, lw=1.7
        )
        ax.plot(zz, [float(r["ideal_point_db"]) for r in rr], color=col, ls=":", lw=1.1)
    ax.axhline(-3, color="#888888", lw=0.8, ls="--")
    ax.set(
        xlim=(20, 80),
        ylim=(-18, 1),
        xlabel="高度 z（cm）",
        ylabel="相对各曲线峰值（dB）",
        title="垂直响应与理想点响应",
    )
    ax.grid(axis="y", alpha=0.2)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles + [Line2D([0], [0], color="#555555", ls=":")],
        labels + ["理想点响应"],
        frameon=False,
        fontsize=8,
    )
    fig.savefig(out / "金属场景三维重建.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    s = np.load(out / "walls_primary.npz")
    x, y, z = [s[k] for k in "xyz"]
    gain = np.clip((np.maximum(y, 42) / 42) ** 0.595050873528954, 1, 10**0.6)
    im = s["holdout_soft"] * gain[None, :, None]
    ref = im.max()
    fig, axs = plt.subplots(1, 3, figsize=(9.8, 4.6), sharey=True, layout="constrained")
    for h, height in zip(axs, [35, 55, 75]):
        k = np.argmin(abs(z - height))
        v = 20 * np.log10(np.maximum(im[:, :, k].T / ref, 1e-10))
        obj = h.pcolormesh(x, y, v, shading="nearest", cmap="magma", vmin=-32, vmax=0)
        h.set(
            xlim=(-20, 140),
            ylim=(0, 250),
            aspect="equal",
            title=f"z = {height} cm",
            xlabel="横向 x（cm）",
        )
    axs[0].set_ylabel("纵深 y（cm）")
    fig.colorbar(obj, ax=axs.tolist(), shrink=0.8, label="相对三维体公共峰值（dB）")
    fig.suptitle("墙体留出阵位的三个水平切片", fontsize=13)
    fig.savefig(out / "墙体分高切片.png", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
