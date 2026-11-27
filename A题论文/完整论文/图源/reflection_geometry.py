"""平面与局部散射点的几何示意。距离使用任意单位。"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": ["PingFang SC", "DejaVu Sans"],
                     "pdf.fonttype": 42, "mathtext.fontset": "stix"})
teal, rust, ink, grey = "#176c75", "#ae5433", "#253d45", "#a9b5b5"
fig, (plane, point) = plt.subplots(1, 2, figsize=(7.3, 2.63))
fig.subplots_adjust(left=.045, right=.98, bottom=.085, top=.85, wspace=.22)
for ax, title in zip((plane, point), ("(a)  平面反射：用镜像展开路程", "(b)  局部散射：在相同位置聚焦")):
    ax.set_title(title, loc="left", size=11, weight="bold", color=ink)
    ax.set(xlim=(-2.95, 3.0), ylim=(-.55, 4.25))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.plot([-2.5, 2.6], [0, 0], lw=1.1, color=grey)

plane.fill_between([-2.6, 2.6], 2, 2.16, color="#eadbcf")
plane.plot([-2.6, 2.6], [2, 2], lw=1.4, color=rust)
plane.plot([-1.75, 0, 1.75], [0, 2, 0], color=teal, lw=2)
plane.plot([0, 1.75], [2, 4], ls="--", lw=1.6, color=teal)
plane.plot([1.75, 1.75], [0, 4], ls=":", lw=1.1, color=grey)
plane.scatter([-1.75, 1.75, 0], [0, 0, 2], s=[24, 24, 25], color=[ink, ink, rust], zorder=4)
plane.scatter([1.75], [4], s=27, facecolors="white", edgecolors=teal, zorder=4)
plane.text(-2.05, -.43, "$T$", size=12); plane.text(1.6, -.43, "$R$", size=12)
plane.text(1.97, 3.81, "$R'$", size=12)
plane.text(-2.52, 2.25, "反射面", size=8.6, color=rust)
plane.annotate("", xy=(-2.25, 1.95), xytext=(-2.25, .05),
               arrowprops=dict(arrowstyle="<->", color=ink, lw=.85))
plane.text(-2.62, .88, "$d$", size=12, color=ink)

target = (.15, 3.35)
for left, right, col, fmt, dy, label in [(-2.25, -.80, teal, "-", -.43, "阵位 1"),
                                          (.65, 2.15, rust, "--", -.43, "阵位 2")]:
    point.plot([left, target[0], right], [0, target[1], 0], color=col, ls=fmt, lw=1.65)
    point.scatter([left], [0], s=31, marker="^", c=col, zorder=4)
    point.scatter([right], [0], s=25, marker="o", facecolor="white", edgecolor=col, zorder=4)
    point.text((left + right)/2, dy, label, ha="center", color=col, size=9)
point.scatter(*target, s=41, marker="o", c=ink, zorder=4)
point.text(.36, 3.43, "$P$", color=ink, size=12)
point.text(-2.25, 3.86, "▲ 发射    ○ 接收", color=ink, size=8.5)
fig.savefig(Path(__file__).resolve().parents[1]/"图版"/"reflection_geometry.pdf")
