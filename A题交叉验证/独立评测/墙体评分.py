"""Compare a sealed wall-delay prediction with independently extracted holdout echoes."""
import bisect
import csv
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


HERE = Path(__file__).resolve().parent
SEALED = HERE.parent / "墙体独立建模"
C_CM_PER_NS = 29.9792458
KEYS = ("j", "timestamp", "x_cm", "tx_row", "tx_physical_col", "rx_row", "rx_k", "rx_physical_col")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(name, rows):
    with (HERE / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def interpolate(x, training):
    xs = [value[0] for value in training]
    i = bisect.bisect_left(xs, x)
    if i == 0:
        return None, "no_valid_left_neighbor", "", ""
    x0, y0 = training[i - 1]
    if i == len(training):
        return y0, "nearest_valid_train_at_right_endpoint", x0, ""
    x1, y1 = training[i]
    return y0 + (x - x0) / (x1 - x0) * (y1 - y0), "two_valid_neighbors", x0, x1


def compare(obs, predictions, training):
    valid_train = sorted((int(row["x_cm"]), float(row["observed_delay_ns"]))
                         for row in training if row["status"] == "ok")
    baseline = median(value for _, value in valid_train)
    j_set = {str(j) for j in range(3, 34, 3)}
    assert {row["j"] for row in obs} == j_set
    assert {row["j"] for row in predictions} == j_set
    assert {int(row["j"]) for row in training} == set(range(1, 34)) - {int(j) for j in j_set}
    assert len(obs) == len(predictions) == 11 and len(training) == 22
    obs_by_j = {row["j"]: row for row in obs}
    rows = []
    for p in predictions:
        o = obs_by_j[p["j"]]
        assert all(p[name] == o[name] for name in KEYS)
        assert int(p["x_cm"]) == -20 + 5 * (int(p["j"]) - 1)
        assert o["status"] in ("ok", "missing", "ambiguous")
        assert bool(o["observed_delay_ns"]) == (o["status"] == "ok")
        x = int(p["x_cm"])
        obs_delay = float(o["observed_delay_ns"]) if o["status"] == "ok" else None
        plane = float(p["predicted_delay_ns"])
        local, rule, left, right = interpolate(x, valid_train)
        assert float(p["constant_baseline_ns"]) == baseline
        chosen = {"plane": plane, "local": local, "constant": baseline}
        residual = {kind: value - obs_delay if obs_delay is not None and value is not None else ""
                    for kind, value in chosen.items()}
        rows.append(dict(
            **{name: p[name] for name in KEYS},
            status=o["status"], observed_delay_ns=obs_delay, detector_candidate_ns=o["candidate_ns"],
            detector_amplitude=o["amplitude"], wide_strongest_ns=o["wide_strongest_ns"],
            inside_train_sensor_span=p["inside_train_sensor_span"],
            plane_delay_ns=plane, plane_residual_ns=residual["plane"],
            local_delay_ns=local, local_residual_ns=residual["local"],
            local_rule=rule, left_train_x_cm=left, right_train_x_cm=right,
            constant_delay_ns=baseline, constant_residual_ns=residual["constant"],
        ))
    return rows, valid_train


def score(rows):
    common = [r for r in rows if r["status"] == "ok" and r["local_delay_ns"] is not None]
    summary = []
    for method in ("plane", "local", "constant"):
        worst = max(common, key=lambda r: abs(r[f"{method}_residual_ns"]))
        maximum = abs(worst[f"{method}_residual_ns"])
        mae = mean(abs(r[f"{method}_residual_ns"]) for r in common)
        summary.append(dict(
            method=method, holdout_total=len(rows),
            valid_observations=sum(r["status"] == "ok" for r in rows),
            ambiguous=sum(r["status"] == "ambiguous" for r in rows),
            missing=sum(r["status"] == "missing" for r in rows),
            predictions_available=sum(r[f"{method}_delay_ns"] is not None for r in rows),
            n_common_scored=len(common), mae_ns=mae, max_abs_ns=maximum,
            mae_equiv_oneway_cm=mae*C_CM_PER_NS/2, max_equiv_oneway_cm=maximum*C_CM_PER_NS/2,
            worst_j=worst["j"], worst_x_cm=worst["x_cm"], worst_residual_ns=worst[f"{method}_residual_ns"],
        ))
    return summary


def draw(rows, training, summary):
    font = Path("/System/Library/Fonts/Hiragino Sans GB.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.unicode_minus": False, "axes.titlelocation": "left"})
    fig, (ax, flag) = plt.subplots(2, 1, sharex=True, figsize=(9.4, 5.25),
                                   gridspec_kw={"height_ratios": [6, 0.85]})
    fig.subplots_adjust(left=0.115, right=0.96, top=0.87, bottom=0.20, hspace=0.12)
    fig.text(0.115, 0.94, "前墙回波的留出阵位检验", ha="left", fontsize=18, weight="bold")
    tx, ty = zip(*training)
    ax.axvspan(tx[0], tx[-1], color="#ebf2f3", alpha=0.7, zorder=0)
    ax.scatter(tx, ty, s=33, color="#6a7e83", alpha=0.8, label="训练观测")
    xx = [int(r["x_cm"]) for r in rows]
    yy = [r["plane_delay_ns"] for r in rows]
    ax.plot(xx, yy, color="#07565b", lw=2, label="留出阵位几何预测")
    valid = [r for r in rows if r["status"] == "ok"]
    invalid = [r for r in rows if r["status"] != "ok"]
    ax.scatter([int(r["x_cm"]) for r in valid], [r["observed_delay_ns"] for r in valid],
               s=58, facecolor="#d26a36", edgecolor="white", linewidth=0.8, zorder=3, label="有效留出观测")
    ax.scatter([int(r["x_cm"]) for r in invalid], [r["plane_delay_ns"] for r in invalid],
               s=43, facecolor="white", edgecolor="#07565b", zorder=3, label="未获有效观测的几何预测")
    ax.set(ylim=(1.16, 3.75), ylabel="相对直达时延（ns）")
    ax.grid(axis="y", color="#c9d0d1", lw=0.65, alpha=0.75)
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=9.5)
    ax.tick_params(axis="x", length=0)
    flag.set_facecolor("#f5f5f2")
    flag.spines[["top", "left", "right"]].set_visible(False)
    flag.set(ylim=(-0.11, 1), yticks=[], xlim=(-20, 151), xlabel="阵位 x（cm）")
    flag.set_xticks(xx)
    flag.set_ylabel("观测\n状态", rotation=0, labelpad=27, va="center", fontsize=9, color="#45545b")
    for r in invalid:
        x = int(r["x_cm"])
        is_missing = r["status"] == "missing"
        flag.scatter(x, 0.64, marker="x" if is_missing else "^", s=31, color="#a34a31", zorder=3)
        flag.text(x, 0.23, "漏检" if is_missing else "歧义", ha="center", va="center", fontsize=8.5,
                  color="#a34a31")
    plane, local = summary[:2]
    caption = (f"11 组留出中 8 组有效。几何 MAE {plane['mae_ns']:.4f} ns，最大绝对误差 "
               f"{plane['max_abs_ns']:.3f} ns。邻点插值 MAE {local['mae_ns']:.4f} ns。")
    fig.text(0.115, 0.035, caption, fontsize=9.5, color="#34454d")
    fig.savefig(HERE / "墙体_留出时延.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    rows, valid_train = compare(read(HERE / "墙体_留出原始观测.csv"),
                                read(SEALED / "predictions.csv"),
                                read(SEALED / "train_observations.csv"))
    metrics = score(rows)
    write("墙体_留出逐组评分.csv", rows)
    write("墙体_留出误差汇总.csv", metrics)
    draw(rows, valid_train, metrics)
