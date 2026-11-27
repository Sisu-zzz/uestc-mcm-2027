"""Apply a pre-frozen first-wall model to front holdout shots and two rear-wall outcomes."""

import csv
import hashlib
import json

import numpy as np
from scipy.stats import spearmanr

from 前墙训练 import HERE, ROOT, MODES, X, extract, score_front, write

REAR_Y = 205.0
THICK = 10.5
ORIGINAL = ROOT / "A题开放探索/墙体遮挡"
OFFSET = X[8:16]


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def rectangle(l, r, intercept, slope):
    origin = np.array([l, intercept + slope * l])
    tangent = np.array([1.0, slope]) / np.hypot(1, slope)
    inward = np.array([-slope, 1.0]) / np.hypot(1, slope)
    return origin, tangent, inward, (r - l) * np.hypot(1, slope)


def hit(start, mid, geometry):
    origin, tangent, normal, length = geometry
    ray = np.array([mid - start, REAR_Y])
    displacement = np.array([start, 0.0]) - origin
    lo, hi = 0.0, 1.0
    for axis, limit in [(tangent, length), (normal, THICK)]:
        proj, delta = displacement @ axis, ray @ axis
        if abs(delta) < 1e-12:
            if not (0 <= proj <= limit):
                return False
        else:
            a, b = sorted((-proj / delta, (limit - proj) / delta))
            lo, hi = max(lo, a), min(hi, b)
    return lo <= hi + 1e-12


def contrasts(name, values, truth, raw=None):
    pred = values >= 0.5
    y = np.asarray(truth, bool)
    tp = int(np.sum(pred & y))
    tn = int(np.sum(~pred & ~y))
    fp = int(np.sum(pred & ~y))
    fn = int(np.sum(~pred & y))
    ba = (tp / (tp + fn) + tn / (tn + fp)) / 2 if (tp + fn) * (tn + fp) > 0 else None
    iou = tp / (tp + fp + fn) if tp + fp + fn > 0 else None
    rho = (
        float(spearmanr(values, raw).statistic)
        if raw is not None and np.ptp(values) > 0 and np.ptp(raw) > 0
        else None
    )
    return dict(
        method=name,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        balanced_accuracy=ba,
        iou=iou,
        spearman=rho,
    )


def runs(x, pred):
    cuts = np.flatnonzero(np.diff(np.r_[False, pred, False].astype(int)))
    return " | ".join(f"{x[a]:g}..{x[b - 1]:g}" for a, b in cuts.reshape(-1, 2))


def main():
    file = HERE / "冻结前墙.json"
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    saved = json.loads(file.read_text())
    assert len(saved["train_stations"]) == 22
    front = extract(False)
    held = score_front(front, saved["model"], "holdout")
    assert len(held) == 11 * 8 and set(r["station"] for r in front).isdisjoint(
        saved["train_stations"]
    )
    write("前墙留出逐通道.csv", held)
    front_summary = []
    for split, table in [
        ("train_block_cv", read(HERE / "训练留块评分.csv")),
        ("11_heldout", held),
    ]:
        for name in MODES:
            per_station = {int(r["station"]): [] for r in table}
            for r in table:
                per_station[int(r["station"])].append(
                    abs(float(r[name]) - float(r["front_db"]))
                )
            station_means = np.array([np.mean(v) for v in per_station.values()])
            front_summary.append(
                dict(
                    split=split,
                    method=name,
                    number_stations=len(per_station),
                    mae_db=station_means.mean(),
                    median_station_mae_db=np.median(station_means),
                )
            )
    write("前墙预测误差.csv", front_summary)
    p = saved["model"]["interval"]
    a, b = p["a"], p["b"]
    c, s = saved["line"]
    learned = rectangle(a, b, c, s)
    # Photo information is only used for comparison after the learned model has been frozen.
    photo_slope = 19 / 81
    photo = rectangle(25, 106, 37 - photo_slope * 25, photo_slope)
    half = (b - a) / 2

    def project(tx, d):
        mid = tx + d / 2
        return {
            "front_ray": int(hit(tx, mid, learned) or hit(tx + d, mid, learned)),
            "front_projection": int(a <= mid <= b),
            "center_equal_width": int(60 - half <= mid <= 60 + half),
            "center_third": int(-20 + 160 / 3 <= mid <= -20 + 320 / 3),
            "diagram_ray": int(hit(tx, mid, photo) or hit(tx + d, mid, photo)),
            "diagram_projection": int(25 <= mid <= 106),
        }

    methods = list(project(0, 0))
    observed = read(ORIGINAL / "逐通道实测.csv")
    station_rows = []
    for j in range(3, 34, 3):
        raw = sorted(
            (r for r in observed if int(r["row"]) == 2 and int(r["station"]) == j),
            key=lambda r: int(r["channel"]),
        )
        assert [float(r["offset_cm"]) for r in raw] == list(OFFSET)
        measured = float(np.median([float(r["rear_to_rival_db"]) for r in raw]))
        tx = -20 + 5 * (j - 1)
        preds = [project(tx, d) for d in OFFSET]
        station_rows.append(
            dict(
                station=j,
                tx_x_cm=tx,
                rear_to_rival_db=measured,
                weak=int(measured < 0),
                **{m: np.mean([r[m] for r in preds]) for m in methods},
            )
        )
    write("后墙逐站预测.csv", station_rows)
    gridtable = read(ORIGINAL / "逐列投影.csv")
    colrows = []
    for r in gridtable:
        x = float(r["x_cm"])
        preds = [project(x - d / 2, d) for d in OFFSET if -20 <= x - d / 2 <= 140]
        colrows.append(
            dict(
                x_cm=x,
                weak=int(r["holdout_gap"]),
                **{m: float(np.mean([v[m] for v in preds])) for m in methods},
                copy_rear_train=int(r["train_gap"]),
            )
        )
    write("后墙逐列预测.csv", colrows)
    summary = []
    for mode, rows in [("station", station_rows), ("image", colrows)]:
        x = np.array([r["tx_x_cm"] if mode == "station" else r["x_cm"] for r in rows])
        truth = np.array([r["weak"] for r in rows])
        raw = (
            np.array([-r["rear_to_rival_db"] for r in rows])
            if mode == "station"
            else None
        )
        for m in methods + (["copy_rear_train"] if mode == "image" else []):
            v = np.array([r[m] for r in rows])
            result = contrasts(m, v, truth, raw)
            summary.append(
                dict(
                    scope=mode,
                    **result,
                    predicted_range=runs(x, v >= 0.5),
                    observed_range=runs(x, truth.astype(bool)),
                )
            )
    write("后墙模型对照.csv", summary)
    print("frozen:", digest)
    print(*front_summary, sep="\n")
    for r in summary:
        print(
            r["scope"],
            r["method"],
            round(r["balanced_accuracy"], 4),
            round(r["iou"], 4),
            r["predicted_range"],
            r["spearman"],
        )


if __name__ == "__main__":
    main()
