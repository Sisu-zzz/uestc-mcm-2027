"""Compare diagram-based shadow predictions against the frozen wall image and same-shot receiver contrasts."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import fft

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
Q2 = ROOT / "A题实跑/问题二"
sys.path.insert(0, str(Q2 / "代码"))
from profiles import CM, N, UPS, X, Z, ReceiverRow, inventory


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ends(dl=0, dr=0):
    slope = 19 / 81
    a = np.array([25 + dl, 37 + slope * dl])
    b = np.array([106 + dr, 56 + slope * dr])
    along = (b - a) / np.linalg.norm(b - a)
    inward = np.array([-along[1], along[0]])
    return a, along, inward, np.linalg.norm(b - a)


def intersects(source, point, y, dl=0, dr=0):
    """Line segment vs finite rectangular wall cross-section; interval clipping in wall coordinates."""
    a, along, inside, length = ends(dl, dr)
    lo, hi = 0.0, 1.0
    ray = np.array([point - source, y])
    start = np.array([source, 0.0]) - a
    for unit, limit in ((along, length), (inside, 10.5)):
        t, v = np.dot(start, unit), np.dot(ray, unit)
        if abs(v) < 1e-12:
            if t < -1e-12 or t > limit + 1e-12:
                return False
        else:
            entry, end = sorted((-t / v, (limit - t) / v))
            lo, hi = max(lo, entry), min(hi, end)
    return lo <= hi + 1e-12


def legs(tx, offset, y=200, dl=0, dr=0):
    mid = tx + offset / 2
    return int(intersects(tx, mid, y, dl, dr)) + int(intersects(tx + offset, mid, y, dl, dr))


def coverage(x, offsets, y=200, dl=0, dr=0):
    return np.array([np.mean([legs(v - d / 2, d, y, dl, dr) > 0
                              for d in offsets if -20 <= v - d / 2 <= 140]) for v in x])


def intervals(x, mask):
    boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return "|".join(f"{x[i]:g}..{x[j-1]:g}" for i, j in boundaries.reshape(-1, 2))


def image_experiment(out):
    table = read(Q2 / "结果/spatial_support.csv")
    def get(split):
        records = [r for r in table if r["wall"] == "B" and r["row"] == "2" and r["split"] == split]
        return sorted(records, key=lambda r: float(r["x_cm"]))
    tr, te = get("train"), get("holdout")
    x = np.array([float(r["x_cm"]) for r in te])
    assert np.array_equal(x, np.arange(-20, 141)) and [r["x_cm"] for r in te] == [r["x_cm"] for r in tr]
    obs = np.array([int(r["supported"]) == 0 for r in te])
    train_gap = np.array([int(r["supported"]) == 0 for r in tr])
    receiver_offsets = X[8:16]
    frac = coverage(x, receiver_offsets)
    col = [{"x_cm": v, "diagram_blocked_fraction": s, "holdout_gap": int(o), "train_gap": int(t)}
           for v, s, o, t in zip(x, frac, obs, train_gap)]
    write(out / "逐列投影.csv", col)
    scores = []
    def score(name, mask):
        tp = np.sum(mask & obs)
        tn = np.sum(~mask & ~obs)
        fp = np.sum(mask & ~obs)
        fn = np.sum(~mask & obs)
        scores.append(dict(method=name, predicted_gap_cm=intervals(x, mask),
                           observed_gap_cm=intervals(x, obs), gap_TP=tp, gap_FP=fp,
                           gap_FN=fn, visible_TN=tn, balanced_accuracy=(tp / obs.sum() + tn / (~obs).sum()) / 2,
                           gap_iou=tp / (tp + fp + fn)))
    score("ray_majority", frac >= 0.5)
    a, _, normal, _ = ends()
    score("footprint_full_thickness", (x >= a[0] + 10.5 * normal[0]) & (x <= 106))
    score("footprint_front_edge", (x >= 25) & (x <= 106))
    score("middle_third", (x >= -20 + 160 / 3) & (x <= -20 + 320 / 3))
    score("copy_train_support", train_gap)
    for threshold in (0.25, 0.75):
        score(f"ray_threshold_{threshold}", frac >= threshold)
    for dl in (-5, 0, 5):
        for dr in (-5, 0, 5):
            if dl or dr:
                score(f"ray_end_x_offsets_{dl}_{dr}", coverage(x, receiver_offsets, dl=dl, dr=dr) >= 0.5)
    score("ray_depth_205", coverage(x, receiver_offsets, y=205) >= 0.5)
    write(out / "剖面预测比较.csv", scores)


def echoes(out):
    scan_folder, = ROOT.glob("竞赛题目/A*/附件/*成像*/墙体")
    paths = inventory(scan_folder)
    table = read(Q2 / "结果/plane_candidates.csv")
    raw_scores = []
    with np.load(ROOT / "A题实跑/问题一/结果/改进验证/calibration_model.npz") as model:
        for row_id in (2, 6):
            rr = ReceiverRow(model, row_id)
            par, = [p for p in table if (p["receiver_row"], p["method"], p["split"], p["ranking"], p["rank"]) ==
                    (str(row_id), "reference", "train", "flank_pair", "1")]
            depth, slope = float(par["center_y_cm"]), float(par["slope"])
            for j, (_, files) in enumerate(paths):
                tx = -20 + 5 * j
                packets = rr.load(files[row_id - 1])
                spec = rr.spectra(packets, "reference")
                env = np.abs(fft.ifft(spec, n=N * UPS, axis=-1)).mean(axis=0)
                for k, i in enumerate(rr.ant):
                    # Equivalent normal distance is sqrt(d_T d_R); compare to calibrated plane.
                    d = X[i]
                    expected = np.sqrt((depth + slope * (tx - 60)) * (depth + slope * (tx + d - 60)) / (1 + slope*slope))
                    path_cm = np.arange(N * UPS // 2) * CM / UPS
                    equiv = 0.5 * np.sqrt(np.maximum(0, path_cm**2 - d**2 - Z[i]**2))
                    v = env[k, :len(equiv)]
                    signal = v[np.abs(equiv - expected) <= 6].max()
                    rival = v[(equiv >= 115) & (equiv <= 238) & (np.abs(equiv - expected) >= 22)].max()
                    crossed = legs(tx, d)
                    raw_scores.append(dict(row=row_id, station=j+1, split="holdout" if (j+1)%3 == 0 else "train",
                                           tx_x_cm=tx, channel=k+1, offset_cm=d, crossings=crossed,
                                           mirror_x_cm=tx + d/2, window_center_cm=expected,
                                           rear_amplitude=signal, rival_amplitude=rival,
                                           rear_to_rival_db=20*np.log10(signal/rival)))
    write(out / "逐通道实测.csv", raw_scores)
    return raw_scores


def contrast(out, raw):
    for r in raw:
        for key in ("row", "station", "channel", "crossings"):
            r[key] = int(r[key])
        for key in ("tx_x_cm", "offset_cm", "rear_to_rival_db", "rear_amplitude"):
            r[key] = float(r[key])
    # Estimate receiver-specific baseline only from geometry-clear *training* shots, never from held-out channels.
    # All eight receive paths must be clear, so each channel at a given row has exactly the same training shots.
    groups = {(row, st): [r for r in raw if r["row"] == row and r["station"] == st]
              for row in (2, 6) for st in range(1, 34)}
    baselines = {}
    for row in (2, 6):
        outside = [g for (y, st), g in groups.items() if y == row and st % 3 and all(r["crossings"] == 0 for r in g)]
        for k in range(1, 9):
            baselines[row, k] = np.median([r["rear_to_rival_db"] for g in outside for r in g if r["channel"] == k])
    comparisons = []
    for geom, dl, dr, y in [("nominal", 0, 0, 200), ("rear_205", 0, 0, 205)] + [
        (f"end_{l}_{r}", l, r, 200) for l in (-5,0,5) for r in (-5,0,5) if l or r]:
        for (row, st), g in groups.items():
            tx = g[0]["tx_x_cm"]
            blocked = np.array([legs(tx, r["offset_cm"], y, dl, dr) > 0 for r in g])
            if blocked.all() or not blocked.any():
                continue
            score = np.array([r["rear_to_rival_db"] for r in g])
            amp = 20*np.log10([r["rear_amplitude"] for r in g])
            corrected = score - [baselines[row, r["channel"]] for r in g]
            def diff(v):
                return np.median(v[~blocked]) - np.median(v[blocked])
            comparisons.append(dict(geometry=geom,row=row,station=st,split=g[0]["split"],tx_x_cm=tx,
                                    clear_n=sum(~blocked),blocked_n=sum(blocked),contrast_diff_db=diff(score),
                                    rear_amplitude_diff_db=diff(amp),channel_centered_diff_db=diff(corrected)))
    write(out / "同阵位对照.csv", comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    image_experiment(args.out)
    contrast(args.out, echoes(args.out))
