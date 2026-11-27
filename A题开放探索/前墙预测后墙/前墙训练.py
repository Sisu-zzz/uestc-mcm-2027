"""Estimate the illuminated first-wall extent. This program has no rear-return / diagram input."""

from pathlib import Path
import csv
import json
import sys

import numpy as np
from scipy import fft
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "A题实跑/问题二/代码"))
from profiles import CM, N, UPS, X, Z, ReceiverRow, inventory

LINE = json.loads((ROOT / "A题交叉验证/墙体独立建模/model.json").read_text())["plane"]
INTERCEPT = LINE["intercept_y_cm"]
SLOPE = LINE["slope_y_per_x"]
GRID = np.arange(-40, 160.1, 2.5)
PAIRS = np.array([(a, b) for a in GRID for b in GRID if b - a >= 20])
MODES = ("interval", "constant", "quadratic")


def write(name, rows):
    with (HERE / name).open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def extract(train):
    (folder,) = ROOT.glob("竞赛题目/A*/附件/*成像*/墙体")
    with np.load(ROOT / "A题实跑/问题一/结果/改进验证/calibration_model.npz") as m:
        rr = ReceiverRow(m, 2)
    normal = np.array([-SLOPE, 1.0]) / np.hypot(1, SLOPE)
    c = INTERCEPT / np.hypot(1, SLOPE)
    travel = np.arange(N * UPS) * CM / UPS
    rows = []
    for idx, (_, files) in enumerate(inventory(folder), 1):
        if bool(idx % 3) != train:
            continue
        tx = -20 + 5 * (idx - 1)
        env = (
            abs(
                fft.ifft(rr.spectra(rr.load(files[1]), "reference"), n=N * UPS, axis=-1)
            ).mean(axis=0)
            * UPS
        )
        t = np.array([tx, 0.0])
        mirrored = t + 2 * (c - t @ normal) * normal
        for k, i in enumerate(rr.ant):
            r = np.array([tx + X[i], 0.0])
            d = r - mirrored
            spec = mirrored + ((c - mirrored @ normal) / (d @ normal)) * d
            distance = np.sqrt(d @ d + Z[i] ** 2)
            gate = abs(travel - distance) <= 8.0
            db = 20 * np.log10(env[k, gate].max()) + 20 * 0.595 * np.log10(
                distance / 120.0
            )
            rows.append(
                dict(
                    station=idx,
                    tx_x_cm=tx,
                    channel=k + 1,
                    mirror_x_cm=spec[0],
                    mirror_y_cm=spec[1],
                    path_cm=distance,
                    front_db=db,
                )
            )
    return rows


def arrays(rows):
    assert len(rows) % 8 == 0
    return tuple(
        np.array([r[key] for r in rows], float).reshape(-1, 8)
        for key in ("mirror_x_cm", "front_db")
    )


def interval(x, a, b):
    return expit((x - a) / 5.0) * expit((b - x) / 5.0)


def polynomial(x):
    u = (x - 60.0) / 80.0
    return np.stack([u, u**2], axis=-1)


def fit(rows):
    x, y = arrays(rows)
    y_mean = y.mean(axis=0)
    yc = y - y_mean
    a, b = PAIRS.T
    masks = interval(x[None, :, :], a[:, None, None], b[:, None, None])
    centered = masks - masks.mean(axis=1, keepdims=True)
    cov = (centered * yc).sum(axis=(1, 2))
    den = (centered**2).sum(axis=(1, 2))
    beta = np.maximum(cov, 0) / np.maximum(den, 1e-12)
    sse = ((beta[:, None, None] * centered - yc) ** 2).sum(axis=(1, 2))
    best = int(sse.argmin())
    features = polynomial(x)
    coeff = np.linalg.lstsq(
        (features - features.mean(axis=0)).reshape(-1, 2), yc.ravel(), rcond=None
    )[0]
    return dict(
        interval=dict(
            a=float(a[best]),
            b=float(b[best]),
            gain=float(beta[best]),
            intercept=(y_mean - beta[best] * masks[best].mean(axis=0)).tolist(),
        ),
        constant=dict(intercept=y_mean.tolist()),
        quadratic=dict(
            coeff=coeff.tolist(),
            intercept=(y_mean - (features @ coeff).mean(axis=0)).tolist(),
        ),
    )


def score_front(rows, models, fold):
    x, y = arrays(rows)
    p = models["interval"]
    estimates = dict(
        interval=np.array(p["intercept"]) + p["gain"] * interval(x, p["a"], p["b"]),
        constant=np.broadcast_to(models["constant"]["intercept"], x.shape),
        quadratic=np.array(models["quadratic"]["intercept"])
        + polynomial(x) @ models["quadratic"]["coeff"],
    )
    return [
        dict(fold=fold, **r, **{k: float(v.flat[i]) for k, v in estimates.items()})
        for i, r in enumerate(rows)
    ]


if __name__ == "__main__":
    rows = extract(True)
    assert len(rows) == 22 * 8
    write("训练前墙观测.csv", rows)
    models = fit(rows)
    blocks = np.array_split(np.unique([r["station"] for r in rows]), 5)
    folds = []
    scores = []
    for f, stations in enumerate(blocks, 1):
        train = [r for r in rows if r["station"] not in stations]
        test = [r for r in rows if r["station"] in stations]
        pars = fit(train)
        scores.extend(score_front(test, pars, f))
        p = pars["interval"]
        folds.append(
            dict(
                fold=f,
                withheld_stations=stations.tolist(),
                a=p["a"],
                b=p["b"],
                gain=p["gain"],
            )
        )
    p = models["interval"]
    outer = {
        k: sorted({r["station"] for r in rows if pred(r["mirror_x_cm"])})
        for k, pred in [
            ("left", lambda x: x < p["a"] - 5),
            ("right", lambda x: x > p["b"] + 5),
        ]
    }
    saved = dict(
        model=models,
        folds=folds,
        outside_stations=outer,
        line=[INTERCEPT, SLOPE],
        train_stations=sorted({r["station"] for r in rows}),
    )
    (HERE / "冻结前墙.json").write_text(
        json.dumps(saved, ensure_ascii=False, indent=2) + "\n"
    )
    write("训练留块评分.csv", scores)
    print(p, outer, folds)
