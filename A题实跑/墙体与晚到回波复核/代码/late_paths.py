"""Predict complex held-out waveforms for competing explanations of one late echo."""

import argparse
import csv
import json
import re
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "问题三/代码"))
from scene import BAND, CM, F, N, RX, TX_Z, X, Z, read_scene, split_ids

MODELS = {
    "reference": (),
    "plane": ("plane",),
    "point": ("point",),
    "plane+point": ("plane", "point"),
    "plane+delayed_pillar": ("plane", "delayed_pillar"),
    "plane+folded": ("plane", "folded"),
    "plane+free_folds": ("plane", "out_reflected", "in_reflected"),
    "plane+folded+point": ("plane", "folded", "point"),
}


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def geometry(tx, coords):
    with (ROOT / "问题三/结果/late_echo_hypotheses.csv").open(
        encoding="utf-8-sig"
    ) as f:
        old = {
            r["hypothesis"]: r["parameters"]
            for r in csv.DictReader(f)
            if r["data"] == "raw"
        }
    b, a = map(
        float, re.fullmatch(r"b=([\d.]+) a=([\d.-]+)", old["vertical_plane"]).groups()
    )
    delay_cm = float(old["middle_plus_constant"].split()[2])
    metal = np.array(coords["middle"]["train"])
    normal = np.array([-a, 1.0, 0.0])
    mirror = metal - 2 * normal * (metal @ normal - (b - 60 * a)) / (normal @ normal)
    t = np.column_stack((tx, np.zeros(len(tx)), np.full(len(tx), TX_Z)))[:, None, :]
    r = t + np.stack((X[RX], np.zeros(len(RX)), Z[RX]), axis=-1)[None, :, :]

    def legs(p):
        return np.linalg.norm(t - p, axis=-1), np.linalg.norm(r - p, axis=-1)

    t0, r0 = legs(metal)
    t1, r1 = legs(mirror)
    tl, rl = legs(np.array(coords["late"]["train"]))
    dt = (b + a * (tx[:, None] - 60)) / np.hypot(1, a)
    dr = (b + a * (tx[:, None] + X[RX] - 60)) / np.hypot(1, a)
    plane = np.sqrt(X[RX] ** 2 + Z[RX] ** 2 + 4 * dt * dr)
    return {
        "plane": plane / CM,
        "point": (tl + rl) / CM,
        "delayed_pillar": (t0 + r0 + 2 * delay_cm) / CM,
        "out_reflected": (t1 + r0) / CM,
        "in_reflected": (t0 + r1) / CM,
    }, mirror


def design(lags, gate, num_basis=3):
    freq = F[BAND]
    centers = np.linspace(freq[0], freq[-1], num_basis)
    basis = (
        np.ones((len(freq), 1))
        if num_basis == 1
        else np.maximum(
            0, 1 - abs(freq[:, None] - centers[None, :]) / (centers[1] - centers[0])
        )
    )
    data = {}
    for name, lag in lags.items():
        phase = np.exp(2j * np.pi * lag[:, :, None] * (1 - freq))
        wave = np.zeros((*lag.shape, N, num_basis), dtype="c16")
        wave[:, :, BAND, :] = phase[:, :, :, None] * basis
        # receiver, scan, common time sample, frequency-basis column
        data[name] = np.fft.ifft(wave, axis=2)[:, :, gate, :].transpose(1, 0, 2, 3)
    data["folded"] = (data["out_reflected"] + data["in_reflected"]) / 2
    return data


def predict(y, active, design, tr, te, intercept):
    baseline = (
        y[:, tr].mean(axis=1, keepdims=True) if intercept else np.zeros_like(y[:, :1])
    )
    if not active:
        return np.broadcast_to(baseline, y[:, te].shape)
    columns = np.concatenate([design[k] for k in active], axis=-1)
    if intercept:
        columns = columns - columns[:, tr].mean(axis=1, keepdims=True)
    dim = columns.shape[-1]
    train = columns[:, tr].reshape(len(RX), -1, dim)
    target = (y[:, tr] - baseline).reshape(len(RX), -1, 1)
    scale = np.maximum(np.linalg.norm(train, axis=1, keepdims=True), 1e-12)
    train = train / scale
    adj = train.conj().transpose(0, 2, 1)
    coef = np.linalg.solve(adj @ train + 1e-5 * np.eye(dim), adj @ target)[
        :, None, :, :
    ] / scale[:, None, :, :].transpose(0, 1, 3, 2)
    return baseline + (columns[:, te] @ coef)[..., 0]


def run(root, out):
    frozen = json.loads((ROOT / "问题三/结果/metal_coordinates.json").read_text())
    calib = dict(np.load(ROOT / "问题一/结果/改进验证/calibration_model.npz"))
    raw, tx, _ = read_scene(root, calib, "metal")
    tr, te = split_ids(len(tx))
    gate = (np.arange(N) * CM / 2 >= 175) & (np.arange(N) * CM / 2 <= 255)
    y = np.fft.ifft(raw, axis=-1)[:, :, gate].transpose(1, 0, 2).astype("c16")
    lags, mirror = geometry(tx, frozen)
    design_cols = design(lags, gate)
    upper = RX // 8 < 4
    groups = [
        ("all", slice(None), slice(None)),
        ("upper", upper, slice(None)),
        ("lower", ~upper, slice(None)),
    ] + [("station_" + str(j + 1), slice(None), [k]) for k, j in enumerate(te)]
    rng = np.random.default_rng(261126)
    noise = (rng.normal(size=y.shape) + 1j * rng.normal(size=y.shape)) / np.sqrt(2)
    coef = (0.6 + rng.random((len(RX), 1, 3, 1))) * np.exp(
        0.4j * rng.normal(size=(len(RX), 1, 3, 1))
    )
    scenarios = {"real": y}
    for k in ["point", "folded", "plane"]:
        pure = (design_cols[k] @ coef)[..., 0]
        scenarios["synthetic_" + k] = pure / np.sqrt(np.mean(abs(pure) ** 2)) + noise
    rows = []
    for scene, observed in scenarios.items():
        for intercept in (False, True):
            if scene != "real" and not intercept:
                continue
            for name, keys in MODELS.items():
                guess = predict(observed, keys, design_cols, tr, te, intercept)
                err = abs(observed[:, te] - guess) ** 2
                energy = abs(observed[:, te]) ** 2
                for group, rx, st in groups if scene == "real" else groups[:1]:
                    err_sum = err[rx][:, st].sum()
                    total = energy[rx][:, st].sum()
                    rows.append(
                        dict(
                            input=scene,
                            train_static=int(intercept),
                            group=group,
                            model=name,
                            complex_coeffs_per_rx=3 * len(keys),
                            relative_mse=float(err_sum / total),
                        )
                    )
    refs = {
        (r["input"], r["train_static"], r["group"]): r["relative_mse"]
        for r in rows
        if r["model"] == "plane"
    }
    for r in rows:
        residual = refs[(r["input"], r["train_static"], r["group"])]
        r["improvement_vs_plane_pct"] = 100 * (1 - r["relative_mse"] / residual)
    save_csv(out / "三维波形预测.csv", rows)
    desc = dict(
        train=(tr + 1).tolist(),
        holdout=(te + 1).tolist(),
        cm_bin=(np.arange(N)[gate] * CM / 2).tolist(),
        mirrored_pillar_cm=mirror.tolist(),
        ridge_normalized=1e-5,
        synthetic_snr_expected_db=0,
    )
    (out / "三维预测条件.json").write_text(json.dumps(desc, indent=2) + "\n")
    sensitivity = []
    ranges = np.arange(N) * CM / 2
    time_domain = np.fft.ifft(raw, axis=-1).transpose(1, 0, 2)
    for lo, hi in [(170, 250), (175, 255), (180, 260)]:
        keep = (ranges >= lo) & (ranges <= hi)
        observed = time_domain[:, :, keep].astype("c16")
        for count in (1, 3, 5):
            cols = design(lags, keep, count)
            for method in [
                "plane",
                "plane+point",
                "plane+folded",
                "plane+free_folds",
                "plane+folded+point",
            ]:
                est = predict(observed, MODELS[method], cols, tr, te, True)
                err = abs(observed[:, te] - est) ** 2
                true = abs(observed[:, te]) ** 2
                sensitivity.append(
                    dict(
                        lo_cm=lo,
                        hi_cm=hi,
                        basis=count,
                        model=method,
                        relative_mse=float(err.sum() / true.sum()),
                    )
                )
    save_csv(out / "三维窗口与频响敏感性.csv", sensitivity)
    for r in rows:
        if r["group"] == "all" and r["train_static"] and r["input"] == "real":
            print(
                r["model"],
                round(r["relative_mse"], 5),
                round(r["improvement_vs_plane_pct"], 3),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("attachments", type=Path)
    p.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parents[1] / "结果"
    )
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    run(a.attachments, a.out)
