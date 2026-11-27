"""Audit axis conventions against channel layout and fixed held-out echoes."""

import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "问题三/代码"))
from scene import (
    BAND,
    CM,
    F,
    N,
    RX,
    TX_Z,
    X,
    Z,
    read_scene,
    remove_stationary,
    split_ids,
)
from profiles import ReceiverRow, TX_X, inventory
from metal import PointModel
from scores import TEST


def check(attachments, out):
    q2 = ROOT / "问题二/结果"
    q3 = ROOT / "问题三/结果"
    model = dict(np.load(ROOT / "问题一/结果/改进验证/calibration_model.npz"))
    row, col = np.indices((8, 8))
    physical = 2 * col + 1 + row % 2
    assert np.allclose(X.reshape(8, 8), (8 - physical) * 3.5)
    assert np.allclose((Z + TX_Z).reshape(8, 8), 75.5 - 7 * row)
    assert (X[27], Z[27]) == (0.0, 0.0) and len(RX) == 63
    manifest = list(
        csv.DictReader((q3 / "input_manifest.csv").open(encoding="utf-8-sig"))
    )
    for scene, n, start in [("walls", 33, -20), ("metal", 27, 0)]:
        record = [r for r in manifest if r["scene"] == scene]
        assert len(record) == 8 * n
        assert all(float(r["x_cm"]) == start + (int(r["scan"]) - 1) * 5 for r in record)
    metal, tx, _ = read_scene(attachments, model, "metal")
    tr, te = split_ids(len(tx))
    metal = remove_stationary(metal, tr)
    points = json.loads((q3 / "metal_coordinates.json").read_text())
    pm = PointModel(metal, tx)
    scans = inventory(next(attachments.glob("附件3*/墙体")))
    rec = ReceiverRow(model, 2)
    specs = rec.spectra(
        np.stack([rec.load(fs[1]).mean(0) for _, fs in scans]), "reference"
    )
    lines = json.loads((q2 / "summary.json").read_text())
    freqs = 1 - F[BAND]
    rows = []
    for label, dirx, diry in [
        ("图示_xOz", 1, 0),
        ("镜像_xOz", -1, 0),
        ("字面_yOz_列向正y", 0, 1),
        ("字面_yOz_列向负y", 0, -1),
    ]:
        for key, obj in [("near", "铲"), ("middle", "柱")]:
            p = points[key]["train"]
            dx = p[0] - tx[:, None]
            y = p[1]
            h = p[2] - TX_Z
            lag = (
                np.sqrt(dx**2 + y**2 + h**2)
                + np.sqrt(
                    (dx - dirx * X[RX]) ** 2
                    + (y - diry * X[RX]) ** 2
                    + (h - Z[RX]) ** 2
                )
            ) / CM
            # All variants retain the frozen image's aperture weights; isolate changing path.
            ref_lag, w = pm.geometry(p)
            if label == "图示_xOz":
                assert np.allclose(lag, ref_lag)
            val = (
                metal[:, :, BAND] * np.exp(-2j * np.pi * lag[:, :, None] * freqs)
            ).sum(axis=-1) / N
            amp = abs((val * w)[te].sum()) / w[te].sum()
            rows.append(
                dict(
                    scene="金属",
                    object=obj,
                    rx_geometry=label,
                    holdout_positions=len(te),
                    coherent_amplitude=float(amp),
                )
            )
        ix = rec.ant
        for key, obj in [("front", "墙A"), ("rear", "墙B")]:
            a, b = lines[key]["slope"], lines[key]["y_at_60_cm"]
            dt = (b + a * (TX_X[:, None] - 60)) / np.hypot(1, a)
            dr = (
                b + a * (TX_X[:, None] + dirx * X[ix] - 60) - diry * X[ix]
            ) / np.hypot(1, a)
            lag = np.sqrt(np.maximum(0, X[ix] ** 2 + Z[ix] ** 2 + 4 * dt * dr)) / CM
            val = (
                specs[:, :, BAND] * np.exp(-2j * np.pi * lag[:, :, None] * freqs)
            ).sum(axis=-1) / N
            amp = abs((val * (dt > 0) * (dr > 0))[TEST].mean())
            rows.append(
                dict(
                    scene="墙体",
                    object=obj,
                    rx_geometry=label,
                    holdout_positions=len(TEST),
                    coherent_amplitude=float(amp),
                )
            )
    for r in rows:
        ref = next(
            y["coherent_amplitude"]
            for y in rows
            if y["object"] == r["object"] and y["rx_geometry"] == "图示_xOz"
        )
        r["relative_db"] = float(20 * np.log10(r["coherent_amplitude"] / ref))
    with (out / "留出回波几何对照.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("attachments", type=Path)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    a = p.parse_args()
    check(a.attachments, a.out)
