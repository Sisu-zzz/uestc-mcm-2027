"""Transfer half-/full-strength split-aperture weighting to OverThrust."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import skfmm
from scipy import ndimage, signal
from skimage.filters import gaussian

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "公开基准/代码"))
from interfaces import C, CELL, DT, SOURCE_PEAK, ap, write_csv
from get_data import DEFAULT


def migrate(traces, model):
    iz, ix = np.indices(model.shape)
    z = iz * CELL
    wave = signal.hilbert(traces, axis=0)
    speed = C / np.sqrt(model)
    accum = np.zeros((2, 2, *model.shape), dtype=complex)
    power = np.zeros_like(accum.real)
    weights = np.zeros_like(power)
    for j in range(traces.shape[1]):
        k = 2 * j
        source = np.ones(model.shape)
        source[0, k] = 0
        times = skfmm.travel_time(source, speed, dx=CELL)
        q = (2 * times + SOURCE_PEAK) / DT
        valid = (q >= 0) & (q < traces.shape[0] - 1)
        left = np.clip(q.astype(int), 0, traces.shape[0] - 2)
        frac = np.clip(q - left, 0, 1)
        amp = (1 - frac) * wave[left, j] + frac * wave[left + 1, j]
        for m, width in enumerate([0.8, 0.25]):
            w = (
                np.exp(-0.5 * (((ix - k) * CELL) / (width * np.maximum(z, 0.18))) ** 2)
                * valid
            )
            accum[m, j % 2] += w * amp
            power[m, j % 2] += w * abs(amp) ** 2
            weights[m, j % 2] += w
    result = {}
    for idx, name in enumerate(["eikonal_DAS08", "eikonal_Q2soft025"]):
        mag = abs(accum[idx].sum(axis=0))
        count = weights[idx].sum(axis=0)
        image = mag / np.maximum(count, 1e-18)
        if idx == 1:
            cf = mag**2 / np.maximum(count * power[idx].sum(axis=0), 1e-25)
            image *= 0.25 + 0.75 * np.sqrt(np.clip(cf, 0, 1))
        even, odd = accum[idx] / np.maximum(weights[idx], 1e-18)

        # Window extends +/-5.5 cm on a 2 cm grid. End cells overlap by 0.5 cm.
        def smooth(x):
            return ndimage.convolve1d(
                x, [0.005, 0.02, 0.02, 0.02, 0.02, 0.02, 0.005], axis=0, mode="nearest"
            )

        corr = smooth((even * odd.conj()).real) / np.sqrt(
            np.maximum(smooth(abs(even) ** 2) * smooth(abs(odd) ** 2), 1e-90)
        )
        corr = np.clip(corr, 0.001, 1)
        for strength in (0.0, 0.5, 1.0):
            result[(name, strength)] = image * (1 - strength + strength * corr)
    return result


def run(root, out):
    src = root / "gpr/00SyntheticModel/01Migration/reverse_time_migration"
    eps = np.load(src / "OverThrust.npy")
    model = gaussian(eps, sigma=30, preserve_range=True)
    model[:5] = 1
    traces = np.load(src / "forward_without_air.npy") - np.load(src / "direct.npy")
    images = migrate(traces, model)
    iz, ix = np.indices(eps.shape)
    roi = (ix >= 20) & (ix <= eps.shape[1] - 21) & (iz >= 10) & (iz <= 140)
    e = np.sqrt(eps)
    ref = np.zeros_like(e)
    ref[1:] = abs((e[1:] - e[:-1]) / (e[1:] + e[:-1]))
    edges = ref >= np.median(ref[roi & (ref > 0)])
    with (ROOT / "公开基准/结果/二维界面评分.csv").open(encoding="utf-8-sig") as f:
        prev = {
            (r["method"], int(r["tolerance_cm"]), r["block"]): float(
                r["average_precision"]
            )
            for r in csv.DictReader(f)
        }
    rows = []
    blocks = np.array_split(np.flatnonzero(roi.any(axis=0)), 8)
    for tol in (2, 4, 6):
        near = (
            ndimage.maximum_filter1d(
                edges.astype("u1"), size=2 * round(tol / (CELL * 100)) + 1, axis=0
            )
            > 0
        )
        for block, cols in [("all", None)] + [
            (str(k + 1), b) for k, b in enumerate(blocks)
        ]:
            mask = roi if cols is None else (roi & (ix >= cols[0]) & (ix <= cols[-1]))
            for (name, strength), im in images.items():
                val = ap(near[mask], im[mask])
                if strength == 0:
                    assert np.isclose(val, prev[name, tol, block], rtol=0, atol=1e-9)
                rows.append(
                    dict(
                        method=name, dax=strength, tolerance_cm=tol, block=block, AP=val
                    )
                )
            for name in ("published_CC_RTM", "local_source_normalized_RTM"):
                rows.append(
                    dict(
                        method=name,
                        dax="",
                        tolerance_cm=tol,
                        block=block,
                        AP=prev[name, tol, block],
                    )
                )
    write_csv(out / "公开剖面转移.csv", rows)
    print(
        [
            (r["method"], r["dax"], round(r["AP"], 5))
            for r in rows
            if r["tolerance_cm"] == 4 and r["block"] == "all"
        ]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DEFAULT)
    p.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parents[1] / "结果"
    )
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    run(a.data, a.out)
