"""Compare migration images on the author's geometry and independent common edge metric."""

import argparse
import csv
import importlib.util
from pathlib import Path

import numpy as np
import skfmm
from scipy import ndimage, signal
from skimage.filters import gaussian

from get_data import DEFAULT

C = 0.299792458  # m/ns
CELL = 0.02
DT = 0.04  # ns
SOURCE_PEAK = 2.0  # ns, 500 MHz Ricker


def write_csv(p, rows):
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def migrate(trace, ep, variable):
    nz, nx = ep.shape
    z, x = np.indices(ep.shape) * CELL
    wave = signal.hilbert(trace, axis=0)
    width = [0.8, 0.25]
    acc = np.zeros((2, nz, nx), complex)
    pw = np.zeros_like(acc.real)
    ws = np.zeros_like(pw)
    speed = C / np.sqrt(ep)
    const = C / np.sqrt(ep).mean()
    for shot in range(trace.shape[1]):
        k = 2 * shot
        if variable:
            source = np.ones(ep.shape)
            source[0, k] = 0
            times = skfmm.travel_time(source, speed, dx=CELL)
        else:
            times = np.hypot(x - k * CELL, z) / const
        q = (2 * times + SOURCE_PEAK) / DT
        valid = (q >= 0) & (q < trace.shape[0] - 1)
        ix = np.clip(q.astype(int), 0, trace.shape[0] - 2)
        frac = np.clip(q - ix, 0, 1)
        amp = wave[ix, shot] * (1 - frac) + wave[ix + 1, shot] * frac
        for j, h in enumerate(width):
            w = np.exp(-0.5 * ((x - k * CELL) / (h * np.maximum(z, 0.18))) ** 2) * valid
            acc[j] += w * amp
            pw[j] += w * abs(amp) ** 2
            ws[j] += w
    das = abs(acc) / np.maximum(ws, 1e-18)
    cf = np.clip(abs(acc) ** 2 / np.maximum(ws * pw, 1e-25), 0, 1)
    return {
        "DAS08": das[0],
        "DAS025": das[1],
        "Q2soft025": das[1] * (0.25 + 0.75 * np.sqrt(cf[1])),
    }


def ap(labels, scores):
    order = np.argsort(-scores, kind="stable")
    lab = labels[order].astype(int)
    c = np.cumsum(lab)
    idx = np.r_[np.flatnonzero(np.diff(scores[order])), len(lab) - 1]
    gain = np.diff(np.r_[0, c[idx]])
    return float(np.sum(c[idx] / (idx + 1) * gain) / max(1, lab.sum()))


def original_fk(data, profile, model, x, z):
    from scipy.interpolate import RegularGridInterpolator

    src = data / "gpr/00SyntheticModel/01Migration/fk_migration/fk_migration.py"
    spec = importlib.util.spec_from_file_location("published_fk", src)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    speed = C / np.sqrt(model).mean()  # m/ns, same as the straight-ray migration
    # Upstream uses 3e8 m/s internally. Match the actual speed exactly.
    migration = upstream.FM_Migration(2 * CELL, DT * 1e-9, (0.3 / speed) ** 2)
    image, time_s, positions = migration.fk_migration(profile)
    amplitude = abs(signal.hilbert(image, axis=0))
    interp = RegularGridInterpolator(
        (time_s * 1e9, positions), amplitude, bounds_error=False, fill_value=0
    )
    return interp(np.stack((2 * z / speed + SOURCE_PEAK, x), axis=-1))


def benchmark(data, out):
    src = data / "gpr/00SyntheticModel/01Migration/reverse_time_migration"
    eps = np.load(src / "OverThrust.npy")
    profile = np.load(src / "forward_without_air.npy") - np.load(src / "direct.npy")
    model = gaussian(eps, sigma=30, preserve_range=True)
    model[:5] = 1
    pics = {}
    for mode, variable in [("const", False), ("eikonal", True)]:
        for k, v in migrate(profile, model, variable).items():
            pics[mode + "_" + k] = v
    load = lambda k: np.load(src / (k + ".npy"))[10:-10, 10:-10]
    cc = load("correlation_rtm_result")
    illumination = load("correlation_rtm_source")
    # The repository stores real signed RTM volumes. Compare the analytic envelopes.
    for key, v in [
        ("published_ER_RTM", load("explosion_rtm")),
        ("published_CC_RTM", cc),
        (
            "local_source_normalized_RTM",
            np.divide(cc, illumination, out=np.zeros_like(cc), where=illumination > 0),
        ),
    ]:
        pics[key] = abs(signal.hilbert(v, axis=0))
    z, x = np.indices(eps.shape) * CELL
    pics["upstream_FK_constant"] = original_fk(data, profile, model, x, z)
    iz, ix = np.indices(eps.shape)
    inside = (ix >= 20) & (ix <= eps.shape[1] - 1 - 20) & (iz >= 10) & (iz <= 140)
    e = np.sqrt(eps)
    ref = np.zeros_like(e)
    ref[1:] = abs((e[1:] - e[:-1]) / (e[1:] + e[:-1]))
    threshold = np.median(ref[inside & (ref > 0)])
    edges = ref >= threshold
    dist = ndimage.distance_transform_edt(~edges) * CELL
    allrows = []
    blocks = np.array_split(np.flatnonzero(inside.any(axis=0)), 8)
    for tol in [0.02, 0.04, 0.06]:
        near = (
            ndimage.maximum_filter1d(
                edges.astype("u1"), size=2 * round(tol / CELL) + 1, axis=0
            )
            > 0
        )
        for block, cols in [("all", None)] + [
            (str(i + 1), c) for i, c in enumerate(blocks)
        ]:
            roi = inside.copy()
            if cols is not None:
                roi &= (x >= cols[0] * CELL) & (x <= cols[-1] * CELL)
            for name, im in pics.items():
                score = im[roi]
                top = score >= np.quantile(score, 0.95)
                allrows.append(
                    dict(
                        method=name,
                        block=block,
                        tolerance_cm=int(tol * 100),
                        pixels=int(roi.sum()),
                        positive_fraction=near[roi].mean(),
                        average_precision=ap(near[roi], score),
                        top5_median_distance_cm=np.median(dist[roi][top]) * 100,
                        top5_hit_rate=near[roi][top].mean(),
                    )
                )
    write_csv(out / "二维界面评分.csv", allrows)
    np.savez_compressed(
        out / "二维对照矩阵.npz",
        x=x[0],
        z=z[:, 0],
        truth=ref,
        mask=inside,
        edges=edges,
        **{k: v.astype("f4") for k, v in pics.items()},
    )
    for r in allrows:
        if r["block"] == "all" and r["tolerance_cm"] == 4:
            print(
                r["method"],
                round(r["average_precision"], 4),
                round(r["top5_hit_rate"], 4),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DEFAULT)
    p.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parents[1] / "结果"
    )
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    benchmark(a.data, a.out)
