"""Blind peak search and subsequent scoring against the single trihedral vertex."""

import argparse
import ctypes
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from numpy.ctypeslib import ndpointer
from scipy import fft, optimize, linalg
from get_data import DEFAULT
import csv

C = 299792458.0
METHODS = ["DAS", "soft_CF", "full_CF", "TR_MUSIC_rank1"]
SPLITS = ["all", "tx_even_index", "tx_odd_index"]


def read_inputs(data):
    base = data / "corner/data"
    tx, rx = [
        np.loadtxt(base / n, delimiter=",", skiprows=1)[1:95].copy()
        for n in ("Tx.dat", "Rx.dat")
    ]
    d = np.load(base / "corner_reflector/signal.npz")
    return tx, rx, d["fvec"].ravel().astype("f8"), np.ascontiguousarray(d["signal"])


def make_subspaces(s):
    # Left singular vector describes TX steering, conjugated right vector RX steering.
    u = []
    v = []
    for m in np.moveaxis(s, 2, 0):
        a, _, vh = linalg.svd(m, full_matrices=False, check_finite=False)
        u.append(a[:, 0])
        v.append(vh[0, :])
    return np.array(u), np.array(v)


def music(disttx, distrx, f, u, v):
    # One dimension for each point and each frequency; missing TX/RX rows are removed upstream.
    loss = 0.0
    for k in range(len(f)):
        wave = -2j * np.pi * f[k] / C
        a = np.abs(np.exp(wave * disttx) @ u[k].conj()) ** 2 / disttx.shape[1]
        b = np.abs(np.exp(wave * distrx) @ v[k].conj()) ** 2 / distrx.shape[1]
        loss += (2 - a - b) / 2
    return 1 / np.maximum(loss / len(f), 1e-8)


def coherent_grid(points, tx, rx, f, s):
    nf = len(f)
    nfft = 1024
    waves = np.ascontiguousarray(fft.ifft(s, n=nfft, axis=2) * nfft, dtype="c8")
    lo, hi = points.min(axis=0), points.max(axis=0)

    def farthest_leg(antennas):
        return np.linalg.norm(
            np.maximum(abs(lo - antennas), abs(hi - antennas)), axis=1
        ).max()

    max_delay = (farthest_leg(tx) + farthest_leg(rx)) / C
    if max_delay * np.diff(f).mean() * nfft >= nfft - 1:
        raise ValueError("Search volume exceeds the interpolation time window")
    live = np.ascontiguousarray(np.any(s != 0, axis=2), dtype="i4")
    dest = np.empty((len(points), 3, 3), "f8")
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "beam.so"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++11",
                "-O3",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("corner_grid.cpp")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        op = ctypes.CDLL(str(lib)).scan
        dbl = ndpointer(dtype="f8", flags="C_CONTIGUOUS")
        op.argtypes = (
            [ctypes.c_int] * 5
            + [
                dbl,
                dbl,
                dbl,
                ndpointer(dtype="c8", flags="C_CONTIGUOUS"),
                ndpointer(dtype="i4", flags="C_CONTIGUOUS"),
            ]
            + [ctypes.c_double] * 3
            + [dbl]
        )
        op.restype = None

        def chunk(ix):
            op(
                len(ix),
                len(tx),
                len(rx),
                nf,
                nfft,
                np.ascontiguousarray(points[ix]),
                tx,
                rx,
                waves,
                live,
                f[0],
                float(np.diff(f).mean()),
                C,
                dest[ix[0] : ix[-1] + 1],
            )

        with ThreadPoolExecutor(max_workers=min(6, os.cpu_count() or 2)) as ex:
            list(ex.map(chunk, np.array_split(np.arange(len(points)), 48)))
    return dest


def search(data, out):
    tx, rx, f, s = read_inputs(data)
    assert np.allclose(np.diff(f), np.diff(f).mean(), rtol=1e-4)
    axes = [
        np.linspace(-0.15, 0.15, 61),
        np.linspace(-0.15, 0.15, 61),
        np.linspace(0.15, 0.50, 71),
    ]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    coarse = coherent_grid(points, tx, rx, f, s)
    predicted = []
    for g, inds in enumerate(
        (np.arange(len(tx)), np.arange(0, len(tx), 2), np.arange(1, len(tx), 2))
    ):
        d = s[inds]
        t = tx[inds]
        r = rx.copy()
        active_t = np.any(d != 0, axis=(1, 2))
        active_r = np.any(d != 0, axis=(0, 2))
        t = t[active_t]
        r = r[active_r]
        d = d[active_t][:, active_r]
        good = np.any(d != 0, axis=2)
        u, v = make_subspaces(d)
        sub = np.linspace(0, len(f) - 1, 8, dtype=int)
        mus = []
        for pp in np.array_split(points, 200):
            dt = np.linalg.norm(pp[:, None] - t[None], axis=2)
            dr = np.linalg.norm(pp[:, None] - r[None], axis=2)
            mus.append(music(dt, dr, f[sub], u[sub], v[sub]))
        for j, name in enumerate(METHODS):
            score = np.concatenate(mus) if j == 3 else coarse[:, g, j]
            order = np.argsort(-score)
            seeds = []
            for idx in order:
                if all(np.linalg.norm(points[idx] - p) > 0.015 for p in seeds):
                    seeds.append(points[idx])
                if len(seeds) == 3:
                    break

            def value(q):
                dt = np.linalg.norm(t - q, axis=1)
                dr = np.linalg.norm(r - q, axis=1)
                if j == 3:
                    return float(music(dt[None], dr[None], f, u, v)[0])
                k = 2j * np.pi * f / C
                wt = np.exp(dt[:, None] * k)
                wr = np.exp(dr[:, None] * k)
                pairs = np.einsum("irf,if,rf->ir", d, wt, wr, optimize=False)[good]
                total = abs(pairs.sum())
                cf = total**2 / (len(pairs) * np.vdot(pairs, pairs).real)
                return float(total / len(pairs) * [1, 0.25 + 0.75 * np.sqrt(cf), cf][j])

            vals = []
            for p in seeds:
                opts = [
                    (max(a[0], val - 0.0075), min(a[-1], val + 0.0075))
                    for a, val in zip(axes, p)
                ]
                sol = optimize.minimize(
                    lambda q: -value(q),
                    p,
                    method="Nelder-Mead",
                    bounds=opts,
                    options={
                        "initial_simplex": np.vstack((p, p + np.diag([0.0007] * 3))),
                        "xatol": 0.00001,
                        "fatol": 1e-8,
                        "maxiter": 150,
                    },
                )
                vals.append((-sol.fun, sol.x.tolist()))
            best = max(vals, key=lambda z: z[0])
            predicted.append(
                dict(
                    split=SPLITS[g],
                    method=name,
                    x_m=best[1][0],
                    y_m=best[1][1],
                    z_m=best[1][2],
                    score=best[0],
                )
            )
        print(SPLITS[g], flush=True)
    (out / "三维盲选峰.json").write_text(json.dumps(predicted, indent=2) + "\n")


def score(data, out):
    base = data / "corner/data/corner_reflector"
    lines = (base / "mesh_recreated.obj").read_text().splitlines()
    pts = np.array(
        [[float(s) for s in l.split()[1:]] for l in lines if l.startswith("v ")]
    )
    faces = [set(int(s) for s in l.split()[1:]) for l in lines if l.startswith("f ")]
    common = set.intersection(*faces)
    assert len(common) == 1
    affine = np.array(
        json.loads((base / "alignment.json").read_text())["photogrammetry2radar"]
    )
    truth = (affine @ np.r_[pts[common.pop() - 1], 1])[:3]
    truth[0] *= -1
    rows = json.loads((out / "三维盲选峰.json").read_text())
    for row in rows:
        p = np.array([row[k] for k in ("x_m", "y_m", "z_m")])
        row.update(
            dict(
                ref_x_m=truth[0],
                ref_y_m=truth[1],
                ref_z_m=truth[2],
                error_mm=np.linalg.norm(p - truth) * 1000,
            )
        )
    with (out / "三维角顶点评分.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print([(r["method"], round(r["error_mm"], 3)) for r in rows if r["split"] == "all"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["predict", "score"])
    p.add_argument("--data", type=Path, default=DEFAULT)
    p.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parents[1] / "结果"
    )
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    (search if a.stage == "predict" else score)(a.data, a.out)
