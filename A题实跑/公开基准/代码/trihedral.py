"""Post-hoc three-mirror travel time on the registered calibration reflector."""

import argparse
import ctypes
import csv
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numpy.ctypeslib import ndpointer
from scipy import fft, optimize

from corner import C, SPLITS, read_inputs
from get_data import DEFAULT


def predict(data):
    tx, rx, freq, signal = read_inputs(data)
    mid = (tx[:, None] + rx[None]) / 2
    centers, inv = np.unique(mid.reshape(-1, 3).round(10), axis=0, return_inverse=True)
    halves = np.indices(mid.shape[:2])[0].ravel() % 2
    groups = np.zeros((len(centers), 2, len(freq)), dtype="c16")
    np.add.at(groups, (inv.ravel(), halves), signal.reshape(-1, len(freq)))
    nfft = 1024
    echo = np.ascontiguousarray(fft.ifft(groups, n=nfft, axis=-1) * nfft, dtype="c8")
    axes = [
        np.linspace(-0.15, 0.15, 61),
        np.linspace(-0.15, 0.15, 61),
        np.linspace(0.15, 0.50, 71),
    ]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    scores = np.empty((len(grid), 3))
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "trihedral.so"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-O3",
                "-shared",
                "-fPIC",
                "-std=c++11",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        fn = ctypes.CDLL(str(lib)).scan_trihedral
        dbl = ndpointer(dtype="f8", flags="C_CONTIGUOUS")
        fn.argtypes = (
            [ctypes.c_int] * 3
            + [dbl, dbl, ndpointer(dtype="c8", flags="C_CONTIGUOUS")]
            + [ctypes.c_double] * 3
            + [dbl]
        )
        fn.restype = None

        def chunk(ix):
            fn(
                len(ix),
                len(centers),
                nfft,
                grid[ix],
                centers,
                echo,
                freq[0],
                np.diff(freq).mean(),
                C,
                scores[ix[0] : ix[-1] + 1],
            )

        with ThreadPoolExecutor(max_workers=min(6, os.cpu_count() or 2)) as pool:
            list(pool.map(chunk, np.array_split(np.arange(len(grid)), 60)))

    result = []
    for split, name in enumerate(SPLITS):
        spec = groups.sum(axis=1) if split == 0 else groups[:, split - 1]
        active = np.any(abs(spec) > 0, axis=1)
        mid = centers[active]
        data_active = spec[active]

        def objective(q):
            tau = 2 * np.linalg.norm(mid - q, axis=1) / C
            return -abs(np.sum(data_active * np.exp(2j * np.pi * tau[:, None] * freq)))

        seeds = []
        for idx in np.argsort(-scores[:, split]):
            if all(np.linalg.norm(grid[idx] - p) > 0.015 for p in seeds):
                seeds.append(grid[idx])
            if len(seeds) == 3:
                break
        sols = []
        for p in seeds:
            limits = [
                (max(x[0], v - 0.0075), min(x[-1], v + 0.0075)) for x, v in zip(axes, p)
            ]
            sols.append(
                optimize.minimize(
                    objective,
                    p,
                    method="Nelder-Mead",
                    bounds=limits,
                    options={
                        "initial_simplex": np.vstack([p, p + np.eye(3) * 0.0007]),
                        "xatol": 1e-5,
                        "fatol": 1e-7,
                        "maxiter": 150,
                    },
                )
            )
        best = min(sols, key=lambda s: s.fun)
        result.append(
            dict(
                split=name,
                method="trihedral_three_reflections",
                x_m=best.x[0],
                y_m=best.x[1],
                z_m=best.x[2],
            )
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DEFAULT)
    p.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parents[1] / "结果"
    )
    a = p.parse_args()
    rows = predict(a.data)
    # Read registered geometry reference only after all three searches have finished.
    with (a.out / "三维角顶点评分.csv").open(encoding="utf-8-sig") as src:
        refrow = next(csv.DictReader(src))
    ref = np.array([float(refrow["ref_" + k + "_m"]) for k in "xyz"])
    for row in rows:
        row["error_mm"] = (
            np.linalg.norm(np.array([row[k + "_m"] for k in "xyz"]) - ref) * 1000
        )
    with (a.out / "三维三次反射追加试验.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as dst:
        w = csv.DictWriter(dst, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(rows)
