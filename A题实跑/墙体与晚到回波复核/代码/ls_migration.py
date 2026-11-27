"""Wave-equation data, first-arrival forward operator, and CGLS reflectivity estimates."""

import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from numpy.ctypeslib import ndpointer
from scipy import ndimage, signal
import skfmm
from skimage.filters import gaussian
from public_transfer import C, CELL, DT, SOURCE_PEAK, DEFAULT, ap, write_csv


class Migration:
    def __init__(self, model, nt, library):
        self.shape = model.shape
        self.nt = nt
        iz, ix = np.indices(model.shape)
        z = iz * CELL
        self.shots = model.shape[1] // 2
        shape = (self.shots, model.size)
        self.indices = np.empty(shape, "i4")
        self.a = np.empty(shape, "f4")
        self.b = np.empty(shape, "f4")
        for j in range(self.shots):
            k = j * 2
            source = np.ones(model.shape)
            source[0, k] = 0
            tau = skfmm.travel_time(source, C / np.sqrt(model), dx=CELL)
            q = (2 * tau + SOURCE_PEAK) / DT
            left = np.clip(q.astype(int), 0, nt - 2)
            frac = np.clip(q - left, 0, 1)
            dx = (ix - k) * CELL
            aperture = np.exp(-0.5 * (dx / (0.8 * np.maximum(z, 0.18))) ** 2)
            w = aperture / np.maximum(np.hypot(dx, z), 0.18)
            w *= (iz >= 5) & (q >= 0) & (q < nt - 1)
            self.indices[j] = left.ravel()
            self.a[j] = (w * (1 - frac)).ravel()
            self.b[j] = (w * frac).ravel()
        t = np.arange(-125, 126) * DT
        v = (np.pi * 0.5 * t) ** 2
        h = (1 - 2 * v) * np.exp(-v)
        self.wavelet = h[None, :] / np.linalg.norm(h)
        self.lib = ctypes.CDLL(str(library))
        integer = ndpointer(dtype="i4", flags="C_CONTIGUOUS")
        float32 = ndpointer(dtype="f4", flags="C_CONTIGUOUS")
        double = ndpointer(dtype="f8", flags="C_CONTIGUOUS")
        for fn in (self.lib.forward, self.lib.adjoint):
            fn.argtypes = [ctypes.c_int] * 3 + [
                integer,
                integer,
                float32,
                float32,
                double,
                double,
            ]
            fn.restype = None

    def convolution(self, y):
        return np.ascontiguousarray(
            signal.fftconvolve(y, self.wavelet, axes=1, mode="same")
        )

    def direct(self, m, ids):
        profile = np.zeros((len(ids), self.nt))
        self.lib.forward(
            m.size,
            self.nt,
            len(ids),
            ids,
            self.indices,
            self.a,
            self.b,
            np.ascontiguousarray(m),
            profile,
        )
        return self.convolution(profile)

    def adjoint(self, y, ids):
        model = np.zeros(np.prod(self.shape))
        self.lib.adjoint(
            model.size,
            self.nt,
            len(ids),
            ids,
            self.indices,
            self.a,
            self.b,
            self.convolution(y),
            model,
        )
        return model

    def preconditioner(self, ids):
        energy = np.zeros(self.a.shape[1])
        for j in ids:
            energy += self.a[j] ** 2 + self.b[j] ** 2
        return 1 / np.sqrt(np.maximum(energy, 0.01 * np.median(energy[energy > 0])))


def sparse_solutions(operator, train, y, pre):
    def direct(x):
        return operator.direct(pre * x, train)

    def adj(y):
        return pre * operator.adjoint(y, train)

    grad0 = adj(y)
    v = grad0 / np.linalg.norm(grad0)
    for _ in range(8):
        v = adj(direct(v))
        v /= np.linalg.norm(v)
    lipschitz = 1.05 * np.sum(direct(v) ** 2)
    for fraction in (0.01, 0.03, 0.10):
        penalty = fraction * np.max(abs(grad0))
        x = np.zeros_like(v)
        accelerated = x.copy()
        t = 1.0
        L = lipschitz
        for _ in range(30):
            current_residual = direct(accelerated) - y
            gradient = adj(current_residual)
            while True:
                estimate = accelerated - gradient / L
                new = np.sign(estimate) * np.maximum(abs(estimate) - penalty / L, 0.0)
                step = new - accelerated
                predstep = direct(step)
                if np.vdot(predstep, predstep) <= L * np.vdot(step, step) * (1 + 1e-10):
                    break
                L *= 2
            next_t = (1 + np.sqrt(1 + 4 * t * t)) / 2
            accelerated = new + (t - 1) / next_t * (new - x)
            x = new
            t = next_t
        yield fraction, pre * x


def run(root, out):
    src = root / "gpr/00SyntheticModel/01Migration/reverse_time_migration"
    eps = np.load(src / "OverThrust.npy")
    ep = gaussian(eps, sigma=30, preserve_range=True)
    ep[:5] = 1
    measured = np.ascontiguousarray(
        (np.load(src / "forward_without_air.npy") - np.load(src / "direct.npy")).T
    )
    measured /= np.sqrt(np.mean(measured**2))
    with tempfile.TemporaryDirectory() as work:
        lib = Path(work) / "spread.so"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-O3",
                "-std=c++11",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("spread.cpp")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        operator = Migration(ep, measured.shape[1], lib)
    ids = np.arange(len(measured), dtype="i4")
    rng = np.random.default_rng(261126)
    m0 = rng.normal(size=eps.size)
    d0 = rng.normal(size=measured.shape)
    lhs = np.vdot(operator.direct(m0, ids), d0)
    rhs = np.vdot(m0, operator.adjoint(d0, ids))
    dot_err = float(abs(lhs - rhs) / max(abs(lhs), abs(rhs)))
    assert dot_err < 1e-8
    iz, ix = np.indices(eps.shape)
    roi = (ix >= 20) & (ix <= eps.shape[1] - 21) & (iz >= 10) & (iz <= 140)
    e = np.sqrt(eps)
    ref = np.zeros_like(e)
    ref[1:] = abs((e[1:] - e[:-1]) / (e[1:] + e[:-1]))
    edges = ref >= np.median(ref[roi & (ref > 0)])
    labels = {
        tol: ndimage.maximum_filter1d(
            edges.astype("u1"), 2 * round(tol / (CELL * 100)) + 1, axis=0
        )
        > 0
        for tol in (2, 4, 6)
    }
    blocks = [("all", roi)] + [
        (str(k + 1), roi & (ix >= w[0]) & (ix <= w[-1]))
        for k, w in enumerate(np.array_split(np.flatnonzero(roi.any(axis=0)), 8))
    ]
    rows = []
    fits = []
    sparse_rows = []
    sparse_fits = []
    for split, train in [("full", ids), ("four_of_five", ids[ids % 5 != 2])]:
        test = ids[ids % 5 == 2]
        pre = operator.preconditioner(train)
        y = measured[train]
        residual = y.copy()
        x = np.zeros(eps.size)
        grad = pre * operator.adjoint(residual, train)
        p = grad.copy()
        squared = np.vdot(grad, grad)
        for it in range(1, 25):
            predicted = operator.direct(pre * p, train)
            alpha = squared / np.vdot(predicted, predicted)
            x += alpha * p
            residual -= alpha * predicted
            if it in (4, 12, 24):
                m = pre * x
                envelope = abs(signal.hilbert(m.reshape(eps.shape), axis=0))
                for tol, lab in labels.items():
                    for block, mask in blocks:
                        rows.append(
                            dict(
                                split=split,
                                iteration=it,
                                tolerance_cm=tol,
                                block=block,
                                AP=ap(lab[mask], envelope[mask]),
                            )
                        )
                fit = dict(
                    split=split,
                    iteration=it,
                    train_relative_mse=float(
                        np.vdot(residual, residual) / np.vdot(y, y)
                    ),
                    holdout_relative_mse="",
                )
                if split == "four_of_five":
                    err = operator.direct(m, test) - measured[test]
                    fit["holdout_relative_mse"] = float(
                        np.vdot(err, err) / np.vdot(measured[test], measured[test])
                    )
                fits.append(fit)
            new = pre * operator.adjoint(residual, train)
            new_squared = np.vdot(new, new)
            p = new + (new_squared / squared) * p
            squared = new_squared
        for fraction, m in sparse_solutions(operator, train, y, pre):
            envelope = abs(signal.hilbert(m.reshape(eps.shape), axis=0))
            for tol, lab in labels.items():
                for block, mask in blocks:
                    sparse_rows.append(
                        dict(
                            split=split,
                            lambda_fraction=fraction,
                            tolerance_cm=tol,
                            block=block,
                            AP=ap(lab[mask], envelope[mask]),
                        )
                    )

            def relative_error(use):
                obs = measured[use]
                error = operator.direct(m, use) - obs
                return float(np.vdot(error, error) / np.vdot(obs, obs))

            sparse_fits.append(
                dict(
                    split=split,
                    lambda_fraction=fraction,
                    train_relative_mse=relative_error(train),
                    holdout_relative_mse=relative_error(test)
                    if split == "four_of_five"
                    else "",
                )
            )
    write_csv(out / "稀疏偏移界面评分.csv", sparse_rows)
    write_csv(out / "稀疏偏移回波预测.csv", sparse_fits)
    write_csv(out / "最小二乘界面评分.csv", rows)
    write_csv(out / "最小二乘回波预测.csv", fits)
    (out / "最小二乘算子检验.json").write_text(
        json.dumps(
            dict(
                relative_dot_error=dot_err,
                main_iterations=12,
                holdout_indices_zero_based=ids[ids % 5 == 2].tolist(),
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        [
            (r["split"], r["iteration"], r["AP"])
            for r in rows
            if r["tolerance_cm"] == 4 and r["block"] == "all"
        ]
    )
    print(fits)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DEFAULT)
    p.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parents[1] / "结果"
    )
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    run(a.data, a.out)
