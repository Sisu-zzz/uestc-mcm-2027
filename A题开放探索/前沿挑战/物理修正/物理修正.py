"""Author-matrix nonlinear scattering inversion. Reference images of measured cases are never indexed here."""

import csv
import gc
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy import linalg as la
from scipy.ndimage import binary_dilation
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
BASE = Path("/Users/sisu/Datasets/数学建模公开基准/SingleTX-EISP")
OUTPUTS = PROJECT / "A题实跑/独立实测对标/结果/官方推理"
CASES = {"FDE": 8, "FDI": 8, "FTD": 18}


def write(name, rows):
    with (HERE / name).open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def load_matrices(case):
    with (BASE / f"legacy/data/test/IF/{case}_test.pkl").open("rb") as f:
        p = pickle.load(f)
    params = p["params"]
    data = p["data"]
    # Discard the reference image without inspecting its values.
    data.pop("epsilon_gt", None)
    factor = (
        -1j
        * (2 * np.pi * 3e8 / params["lam_0"])
        * 8.85e-12
        * (2 * params["MAX"] / (params["Mx"] - 1)) ** 2
    )
    return data, factor


def as_complex(data, key, subset):
    return (
        data[key + "_real"][subset].astype(np.complex128)
        + 1j * data[key + "_imag"][subset]
    )


def norm(a):
    return float(np.linalg.norm(a))


class Forward:
    def __init__(self, data, q, ids):
        self.phi = as_complex(data, "Phi_mat", np.ix_(ids, ids))
        self.ei = as_complex(data, "E_inc", (ids, slice(None)))
        # The advanced-index axis stays last for a contiguous three-dimensional array.
        self.r = np.ascontiguousarray(
            as_complex(data, "R_mat", (slice(None), slice(None), ids))
        )
        self.q = q
        self.diag = np.diag_indices(len(ids))

    def solve(self, chi):
        a = -self.q * chi[:, None] * self.phi
        a[self.diag] += 1
        lu = la.lu_factor(a, check_finite=False, overwrite_a=True)
        j = la.lu_solve(lu, self.q * chi[:, None] * self.ei, check_finite=False)
        total = self.ei + self.phi @ j
        f = np.einsum("trp,pt->rt", self.r, j, optimize=False)
        return f, total, lu


def report_residual(f, obs, train):
    alpha = (f[train].conj() * obs[train]).sum(axis=0) / np.maximum(
        (abs(f[train]) ** 2).sum(axis=0), 1e-60
    )
    fitted = f * alpha
    return alpha, fitted - obs


def synth():
    records = []
    for case, nt in [("FDE", 8), ("FTD", 18)]:
        data, q = load_matrices(case)
        with np.load(BASE / f"calibration/train{nt}_first16.npz") as d:
            imgs = d["epsilon_gt"][:4]
            obs = as_complex(d, "E_s", slice(0, 4))
        for k, (truth, y) in enumerate(zip(imgs, obs)):
            for order in ["F", "C"]:
                chi = truth.ravel(order=order).astype(float) - 1
                ids = np.flatnonzero(abs(chi) > 1e-6)
                fw = Forward(data, q, ids)
                f, *_ = fw.solve(chi[ids])
                a, r = report_residual(f, y, np.ones(len(f), bool))
                records.append(
                    dict(
                        nt=nt,
                        object=k,
                        order=order,
                        raw_relative=norm(f - y) / norm(y),
                        gain_relative=norm(r) / norm(y),
                        median_gain_mod=np.median(abs(a)),
                    )
                )
        del data, fw
        gc.collect()
    write("合成约定核对.csv", records)
    avg = {
        order: np.mean([r["gain_relative"] for r in records if r["order"] == order])
        for order in ["F", "C"]
    }
    best = min(avg, key=avg.get)
    for nt in [8, 18]:
        picked = min(
            ("F", "C"),
            key=lambda o: np.mean(
                [
                    r["gain_relative"]
                    for r in records
                    if r["nt"] == nt and r["order"] == o
                ]
            ),
        )
        if picked != best:
            raise RuntimeError("The two synthetic geometries disagree")
    (HERE / "正演约定.json").write_text(
        json.dumps(dict(matrix_order=best, mean_residual=avg), indent=2) + "\n"
    )
    print("synthetic", avg, flush=True)


class Objective:
    def __init__(self, fw, obs, anchor, mask, order):
        self.fw, self.obs, self.anchor = fw, obs, anchor
        self.train = np.arange(len(obs)) % 4 != 0
        self.test = ~self.train
        self.den = float(np.sum(abs(obs[self.train]) ** 2))
        grid = np.full(mask.size, -1, int)
        grid[np.flatnonzero(mask.ravel(order=order))] = np.arange(len(anchor))
        grid = grid.reshape(mask.shape, order=order)
        edges = []
        for left, right in [(grid[1:], grid[:-1]), (grid[:, 1:], grid[:, :-1])]:
            present = (left >= 0) & (right >= 0)
            edges.extend(zip(left[present], right[present]))
        self.i, self.j = np.array(edges).T
        self.last_x = None

    def evaluate(self, x):
        if self.last_x is not None and np.array_equal(x, self.last_x):
            return self.last
        f, total, lu = self.fw.solve(x)
        alpha, r = report_residual(f, self.obs, self.train)
        train_r = r.copy()
        train_r[self.test] = 0
        # Derivative of the variable-projection loss; the fitted complex source gains are stationary.
        rhs = np.einsum(
            "trp,rt->pt", self.fw.r.conj(), train_r * alpha.conj(), optimize=False
        )
        adj = la.lu_solve(lu, rhs, trans=2, check_finite=False)
        gradient = 2 * np.sum((adj.conj() * self.fw.q * total).real, axis=1) / self.den
        delta = x - self.anchor
        edge = delta[self.i] - delta[self.j]
        val = (
            np.sum(abs(r[self.train]) ** 2) / self.den
            + 0.03 * np.mean(delta**2)
            + 0.01 * np.mean(edge**2)
        )
        gradient += 0.06 * delta / len(delta)
        gradient += (
            0.02
            * (
                np.bincount(self.i, weights=edge, minlength=len(x))
                - np.bincount(self.j, weights=edge, minlength=len(x))
            )
            / len(edge)
        )
        meta = dict(
            fit_res=norm(r[self.train]) / norm(self.obs[self.train]),
            hold_res=norm(r[self.test]) / norm(self.obs[self.test]),
            raw_fit_res=norm((f - self.obs)[self.train]) / norm(self.obs[self.train]),
            raw_hold_res=norm((f - self.obs)[self.test]) / norm(self.obs[self.test]),
            gain_abs_min=float(abs(alpha).min()),
            gain_abs_max=float(abs(alpha).max()),
        )
        self.last_x = x.copy()
        self.last = (float(val), gradient, meta)
        return self.last

    def value(self, x):
        val, grad, _ = self.evaluate(x)
        return val, grad


def gradient_check(data, q, order):
    rng = np.random.default_rng(1939)
    mask = np.zeros((64, 64), bool)
    mask[28:34, 30:36] = True
    ids = np.flatnonzero(mask.ravel(order=order))
    fw = Forward(data, q, ids)
    x = rng.uniform(0.1, 0.5, len(ids))
    obs = fw.solve(rng.uniform(0.15, 0.55, len(ids)))[0]
    obj = Objective(fw, obs, x.copy(), mask, order)
    direction = rng.normal(size=len(x))
    direction /= norm(direction)
    expected = obj.value(x)[1] @ direction
    h = 1e-5
    fd = (obj.value(x + h * direction)[0] - obj.value(x - h * direction)[0]) / (2 * h)
    rel = abs(fd - expected) / max(abs(fd), abs(expected), 1e-12)
    assert rel < 1e-5, rel
    return dict(
        central_difference=float(fd), adjoint=float(expected), relative_error=float(rel)
    )


def optimize_prior(obj, anchor, case, rows):
    steps = {}
    niter = 0

    def record(x):
        val, _, meta = obj.evaluate(x)
        steps[niter] = (x.copy(), meta)
        rows.append(dict(case=case, step=niter, objective=val, **meta))

    def cb(x):
        nonlocal niter
        niter += 1
        if niter in (1, 2, 4, 8, 12):
            record(x)

    record(anchor)
    bounds = list(zip(np.maximum(0, anchor - 0.4), np.minimum(4, anchor + 0.4)))
    opt = minimize(
        obj.value,
        anchor,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        callback=cb,
        options=dict(maxiter=12, maxls=15, gtol=1e-9, ftol=1e-12),
    )
    best = min(steps, key=lambda s: steps[s][1]["hold_res"])
    improvement = 1 - steps[best][1]["hold_res"] / steps[0][1]["hold_res"]
    adopt = improvement >= 0.01
    return steps, best, improvement, adopt


def predict():
    order = json.loads((HERE / "正演约定.json").read_text())["matrix_order"]
    rows = []
    summ = []
    for case, nt in CASES.items():
        start = time.monotonic()
        data, q = load_matrices(case)
        if case == "FDE":
            (HERE / "伴随梯度核对.json").write_text(
                json.dumps(gradient_check(data, q, order), indent=2) + "\n"
            )
        batch = OUTPUTS / f"{case}_N{nt}/predictions/batch_000000.npz"
        with np.load(batch) as d:
            pred = d["eps_pred"][0].reshape(
                (64, 64), order=str(d["flatten_order"].item())
            )
        chi = np.maximum(0, pred.astype(float) - 1)
        support = binary_dilation(chi > 0.1, iterations=1)
        ids = np.flatnonzero(support.ravel(order=order))
        anchor = chi.ravel(order=order)[ids]
        fw = Forward(data, q, ids)
        obs = as_complex(data, "E_s", 0)
        del data
        gc.collect()
        obj = Objective(fw, obs, anchor, support, order)
        steps, best, improvement, adopt = optimize_prior(obj, anchor, case, rows)

        def image(x):
            flat = np.ones(4096, float)
            flat[ids] += x
            return flat.reshape((64, 64), order=order)

        best_image = image(steps[best][0])
        chosen = best_image if adopt else pred
        np.savez_compressed(
            HERE / f"{case}_predictions.npz",
            baseline=pred,
            anchor=image(anchor),
            best_iterate=best_image,
            selected=chosen,
        )
        summ.append(
            dict(
                case=case,
                angles=nt,
                pixels=len(ids),
                best_step=best,
                retained=int(adopt),
                hold_relative_gain=improvement,
                seconds=time.monotonic() - start,
                source_sha256=hashlib.sha256(batch.read_bytes()).hexdigest(),
            )
        )
        print(case, summ[-1], steps[0][1], steps[best][1], flush=True)
    write("散射残差轨迹.csv", rows)
    write("无标签选择.csv", summ)


if __name__ == "__main__":
    {"synthetic": synth, "predict": predict}[sys.argv[1]]()
