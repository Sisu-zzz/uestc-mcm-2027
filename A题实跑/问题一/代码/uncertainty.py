"""Jackknife+ prediction intervals in units of labelled acquisition groups."""

import argparse
from pathlib import Path
import numpy as np
from capture import average_groups, process_background
from estimators import estimate, fit
from evaluate import load_capture, write_csv


def intervals(data, out):
    mat = data["material"]
    num = data["number"]
    y = data["distance"]
    tr = np.flatnonzero((mat != "empty") & (num % 2 == 1))
    te = np.flatnonzero((mat != "empty") & (num % 2 == 0))
    clean = average_groups(process_background(data, "gated")[0], data["groups"])
    low = []
    high = []
    for i in tr:
        model = fit(clean, y, mat, tr[tr != i])
        err = abs(estimate(clean[i], mat[i], model)["qips_phase"] - y[i])
        p = np.array([estimate(clean[j], mat[j], model)["qips_phase"] for j in te])
        low.append(p - err)
        high.append(p + err)
    alpha = 0.05
    n = len(tr)
    lo = np.sort(low, axis=0)[int(np.floor((n + 1) * alpha)) - 1]
    hi = np.sort(high, axis=0)[int(np.ceil((n + 1) * (1 - alpha))) - 1]
    rows = [
        dict(
            material=mat[j],
            group=num[j],
            lower_cm=l,
            upper_cm=h,
            label_cm=y[j],
            covered=int(l <= y[j] <= h),
        )
        for j, l, h in zip(te, lo, hi)
    ]
    write_csv(out / "prediction_intervals.csv", rows)
    print("covered", sum(r["covered"] for r in rows), len(te), "median width cm", np.median(hi - lo))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cache", type=Path)
    a = p.parse_args()
    intervals(load_capture(a.data, 1, a.cache), a.out)
