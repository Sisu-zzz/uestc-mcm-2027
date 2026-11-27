"""Form each local image from its own records. Attach global origins only during scoring."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CODE = ROOT / "A题实跑/问题三/代码"
sys.path.insert(0, str(CODE))
from metal import PointModel, peaks
from scene import read_scene, remove_stationary
from volume import focus, make_maps


WINDOWS = {
    "left13": np.arange(13),
    "right13": np.arange(14, 27),
    "odd13": np.arange(0, 26, 2),
    "even13": np.arange(1, 27, 2),
    "left9": np.arange(9),
    "middle9": np.arange(9, 18),
    "right9": np.arange(18, 27),
}
COMPARISONS = (
    ("odd13", "even13"),
    ("left13", "right13"),
    ("left9", "middle9"),
    ("middle9", "right9"),
    ("left9", "right9"),
)
DEPTHS = {"spade": 79, "column": 146, "late": 205}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def refine(model, ids, seed):
    spans = np.array([4.0, 4.0, 6.0])
    low = np.maximum(seed - spans, [-130, 0, 20])
    high = np.minimum(seed + spans, [130, 250, 80])
    objective = lambda point: -model.weighted(point, ids)
    result = minimize(
        objective,
        seed,
        method="Nelder-Mead",
        bounds=list(zip(low, high)),
        options={
            "initial_simplex": np.vstack((seed, seed + np.diag([0.65, 0.65, 0.75]))),
            "xatol": 0.015,
            "fatol": 0.001,
            "maxiter": 180,
        },
    )
    return result.x


def local_image(raw, local_tx, prepared=None):
    ids = np.arange(len(local_tx))
    spectra = remove_stationary(raw, ids) if prepared is None else prepared
    axes, parts = focus(spectra, local_tx, 0.8, axes_x=np.arange(-130, 130.1, 2.5))
    maps = make_maps(parts, [0, 1, 2])
    model = PointModel(spectra, local_tx)
    rows = []
    for method in ("soft", "das"):
        candidates = peaks(maps[method], axes)
        for rank, (amplitude, seed) in enumerate(candidates, 1):
            x, y, z = refine(model, ids, seed)
            rows.append(
                dict(
                    method=method,
                    rank=rank,
                    grid_x=seed[0],
                    grid_y=seed[1],
                    grid_z=seed[2],
                    x=x,
                    y=y,
                    z=z,
                    amplitude=amplitude,
                    db_to_first=20 * np.log10(amplitude / candidates[0][0]),
                )
            )
    return axes, maps["soft"].max(axis=2), rows


def score(peaks_table):
    rows = []
    for left, right in COMPARISONS:
        separation = 5 * int(WINDOWS[right][0] - WINDOWS[left][0])
        for method in ("soft", "das"):
            for label, depth in DEPTHS.items():
                ends = []
                for window in (left, right):
                    matches = [
                        r
                        for r in peaks_table
                        if r["window"] == window
                        and r["method"] == method
                        and abs(r["grid_y"] - depth) <= 15
                        and r["rank"] <= 3
                    ]
                    ends.append(matches[0] if matches else None)
                a, b = ends
                row = dict(
                    left=left,
                    right=right,
                    candidate=label,
                    method=method,
                    reference_shift_cm=separation,
                    left_rank=a["rank"] if a else None,
                    right_rank=b["rank"] if b else None,
                    observed_shift_cm=None,
                    dx_residual_cm=None,
                    dy_cm=None,
                    dz_cm=None,
                    closure_cm=None,
                )
                if a and b:
                    diff = np.array([a[k] - b[k] for k in ("x", "y", "z")])
                    dx, dy, dz = diff - np.array([separation, 0, 0])
                    row.update(
                        observed_shift_cm=diff[0],
                        dx_residual_cm=dx,
                        dy_cm=dy,
                        dz_cm=dz,
                        closure_cm=np.linalg.norm([dx, dy, dz]),
                    )
                rows.append(row)
    return rows


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    (attachments,) = (ROOT / "竞赛题目").glob("A*/附件")
    calibration = ROOT / "A题实跑/问题一/结果/改进验证/calibration_model.npz"
    with np.load(calibration) as data:
        raw, tx, _ = read_scene(attachments, dict(data), "metal")
    projections, all_peaks = {}, []
    for name, subset in WINDOWS.items():
        local_tx = tx[subset] - tx[subset[0]]
        axes, projections[name], rows = local_image(raw[subset], local_tx)
        all_peaks.extend(dict(window=name, **row) for row in rows)
        print(
            name,
            [
                (r["rank"], round(r["x"], 1), round(r["y"], 1), round(r["z"], 1))
                for r in rows
                if r["method"] == "soft" and r["rank"] <= 3
            ],
            flush=True,
        )
    np.savez_compressed(out / "短段俯视图.npz", x=axes[0], y=axes[1], **projections)
    write_csv(out / "全域峰表.csv", all_peaks)
    write_csv(out / "视角差.csv", score(all_peaks))
    manifest = [
        {
            "window": name,
            "stations_1_based": (indices + 1).tolist(),
            "relative_spacing_cm": np.diff(tx[indices]).tolist()[0],
        }
        for name, indices in WINDOWS.items()
    ]
    (out / "分段清单.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE)
    main(parser.parse_args().out)
