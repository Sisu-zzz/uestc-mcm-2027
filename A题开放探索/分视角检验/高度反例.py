"""Compare the observed short-aperture height failure with ideal points and background controls."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from 短段成像 import DEPTHS, HERE, ROOT, WINDOWS, local_image, write_csv
from metal import PointModel
from scene import BAND, F, read_scene, remove_stationary, split_ids


def synthetic_fields(raw, tx, positions, relative_db):
    train, _ = split_ids(len(tx))
    power_shape = abs(remove_stationary(raw, train)[train]).mean(axis=(0, 1)) * BAND
    signal = np.zeros(raw.shape, dtype=np.complex128)
    pm = PointModel(raw, tx)
    for label, point in positions.items():
        lag, _ = pm.geometry(point)
        signal += (
            10 ** (relative_db[label] / 20)
            * power_shape[None, None, :]
            * np.exp(2j * np.pi * lag[:, :, None] * (1 - F))
        )
    rng = np.random.default_rng(261126)
    noise = (rng.normal(size=raw.shape) + 1j * rng.normal(size=raw.shape)) / np.sqrt(2)
    return {
        "ideal": signal.astype("c8"),
        "ideal_noise": (signal + 0.6 * power_shape * noise).astype("c8"),
    }


def height_profile(spec, tx, center):
    model = PointModel(spec, tx)
    ids = np.arange(len(tx))
    offsets = np.arange(-7.5, 7.51, 2.5)
    profile = []
    for z in np.arange(20, 80.1, 0.5):
        amplitude = max(
            model.weighted([center[0] + dx, center[1] + dy, z], ids)
            for dx in offsets
            for dy in offsets
        )
        profile.append((z, amplitude))
    scale = max(a for _, a in profile)
    return [(z, 20 * np.log10(a / scale)) for z, a in profile]


def main(out):
    out.mkdir(exist_ok=True, parents=True)
    (attachments,) = (ROOT / "竞赛题目").glob("A*/附件")
    calibration = ROOT / "A题实跑/问题一/结果/改进验证/calibration_model.npz"
    with np.load(calibration) as data:
        raw, tx, _ = read_scene(attachments, dict(data), "metal")
    original = ROOT / "A题实跑/问题三/结果"
    centers = json.loads((original / "metal_coordinates.json").read_text())
    labels = {"near": "spade", "middle": "column", "late": "late"}
    positions = {labels[k]: np.array(v["all"]) for k, v in centers.items()}
    with (original / "metal_global_peaks.csv").open(encoding="utf-8-sig") as f:
        ranked = [
            r
            for r in csv.DictReader(f)
            if r["method"] == "train_soft" and int(r["rank"]) <= 3
        ]
    relative_db = {
        name: float(
            next(r for r in ranked if abs(float(r["y_cm"]) - depth) <= 15)[
                "db_to_first"
            ]
        )
        for name, depth in DEPTHS.items()
    }
    fields = synthetic_fields(raw, tx, positions, relative_db)
    selected_rows, curves, rankings = [], [], []
    for window in ("left9", "middle9", "right9"):
        subset = WINDOWS[window]
        others = np.setdiff1d(np.arange(len(raw)), subset)
        local_tx = tx[subset] - tx[subset[0]]
        for treatment, spectra in (
            ("local", remove_stationary(raw[subset], np.arange(9))),
            ("other18", remove_stationary(raw, others)[subset]),
            ("no_scene_subtraction", raw[subset]),
            *(
                (label, remove_stationary(field[subset], np.arange(9)))
                for label, field in fields.items()
            ),
        ):
            _, _, rows = local_image(raw[subset], local_tx, prepared=spectra)
            for r in rows:
                rankings.append(dict(window=window, treatment=treatment, **r))
            for name, depth in DEPTHS.items():
                row = next(
                    (
                        r
                        for r in rows
                        if r["method"] == "soft"
                        and r["rank"] <= 3
                        and abs(r["grid_y"] - depth) <= 15
                    ),
                    None,
                )
                point = (
                    np.array([row["x"] + tx[subset[0]], row["y"], row["z"]])
                    if row
                    else None
                )
                selected_rows.append(
                    dict(
                        window=window,
                        treatment=treatment,
                        candidate=name,
                        rank=row["rank"] if row else None,
                        world_x_cm=point[0] if row else None,
                        y_cm=point[1] if row else None,
                        z_cm=point[2] if row else None,
                        synthetic_error_cm=np.linalg.norm(point - positions[name])
                        if treatment.startswith("ideal") and row
                        else None,
                    )
                )
            local_center = positions["spade"] - np.array([tx[subset[0]], 0, 0])
            curves.extend(
                dict(window=window, treatment=treatment, z_cm=z, profile_db=db)
                for z, db in height_profile(spectra, local_tx, local_center)
            )
            print(window, treatment, flush=True)
    write_csv(out / "高度对照.csv", selected_rows)
    write_csv(out / "高度曲线.csv", curves)
    write_csv(out / "追加全域峰表.csv", rankings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE)
    main(parser.parse_args().out)
