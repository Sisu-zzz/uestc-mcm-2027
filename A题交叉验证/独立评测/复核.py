"""Re-score the frozen odd/even range run and detect independent 3-D peaks."""
import argparse
import csv
import hashlib
import math
import re
import shutil
import sys
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.optimize import linear_sum_assignment


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
ASSETS = next((ROOT / "竞赛题目").glob("A 题*")) / "附件"
RELEASE = OUT / "首轮测距重放快照.zip"
IMAGING = ROOT / "A题实跑" / "结果"
MATERIALS = {"wall": "墙体数据", "plate": "金属板数据"}
VOLUMES = ("coherent", "coherent0", "coherent1", "upper", "lower")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def attachments_by_group():
    raw = ASSETS / "附件2-测距数据"
    truth = {}
    for material, folder in MATERIALS.items():
        for capture in (raw / folder).iterdir():
            if not capture.is_dir():
                continue
            group, label = re.fullmatch(r"data(\d+)-(\d+(?:\.\d+)?)cm", capture.name).groups()
            key = material, int(group)
            if key in truth:
                raise ValueError(f"duplicate material/group {key}")
            truth[key] = float(label), capture
    assert set(truth) == {(m, j) for m in MATERIALS for j in range(1, 21)}
    return truth


def range_metrics(rows):
    stats = []
    for method in dict.fromkeys(row["method"] for row in rows):
        for kind in ("all", "wall", "plate"):
            group = [row for row in rows if row["method"] == method and kind in ("all", row["material"])]
            worst = max(group, key=lambda row: abs(row["residual_cm"]))
            assert len(group) == (20 if kind == "all" else 10)
            stats.append(dict(
                method=method, material=kind, n=len(group),
                mae_cm=mean(abs(row["residual_cm"]) for row in group),
                max_abs_cm=abs(worst["residual_cm"]), worst_material=worst["material"],
                worst_group=worst["group"], worst_truth_cm=worst["truth_cm"],
                worst_predicted_cm=worst["predicted_cm"], worst_residual_cm=worst["residual_cm"],
            ))
    return stats


def run_ranges(published):
    sys.path.insert(0, str(published / "代码"))
    import predict as inference

    truth = attachments_by_group()
    test = {key for key in truth if key[1] % 2 == 0}
    train = set(truth) - test
    results = published / "结果"
    model = results / "calibration_model.npz"
    with np.load(model) as payload:
        assert set(zip(payload["train_material"], payload["train_group"])) == train
        assert "fractional_reference" not in payload.files
    original = {}
    for row in read_csv(results / "fold_predictions.csv"):
        if row["split"] != "odd_to_even":
            continue
        key = row["material"], int(row["group"])
        assert key in test and truth[key][0] == float(row["truth_cm"])
        original.setdefault(key, {})[row["method"]] = float(row["predicted_cm"])
    main_table = {(r["material"], int(r["group"])): r for r in read_csv(results / "held_out_ranges.csv")}
    assert set(main_table) == set(original) == test
    rows, hashes = [], []
    with TemporaryDirectory(dir=OUT, prefix=".anon_") as scratch:
        folder = Path(scratch)
        for material, group in sorted(test):
            key = material, group
            label, path = truth[key]
            # Copy bytes to erase names and symlink targets before the inference call.
            source = {int(f.stem.rsplit("_", 1)[1]): f for f in path.glob("*.dat")}
            assert set(source) == set(range(8))
            for row, file in sorted(source.items()):
                anonymous_file = folder / f"row_{row}.dat"
                shutil.copyfile(file, anonymous_file)
                hashes.append((digest(anonymous_file), file.relative_to(ROOT)))
            estimates = {}
            estimate = inference.estimate

            def capture_estimates(trace, kind, fitted_model):
                estimates.update(estimate(trace, kind, fitted_model))
                return estimates

            with patch.object(inference, "estimate", side_effect=capture_estimates):
                selected = inference.predict(folder, material, model)
            assert selected["distance_cm"] == estimates["qips_phase"]
            assert selected["joint_check_cm"] == estimates["carrier"]
            assert estimates.keys() == original[key].keys()
            assert float(main_table[key]["label_cm"]) == label
            assert float(main_table[key]["estimated_cm"]) == original[key]["qips_phase"]
            for method, estimated in estimates.items():
                diff = estimated - original[key][method]
                if abs(diff) > 1e-7:
                    raise ValueError(f"anonymous replay mismatch {key} {method} {diff}")
                rows.append(dict(method=method, material=material, group=group, truth_cm=label,
                                 predicted_cm=estimated, residual_cm=estimated-label,
                                 mainline_prediction_delta_cm=diff, n_packets=selected["common_packets"]))
            historical = float(main_table[key]["legacy_cm"])
            rows.append(dict(method="legacy_equalized", material=material, group=group, truth_cm=label,
                             predicted_cm=historical, residual_cm=historical-label,
                             mainline_prediction_delta_cm="", n_packets=""))
    write_csv("测距_逐组独立评分.csv", rows)
    write_csv("测距_分材料汇总.csv", range_metrics(rows))
    (OUT / "测距_160份留出DAT.sha256").write_text(
        "".join(f"{sha}  {source}\n" for sha, source in hashes), encoding="utf-8"
    )


def field_peaks(field, axes, footprint=(9, 9, 5), xy_separation=25):
    # The maxima and the suppression use the whole volume. Other volumes are invisible here.
    candidates = np.argwhere(field == maximum_filter(field, size=footprint, mode="nearest"))
    selected = []
    for index in sorted(map(tuple, candidates), key=lambda ijk: (-field[ijk], ijk)):
        xyz = np.array([axis[i] for axis, i in zip(axes, index)])
        if any(np.linalg.norm(xyz[:2] - other["xyz"][:2]) <= xy_separation for other in selected):
            continue
        selected.append({"xyz": xyz, "amplitude": float(field[index])})
    return selected


def match_candidates(reference, comparison):
    distances = np.linalg.norm(
        np.array([peak["xyz"] for peak in reference])[:, None]
        - np.array([peak["xyz"] for peak in comparison])[None, :], axis=-1
    )
    penalties = np.where(distances <= 15, distances, 1e6)
    rows, columns = linear_sum_assignment(penalties)
    return {i: j for i, j in zip(rows, columns) if distances[i, j] <= 15}


def run_metal():
    peak_tables = []
    match_tables = []
    with np.load(IMAGING / "metal_volume.npz") as payload:
        axes = [payload[k] for k in "xyz"]
        profiles = []
        for footprint, separation in [((9, 9, 5), 25), ((7, 7, 5), 20), ((11, 11, 7), 30)]:
            by_volume = {name: field_peaks(abs(payload[name]), axes, footprint, separation) for name in VOLUMES}
            reference = by_volume["coherent"][:3]
            names = {i: letter for i, letter in zip(
                sorted(range(3), key=lambda i: reference[i]["xyz"][1]), "ABC"
            )}
            for name in VOLUMES:
                field = abs(payload[name])
                peaks = by_volume[name]
                mapping = match_candidates(reference, peaks)
                matched = {idx: names[i] for i, idx in mapping.items()}
                for rank, peak in enumerate(peaks, start=1):
                    x, y, z = peak["xyz"]
                    peak_tables.append(dict(
                        footprint=str(footprint), xy_nms_cm=separation, volume=name, rank=rank,
                        x_cm=x, y_cm=y, z_cm=z, amplitude=peak["amplitude"],
                        db_from_own_max=20*math.log10(peak["amplitude"]/peaks[0]["amplitude"]),
                        matched_full_top3=matched.get(rank-1, ""),
                    ))
                for i, letter in sorted(names.items(), key=lambda item: item[1]):
                    peak_index = mapping.get(i)
                    row = dict(footprint=str(footprint), xy_nms_cm=separation, volume=name,
                               full_target=letter, matched_rank="", x_cm="", y_cm="", z_cm="",
                               shift_cm="", db_from_own_max="")
                    if peak_index is not None:
                        peak = peaks[peak_index]
                        x, y, z = peak["xyz"]
                        row.update(matched_rank=peak_index+1, x_cm=x, y_cm=y, z_cm=z,
                                   shift_cm=np.linalg.norm(peak["xyz"]-reference[i]["xyz"]),
                                   db_from_own_max=20*math.log10(peak["amplitude"]/peaks[0]["amplitude"]))
                        if separation == 25:
                            xi = np.flatnonzero(axes[0] == x)[0]
                            yi = np.flatnonzero(axes[1] == y)[0]
                            for zi, height in enumerate(axes[2]):
                                profiles.append(dict(volume=name, full_target=letter, x_cm=x, y_cm=y,
                                                     z_cm=height, amplitude=float(field[xi, yi, zi])))
                    match_tables.append(row)
    write_csv("金属_全图独立峰.csv", peak_tables)
    write_csv("金属_三峰坐标匹配.csv", match_tables)
    write_csv("金属_各峰垂直剖面.csv", profiles)


def run_row_gain():
    with np.load(IMAGING / "walls_volume.npz") as payload:
        y = payload["y"]
        depth_profile = payload["row2_profile"].mean(axis=0)
    gain = 1 + (np.clip(y, 5, 225) / 70) ** 1.6
    rows = []
    for name, profile in [("before", depth_profile), ("after", depth_profile * gain)]:
        picked = {}
        for tag, low, high in [("front", 28, 83), ("clutter", 140, 175), ("rear", 185, 215)]:
            candidates = np.flatnonzero((y >= low) & (y <= high))
            i = candidates[profile[candidates].argmax()]
            picked[tag] = float(y[i]), float(profile[i])
        rows.append(dict(state=name, rear_cm=picked["rear"][0], front_cm=picked["front"][0],
                         clutter_cm=picked["clutter"][0],
                         rear_over_front_db=20*math.log10(picked["rear"][1]/picked["front"][1]),
                         rear_over_clutter_db=20*math.log10(picked["rear"][1]/picked["clutter"][1])))
    write_csv("墙体_单行二维增益.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=("range", "imaging", "all"), default="all", nargs="?")
    task = parser.parse_args().run
    if task in ("range", "all"):
        with TemporaryDirectory(dir=OUT, prefix=".published_") as scratch, ZipFile(RELEASE) as archive:
            members = [
                "代码/predict.py", "代码/capture.py", "代码/estimators.py", "代码/upstream/estimator.py",
                "代码/refinement.py",
                "结果/calibration_model.npz", "结果/fold_predictions.csv", "结果/held_out_ranges.csv",
            ]
            for member in members:
                archive.extract(f"问题一/{member}", scratch)
            run_ranges(Path(scratch) / "问题一")
    if task in ("imaging", "all"):
        run_metal()
        run_row_gain()
