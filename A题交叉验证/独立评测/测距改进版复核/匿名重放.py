"""Replay the frozen range inference and compare it with the first independent evaluation."""

import argparse
import csv
import math
import re
import shutil
import sys
from collections import defaultdict
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MATERIALS = {"墙体数据": "wall", "金属板数据": "plate"}
EXPECTED_GROUPS = {(material, group) for material in MATERIALS.values()
                   for group in range(2, 21, 2)}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def frozen_groups():
    groups = defaultdict(list)
    manifest = HERE.parent / "测距_160份留出DAT.sha256"
    for line in manifest.read_text(encoding="utf-8").splitlines():
        checksum, relative_path = line.split("  ", 1)
        source = ROOT / relative_path
        material = MATERIALS[source.parent.parent.name]
        group = int(re.fullmatch(r"data(\d+)-[\d.]+cm", source.parent.name)[1])
        row_number = int(source.stem.rsplit("_", 1)[1])
        groups[material, group].append((row_number, source, checksum))
    if set(groups) != EXPECTED_GROUPS:
        raise ValueError("DAT manifest differs from the frozen material/group split")
    for key, files in groups.items():
        if sorted(row for row, _, _ in files) != list(range(8)):
            raise ValueError(f"Expected eight distinct DAT rows for {key}")
    return groups


def replay(groups, release, anonymous):
    sys.path.insert(0, str(release / "代码"))
    from predict import predict

    model_path = release / "结果" / "改进验证" / "calibration_model.npz"
    with np.load(model_path) as model:
        if not {"fractional_reference", "aperture_coeff", "wall_span", "plate_span"} <= set(model.files):
            raise ValueError("Model lacks the published second-round corrections")

    predictions = {}
    anonymous.mkdir()
    for (material, group), files in sorted(groups.items()):
        for row_number, source, checksum in files:
            destination = anonymous / f"row_{row_number}.dat"
            shutil.copyfile(source, destination)
            with destination.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != checksum:
                    raise ValueError(f"DAT checksum changed: {source}")
        predictions[material, group] = predict(anonymous, material, model_path)
    return predictions


def compare(groups, predictions, published_path):
    previous = {(r["material"], int(r["group"])): r
                for r in read_csv(HERE.parent / "测距_逐组独立评分.csv") if r["method"] == "qips_phase"}
    published = {(r["material"], int(r["group"])): r for r in read_csv(published_path)}
    if set(previous) != set(published) or set(published) != set(predictions):
        raise ValueError("Previous, published and replayed group keys must agree")

    rows = []
    for (material, group), prediction in predictions.items():
        key = material, group
        truth = float(previous[key]["truth_cm"])
        labels = {float(source.parent.name.split("-", 1)[1][:-2]) for _, source, _ in groups[key]}
        if labels != {truth} or float(published[key]["label_cm"]) != truth:
            raise ValueError(f"Nominal distance mismatch for {key}")
        old_distance = float(previous[key]["predicted_cm"])
        if old_distance != float(published[key]["previous_cm"]):
            raise ValueError(f"Previous prediction mismatch for {key}")
        new_distance = prediction["distance_cm"]
        replay_delta = new_distance - float(published[key]["estimated_cm"])
        if not math.isclose(replay_delta, 0.0, rel_tol=0.0, abs_tol=1e-7):
            raise ValueError(f"Published prediction mismatch for {key}: {replay_delta} cm")
        if prediction["common_packets"] != int(previous[key]["n_packets"]):
            raise ValueError(f"Common packet count mismatch for {key}")
        old_residual, new_residual = old_distance - truth, new_distance - truth
        old_error, new_error = abs(old_residual), abs(new_residual)
        improvement = old_error - new_error
        outcome = "unchanged"
        if improvement > 0:
            outcome = "improved"
        elif improvement < 0:
            outcome = "worse"
        rows.append(dict(
            material=material, group=group, nominal_cm=truth,
            old_prediction_cm=old_distance, new_prediction_cm=new_distance,
            old_signed_error_cm=old_residual, new_signed_error_cm=new_residual,
            old_abs_error_cm=old_error, new_abs_error_cm=new_error,
            abs_error_reduction_cm=improvement, outcome=outcome,
            new_minus_published_cm=replay_delta, common_packets=prediction["common_packets"],
        ))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="where to save the comparison CSV")
    args = parser.parse_args()

    groups = frozen_groups()
    with TemporaryDirectory(prefix="range_replay_") as scratch:
        release = Path(scratch) / "release"
        with ZipFile(HERE / "改进版推理快照.zip") as snapshot:
            snapshot.extractall(release)
        predictions = replay(groups, release, Path(scratch) / "capture")
        rows = compare(groups, predictions, release / "结果" / "改进验证" / "held_out_ranges.csv")
    with args.output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Replayed {len(rows)} groups in {args.output}")


if __name__ == "__main__":
    main()
