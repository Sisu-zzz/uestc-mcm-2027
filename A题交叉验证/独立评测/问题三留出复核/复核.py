"""Independently rank peaks in the full held-out metal volumes."""

import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import maximum_filter


HERE = Path(__file__).resolve().parent
FOOTPRINT = (9, 9, 5)
XY_SEPARATION_CM = 25


def top_three(matrix, axes):
    field = abs(matrix)
    maxima = (field > 0) & (field == maximum_filter(field, size=FOOTPRINT, mode="nearest"))
    ordered = sorted(map(tuple, np.argwhere(maxima)), key=lambda idx: (-field[idx], idx))
    peaks = []
    for index in ordered:
        point = np.array([axis[i] for axis, i in zip(axes, index, strict=True)])
        if any(np.linalg.norm(point[:2] - found[:2]) <= XY_SEPARATION_CM for found, _ in peaks):
            continue
        peaks.append((point, float(field[index])))
        if len(peaks) == 3:
            return peaks
    raise ValueError("Fewer than three separated positive peaks")


def independent_peaks(snapshot):
    with np.load(io.BytesIO(snapshot.read("结果/metal_primary.npz"))) as volume:
        axes = tuple(volume[axis] for axis in "xyz")
        rows = []
        for key in ("holdout_das", "holdout_soft"):
            peaks = top_three(volume[key], axes)
            for rank, (point, amplitude) in enumerate(peaks, start=1):
                rows.append(dict(volume=key, rank=rank, x_cm=point[0], y_cm=point[1],
                                 z_cm=point[2], amplitude=amplitude,
                                 relative_db=float(20 * np.log10(amplitude / peaks[0][1]))))
    return rows


def read_table(snapshot, name):
    content = snapshot.read("结果/" + name).decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(content)))


def point(row):
    return np.array([float(row[f"{axis}_cm"]) for axis in "xyz"])


def width_at_minus_3db(profile, key):
    z = np.array([float(row["z_cm"]) for row in profile])
    db = np.array([float(row[key]) for row in profile])
    lo = hi = int(db.argmax())
    threshold = db[lo] - 3
    while lo > 0 and db[lo - 1] >= threshold:
        lo -= 1
    while hi + 1 < len(z) and db[hi + 1] >= threshold:
        hi += 1
    return z[lo], z[hi], z[hi] - z[lo]


def compare(snapshot, independent):
    manifest = [row for row in read_table(snapshot, "input_manifest.csv") if row["scene"] == "metal"]
    stations = {int(row["scan"]) for row in manifest}
    heldout_ids = set(range(3, 28, 3))
    assert stations == set(range(1, 28))
    assert {(int(r["scan"]), int(r["row"])) for r in manifest} == {
        (j, row) for j in stations for row in range(1, 9)
    }
    assert len(manifest) == 216 and sum(int(r["scan"]) in heldout_ids for r in manifest) == 72

    global_peaks = read_table(snapshot, "metal_global_peaks.csv")
    for row in independent:
        published = next(r for r in global_peaks
                         if r["method"] == row["volume"] and int(r["rank"]) == row["rank"])
        np.testing.assert_array_equal(point(row), point(published))
        np.testing.assert_allclose(row["relative_db"], float(published["db_to_first"]), atol=1e-5, rtol=0)

    train_rows = sorted(
        (r for r in global_peaks if r["method"] == "train_soft" and int(r["rank"]) <= 3),
        key=lambda r: float(r["y_cm"]),
    )
    with np.load(io.BytesIO(snapshot.read("结果/metal_primary.npz"))) as volume:
        axes = tuple(volume[axis] for axis in "xyz")
        training = sorted((p for p, _ in top_three(volume["train_soft"], axes)), key=lambda p: p[1])
    np.testing.assert_array_equal(training, [point(r) for r in train_rows])

    heldout = [r for r in independent if r["volume"] == "holdout_soft"]
    labels = read_table(snapshot, "metal_comparison.csv")
    published_drift = {r["candidate"]: float(r["off_grid_train_test_drift_cm"])
                       for r in read_table(snapshot, "metal_heldout_evidence.csv")}
    refined = json.loads(snapshot.read("结果/metal_coordinates.json"))
    profiles = read_table(snapshot, "metal_vertical_psf.csv")
    rows = []
    for label, train in zip(("near", "middle", "late"), training, strict=True):
        matched = min(heldout, key=lambda r: np.linalg.norm(point(r)[:2] - train[:2]))
        published_match = next(r for r in labels if r["method"] == "holdout_soft" and r["candidate"] == label)
        assert int(published_match["global_rank"]) == matched["rank"]
        np.testing.assert_array_equal(point(matched), point(published_match))
        grid_drift = float(np.linalg.norm(point(matched) - train))

        train_refined = np.array(refined[label]["train"])
        test_refined = np.array(refined[label]["holdout"])
        drift = float(np.linalg.norm(test_refined - train_refined))
        np.testing.assert_allclose(drift, published_drift[label], atol=1e-12, rtol=0)
        profile = sorted((r for r in profiles if r["candidate"] == label), key=lambda r: float(r["z_cm"]))
        measured = width_at_minus_3db(profile, "measured_db")
        ideal = width_at_minus_3db(profile, "ideal_point_db")
        rows.append(dict(
            candidate=label, holdout_rank=matched["rank"],
            train_grid_x_cm=train[0], train_grid_y_cm=train[1], train_grid_z_cm=train[2],
            holdout_grid_x_cm=matched["x_cm"], holdout_grid_y_cm=matched["y_cm"],
            holdout_grid_z_cm=matched["z_cm"], grid_drift_cm=grid_drift,
            refined_dx_cm=test_refined[0] - train_refined[0],
            refined_dy_cm=test_refined[1] - train_refined[1],
            refined_dz_cm=test_refined[2] - train_refined[2], refined_drift_cm=drift,
            measured_low_cm=measured[0], measured_high_cm=measured[1], measured_width_cm=measured[2],
            ideal_low_cm=ideal[0], ideal_high_cm=ideal[1], ideal_width_cm=ideal[2],
        ))
    assert len({r["holdout_rank"] for r in rows}) == 3
    return rows


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--peaks", required=True, type=Path, help="write the independent peak CSV here")
    parser.add_argument("--comparison", type=Path, help="also compare to the published labels and profiles")
    args = parser.parse_args()
    with ZipFile(HERE / "主线快照.zip") as snapshot:
        rows = independent_peaks(snapshot)
        write_csv(args.peaks, rows)
        if args.comparison is not None:
            write_csv(args.comparison, compare(snapshot, rows))


if __name__ == "__main__":
    main()
