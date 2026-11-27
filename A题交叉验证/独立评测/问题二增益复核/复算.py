"""Score the frozen row-2 holdout sections without importing the main solver."""

import csv
import io
import json
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
CENTER_X_CM = 60


def db(ratio):
    return 20 * np.log10(np.maximum(ratio, 1e-14))


def score_contrast(profile, y, center, halfwidth, exclusion, rival_range):
    wall = np.flatnonzero(abs(y - center) <= halfwidth)
    rivals = np.flatnonzero(
        (y >= rival_range[0]) & (y <= rival_range[1]) & (abs(y - center) >= exclusion)
    )
    wall_peak = wall[profile[wall].argmax()]
    rival_peak = rivals[profile[rivals].argmax()]
    return float(db(profile[wall_peak] / profile[rival_peak])), y[wall_peak], y[rival_peak]


def support_results(image, x, y, rear, rules):
    line_y = rear["y_at_60_cm"] + rear["slope"] * (x - CENTER_X_CM)
    offset = abs(y[None, :] - line_y[:, None])
    lo, hi = rules["flank_offsets_cm"]
    flank = np.nanpercentile(
        np.where((offset >= lo) & (offset <= hi), image, np.nan),
        rules["flank_percentile"],
        axis=1,
    )
    lo, hi = rules["middle_x_range_cm"]
    regions = (x < lo, (x >= lo) & (x <= hi), x > hi)
    sizes = tuple(int(np.count_nonzero(region)) for region in regions)
    counts_by_threshold = {}
    nominal_mask = None
    for width in rules["wall_halfwidths_cm"]:
        peaks = np.where(offset <= width, image, 0).max(axis=1)
        relative_db = db(peaks / peaks.max())
        contrast_db = db(peaks / np.maximum(flank, 1e-15))
        for relative, contrast in product(rules["relative_thresholds_db"], rules["flank_thresholds_db"]):
            mask = (relative_db >= relative) & (contrast_db >= contrast)
            key = width, relative, contrast
            counts_by_threshold[key] = tuple(int(np.count_nonzero(mask & region)) for region in regions)
            if key == (
                rules["baseline_wall_halfwidth_cm"],
                rules["baseline_relative_threshold_db"],
                rules["baseline_flank_threshold_db"],
            ):
                nominal_mask = mask
    bounds = np.flatnonzero(np.diff(np.r_[False, nominal_mask, False]))
    nominal_intervals = [(int(x[start]), int(x[stop - 1])) for start, stop in bounds.reshape(-1, 2)]
    return sizes, counts_by_threshold, nominal_intervals


def main():
    plan = json.loads((HERE / "评分约定.json").read_text(encoding="utf-8"))
    with ZipFile(HERE / "发布评分依据.zip") as release:
        summary = json.loads(release.read("summary.json"))
        with np.load(io.BytesIO(release.read("sections.npz"))) as stored:
            names = ("x", "y", "gain", "holdout_before", "holdout_gain_only", "holdout_after")
            sections = {name: stored[name] for name in names}
        published = list(csv.DictReader(io.StringIO(release.read("image_metrics.csv").decode("utf-8-sig"))))
    x, y, gain = sections["x"], sections["y"], sections["gain"]
    before, gain_only, final = (sections[key] for key in ("holdout_before", "holdout_gain_only", "holdout_after"))
    np.testing.assert_allclose(gain_only, before * gain[None, :], rtol=1e-12, atol=0)
    if np.any(gain <= 0):
        raise ValueError("The saved gain vector must be positive")
    ungained_final = final / gain[None, :]

    row = plan["receiver_row"]
    published_holdout = {
        (float(r["angular_width"]), r["beam"], r["gain"]): r
        for r in published if int(r["row"]) == row and r["split"] == "holdout"
    }
    profiles = [matrix.mean(axis=0, dtype=np.float64) for matrix in (before, gain_only, final)]
    rear = summary["rear"]
    center = rear["y_at_60_cm"]
    contrast = plan["contrast"]
    nominal = contrast["baseline_wall_halfwidth_cm"], contrast["baseline_rival_exclusion_cm"]
    rival_range = contrast["rival_depth_range_cm"]
    baseline_score, gain_score, final_score = [
        score_contrast(profile, y, center, *nominal, rival_range) for profile in profiles
    ]

    narrow_width = summary["angular_width"]
    with np.load(HERE / "留出窄孔径矩阵.npz") as replay:
        np.testing.assert_array_equal(replay["x"], x)
        np.testing.assert_array_equal(replay["y"], y)
        np.testing.assert_array_equal(replay["station_ids"], plan["held_out_stations"])
        np.testing.assert_equal(replay["angular_width"].item(), narrow_width)
        narrow_profile = replay["holdout_narrow_gain"].mean(axis=0, dtype=np.float64)
    narrow_score = score_contrast(narrow_profile, y, center, *nominal, rival_range)
    for key, measured in [
        ((0.8, "das", "none"), baseline_score),
        ((0.8, "das", "fitted"), gain_score),
        ((narrow_width, "das", "fitted"), narrow_score),
        ((narrow_width, summary["beam_choice"], "fitted"), final_score),
    ]:
        checks = published_holdout[key]
        np.testing.assert_allclose(
            measured, [float(checks[k]) for k in ("rear_rival_db", "rear_cm", "rival_cm")],
            rtol=0, atol=1e-5,
        )

    print("Stage | contrast dB | change vs previous dB | rear/competitor depth cm | source")
    previous = baseline_score[0]
    for stage, score, source in [
        ("No gain", baseline_score, "matrix"),
        ("Fitted gain", gain_score, "matrix"),
        ("+ narrow aperture", narrow_score, "matrix replayed from DAT"),
        ("+ coherence weighting", final_score, "matrix"),
    ]:
        ratio, peak, competitor = score
        print(f"{stage} | {ratio:.6f} | {ratio - previous:+.6f} | {peak:g}/{competitor:g} | {source}")
        previous = ratio

    front = (y >= 20) & (y <= 110)
    gain_front = db(profiles[1][y == gain_score[1]][0] / profiles[1][front].max())
    no_gain_front = db(profiles[0][y == baseline_score[1]][0] / profiles[0][front].max())
    print(f"Fitted gain only, change in rear/front contrast: {gain_front - no_gain_front:+.6f} dB")
    rear_column = y == final_score[1]
    lo_before, hi_before = np.percentile(ungained_final[:, rear_column], [20, 85])
    lo_after, hi_after = np.percentile(final[:, rear_column], [20, 85])
    print(f"Same-depth 85/20 amplitude ratio: {db(hi_before / lo_before):.8f} to {db(hi_after / lo_after):.8f} dB")

    improvements = {}
    print("Window sensitivity, final minus baseline (dB):")
    for halfwidth, exclusion in product(contrast["wall_halfwidths_cm"], contrast["rival_exclusions_cm"]):
        windows = halfwidth, exclusion, rival_range
        new = score_contrast(profiles[2], y, center, *windows)
        old = score_contrast(profiles[0], y, center, *windows)
        delta = new[0] - old[0]
        improvements[halfwidth, exclusion] = delta
        print(f"  wall ±{halfwidth} cm, exclusion {exclusion} cm: {delta:+.6f}"
              f"  ({old[1]:g}/{old[2]:g} to {new[1]:g}/{new[2]:g} cm)")
    print(f"Positive: {sum(delta > 0 for delta in improvements.values())}/{len(improvements)}")

    support = plan["support"]
    sizes, counts, intervals = support_results(ungained_final, x, y, rear, support)
    nominal_key = (support["baseline_wall_halfwidth_cm"], support["baseline_relative_threshold_db"],
                   support["baseline_flank_threshold_db"])
    print(f"Nominal column support (left/middle/right): {counts[nominal_key]} of {sizes}")
    print(f"Nominal support intervals: {intervals}")
    passes = 0
    for key, (left, middle, right) in counts.items():
        middle_fraction = middle / sizes[1]
        passes += left / sizes[0] > middle_fraction and right / sizes[2] > middle_fraction
        print(f"  support width/relative/flank: {key}: {(left, middle, right)}")
    print(f"Both ends stronger than the middle: {passes}/{len(counts)}")


if __name__ == "__main__":
    main()
