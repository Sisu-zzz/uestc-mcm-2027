"""Rebuild the single-row wall profiles and evaluation from the competition DAT files."""

import argparse
import csv
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
from planes import CENTER, best_lines, plane_votes
from profiles import (
    BAND,
    CM,
    GRID_X,
    GRID_Y,
    TX_X,
    F,
    N,
    ReceiverRow,
    X,
    Z,
    focus_parts,
    image,
    inventory,
)
from scipy.stats import theilslopes
from scores import (
    ALL,
    BEAMS,
    TEST,
    TRAIN,
    db,
    gain_curve,
    local_support,
    metrics,
    plane_null,
    raw_peak_evidence,
)
from shadow import test_shadow
from upstream.gprpy_gain import agcGain, tpowGain


def write(out, name, rows):
    with (out / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def attenuation(row, folder):
    points = []
    for p in folder.glob("data*-*cm"):
        group, dist = p.name[4:].split("-")
        n = int(group)
        if n % 2 == 0:
            continue
        y = float(dist[:-2])
        spec = row.spectra(
            row.load(next(p.glob("*_" + str(row.row - 1) + ".dat"))).mean(0),
            "reference",
        )
        path = np.sqrt((2 * y) ** 2 + X[row.ant] ** 2 + Z[row.ant] ** 2) / CM
        z = np.sum(spec * np.exp(-2j * np.pi * (1 - F) * path[:, None]), axis=-1) / N
        points.append(
            {"group": n, "label_cm": y, "median_echo_amplitude": np.median(abs(z))}
        )
    points.sort(key=lambda p: p["group"])
    yy = np.array([v["label_cm"] for v in points])
    amp = np.array([v["median_echo_amplitude"] for v in points])
    slope = theilslopes(np.log(amp), np.log(yy))
    return points, {
        "exponent": -slope.slope,
        "exponent_lo": -slope.high_slope,
        "exponent_hi": -slope.low_slope,
        "min_calibration_cm": yy.min(),
        "max_calibration_cm": yy.max(),
    }


def apply_gain(im, method, g, anchor):
    if method == "none":
        return im
    if method == "fitted":
        return im * g[None, :]
    if method == "previous":
        return im * (1 + (np.clip(GRID_Y, 5, 225) / 70) ** 1.6)[None, :]
    if method == "gprpy_power":
        return np.asarray(tpowGain(im.T, GRID_Y / anchor, 1.0)).T
    if method == "gprpy_agc":
        # Native AGC output is dimensionless. A single calibration scale only affects absolute brightness.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PendingDeprecationWarning)
            return np.asarray(agcGain(im.T, 31)).T
    raise ValueError(method)


def line_rows(table, rownum, method, split, votes, ids):
    for wide in (False, True):
        peaks = best_lines(votes, ids, wide)
        for family, group in zip(("near", "far"), peaks):
            if wide and family == "near":
                continue
            for rank, (d, a, p, _, _) in enumerate(group, 1):
                table.append(
                    {
                        "receiver_row": rownum,
                        "method": method,
                        "split": split,
                        "n": len(ids),
                        "family": family,
                        "ranking": "flank_pair" if wide else "global",
                        "rank": rank,
                        "center_y_cm": d,
                        "slope": a,
                        "angle_deg": np.degrees(np.arctan(a)),
                        "strength": p,
                        "relative_to_first_db": db(p / group[0][2]),
                    }
                )
    return [s[0] for s in peaks], best_lines(votes, ids)


def synthetic(mainrow, out):
    # Distances intentionally differ from the contest diagram. Reflector phase, support and shot noise vary.
    ix = mainrow.ant
    rng = np.random.default_rng(294)
    h = np.exp(-0.5 * ((F - 0.25) / 0.11) ** 2) * BAND
    noise = (
        (
            rng.standard_normal((33, len(ix), N))
            + 1j * rng.standard_normal((33, len(ix), N))
        )
        * h
        * 0.45
    )
    results = []
    for name, rear_amp in [
        ("two_walls", 0.29),
        ("two_walls_competing_patch", 0.29),
        ("no_rear_wall", 0.0),
    ]:
        s = noise.copy()
        components = [(55.3, 0.163, 1.0), (183.3, -0.043, rear_amp)]
        if name == "two_walls_competing_patch":
            components.append((151.0, 0.19, 0.8))
        for depth, slope, amp in components:
            denom = np.sqrt(1 + slope**2)
            dt = (depth + slope * (TX_X - CENTER)) / denom
            dr = (depth + slope * (TX_X[:, None] + X[ix] - CENTER)) / denom
            lag = np.sqrt(X[ix] ** 2 + Z[ix] ** 2 + 4 * dt[:, None] * dr) / CM
            vis = (
                (0.05 + 0.95 * np.exp(-(((TX_X - 60) / 51) ** 6)))
                if depth < 100
                else (0.20 + 0.8 * (1 - np.exp(-(((TX_X - 60) / 48) ** 6))))
            )
            if depth == 151.0:
                vis = np.exp(-(((TX_X - 60) / 34) ** 4))
            s += (
                amp
                * vis[:, None, None]
                * h
                * np.exp(2j * np.pi * (1 - F) * lag[:, :, None])
            )
        votes = plane_votes(s, ix, ALL)
        for family, g, truth_d, truth_a in zip(
            ("front", "far"),
            best_lines(votes, TRAIN, True),
            (55.3, 183.3),
            (0.163, -0.043),
        ):
            z = g[0]
            t = plane_null(votes, z, TEST)
            present = family == "front" or rear_amp > 0
            results.append(
                {
                    "case": name,
                    "band": family,
                    "injected": int(present),
                    "truth_cm": truth_d if present else "",
                    "estimated_cm": z[0],
                    "depth_error_cm": z[0] - truth_d if present else "",
                    "slope_error": z[1] - truth_a if present else "",
                    "heldout_phase_p": t["permutation_p"],
                }
            )
    write(out, "synthetic_controls.csv", results)


def run(args):
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    root = args.attachments
    folder = next(root.glob("附件3*/墙体"))
    known = next(root.glob("附件2*/墙体数据"))
    model = dict(np.load(args.model))
    scans = inventory(folder)
    line_table = []
    comparison = []
    supports = []
    audits = []
    nulls = []
    timeline = []
    station_evidence = []
    rows_for_plot = {}
    summ = {}
    g = None
    shadow = []
    block_metrics = []
    for rownum in (2, 6):
        rr = ReceiverRow(model, rownum)
        groups = [rr.load(files[rownum - 1]) for _, files in scans]
        raw = np.stack([p.mean(axis=0) for p in groups])
        for j, (stamp, fs) in enumerate(scans):
            timeline.append(
                {
                    "row": rownum,
                    "scan": j + 1,
                    "timestamp": stamp,
                    "x_cm": TX_X[j],
                    "packets": len(groups[j]),
                    "sha256": hashlib.sha256(fs[rownum - 1].read_bytes()).hexdigest(),
                }
            )
        if rownum == 2:
            points, fit = attenuation(rr, known)
            write(out, "gain_fit.csv", points)
            summ["gain_fit"] = fit
            g = gain_curve(fit["exponent"], fit["min_calibration_cm"])
            synthetic(rr, out)
        spec = rr.spectra(raw, "reference")
        votes = plane_votes(spec, rr.ant, ALL)
        lines, peaks = line_rows(line_table, rownum, "reference", "train", votes, TRAIN)
        for label, ids in [
            ("holdout", TEST),
            ("all", ALL),
            ("odd_station", ALL[::2]),
            ("even_station", ALL[1::2]),
        ]:
            line_rows(line_table, rownum, "reference", label, votes, ids)
        for k, block in enumerate(np.array_split(ALL, 5)):
            line_rows(
                line_table,
                rownum,
                "reference",
                "omit_block_" + str(k + 1),
                votes,
                np.setdiff1d(ALL, block),
            )
        if rownum == 2:
            frozen = lines
            for tag in ("pulse", "inverse"):
                alternate = rr.spectra(raw, tag)
                v = plane_votes(alternate, rr.ant, ALL)
                line_rows(line_table, rownum, tag, "train", v, TRAIN)
            for tag, line in [
                ("front", lines[0]),
                ("rear", lines[1]),
                ("far_competitor", peaks[1][1]),
            ]:
                nulls.append(
                    dict(wall=tag, center_cm=line[0], **plane_null(votes, line, TEST))
                )
                signal = votes[:, line[3], line[4]]
                for j in ALL:
                    station_evidence.append(
                        {
                            "candidate": tag,
                            "scan": int(j + 1),
                            "x_cm": TX_X[j],
                            "split": "holdout" if j in TEST else "train",
                            "amplitude": abs(signal[j]),
                        }
                    )
            audits = raw_peak_evidence(rr, groups, lines)
        base_parts = focus_parts(spec, rr.ant)
        if rownum == 2:
            baseline = metrics(image(base_parts, TRAIN, "das"), frozen)
            selection = []
            for width in (0.10, 0.15, 0.20, 0.25, 0.30, 0.45, 0.8, 1.2):
                trial = (
                    base_parts
                    if width == 0.8
                    else focus_parts(spec, rr.ant, angular_width=width)
                )
                for beam in BEAMS:
                    score = metrics(image(trial, TRAIN, beam), frozen)
                    eligible = (
                        width >= abs(frozen[0][1])
                        and score["front_support"] >= 0.8 * baseline["front_support"]
                        and score["rear_support"] >= 0.8 * baseline["rear_support"]
                    )
                    selection.append(
                        dict(
                            angular_width=width,
                            beam=beam,
                            eligible=int(eligible),
                            **score,
                        )
                    )
            best = max(
                (v for v in selection if v["eligible"]),
                key=lambda v: v["rear_rival_db"],
            )
            choice = best["beam"]
            width = best["angular_width"]
            summ["beam_choice"] = choice
            summ["angular_width"] = width
            write(out, "beam_selection.csv", selection)
        chosen_parts = focus_parts(spec, rr.ant, angular_width=width)
        shadow.extend(test_shadow(spec, rr.ant, rownum, frozen[1]))
        for k, block in enumerate(np.array_split(ALL, 5)):
            use = np.setdiff1d(ALL, block)
            for tag, trial in [
                ("before", image(base_parts, use, "das")),
                ("after", image(chosen_parts, use, choice) * g),
            ]:
                block_metrics.append(
                    dict(
                        row=rownum,
                        dropped_first=int(block[0] + 1),
                        dropped_last=int(block[-1] + 1),
                        stage=tag,
                        **metrics(trial, frozen),
                    )
                )
        for split, ids in [("train", TRAIN), ("holdout", TEST), ("all", ALL)]:
            plain = image(base_parts, ids, "das")
            modes = [
                (0.8, "das", "none"),
                (0.8, "das", "fitted"),
                (0.8, "das", "previous"),
                (0.8, "das", "gprpy_power"),
                (0.8, "das", "gprpy_agc"),
                (0.8, "envelope", "none"),
                (0.8, "sqrt_cf", "fitted"),
                (0.8, "cf", "fitted"),
                (0.8, "soft_cf", "fitted"),
                (width, "das", "none"),
                (width, "das", "fitted"),
                (width, choice, "none"),
                (width, choice, "fitted"),
            ]
            for aw, beam, gain in dict.fromkeys(modes):
                raw_image = image(base_parts if aw == 0.8 else chosen_parts, ids, beam)
                result = apply_gain(raw_image, gain, g, fit["min_calibration_cm"])
                comparison.append(
                    dict(
                        row=rownum,
                        split=split,
                        angular_width=aw,
                        beam=beam,
                        gain=gain,
                        **metrics(result, frozen),
                    )
                )
            selected = image(chosen_parts, ids, choice)
            final = selected * g[None, :]
            for label, line in zip(("A", "B"), frozen):
                s = local_support(selected, line)
                for x, rel, contrast, valid in zip(
                    GRID_X, s["relative_db"], s["contrast_db"], s["valid"]
                ):
                    supports.append(
                        {
                            "row": rownum,
                            "split": split,
                            "wall": label,
                            "x_cm": x,
                            "along_line_db": rel,
                            "flank_contrast_db": contrast,
                            "supported": int(valid),
                        }
                    )
            if rownum == 2:
                rows_for_plot[split + "_before"] = plain
                rows_for_plot[split + "_gain_only"] = plain * g
                rows_for_plot[split + "_after"] = final
            if split == "holdout" and rownum == 2:
                depth = metrics(final, frozen)["rear_cm"]
                # A uniform gain on a single depth multiplies signal and same-depth background equally.
                line_col = GRID_Y.argmin() if not np.isfinite(depth) else int(depth)
                stripe = selected[:, line_col]
                background = np.percentile(stripe, 20)
                summ["same_depth_gain_check_db"] = [
                    float(db(np.percentile(stripe, 85) / background)),
                    float(
                        db(
                            np.percentile(final[:, line_col], 85)
                            / np.percentile(final[:, line_col], 20)
                        )
                    ),
                ]
        if rownum == 2:
            for name, rowline in zip(("front", "rear"), frozen):
                summ[name] = {
                    "y_at_60_cm": float(rowline[0]),
                    "slope": float(rowline[1]),
                    "angle_deg": float(np.degrees(np.arctan(rowline[1]))),
                }
            for label, pick in [
                ("odd_receivers", np.arange(len(rr.ant))[::2]),
                ("even_receivers", np.arange(len(rr.ant))[1::2]),
            ]:
                v = plane_votes(spec[:, pick], rr.ant[pick], ALL)
                line_rows(line_table, rownum, "reference", label, v, TRAIN)
            for label, window in [("low_rf", F >= 0.25), ("high_rf", F < 0.25)]:
                v = plane_votes(spec * window, rr.ant, ALL)
                line_rows(line_table, rownum, label, "train", v, TRAIN)
            for label, pick in [("first_packet", 0), ("last_packet", -1)]:
                s = rr.spectra(np.stack([p[pick] for p in groups]), "reference")
                line_rows(
                    line_table,
                    rownum,
                    label,
                    "train",
                    plane_votes(s, rr.ant, ALL),
                    TRAIN,
                )
    write(out, "shadow_delay_test.csv", shadow)
    write(out, "delete_block_metrics.csv", block_metrics)
    summ["q1_model_sha256"] = hashlib.sha256(args.model.read_bytes()).hexdigest()
    write(out, "image_metrics.csv", comparison)
    write(out, "plane_candidates.csv", line_table)
    write(out, "spatial_support.csv", supports)
    write(out, "heldout_single_receiver.csv", audits)
    write(out, "phase_shuffle.csv", nulls)
    write(out, "plane_scan_support.csv", station_evidence)
    write(out, "inputs.csv", timeline)
    np.savez_compressed(
        out / "sections.npz", x=GRID_X, y=GRID_Y, gain=g, **rows_for_plot
    )
    (out / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    from draw_q2 import draw

    draw(out)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("attachments", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "问题一/结果/改进验证/calibration_model.npz",
    )
    run(p.parse_args())
