"""Evaluate the fractional registration and aperture correction against the frozen QIPS baseline."""

import argparse
import csv
from pathlib import Path
import tempfile
import numpy as np
from scipy import fft
from capture import average_groups, process_background, subtract_templates, RX, REF, U, CM, SEP
from diagnostics import characterize, ratio_db
from evaluate import metrics, splits, load_capture, write_csv
from estimators import plane_spectra, BAND
from refinement import (
    register_packets,
    measure_aperture,
    learn,
    calibration_span,
    support_weight,
    corrected_range,
)
from predict import predict


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def injections(data, model, out):
    """Exclude the empty group from both reference registration and the leakage bank; inject before re-registration."""
    groups = data["groups"]
    mat = data["material"]
    y = data["distance"]
    num = data["number"]
    by_group = average_groups(data["obs"], groups)
    empty = np.flatnonzero(mat == "empty")
    coarse = average_groups(process_background(data, "gated")[0], groups)
    apply = lambda x: fft.ifft(fft.fft(x) * model[2])
    sources = [
        np.flatnonzero((mat == k) & (num == n))[0] for k, n in [("wall", 1), ("plate", 3), ("wall", 7)]
    ]
    rows = []
    for j in empty[1:]:
        allowed = empty[empty != j]
        reference = by_group[allowed].mean(axis=0)
        keep = np.isin(groups, allowed)
        reg, _ = register_packets(data["obs"][keep], reference)
        bank = average_groups(reg, groups[keep])
        blank = data["obs"][groups == j]
        for target in sources:
            lag = np.hypot(2 * y[target], SEP) / CM
            taper = 0.5 * (
                1 + np.cos(np.pi * np.minimum(abs(U[None, :] - lag[:, None] - model[0][:, None]) / 8, 1))
            )
            gate = abs(U[None, :] - lag[:, None] - model[0][REF]) <= 3
            for strength in (1.0, 0.25):
                pulse = strength * coarse[target] * taper
                registered, ideal = register_packets(blank, reference, probe=pulse)
                mixed, _ = register_packets(blank + pulse, reference)
                without, _ = subtract_templates(registered, bank, "gated")
                with_target, _ = subtract_templates(mixed, bank, "gated")
                expected = apply(ideal.mean(axis=0))
                recovered = apply(with_target.mean(axis=0))
                bg = apply(without.mean(axis=0))
                rows.append(
                    dict(
                        empty_group=num[j],
                        material=mat[target],
                        source_group=num[target],
                        scale=strength,
                        residual_blank_direct_db=np.median(
                            ratio_db(bg, apply(registered.mean(axis=0)), abs(U) <= 3)
                        ),
                        marginal_target_db=np.median(ratio_db(recovered - bg, expected, gate)),
                        recovery_snr_db=np.median(-ratio_db(recovered - expected, expected, gate)),
                    )
                )
    write_csv(out / "injections.csv", rows)


def range_intervals(clean, y, mat, num, train, test, out, cache):
    # Jackknife+ repeats both training levels, including regression, without each omitted group.
    lo = []
    hi = []
    for j in train:
        keep = train[train != j]
        model, coefs = learn(clean, y, mat, keep, cache)
        spans = {m: calibration_span(y, mat, keep, m) for m in ("wall", "plate")}

        def score(i):
            return corrected_range(clean[i], mat[i], model, coefs["slope"], spans[mat[i]])

        err = abs(score(j) - y[j])
        p = np.array([score(i) for i in test])
        lo.append(p - err)
        hi.append(p + err)
    # At n=20, the finite-sample order statistics for tail probability 0.05 are 1 and 20.
    lower = np.min(lo, axis=0)
    upper = np.max(hi, axis=0)
    write_csv(
        out / "prediction_intervals.csv",
        [
            dict(
                material=mat[j],
                group=num[j],
                lower_cm=a,
                upper_cm=b,
                truth_cm=y[j],
                covered=int(a <= y[j] <= b),
            )
            for j, a, b in zip(test, lower, upper)
        ],
    )


def compare(data, root, results):
    out = results / "改进验证"
    out.mkdir(parents=True, exist_ok=True)
    y = data["distance"]
    mat = data["material"]
    num = data["number"]
    g = data["groups"]
    ids = np.flatnonzero(mat != "empty")
    old = {
        (r["split"], r["material"], int(r["group"])): float(r["predicted_cm"])
        for r in read(results / "fold_predictions.csv")
        if r["method"] == "qips_phase"
    }
    by_group = average_groups(data["obs"], g)
    ref = by_group[mat == "empty"].mean(axis=0)
    registered, _ = register_packets(data["obs"], ref)
    improved = dict(data, obs=registered)
    residual, bg = process_background(improved, "gated")
    clean = average_groups(residual, g)
    rows = []
    selection = []
    per_packet = []
    diagnostic = []
    train_cache = {}
    primary_table = []
    odd = ids[num[ids] % 2 == 1]
    for k in range(5):
        te = odd[(num[odd] - 1) // 4 == k]
        tr = np.setdiff1d(odd, te)
        model, coefs = learn(clean, y, mat, tr, train_cache)
        for j in te:
            base, features = measure_aperture(clean[j], mat[j], model)
            span = calibration_span(y, mat, tr, mat[j])
            estimates = {name: base + features @ coeff for name, coeff in coefs.items()}
            estimates["slope_guarded"] = base + support_weight(base, span) * (features @ coefs["slope"])
            for name, val in estimates.items():
                selection.append(
                    dict(fold=k, material=mat[j], group=num[j], method=name, error_cm=val - y[j])
                )
    write_csv(out / "odd_only_selection.csv", selection)
    for split, k, te in splits(ids, num, y):
        tr = np.setdiff1d(ids, te)
        model, coefs = learn(clean, y, mat, tr, train_cache)
        coeff = coefs["slope"]
        spans = {m: calibration_span(y, mat, tr, m) for m in ("plate", "wall")}
        if split == "odd_to_even":
            characterize(
                improved, residual, bg, clean, model, te, out, write_csv, include_injections=False
            )
            injections(data, model, out)
            with np.load(results / "calibration_model.npz") as earlier:
                anchor = earlier["anchor"]
                centers = earlier["registration_centers"]
            np.savez_compressed(
                out / "calibration_model.npz",
                anchor=anchor,
                registration_centers=centers,
                empty_templates=average_groups(registered, g)[mat == "empty"],
                fractional_reference=ref,
                offset_samples=model[0],
                response=model[1],
                window_equalizer=model[2],
                wall_template=model[3]["wall"],
                plate_template=model[3]["plate"],
                aperture_coeff=coeff,
                wall_span=spans["wall"],
                plate_span=spans["plate"],
            )
        for j in te:
            base, f = measure_aperture(clean[j], mat[j], model)
            span = spans[mat[j]]
            weight = support_weight(base, span)
            new = base + weight * (f @ coeff)
            legacy = old[split, mat[j], num[j]]
            rows.append(
                dict(
                    split=split,
                    fold=k,
                    material=mat[j],
                    group=num[j],
                    truth_cm=y[j],
                    previous_cm=legacy,
                    registration_only_cm=base,
                    untapered_cm=base + f @ coeff,
                    improved_cm=new,
                    support_weight=weight,
                )
            )
            if split == "odd_to_even":
                p = []
                for packet in np.flatnonzero(g == j):
                    val = corrected_range(residual[packet], mat[j], model, coeff, span)
                    p.append(val)
                    per_packet.append(
                        dict(
                            material=mat[j],
                            group=num[j],
                            counter=data["counters"][packet],
                            distance_cm=val,
                        )
                    )
                primary_table.append(
                    dict(
                        material=mat[j],
                        group=num[j],
                        label_cm=y[j],
                        estimated_cm=new,
                        signed_error_cm=new - y[j],
                        abs_error_cm=abs(new - y[j]),
                        previous_cm=legacy,
                        packet_span_cm=np.ptp(p),
                    )
                )
            zz = plane_spectra(clean[j], y[j], model[0]) * model[2]
            selected = RX[(RX != REF) & (SEP[RX] >= np.quantile(SEP[RX[RX != REF]], 0.75))]
            ratio = (zz[selected] / zz[REF])[:, BAND]
            diagnostic.append((split, np.angle(ratio, deg=True), 20 * np.log10(abs(ratio))))
    write_csv(out / "fold_predictions.csv", rows)
    write_csv(out / "held_out_ranges.csv", primary_table)
    write_csv(out / "packet_repeatability.csv", per_packet)
    write_csv(
        out / "outer_aperture.csv",
        [
            dict(
                split=s,
                median_abs_phase_deg=np.median(abs(np.stack([x[1] for x in diagnostic if x[0] == s]))),
                median_abs_gain_db=np.median(abs(np.stack([x[2] for x in diagnostic if x[0] == s]))),
            )
            for s in dict.fromkeys(x[0] for x in diagnostic)
        ],
    )
    stats = []
    pairs = []
    for s in dict.fromkeys(r["split"] for r in rows):
        sub = [r for r in rows if r["split"] == s]
        for which in ["all", "wall", "plate"]:
            v = [r for r in sub if which in ("all", r["material"])]
            for method in ["previous_cm", "registration_only_cm", "untapered_cm", "improved_cm"]:
                e = np.array([r[method] - r["truth_cm"] for r in v])
                stats.append(dict(split=s, material=which, method=method, **metrics(e)))
        rng = np.random.default_rng(20261126)
        delta = np.array(
            [abs(r["truth_cm"] - r["previous_cm"]) - abs(r["truth_cm"] - r["improved_cm"]) for r in sub]
        )
        pick = np.concatenate(
            [
                rng.choice(
                    [i for i, r in enumerate(sub) if r["material"] == m],
                    (10000, sum(r["material"] == m for r in sub)),
                )
                for m in ("wall", "plate")
            ],
            axis=1,
        )
        lo, hi = np.quantile(delta[pick].mean(axis=1), [0.025, 0.975])
        pairs.append(
            dict(
                split=s,
                n=len(delta),
                mae_reduction_cm=delta.mean(),
                lo95_cm=lo,
                hi95_cm=hi,
                improved_groups=sum(delta > 0),
            )
        )
    write_csv(out / "benchmark.csv", stats)
    write_csv(out / "paired.csv", pairs)

    range_intervals(clean, y, mat, num, odd, ids[num[ids] % 2 == 0], out, train_cache)
    # Validate anonymous replay from binary files through the public inference entry.
    replay = []
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        for r in primary_table:
            parent = root / ("墙体数据" if r["material"] == "wall" else "金属板数据")
            (group,) = parent.glob("data" + str(r["group"]) + "-*")
            for i, f in enumerate(sorted(group.glob("*.dat"))):
                (folder / f"row_{i}.dat").symlink_to(f.resolve())
            val = predict(folder, r["material"], out / "calibration_model.npz")["distance_cm"]
            err = abs(val - r["estimated_cm"])
            if err > 1e-7:
                raise ValueError(("anonymous replay", r, err))
            replay.append(
                dict(material=r["material"], group=r["group"], replayed_cm=val, difference_cm=err)
            )
            for f in folder.glob("*.dat"):
                f.unlink()
    write_csv(out / "anonymous_replay.csv", replay)
    print("max unnamed replay difference:", max(r["difference_cm"] for r in replay), flush=True)
    for r in stats:
        if r["material"] == "all" and r["method"] == "improved_cm":
            print(r["split"], r["mae_cm"], r["max_abs_cm"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--cache", type=Path)
    a = parser.parse_args()
    compare(load_capture(a.data, 1, a.cache), a.data, a.results)
