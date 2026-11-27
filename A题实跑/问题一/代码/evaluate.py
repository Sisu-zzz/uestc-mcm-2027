"""Grouped validation. A predictor receives an echo, its known material, and fitted calibration only."""

import argparse
import csv
from pathlib import Path
import numpy as np
from scipy import fft
from capture import average_groups, ingest, process_background, synchronized, chirp_filter
from estimators import estimate, fit
from diagnostics import characterize


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics(err):
    a = abs(err)
    return dict(
        n=len(err),
        mae_cm=a.mean(),
        median_abs_cm=np.median(a),
        rmse_cm=np.sqrt(np.mean(err**2)),
        bias_cm=err.mean(),
        p90_abs_cm=np.quantile(a, 0.9),
        max_abs_cm=a.max(),
    )


def splits(ids, num, y):
    yield "odd_to_even", 0, ids[num[ids] % 2 == 0]
    yield "even_to_odd", 0, ids[num[ids] % 2 == 1]
    for k in range(5):
        yield "group_block", k, ids[(num[ids] - 1) // 4 == k]
    for k, v in enumerate(np.unique(y[ids])):
        yield "hold_distance", k, ids[y[ids] == v]
    yield "near_to_far", 0, ids[y[ids] > 75]
    yield "far_to_near", 0, ids[y[ids] <= 75]


def load_capture(root, exponent, cache):
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
        path = cache / ("q1data_wide.npz" if exponent else "q1data_matched.npz")
        if path.exists():
            with np.load(path) as f:
                return dict(f)
    data = ingest(root, exponent)
    if cache:
        np.savez(path, **data)
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path, help="directory containing 空场数据, 墙体数据 and 金属板数据")
    parser.add_argument("out", type=Path)
    parser.add_argument("--cache", type=Path, help="optional working cache dedicated to this dataset")
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    data = load_capture(args.data, 1, args.cache)
    materials = data["material"]
    y = data["distance"]
    num = data["number"]
    group = data["groups"]
    ids = np.flatnonzero(materials != "empty")
    resid, background = process_background(data, "gated")
    clean = average_groups(resid, group)
    rows = []
    packet_rows = []
    for split, fold, test in splits(ids, num, y):
        train = np.setdiff1d(ids, test)
        model = fit(clean, y, materials, train)
        if split == "odd_to_even":
            characterize(data, resid, background, clean, model, test, out, write_csv)
        for j in test:
            methods = estimate(clean[j], materials[j], model)
            for method, p in methods.items():
                rows.append(
                    dict(
                        split=split,
                        fold=fold,
                        material=materials[j],
                        group=num[j],
                        truth_cm=y[j],
                        method=method,
                        predicted_cm=p,
                        error_cm=p - y[j],
                    )
                )
            if split == "odd_to_even":
                for i in np.flatnonzero(group == j):
                    pred = estimate(resid[i], materials[j], model)
                    packet_rows.append(
                        dict(
                            material=materials[j],
                            group=num[j],
                            counter=data["counters"][i],
                            truth_cm=y[j],
                            joint_cm=pred["carrier"],
                            qips_phase_cm=pred["qips_phase"],
                        )
                    )
        if split == "odd_to_even":
            _, anchor_packets, _ = synchronized(args.data / "空场数据" / "data1")
            anchor = fft.ifft(fft.fft(anchor_packets[0]) * chirp_filter(1))
            bank = average_groups(data["obs"], group)[materials == "empty"]
            np.savez_compressed(
                out / "calibration_model.npz",
                offset_samples=model[0],
                response=model[1],
                anchor=anchor,
                empty_templates=bank,
                window_equalizer=model[2],
                plate_template=model[3]["plate"],
                wall_template=model[3]["wall"],
                registration_centers=data["centers"],
                train_group=num[train],
                train_material=materials[train],
            )
    write_csv(out / "fold_predictions.csv", rows)
    write_csv(out / "packet_repeatability.csv", packet_rows)
    stats = []
    for split in dict.fromkeys(r["split"] for r in rows):
        for method in methods:
            for material in ["all", "wall", "plate"]:
                err = np.array(
                    [
                        r["error_cm"]
                        for r in rows
                        if r["split"] == split
                        and r["method"] == method
                        and material in ("all", r["material"])
                    ]
                )
                stats.append(dict(split=split, method=method, material=material, **metrics(err)))
    write_csv(out / "benchmark.csv", stats)
    test = ids[num[ids] % 2 == 0]
    train = np.setdiff1d(ids, test)
    primary = [r for r in rows if r["split"] == "odd_to_even"]
    rng = np.random.default_rng(20261126)
    draw = np.concatenate(
        [
            rng.choice(np.flatnonzero(materials[test] == s), (10000, sum(materials[test] == s)))
            for s in ("wall", "plate")
        ],
        axis=1,
    )
    a = lambda m: np.array([abs(r["error_cm"]) for r in primary if r["method"] == m])
    pairs = []
    for method in methods:
        delta = a(method) - a("qips_phase")
        lower, upper = np.quantile(delta[draw].mean(axis=1), [0.025, 0.975])
        pairs.append(
            dict(
                baseline=method,
                reference="qips_phase",
                mae_improvement_cm=delta.mean(),
                paired_lo95_cm=lower,
                paired_hi95_cm=upper,
                reference_wins=sum(delta > 0),
            )
        )
    write_csv(out / "paired_bootstrap.csv", pairs)
    alternatives = []
    for exponent in (0, 1):
        dat = data if exponent else load_capture(args.data, 0, args.cache)
        for mode in ("mean", "adaptive", "gated"):
            rr, _ = process_background(dat, mode)
            avg = average_groups(rr, group)
            for name, tr, te in [("odd_to_even", train, test), ("even_to_odd", test, train)]:
                mod = fit(avg, y, materials, tr)
                preds = [estimate(avg[j], materials[j], mod) for j in te]
                for k in ["carrier", "qips_phase", "two_band", "quadratic"]:
                    err = np.array([p[k] for p in preds]) - y[te]
                    alternatives.append(
                        dict(
                            filter_exponent=exponent,
                            background=mode,
                            split=name,
                            method=k,
                            **metrics(err),
                        )
                    )
    write_csv(out / "variants.csv", alternatives)
    print(
        "groups",
        len(y),
        "common packets",
        len(group),
        "unmatched row records",
        data["dropped"].sum(),
        flush=True,
    )
    for r in stats:
        if r["material"] == "all" and r["method"] in ("carrier", "qips_phase", "two_band", "quadratic"):
            print(r["split"], r["method"], round(r["mae_cm"], 4), round(r["max_abs_cm"], 4))


if __name__ == "__main__":
    main()
