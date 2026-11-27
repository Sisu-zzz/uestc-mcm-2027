"""在同批原始波形上分开改变训练和评分参照；所有输出位于本目录。"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "A题实跑/问题一/代码"))
from capture import average_groups, ingest, process_background
from estimators import estimate, fit
from refinement import calibration_span, corrected_range, learn, register_packets


SHIFTS = (0.0, -0.5, 0.5)


def dump(out, name, rows):
    with (out / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(out):
    (raw,) = (ROOT / "竞赛题目").glob("A*/附件/附件2-测距数据")
    published = ROOT / "A题实跑/问题一/结果/改进验证/fold_predictions.csv"
    with published.open(encoding="utf-8-sig", newline="") as f:
        baseline = {(r["split"], r["material"], int(r["group"])):
                    (float(r["previous_cm"]), float(r["improved_cm"]))
                    for r in csv.DictReader(f) if r["split"] in ("odd_to_even", "even_to_odd")}
    data = ingest(raw, exponent=1)
    ids, mat, num, labels = (data[k] for k in ("groups", "material", "number", "distance"))
    coarse = average_groups(process_background(data, "gated")[0], ids)
    reference = average_groups(data["obs"], ids)[mat == "empty"].mean(axis=0)
    registered, _ = register_packets(data["obs"], reference)
    refined = average_groups(process_background(dict(data, obs=registered), "gated")[0], ids)
    rows, scores = [], []
    for split, parity in (("odd_to_even", 1), ("even_to_odd", 0)):
        train = np.flatnonzero((mat != "empty") & (num % 2 == parity))
        test = np.flatnonzero((mat != "empty") & (num % 2 != parity))
        assert len(train) == len(test) == 20
        for train_shift in SHIFTS:
            # Explicitly withhold even the nominal evaluation labels from both fitting functions.
            train_labels = np.full_like(labels, np.nan)
            train_labels[train] = labels[train] + train_shift
            old_model = fit(coarse, train_labels, mat, train)
            new_model, coeffs = learn(refined, train_labels, mat, train)
            samples = []
            for j in test:
                kind, number = str(mat[j]), int(num[j])
                old = estimate(coarse[j], kind, old_model)["qips_phase"]
                span = calibration_span(train_labels, mat, train, kind)
                new = corrected_range(refined[j], kind, new_model, coeffs["slope"], span)
                pub_old, pub_new = baseline[split, kind, number]
                if train_shift == 0 and max(abs(old - pub_old), abs(new - pub_new)) > 1e-6:
                    raise ValueError(("zero shift mismatch", split, kind, number, old, new, pub_old, pub_new))
                samples.append(dict(split=split, train_shift_cm=train_shift, material=kind, group=number,
                                    nominal_cm=labels[j], old_cm=old, new_cm=new,
                                    old_delta_from_published_cm=old - pub_old,
                                    new_delta_from_published_cm=new - pub_new))
            rows.extend(samples)
            for score_shift in SHIFTS:
                for scope in ("all", "wall", "plate"):
                    sub = [r for r in samples if scope in ("all", r["material"])]
                    target = np.array([r["nominal_cm"] + score_shift for r in sub])
                    old_mae = np.mean(np.abs(np.array([r["old_cm"] for r in sub]) - target))
                    new_mae = np.mean(np.abs(np.array([r["new_cm"] for r in sub]) - target))
                    scores.append(dict(split=split, scope=scope, n=len(sub), train_shift_cm=train_shift,
                                       score_shift_cm=score_shift, old_mae_cm=old_mae,
                                       new_mae_cm=new_mae, gain_cm=old_mae - new_mae))
            print(split, train_shift, flush=True)
    out.mkdir(exist_ok=True, parents=True)
    dump(out, "重标记逐组预测.csv", rows)
    dump(out, "校准与评分组合.csv", scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=HERE)
    main(parser.parse_args().output)
