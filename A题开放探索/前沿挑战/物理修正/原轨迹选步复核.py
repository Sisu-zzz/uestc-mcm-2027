"""Replay the six pre-existing checkpoints, verify the sealed result, then open references for scoring."""

import csv
import hashlib
import json

import numpy as np
from scipy.ndimage import binary_dilation

from 物理修正 import (
    BASE,
    CASES,
    HERE,
    OUTPUTS,
    Forward,
    Objective,
    as_complex,
    load_matrices,
    optimize_prior,
    write,
)

CHECKPOINTS = (0, 1, 2, 4, 8, 12)


def replay():
    for row in (HERE / "封存预测.sha256").read_text().splitlines():
        sha, filename = row.split()
        assert hashlib.sha256((HERE / filename).read_bytes()).hexdigest() == sha
    order = json.loads((HERE / "正演约定.json").read_text())["matrix_order"]
    tracks = {}
    with (HERE / "散射残差轨迹.csv").open() as f:
        old = {
            (r["case"], int(r["step"])): float(r["hold_res"]) for r in csv.DictReader(f)
        }
    for case, nt in CASES.items():
        data, q = load_matrices(case)
        with np.load(OUTPUTS / f"{case}_N{nt}/predictions/batch_000000.npz") as batch:
            initial = batch["eps_pred"][0].reshape(
                (64, 64), order=str(batch["flatten_order"].item())
            )
        chi = np.maximum(0, initial.astype(float) - 1)
        support = binary_dilation(chi > 0.1, iterations=1)
        ids = np.flatnonzero(support.ravel(order=order))
        anchor = chi.ravel(order=order)[ids]
        obj = Objective(
            Forward(data, q, ids), as_complex(data, "E_s", 0), anchor, support, order
        )
        steps, best, improvement, adopt = optimize_prior(obj, anchor, case, [])
        assert tuple(steps) == CHECKPOINTS and adopt
        maps = {}
        for step, (x, meta) in steps.items():
            assert abs(meta["hold_res"] - old[case, step]) < 1e-12
            v = np.ones(4096, dtype=float)
            v[ids] += x
            maps[f"step_{step}"] = v.reshape((64, 64), order=order)
        with np.load(HERE / f"{case}_predictions.npz") as frozen:
            np.testing.assert_array_equal(initial, frozen["baseline"])
            np.testing.assert_array_equal(maps["step_0"], frozen["anchor"])
            np.testing.assert_array_equal(maps[f"step_{best}"], frozen["selected"])
        np.savez_compressed(HERE / f"{case}_六步重放.npz", official=initial, **maps)
        tracks[case] = best
    return tracks, old


def score(selected, residuals):
    records = []
    summary = []
    for case in CASES:
        truth = np.load(BASE / f"data/test/IF/{case}/epsilon_gt.npy")[0].astype(float)
        with np.load(HERE / f"{case}_六步重放.npz") as maps:
            scores = {
                k: float(np.sqrt(np.mean(((maps[k] - truth) / truth) ** 2)))
                for k in maps
            }
        original = scores["official"]
        records.append(
            dict(
                case=case,
                stage="official",
                rrmse=original,
                delta_vs_official=0.0,
                holdout_residual="",
            )
        )
        for k in CHECKPOINTS:
            err = scores[f"step_{k}"]
            records.append(
                dict(
                    case=case,
                    stage=k,
                    rrmse=err,
                    delta_vs_official=err - original,
                    holdout_residual=residuals[case, k],
                )
            )
        best = min(CHECKPOINTS, key=lambda k: scores[f"step_{k}"])
        pos_best = min(CHECKPOINTS[1:], key=lambda k: scores[f"step_{k}"])
        chosen = selected[case]
        lowest = scores[f"step_{best}"]
        chosen_err = scores[f"step_{chosen}"]
        better = [str(k) for k in CHECKPOINTS if scores[f"step_{k}"] < original]
        summary.append(
            dict(
                case=case,
                original_rrmse=original,
                wave_pick=chosen,
                wave_rrmse=chosen_err,
                reference_best=best,
                reference_best_rrmse=lowest,
                positive_step_best=pos_best,
                positive_step_best_rrmse=scores[f"step_{pos_best}"],
                better_than_official="|".join(better),
                wave_excess_vs_official=chosen_err - original,
                wave_minus_best=chosen_err - lowest,
                attainable_gain=original - lowest,
            )
        )
    write("既定六步逐项评分.csv", records)
    write("波形选步与候选质量.csv", summary)
    print(*summary, sep="\n")


if __name__ == "__main__":
    score(*replay())
