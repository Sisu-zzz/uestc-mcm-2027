"""Replay held-out data through the inference entry point with all identifying names removed."""

import argparse
import csv
import json
from pathlib import Path
import tempfile
import numpy as np
from predict import predict


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    rows = read(args.out / "held_out_ranges.csv")
    assert len(rows) == 20
    delta = []
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for r in rows:
            mat = r["material"]
            parent = args.data / ("墙体数据" if mat == "wall" else "金属板数据")
            (source,) = parent.glob("data" + r["group"] + "-*")
            for i, f in enumerate(sorted(source.glob("*.dat"))):
                (folder / f"row_{i}.dat").symlink_to(f.resolve())
            result = predict(folder, mat, args.out / "calibration_model.npz")
            delta.append(abs(result["distance_cm"] - float(r["estimated_cm"])))
            for f in folder.glob("*.dat"):
                f.unlink()
    assert max(delta) < 1e-5
    assert len(read(args.out / "channel_delays.csv")) == 63
    freq = read(args.out / "channel_frequency.csv")
    assert len(freq) == 63 * 67 and all(np.isfinite(float(r["gain_applied_db"])) for r in freq)
    pred = read(args.out / "fold_predictions.csv")
    for split, n in [("odd_to_even", 20), ("group_block", 40), ("hold_distance", 40)]:
        part = [r for r in pred if r["split"] == split and r["method"] == "qips_phase"]
        assert len(part) == len({(r["material"], r["group"]) for r in part}) == n
    e = np.array([float(r["abs_error_cm"]) for r in rows])
    older = np.array([abs(float(r["legacy_cm"]) - float(r["label_cm"])) for r in rows])
    rng = np.random.default_rng(20261126)
    draw = np.concatenate(
        [
            rng.choice([i for i, r in enumerate(rows) if r["material"] == m], (10000, 10))
            for m in ("wall", "plate")
        ],
        axis=1,
    )
    report = dict(
        replayed_anonymous_groups=len(delta),
        max_replay_difference_cm=max(delta),
        group_mae_cm=float(e.mean()),
        group_mae_bootstrap_95_cm=np.quantile(e[draw].mean(1), [0.025, 0.975]).tolist(),
        legacy_minus_current_mae_cm=float((older - e).mean()),
        legacy_minus_current_paired_95_cm=np.quantile((older - e)[draw].mean(1), [0.025, 0.975]).tolist(),
    )
    (args.out / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
