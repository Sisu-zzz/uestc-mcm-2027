"""Fixed unit-phase weighting test on the original single-row contest scans."""

import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "问题二/代码"))
from profiles import ReceiverRow, focus_parts, image, inventory
from scores import ALL, TEST, TRAIN, gain_curve, metrics


def run(root, out):
    q2 = PROJECT / "问题二/结果"
    report = json.loads((q2 / "summary.json").read_text())
    lines = [(report[k]["y_at_60_cm"], report[k]["slope"]) for k in ("front", "rear")]
    gain = gain_curve(
        report["gain_fit"]["exponent"], report["gain_fit"]["min_calibration_cm"]
    )
    model = dict(np.load(PROJECT / "问题一/结果/改进验证/calibration_model.npz"))
    scans = inventory(next(root.glob("附件3*/墙体")))
    rows = []
    for row in (2, 6):
        rx = ReceiverRow(model, row)
        raw = np.stack([rx.load(files[row - 1]).mean(0) for _, files in scans])
        spec = rx.spectra(raw, "reference")
        broad = focus_parts(spec, rx.ant, angular_width=0.8)
        narrow = focus_parts(spec, rx.ant, angular_width=0.25)
        phase_sum = np.zeros_like(narrow[0])
        for k in range(len(rx.ant)):
            a, _, w, _ = focus_parts(
                spec[:, k : k + 1, :], rx.ant[k : k + 1], angular_width=0.25
            )
            unit = np.exp(1j * np.angle(a))
            phase_sum += np.where(a != 0, unit * w, 0)
        assert np.isfinite(phase_sum).all()
        splits = [("train", TRAIN), ("holdout", TEST)] + [
            ("omit_" + str(i + 1), np.setdiff1d(ALL, seg))
            for i, seg in enumerate(np.array_split(ALL, 5))
        ]
        for split, ids in splits:
            coherence = abs(phase_sum[ids].sum(axis=0)) / np.maximum(
                narrow[2][ids].sum(axis=0), 1e-18
            )
            candidates = {
                "broad_DAS": image(broad, ids),
                "released_soft_CF": image(narrow, ids, "soft_cf"),
                "unit_phase": image(narrow, ids) * (0.25 + 0.75 * coherence),
            }
            base = metrics(candidates["broad_DAS"], lines)
            for name, im in candidates.items():
                raw_m = metrics(im, lines)
                scored = metrics(im * gain, lines)
                rows.append(
                    dict(
                        row=row,
                        split=split,
                        method=name,
                        contrast_db=scored["rear_rival_db"],
                        front_cols=round(161 * raw_m["front_support"]),
                        rear_cols=round(161 * raw_m["rear_support"]),
                        coverage_pass=int(
                            all(
                                raw_m[k] >= 0.8 * base[k]
                                for k in ("front_support", "rear_support")
                            )
                        ),
                    )
                )
    with (out / "校赛相位一致性追加试验.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("attachments", type=Path)
    p.add_argument("--out", type=Path, default=PROJECT / "公开基准/结果")
    a = p.parse_args()
    run(a.attachments, a.out)
