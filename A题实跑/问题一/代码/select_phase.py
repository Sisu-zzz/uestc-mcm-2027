"""Compare calibration rules using only the odd-numbered calibration groups."""

import argparse
from pathlib import Path
import numpy as np
from capture import RX, REF, average_groups, process_background
from estimators import BAND, CORE, fit, plane_spectra
from evaluate import load_capture, write_csv


def evaluate_rules(d, out):
    m = d["material"]
    no = d["number"]
    y = d["distance"]
    traces = average_groups(process_background(d, "gated")[0], d["groups"])
    train = np.flatnonzero((m != "empty") & (no % 2 == 1))
    results = []
    for mag in ("cross", "robust"):
        for rule in ("power", "unit", "circular"):
            by_band = {name: [] for name in ("core", "edges")}
            for k in range(5):
                test = train[(no[train] - 1) // 4 == k]
                model = fit(traces, y, m, np.setdiff1d(train, test), mag, rule)
                s = np.stack([plane_spectra(traces[j], y[j], model[0]) for j in test]) * model[2]
                ratio = s[:, RX[RX != REF]] / s[:, REF : REF + 1]
                for name, band in [("core", CORE), ("edges", BAND & ~CORE)]:
                    by_band[name].append(ratio[:, :, band].ravel())
            for name, v in by_band.items():
                z = np.concatenate(v)
                results.append(
                    dict(
                        amplitude_rule=mag,
                        phase_rule=rule,
                        band=name,
                        median_phase_deg=np.median(abs(np.angle(z, deg=True))),
                        median_gain_db=np.median(abs(20 * np.log10(abs(z)))),
                    )
                )
    write_csv(out / "training_only_calibration_rules.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cache", type=Path)
    a = parser.parse_args()
    evaluate_rules(load_capture(a.data, 1, a.cache), a.out)
