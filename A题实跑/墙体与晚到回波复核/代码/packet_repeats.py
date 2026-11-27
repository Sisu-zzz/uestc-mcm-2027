"""Compare the fixed enhancement on two independently averaged packet subsets."""

import argparse
import json
from pathlib import Path
import numpy as np
from wall_contrast import (
    ROOT,
    BASE,
    SOFT_DAX,
    TEST,
    ReceiverRow,
    inventory,
    parts,
    components,
    evaluate,
    render,
    support,
    gain_curve,
    csvout,
)


def main(attachments, out):
    report = json.loads((ROOT / "问题二/结果/summary.json").read_text())
    lines = [(report[k]["y_at_60_cm"], report[k]["slope"]) for k in ("front", "rear")]
    g = gain_curve(
        report["gain_fit"]["exponent"], report["gain_fit"]["min_calibration_cm"]
    )
    model = dict(np.load(ROOT / "问题一/结果/改进验证/calibration_model.npz"))
    scans = inventory(next(attachments.glob("附件3*/墙体")))
    table = []
    for row in (2, 6):
        rx = ReceiverRow(model, row)
        spectra = {}
        counts = [[], []]
        for j in TEST:
            packets = rx.load(scans[j][1][row - 1])
            for half in (0, 1):
                selected = packets[half::2]
                counts[half].append(len(selected))
                spec = rx.spectra(selected.mean(0), "reference")
                if half not in spectra:
                    spectra[half] = np.zeros(
                        (len(scans), *spec.shape), dtype=spec.dtype
                    )
                spectra[half][j] = spec
        for half, spec in spectra.items():
            c = components(parts(spec, rx.ant, 0.25, True), TEST)
            wide = support(components(parts(spec, rx.ant, 0.8), TEST)[0], lines)
            old = render(c, BASE)
            ref = support(old, lines)
            for name, im in [("released", old), ("half_DAX", render(c, SOFT_DAX))]:
                table.append(
                    dict(
                        row=row,
                        packet_subset=half + 1,
                        packets=sum(counts[half]),
                        min_per_station=min(counts[half]),
                        method=name,
                        **evaluate(im, lines, g, ref, wide),
                    )
                )
    csvout(out / "分包重复测量.csv", table)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("attachments", type=Path)
    p.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parents[1] / "结果"
    )
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    main(a.attachments, a.out)
