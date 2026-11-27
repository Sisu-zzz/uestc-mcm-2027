"""Select a single wall imager on row 2 training shots, then compare on fixed splits."""

import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter1d

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "问题二/代码"))
from profiles import ReceiverRow, focus_parts, inventory, GRID_X, GRID_Y
from scores import TRAIN, TEST, ALL, local_support, metrics, gain_curve

BASE = (0.25, 0.25, 0.5, 0.0)
DAX = (0.25, 0.25, 0.5, 1.0)
SOFT_DAX = (0.25, 0.25, 0.5, 0.5)


def csvout(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def front_end(scans, model, row, ids):
    receiver = ReceiverRow(model, row)
    spectra = None
    for j in ids:
        data = receiver.load(scans[j][1][row - 1]).mean(0)
        # Row 4 contains the unused transmitter slot; ReceiverRow discards it.
        with np.errstate(invalid="ignore"):
            one = receiver.spectra(data, "reference")
        if not np.isfinite(one).all():
            raise ValueError("Nonfinite calibrated receive channel")
        if spectra is None:
            spectra = np.zeros((len(scans), *one.shape), dtype=one.dtype)
        spectra[j] = one
    return spectra, receiver.ant


def parts(spec, ant, width, split_rx=False):
    data = focus_parts(spec, ant, angular_width=width)[:3]
    mask = (ant % 8) % 2 == 0
    even = (
        focus_parts(spec[:, mask, :], ant[mask], angular_width=width)[:3]
        if split_rx
        else None
    )
    return data, even


def components(parts, ids):
    all_parts, even = parts
    a, b, w = (v[ids].sum(0) for v in all_parts)
    das = abs(a) / np.maximum(w, 1e-18)
    cf = np.clip(abs(a) ** 2 / np.maximum(w * b, 1e-18), 0, 1)
    corr = None
    if even is not None:
        ae = even[0][ids].sum(0)
        we = even[2][ids].sum(0)
        # Normalize both complementary apertures independently before depth-window correlation.
        odd = (a - ae) / np.maximum(w - we, 1e-10)
        ev = ae / np.maximum(we, 1e-10)

        def smooth(v):
            return uniform_filter1d(v.astype("f8"), 11, axis=1, mode="nearest")

        power = np.maximum(smooth(abs(ev) ** 2) * smooth(abs(odd) ** 2), 1e-20)
        corr = np.clip(smooth((ev * odd.conj()).real) / np.sqrt(power), 0, 1)
    return das, cf, corr


def render(c, params):
    _, floor, exponent, strength = params
    das, cf, corr = c
    out = das * (floor + (1 - floor) * cf**exponent)
    if strength:
        out = out * (1 - strength + strength * np.maximum(corr, 0.001))
    return out


def support(im, lines):
    return [local_support(im, line)["valid"] for line in lines]


def evaluate(im, lines, gain, base, wide):
    masks = support(im, lines)
    m = metrics(im * gain, lines)
    counts = [int(v.sum()) for v in masks]
    overlap = [int((v & b).sum()) / max(1, b.sum()) for v, b in zip(masks, base)]
    passes = all(
        n >= 0.8 * w.sum() and n >= 0.95 * b.sum() and o >= 0.9
        for n, w, b, o in zip(counts, wide, base, overlap)
    )
    return dict(
        rear_rival_db=float(m["rear_rival_db"]),
        rear_front_db=float(m["rear_front_db"]),
        rear_cm=float(m["rear_cm"]),
        rival_cm=float(m["rival_cm"]),
        front_cols=counts[0],
        rear_cols=counts[1],
        front_overlap=overlap[0],
        rear_overlap=overlap[1],
        support_pass=int(passes),
    )


def key(p):
    return dict(width=p[0], floor=p[1], exponent=p[2], dax=p[3])


def run(attachments, out):
    out.mkdir(exist_ok=True, parents=True)
    rep = json.loads((ROOT / "问题二/结果/summary.json").read_text())
    lines = [(rep[k]["y_at_60_cm"], rep[k]["slope"]) for k in ("front", "rear")]
    gain = gain_curve(
        rep["gain_fit"]["exponent"], rep["gain_fit"]["min_calibration_cm"]
    )
    model = dict(np.load(ROOT / "问题一/结果/改进验证/calibration_model.npz"))
    scans = inventory(next(attachments.glob("附件3*/墙体")))
    spec, ant = front_end(scans, model, 2, TRAIN)
    wide_train = support(components(parts(spec, ant, 0.8), TRAIN)[0], lines)
    old_comp = components(parts(spec, ant, 0.25, True), TRAIN)
    base_train = support(render(old_comp, BASE), lines)
    train = []
    for width in [0.24, 0.25, 0.30]:
        c = old_comp if width == 0.25 else components(parts(spec, ant, width), TRAIN)
        configs = [
            (width, f, e, 0.0) for f in [0.125, 0.25, 0.375] for e in [0.5, 0.75, 1.0]
        ]
        if width == 0.25:
            configs.extend([(0.25, 0.25, 0.5, 0.5), DAX])
        for p in configs:
            train.append(
                dict(
                    **key(p),
                    **evaluate(render(c, p), lines, gain, base_train, wide_train),
                )
            )
    csvout(out / "二维建模候选.csv", train)
    best = max(
        (r for r in train if r["support_pass"]), key=lambda r: r["rear_rival_db"]
    )
    chosen = tuple(best[k] for k in ("width", "floor", "exponent", "dax"))
    (out / "冻结选择.json").write_text(json.dumps(key(chosen), indent=2) + "\n")
    rows = []
    maps = {}
    for row in (2, 6, 1, 3, 5, 7, 4, 8):
        spec, ant = front_end(scans, model, row, ALL)
        bank = {
            w: parts(spec, ant, w, w == 0.25) for w in sorted({0.8, 0.25, chosen[0]})
        }
        splits = [("holdout", TEST), ("all", ALL)]
        if row in (2, 6):
            splits += [
                ("omit_" + str(i + 1), np.setdiff1d(ALL, seg))
                for i, seg in enumerate(np.array_split(ALL, 5))
            ]
        for split, ids in splits:
            c = {w: components(v, ids) for w, v in bank.items()}
            base_im = render(c[0.25], BASE)
            wide_im = c[0.8][0]
            base = support(base_im, lines)
            wide = support(wide_im, lines)
            for method, image in [
                ("released", base_im),
                ("selected", render(c[chosen[0]], chosen)),
                ("DAX", render(c[0.25], DAX)),
                ("half_DAX", render(c[0.25], SOFT_DAX)),
            ]:
                rows.append(
                    dict(
                        row=row,
                        split=split,
                        method=method,
                        **evaluate(image, lines, gain, base, wide),
                    )
                )
                if row == 2 and split in ("all", "holdout"):
                    maps[split + "_" + method] = image * gain
                    for tag, mask in zip(("front", "rear"), support(image, lines)):
                        maps[split + "_" + method + "_" + tag] = mask
    csvout(out / "二维留出与删段.csv", rows)
    np.savez_compressed(out / "二维主行成像.npz", x=GRID_X, y=GRID_Y, **maps)
    print("frozen", chosen)
    for r in rows:
        if r["split"] == "holdout":
            print(
                r["row"],
                r["method"],
                round(r["rear_rival_db"], 2),
                r["front_cols"],
                r["rear_cols"],
                r["support_pass"],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("attachments", type=Path)
    p.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parents[1] / "结果"
    )
    a = p.parse_args()
    run(a.attachments, a.out)
