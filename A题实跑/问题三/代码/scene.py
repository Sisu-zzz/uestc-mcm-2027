"""Read only the two fixed competition scans and the pre-existing calibration."""

import csv
import hashlib
import sys
from pathlib import Path

import numpy as np

Q2_CODE = Path(__file__).resolve().parents[2] / "问题二" / "代码"
sys.path[:0] = [str(Q2_CODE), str(Q2_CODE.parents[1] / "问题一" / "代码")]
from capture import RX, packets
from profiles import BAND, CM, FILE, UPS, F, N, ReceiverRow, X, Z

__all__ = [
    "BAND",
    "CM",
    "RX",
    "TX_Z",
    "UPS",
    "F",
    "N",
    "ReceiverRow",
    "X",
    "Z",
    "read_scene",
    "remove_stationary",
    "split_ids",
    "write",
]

TX_Z = 54.5
LABELS = {"walls": ("墙体", 33, -20), "metal": ("金属柱和金属铲", 27, 0)}


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_scene(root, model, scene):
    name, count, start = LABELS[scene]
    folder = next(root.glob("附件3*/" + name))
    groups = {}
    for p in folder.glob("*.dat"):
        if p.stat().st_size == 0:
            continue
        m = FILE.fullmatch(p.name)
        if not m:
            raise ValueError(p.name)
        groups.setdefault(m[1], {})[int(m[2])] = p
    assert len(groups) == count and all(len(g) == 8 for g in groups.values())
    rows = [ReceiverRow(model, i + 1) for i in range(8)]
    if scene == "metal":
        for r in rows:
            r.template = model["plate_template"][r.ix]
    records, inventory = [], []
    for j, (stamp, g) in enumerate(sorted(groups.items())):
        by_row = [packets(g[i]) for i in range(8)]
        common = sorted(set.intersection(*(set(d) for d in by_row)))
        if not common:
            raise ValueError(stamp)
        lines = []
        for i, (r, pack) in enumerate(zip(rows, by_row)):
            waves = [r.subtract(r.compressed(pack[k])) for k in common]
            # The unused transmitter slot has a zero template and is discarded internally.
            with np.errstate(invalid="ignore"):
                line = r.spectra(np.mean(waves, axis=0), "reference")
            if not np.isfinite(line).all():
                raise ValueError((stamp, i))
            lines.append(line)
            inventory.append(
                {
                    "scene": scene,
                    "scan": j + 1,
                    "x_cm": start + 5 * j,
                    "row": i + 1,
                    "common_packets": len(common),
                    "unused": len(pack) - len(common),
                    "sha256": hashlib.sha256(g[i].read_bytes()).hexdigest(),
                }
            )
        records.append(np.concatenate(lines))
    return np.asarray(records, dtype="c8"), start + np.arange(count) * 5.0, inventory


def split_ids(n):
    j = np.arange(n)
    return j[(j + 1) % 3 != 0], j[(j + 1) % 3 == 0]


def remove_stationary(spec, train):
    from scipy import fft

    waves = fft.ifft(spec, axis=-1)
    bg = np.median(waves[train].real, axis=0) + 1j * np.median(
        waves[train].imag, axis=0
    )
    return spec - fft.fft(bg, axis=-1)[None, :, :] * BAND
