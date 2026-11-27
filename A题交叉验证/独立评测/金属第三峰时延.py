"""Compare fixed-gate late echoes with constant and point travel-time shapes."""
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "墙体独立建模"))
from signals import C, DT, N, RAW, TIMES, TX, UP, packets

PAIRS = ((2, 4), (6, 4))
GATE_NS = (11.0, 16.5)
CANDIDATE_XYZ_CM = (30.0, 202.5, 55.0)


def aligned(path, element):
    frequency = np.fft.rfft(packets(path, channel=element), axis=1)
    compressed = np.fft.ifft(frequency * TX.conj(), n=UP * N, axis=1)
    windows = []
    for wave in compressed:
        anchor = np.argmax(abs(wave))
        indices = (anchor + np.rint(TIMES / DT).astype(int)) % len(wave)
        windows.append(wave[indices] / wave[anchor])
    return np.mean(windows, axis=0)


def detect(amplitude):
    indexes, _ = find_peaks(amplitude, prominence=0.003, distance=round(1/1.4/DT))
    peaks = sorted((i for i in indexes if GATE_NS[0] <= TIMES[i] <= GATE_NS[1]),
                   key=lambda i: -amplitude[i])
    if not peaks:
        return "missing", None, None
    second = peaks[1] if len(peaks) > 1 else None
    comparable = second is not None and amplitude[second] >= 0.8 * amplitude[peaks[0]]
    return "ambiguous" if comparable else "ok", peaks[0], second


def point_delay(x, row):
    cx, cy, cz = CANDIDATE_XYZ_CM
    tx_z = 54.5
    rx_z = 75.5 - 7 * (row - 1)
    tx_length = np.sqrt((x-cx)**2 + cy**2 + (tx_z-cz)**2)
    rx_length = np.sqrt((x-cx)**2 + cy**2 + (rx_z-cz)**2)
    return (tx_length + rx_length - abs(tx_z-rx_z))/C


def analyze():
    metal = RAW / "附件3-成像数据" / "金属柱和金属铲"
    empty = RAW / "附件2-测距数据" / "空场数据"
    all_rows, summaries, inputs = [], [], []
    for row, element in PAIRS:
        scene = sorted(metal.glob(f"*_{row-1}.dat"))
        empty_files = [next((empty/f"data{j}").glob(f"*_{row-1}.dat")) for j in range(1, 11)]
        assert len(scene) == 27
        inputs.extend(scene + empty_files)
        reference = np.stack([aligned(p, element) for p in empty_files])
        background = np.median(reference.real, axis=0) + 1j * np.median(reference.imag, axis=0)
        pair_rows = []
        for j, path in enumerate(scene, 1):
            x = 5 * (j - 1)
            a = abs(aligned(path, element) - background)
            status, peak, second = detect(a)
            pair_rows.append(dict(
                rx_row=row, rx_element=element, j=j, x_cm=x, status=status,
                point_delay_ns=point_delay(x, row), observed_ns=TIMES[peak] if peak is not None else "",
                observed_amplitude=a[peak] if peak is not None else "",
                second_ns=TIMES[second] if second is not None else "",
                second_amplitude=a[second] if second is not None else "",
            ))
        all_rows.extend(pair_rows)
        for use in ("clear", "all_with_candidate"):
            valid = [r for r in pair_rows if r["status"] == "ok"
                     or (use == "all_with_candidate" and r["status"] == "ambiguous")]
            times = np.array([r["observed_ns"] for r in valid])
            points = np.array([r["point_delay_ns"] for r in valid])
            x = np.array([r["x_cm"] for r in valid])
            for model, shape in [("constant", np.zeros_like(points)), ("point", points)]:
                offset = np.median(times - shape)
                residuals = shape + offset - times
                summaries.append(dict(
                    rx_row=row, rx_element=element, select=use, model=model, n=len(times), total=27,
                    ambiguous=sum(r["status"] == "ambiguous" for r in pair_rows),
                    missing=sum(r["status"] == "missing" for r in pair_rows),
                    offset_ns=offset, mae_ns=np.mean(abs(residuals)), max_abs_ns=np.max(abs(residuals)),
                    min_x_cm=x.min(), max_x_cm=x.max(),
                    observed_span_ns=np.ptp(times), prediction_span_ns=np.ptp(shape),
                ))
    for file, rows in [("金属_第三峰时延观测.csv", all_rows), ("金属_第三峰时延比较.csv", summaries)]:
        with (HERE/file).open("w", encoding="utf-8-sig", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (HERE/"金属_第三峰输入74份DAT.sha256").write_text(
        "".join(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(ROOT)}\n"
                for path in inputs), encoding="utf-8"
    )


if __name__ == "__main__":
    analyze()
