"""Prediction-blind, position-independent front-surface delay measurement."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from signals import RAW, CHANNEL, ROW, C, DZ, DT, TIMES, background, direct_aligned, paths

BANDWIDTH = 1.4   # GHz


def local_peaks(amplitudes, low, high):
    indexes, _ = find_peaks(amplitudes, distance=round(1/BANDWIDTH/DT), prominence=.003)
    return sorted((int(i) for i in indexes if low <= TIMES[i] <= high),
                  key=lambda i: amplitudes[i], reverse=True)


def path_delay(distance):
    return (np.hypot(2*distance, DZ) - DZ)/C


def calibrate(walls, bg):
    records = []
    for j, dist, path in walls:
        amplitudes = np.abs(direct_aligned(path)-bg)
        geometric = path_delay(dist)
        indices = local_peaks(amplitudes, geometric-1.4, geometric+1.4)
        if not indices:
            raise ValueError(f'No calibration echo in odd group {j}')
        peak = indices[0]
        records.append(dict(j=j, distance_cm=dist, geometric_delay_ns=geometric,
                            measured_delay_ns=TIMES[peak], amplitude=amplitudes[peak],
                            offset_ns=TIMES[peak]-geometric))
    delays = [r['measured_delay_ns'] for r in records]
    weakest = min(r['amplitude'] for r in records)
    settings = dict(min_ns=min(delays)-1/BANDWIDTH, max_ns=max(delays)+1/BANDWIDTH,
                    clear_amplitude=.30*weakest, weak_amplitude=.20*weakest,
                    ambiguous_peak_ratio=.8,
                    wide_min_ns=1/BANDWIDTH, wide_max_ns=2*250/C+1/BANDWIDTH)
    return records, settings


def observe(path, bg, detector):
    amplitude = np.abs(direct_aligned(path)-bg)
    near = local_peaks(amplitude, detector['min_ns'], detector['max_ns'])
    wide = local_peaks(amplitude, detector['wide_min_ns'], detector['wide_max_ns'])
    p = near[0] if near else None
    q = near[1] if len(near) > 1 else None
    w = wide[0] if wide else None
    status = 'missing'
    if p is not None and amplitude[p] >= detector['weak_amplitude']:
        similar = q is not None and amplitude[q] >= detector['ambiguous_peak_ratio']*amplitude[p]
        status = 'ambiguous' if similar or amplitude[p] < detector['clear_amplitude'] else 'ok'
    return dict(status=status, observed_delay_ns=TIMES[p] if status=='ok' else '',
                candidate_ns=TIMES[p] if p is not None else '',
                amplitude=amplitude[p] if p is not None else '',
                second_ns=TIMES[q] if q is not None else '',
                second_amplitude=amplitude[q] if q is not None else '',
                wide_strongest_ns=TIMES[w] if w is not None else '',
                wide_amplitude=amplitude[w] if w is not None else '')


def identity(j, path):
    return dict(j=j, timestamp=path.name.split('_')[0], x_cm=-20+5*(j-1),
                tx_row=4, tx_physical_col=8, rx_row=ROW, rx_k=CHANNEL, rx_physical_col=8)


def measure(scan, bg, detector, split):
    result = []
    for j, path in enumerate(scan, 1):
        if (j % 3 == 0) != (split == 'holdout'):
            continue
        result.append({**identity(j, path), **observe(path, bg, detector)})
    return result


def write_csv(path, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--raw', type=Path, default=RAW, help='official 附件 folder')
    cli.add_argument('--split', choices=('train','holdout'), required=True)
    cli.add_argument('--detector', type=Path, default=Path(__file__).with_name('detector.json'))
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    scan, empty, _ = paths(args.raw)
    detector = json.loads(args.detector.read_text())
    write_csv(args.output, measure(scan, background(empty), detector, args.split))
