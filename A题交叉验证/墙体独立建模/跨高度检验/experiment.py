"""Frozen row-8 transfer test. Run with the first-round Python environment and -B."""
import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIRST = HERE.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(FIRST))
from observe import BANDWIDTH, local_peaks, observe, write_csv
from signals import C, CHANNEL, RAW, TIMES, background, direct_aligned

ROW, K = 8, 4
TX_Z, RX_Z = 54.5, 26.5
BASELINE = abs(TX_Z - RX_Z)
SPECULAR_Z = (TX_Z + RX_Z) / 2
PATTERN = f'*_{ROW - 1}.dat'
if K != CHANNEL:
    raise ValueError("Shared matched filter must read in-row channel 4")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seal(out, manifest, files):
    with (out / manifest).open('x', encoding='utf-8') as stream:
        for name in files:
            stream.write(f'{sha(out / name)}  {name}\n')


def verify(base, manifest):
    for line in (base / manifest).read_text().splitlines():
        expected, name = line.split('  ', 1)
        if sha(base / name) != expected:
            raise ValueError(f'Checksum mismatch: {name}')


def utc():
    return datetime.now(timezone.utc).isoformat()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def one_file(folder):
    path, = folder.glob(PATTERN)
    return path


def empty_paths():
    directory = RAW / '附件2-测距数据' / '空场数据'
    return [one_file(directory / f'data{j}') for j in range(1, 11)]


def scan_groups():
    files = sorted((RAW / '附件3-成像数据' / '墙体').glob(PATTERN))
    if len(files) != 33 or len({path.name.split('_')[0] for path in files}) != 33:
        raise ValueError('Expected 33 distinct row-8 scans')
    return list(enumerate(files, start=1))


def key(j, path):
    return dict(j=j, timestamp=path.name.split('_')[0], x_cm=-20 + 5*(j-1))


def geometric_delay(distance):
    return (np.hypot(2*distance, BASELINE) - BASELINE) / C


def calibrate(bg):
    folder = RAW / '附件2-测距数据' / '墙体数据'
    records = []
    for group in folder.glob('data*-*cm'):
        j, distance = map(int, re.fullmatch(r'data(\d+)-(\d+)cm', group.name).groups())
        if j % 2 == 0:
            continue
        path = one_file(group)
        tau = geometric_delay(distance)
        amplitude = np.abs(direct_aligned(path) - bg)
        # One inverse-bandwidth each side of the known first surface.
        peaks = local_peaks(amplitude, tau - 1/BANDWIDTH, tau + 1/BANDWIDTH)
        if not peaks:
            raise ValueError(f'No calibration echo for odd group {j}')
        p = peaks[0]
        records.append(dict(j=j, distance_cm=distance, geometric_ns=tau, measured_ns=TIMES[p],
                            amplitude=amplitude[p], offset_ns=TIMES[p]-tau, dat_sha256=sha(path)))
    records.sort(key=lambda r: r['j'])
    if [r['j'] for r in records] != list(range(1, 20, 2)):
        raise ValueError('Expected odd wall calibration groups 1 through 19')
    return records


def extract(groups, bg, detector):
    # observe() receives neither the station coordinates nor a predicted arrival time.
    return [{**key(j, path), **observe(path, bg, detector), 'dat_sha256': sha(path)}
            for j, path in groups]


def freeze(out):
    if any(out.iterdir()):
        # The source directory itself may contain the script and no prior artifacts.
        if set(out.iterdir()) != {Path(__file__).resolve()}:
            raise ValueError('Freeze into a fresh directory')
    verify(FIRST, 'SHA256SUMS')
    blank = empty_paths()
    bg = background(blank)
    cal = calibrate(bg)
    write_csv(out / 'calibration.csv', cal)
    offset = np.median([r['offset_ns'] for r in cal])
    residuals = np.array([r['offset_ns'] - offset for r in cal])
    weakest = min(r['amplitude'] for r in cal)
    arrivals = [r['measured_ns'] for r in cal]
    detector = dict(min_ns=min(arrivals)-1/BANDWIDTH, max_ns=max(arrivals)+1/BANDWIDTH,
                    clear_amplitude=.30*weakest, weak_amplitude=.20*weakest,
                    ambiguous_peak_ratio=.8, wide_min_ns=1/BANDWIDTH, wide_max_ns=2*250/C+1/BANDWIDTH)
    dump(out / 'detector.json', detector)
    plane = json.loads((FIRST / 'model.json').read_text())['plane']
    methods = dict(rx_row=ROW, rx_k=K, physical_col=8, tx_row=4, tx_z_cm=TX_Z, rx_z_cm=RX_Z,
                   direct_cm=BASELINE, specular_z_cm=SPECULAR_Z, plane=plane, offset_ns=offset,
                   calibration_rmse_ns=np.sqrt(np.mean(residuals**2)),
                   calibration_max_abs_ns=max(abs(residuals)),
                   baseline_rule='median delay of ok row-8 training observations with j % 3 != 0',
                   calibration_complete_utc=utc(), code_sha256=sha(Path(__file__)),
                   first_manifest_sha256=sha(FIRST / 'SHA256SUMS'),
                   empty_dat_sha256={str(p.relative_to(RAW)):sha(p) for p in blank})
    dump(out / 'method.json', methods)
    seal(out, 'CALIBRATION.sha256', ['detector.json', 'method.json', 'calibration.csv'])

    groups = scan_groups()  # Filenames only, used to bind the same 33 positions.
    old = read_csv(FIRST / 'predictions.csv')
    holdout = [(j, p) for j, p in groups if j % 3 == 0]
    keys = [(int(r['j']), r['timestamp'], int(r['x_cm'])) for r in old]
    if [tuple(key(j, p).values()) for j, p in holdout] != keys:
        raise ValueError('Holdout keys differ from round one')
    train = extract([(j, p) for j, p in groups if j % 3 != 0], bg, detector)
    write_csv(out / 'training.csv', train)
    clear = [r['observed_delay_ns'] for r in train if r['status'] == 'ok']
    baseline = np.median(clear) if clear else ''
    predictions = []
    for j, path in holdout:
        station = key(j, path)
        x = station['x_cm']
        d = plane['d0_cm'] + plane['distance_slope'] * x
        predictions.append({**station, 'normal_distance_cm': d,
                            'specular_x_cm': x - plane['distance_slope']*d,
                            'specular_z_cm': SPECULAR_Z, 'predicted_ns': geometric_delay(d)+offset,
                            'baseline_ns': baseline})
    write_csv(out / 'predictions.csv', predictions)
    dump(out / 'freeze.json', dict(sealed_utc=utc(), train_n=len(train), train_clear_n=len(clear),
                                  baseline_ns=baseline, holdout_n=len(holdout)))
    seal(out, 'FROZEN.sha256', ['CALIBRATION.sha256', 'predictions.csv', 'training.csv', 'freeze.json'])


def check_sources(out):
    verify(FIRST, 'SHA256SUMS')
    verify(out, 'CALIBRATION.sha256')
    verify(out, 'FROZEN.sha256')
    methods = json.loads((out / 'method.json').read_text())
    if sha(Path(__file__)) != methods['code_sha256'] or sha(FIRST / 'SHA256SUMS') != methods['first_manifest_sha256']:
        raise ValueError('Shared or round-2 sources differ from the freeze')
    for name, expected in methods['empty_dat_sha256'].items():
        if sha(RAW / name) != expected:
            raise ValueError(f'Empty background differs from calibration: {name}')


def observe_holdout(out):
    if any((out / n).exists() for n in ('observations.csv', 'OBSERVED.sha256')):
        raise ValueError('Observations already exist')
    check_sources(out)
    start = utc()
    detector = json.loads((out / 'detector.json').read_text())
    rows = extract([(j, p) for j, p in scan_groups() if j % 3 == 0], background(empty_paths()), detector)
    write_csv(out / 'observations.csv', rows)
    dump(out / 'observation_run.json', dict(started_utc=start, finished_utc=utc(), rows=len(rows)))
    seal(out, 'OBSERVED.sha256', ['observations.csv', 'observation_run.json'])


def score(out):
    check_sources(out)
    verify(out, 'OBSERVED.sha256')
    pred = read_csv(out / 'predictions.csv')
    obs = read_csv(out / 'observations.csv')
    rows = []
    for p, o in zip(pred, obs, strict=True):
        if any(p[k] != o[k] for k in ('j', 'timestamp', 'x_cm')):
            raise ValueError('Observations and predictions are misaligned')
        row = {**p, **{k:o[k] for k in ('status', 'observed_delay_ns', 'candidate_ns', 'amplitude',
                                          'second_ns', 'second_amplitude')}}
        for model, column in [('model', 'predicted_ns'), ('baseline', 'baseline_ns')]:
            row[model+'_error_ns'] = (float(p[column]) - float(o['observed_delay_ns'])
                                      if o['status'] == 'ok' and p[column] != '' else '')
        rows.append(row)
    write_csv(out / 'scores.csv', rows)
    result = dict(counts=dict(Counter(r['status'] for r in rows)), scored_utc=utc())
    for model in ('model', 'baseline'):
        errors = np.array([r[model+'_error_ns'] for r in rows if r[model+'_error_ns'] != ''])
        result[model] = dict(n=len(errors))
        if len(errors):
            result[model].update(mae_ns=np.mean(abs(errors)), rmse_ns=np.sqrt(np.mean(errors**2)),
                                 bias_ns=np.mean(errors), max_abs_ns=max(abs(errors)))
    dump(out / 'summary.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'observe', 'score'))
    parser.add_argument('--output', type=Path, default=HERE)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    {'freeze':freeze, 'observe':observe_holdout, 'score':score}[args.stage](args.output.resolve())
