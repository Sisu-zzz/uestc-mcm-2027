"""Identify array/phasor conventions using only authors' synthetic training data."""
import argparse
import csv
import itertools
import json
from pathlib import Path
import numpy as np

from fetch_fresnel import DEFAULT
from focus import as_complex, focus


def correlations(first, second):
    a, b = [v.reshape(len(v), -1).astype(float) for v in (first, second)]
    a -= a.mean(1, keepdims=True)
    b -= b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=DEFAULT)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    records = []
    for count in [8, 18]:
        data = np.load(args.root / 'calibration' / f'train{count}_first16.npz')
        x, y = data['x_dom'][::2, ::2], data['y_dom'][::2, ::2]
        for signs in itertools.product([1, -1], repeat=3):
            _, soft = focus(as_complex(data), x, y, signs, range(count))
            score = correlations(soft, data['epsilon_gt'][:, ::2, ::2])
            if not np.isfinite(score).all():
                raise ValueError('Bad calibration case')
            records.append(dict(count=count, receiver=signs[0], transmitter=signs[1],
                                phase=signs[2], selection=score[:8].mean(), holdout=score[8:].mean()))
    with (args.output / 'calibration.csv').open('w') as f:
        writer = csv.DictWriter(f, records[0])
        writer.writeheader()
        writer.writerows(records)
    pooled = {}
    for row in records:
        key = tuple(row[k] for k in ('receiver', 'transmitter', 'phase'))
        pooled[key] = pooled.get(key, 0) + row['selection'] / 2
    best = max(pooled, key=pooled.get)
    (args.output / 'convention.json').write_text(json.dumps(dict(signs=best, selection_r=pooled[best]), indent=2) + '\n')
    for row in records:
        if tuple(row[k] for k in ('receiver','transmitter','phase')) == best:
            print(row)


if __name__ == '__main__':
    main()
