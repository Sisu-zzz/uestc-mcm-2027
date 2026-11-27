"""Evaluate identical measurement subsets against the same registered specimen masks."""
import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import label

from fetch_fresnel import DEFAULT
from focus import as_complex, focus
from run_official import CASES


def average_precision(score, mask):
    values, labels = score.ravel(), mask.ravel()
    rank = np.argsort(-values, kind='stable')
    labels, values = labels[rank], values[rank]
    last = np.flatnonzero(np.r_[values[:-1] != values[1:], True])
    true_positive = np.cumsum(labels)[last]
    return (np.diff(np.r_[0, true_positive]) * true_positive / (last + 1)).sum() / mask.sum()


def evaluate(score, truth, x, y):
    inner = truth > 2
    connected, count = label(inner)
    i, j = np.unravel_index(score.argmax(), score.shape)
    centers = np.array([(x[connected == k].mean(), y[connected == k].mean())
                        for k in range(1, count + 1)])
    peak = np.array([x[i, j], y[i, j]])
    distances = np.linalg.norm(centers - peak, axis=1)
    return dict(ap_all=average_precision(score, truth > 1.2), ap_core=average_precision(score, inner),
                peak_mm=distances.min() * 1000, core_count=count,
                peak_x_mm=peak[0] * 1000, peak_y_mm=peak[1] * 1000)


def write_table(path, rows):
    with path.open('w') as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)


def plot_maps(examples, destination, network_title="SingleTX-EISP"):
    fig, axes = plt.subplots(3, 3, figsize=(8.4, 8.9), constrained_layout=True)
    titles = ['Specimen reference', 'Soft-CF focus', network_title]
    for ax, title in zip(axes[0], titles):
        ax.set_title(title, fontsize=13)
    for row, (case, count, x, y, truth, soft, predicted) in enumerate(examples):
        for col, arr in enumerate([truth, soft, predicted]):
            ax = axes[row, col]
            if col == 1:
                val = arr / arr.max()
                limits, cmap = (0, 1), 'magma'
            else:
                val, limits, cmap = arr, (1, 3), 'viridis'
            im = ax.pcolormesh(1000*x, 1000*y, val, shading='nearest', cmap=cmap, vmin=limits[0], vmax=limits[1], rasterized=True)
            ax.set_aspect('equal')
            ax.set_xticks([-50, 0, 50])
            ax.set_yticks([-50, 0, 50])
            if row == 2: ax.set_xlabel('x (mm)')
            if col == 0: ax.set_ylabel(f'{case} · {count} view{"s" if count != 1 else ""}\ny (mm)')
            if row == 2:
                fig.colorbar(im, ax=ax, orientation='horizontal', fraction=0.08, pad=0.10,
                             label='Relative response' if col == 1 else 'Relative permittivity')
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=DEFAULT)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    signs = json.loads((out / 'convention.json').read_text())['signs']
    rows, official, figures, timing = [], [], [], []
    for case, available in CASES.items():
        data = {p.stem: np.load(p) for p in (args.root / 'data/test/IF' / case).glob('*.npy')}
        x, y, truth = data['x_dom'], data['y_dom'], data['epsilon_gt'][0]
        for count in (1, available):
            run = out / '官方推理' / f'{case}_N{count}'
            if not run.is_dir():
                continue
            batch = np.load(run / 'predictions/batch_000000.npz')
            views = np.arange(count)
            np.testing.assert_array_equal(batch['incidences'].ravel(), views)
            np.testing.assert_array_equal(truth, batch['eps_true'][0].reshape(x.shape, order='F'))
            net = batch['eps_pred'][0].reshape(x.shape, order='F')
            t0 = time.perf_counter()
            das, soft = [a[0] for a in focus(as_complex(data), x, y, signs, views)]
            timing.append(dict(case=case, count=count, focus_seconds=time.perf_counter()-t0))
            for method, arr in [('DAS', das), ('Soft-CF', soft), ('SingleTX-EISP', net)]:
                assert np.isfinite(arr).all() and arr.shape == truth.shape
                rows.append(dict(case=case, count=count, method=method, **evaluate(arr, truth, x, y)))
            scores = json.loads((run / 'metrics.json').read_text())['metrics']
            official.append(dict(case=case, count=count, **{k:scores[k] for k in ['rrmse','ssim','psnr','mse','iou']}))
            np.savez_compressed(out / f'{case}_N{count}_maps.npz', x=x, y=y, truth=truth, das=das, soft=soft, network=net)
            if count == available:
                figures.append((case, count, x, y, truth, soft, net))
    means = []
    for group, subset in [('multi', [r for r in rows if r['count'] > 1]), ('single', [r for r in rows if r['count'] == 1])]:
        for method in ('DAS','Soft-CF','SingleTX-EISP'):
            selected = [r for r in subset if r['method'] == method]
            means.append(dict(group=group, method=method, specimens=len(selected), **{
                k:np.mean([r[k] for r in selected]) for k in ('ap_all','ap_core','peak_mm')}))
    write_table(out / 'paired.csv', rows)
    write_table(out / 'summary.csv', means)
    write_table(out / 'network_metrics.csv', official)
    write_table(out / 'focus_runtime.csv', timing)
    plot_maps(figures, out / '实物对照.png')
    for row in means: print(row)


if __name__ == '__main__':
    main()
