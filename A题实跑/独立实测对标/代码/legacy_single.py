"""Single-incidence inference using the authors' original current-prediction release."""
import argparse
from contextlib import chdir
import tempfile
from unittest.mock import patch
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from compare import evaluate, plot_maps, write_table
from fetch_fresnel import DEFAULT
from focus import as_complex, focus

LEGACY = '52b3ba739324edf39a1dbbd0a6ce06a51ef5dfa4'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=DEFAULT)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = next(args.root.glob('SingleTX-EISP-52b3ba*'))
    sys.path.insert(0, str(source))
    import main as official
    from model import NeRF
    from dataset import MoEDataset
    from util import get_metric

    signs = json.loads((args.output / 'convention.json').read_text())['signs']
    torch.set_num_threads(4)
    rows, audit, physical, figures = [], [], [], []
    for case, ntx in [('FDE', 8), ('FDI', 8), ('FTD', 18)]:
        start = time.perf_counter()
        config = yaml.safe_load((source / f'config/IF_{case}_noise00_N{ntx}.yaml').read_text())
        config['experiment']['channels'] = [0]
        legacy = args.root / 'legacy'
        ds = MoEDataset(legacy / f'data/test/IF/{case}_test.pkl', config, 0, 'test')
        current = {p.stem: np.load(p) for p in (args.root / 'data/test/IF' / case).glob('*.npy')}
        for key, arr in current.items():
            np.testing.assert_array_equal(ds.data[key].numpy(), arr)
        model_name = config['global']['experiment_name']
        weight = legacy / f'model/{model_name}/{model_name}_0.pth'
        m, adv = config['model'], config['advanced']
        d, n = adv['dimesions'], ds.Mx
        model = NeRF(m['D'], m['W'], 2 * ds.params['N_rec'] + 4*d, 2, m['skips'], config)
        model.load_state_dict(torch.load(weight, map_location='cpu', weights_only=True))
        model.eval()
        data = ds.data
        # The old test() scores its prediction twice and only saves a figure. Capture
        # its numeric metric input and leave its dataset, model and physics unchanged.
        captured = []

        def capture(prediction, reference, grid_size):
            captured.append(prediction.copy())
            return get_metric(prediction, reference, grid_size)

        official.x_dom, official.y_dom = data['x_dom'], data['y_dom']
        official.experiment_name = model_name
        ei = torch.complex(data['E_inc_real'], data['E_inc_imag'])
        phi = torch.complex(data['Phi_mat_real'], data['Phi_mat_imag'])
        omega = 2 * torch.pi * 3e8 / ds.params['lam_0']
        area = (2 * ds.params['MAX'] / (n - 1)) ** 2
        loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False)
        with tempfile.TemporaryDirectory() as scratch, chdir(scratch), patch.object(official, 'get_metric', capture):
            official.test([model], loader, 'cpu', 1, [0], n, True, d, ei, phi, omega, 8.85e-12,
                          area, adv['limit_output_range'], adv['output_upper_limit'],
                          adv['output_lower_limit'], adv['fig_save_interval'])
            official.plt.close('all')
        assert len(captured) == 2
        np.testing.assert_array_equal(captured[0], captured[1])
        eps = captured[-1].reshape((n, n), order='F')
        x, y, truth = current['x_dom'], current['y_dom'], current['epsilon_gt'][0]
        das, soft = [a[0] for a in focus(as_complex(current), x, y, signs, [0])]
        rrmse, psnr, ssim = get_metric(eps.reshape(1, -1, order='F'), truth.reshape(1, -1, order='F'), n)
        physical.append(dict(case=case, rrmse=float(rrmse), psnr=float(psnr), ssim=float(ssim)))
        for method, arr in [('DAS', das), ('Soft-CF', soft), ('SingleTX-EISP (legacy current)', eps)]:
            rows.append(dict(case=case, count=1, method=method, **evaluate(arr, truth, x, y)))
        np.savez_compressed(args.output / f'{case}_legacy_N1.npz', network=eps, soft=soft, das=das)
        audit.append(dict(case=case, arrays_identical=list(current), sha256_weights=hashlib.sha256(weight.read_bytes()).hexdigest(),
                          weight=weight.name, total_seconds=time.perf_counter()-start))
        figures.append((case, 1, x, y, truth, soft, eps))
        del data, ds, phi
    plot_maps(figures, args.output / '单发实物对照.png', 'SingleTX-EISP (original)')
    write_table(args.output / 'legacy_single.csv', rows)
    write_table(args.output / 'legacy_network_metrics.csv', physical)
    means = []
    for method in ('Soft-CF', 'SingleTX-EISP (legacy current)'):
        selected = [r for r in rows if r['method'] == method]
        means.append(dict(method=method, specimens=len(selected), **{
            key:np.mean([r[key] for r in selected]) for key in ('ap_all', 'ap_core', 'peak_mm')}))
    write_table(args.output / 'legacy_summary.csv', means)
    (args.output / 'legacy_audit.json').write_text(json.dumps(audit, indent=2) + '\n')


if __name__ == '__main__':
    main()
