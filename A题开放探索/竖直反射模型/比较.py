"""共用三项频带响应，比较点和竖线在未参与拟合的阵位及接收高度上的波形。"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'A题实跑/问题三/代码'))
from scene import BAND, CM, F, N, RX, TX_Z, X, Z, read_scene, split_ids

UP = 64
freq = F[BAND]
centers = np.linspace(freq[0], freq[-1], 3)
splines = np.maximum(0, 1 - np.abs(freq[:, None] - centers) / np.diff(centers)[0])
# Oversample three IFFT kernels once. Relative argument has units of ADC samples.
freq_idx = np.flatnonzero(BAND)
lookup_spec = np.zeros((N * UP, 3), dtype=complex)
lookup_spec[freq_idx] = splines
lookup = np.fft.ifft(lookup_spec, axis=0) * UP


def aperture(tx, ids, xy):
    return np.exp(-.5 * ((xy[0] - tx[:, None] - X[RX[ids]] / 2) / (.8 * xy[1])) ** 2)


def path_cm(tx, ids, position):
    x, y = position[:2]
    d_t = np.hypot(x - tx[:, None], y)
    d_r = np.hypot(x - tx[:, None] - X[RX[ids]], y)
    if len(position) == 2:
        return np.hypot(d_t + d_r, Z[RX[ids]])
    z = position[2] - TX_Z
    return np.hypot(d_t, z) + np.hypot(d_r, z - Z[RX[ids]])


class Window:
    def __init__(self, tx, ids, xy):
        self.tx = tx
        self.ids = ids
        # Horizontal travel times are fixed, including for the point candidate.
        x, y = xy
        flat = np.hypot(x - tx[:, None], y) + np.hypot(x - tx[:, None] - X[RX[ids]], y)
        times = np.rint(flat / CM).astype(int)[..., None] + np.arange(-4, 5)
        self.bins = np.arange(times.min(), times.max() + 1)
        self.i = times - self.bins[0]
        self.s, self.c = np.ogrid[:len(tx), :len(ids)]
        self.weights = aperture(tx, ids, xy)

    def sample(self, a):
        return a[self.s[..., None], self.c[..., None], self.i]

    def contrast(self, a):
        return self.sample(a - a.mean(axis=0, keepdims=True))

    def columns(self, position):
        lag = path_cm(self.tx, self.ids, position) / CM
        shifts = (self.bins[None, None, :] - lag[..., None]) * UP
        floored = np.floor(shifts).astype(int)
        frac = (shifts - floored)[..., None]
        pulses = lookup[floored % len(lookup)] * (1 - frac) + lookup[(floored + 1) % len(lookup)] * frac
        carrier = np.exp(2j * np.pi * lag) * self.weights
        return pulses * carrier[..., None, None]


def part(tx, raw, stations, channels, xy):
    win = Window(tx[stations], channels, xy)
    wave = raw[np.ix_(stations, channels, win.bins)]
    return win, win.contrast(wave)


def solve(win, data, position):
    design = win.contrast(win.columns(position)).reshape(-1, 3)
    target = data.ravel()
    # Three complex numbers common to every fit receiver and scan.
    coeff = np.linalg.lstsq(design, target, rcond=None)[0]
    return float(np.sum(abs(target - design @ coeff) ** 2) / np.sum(abs(target) ** 2)), coeff


def fit(model, win, data, xy):
    bounds = [(x - 5., x + 5.) for x in xy]
    starts = [list(xy)]
    scale = [0.9, 0.9]
    if model == 'point':
        starts = [[*xy, height] for height in (38., 50., 62.)]
        bounds.append((25., 75.))
        scale.append(2.)
    best = None
    for start in starts:
        start = np.array(start)
        result = minimize(lambda p: solve(win, data, p)[0], start,
                          method='Nelder-Mead', bounds=bounds,
                          options={'initial_simplex': np.vstack([start, start + np.diag(scale)]),
                                   'xatol': .018, 'fatol': 4e-7, 'maxiter': 180})
        if best is None or result.fun < best.fun:
            best = result
    loss, coeff = solve(win, data, best.x)
    return best.x, coeff, loss


def synthetic(tx, xy, model, rng):
    win = Window(tx, np.arange(len(RX)), xy)
    truth = [*xy, 47.] if model == 'point' else xy
    freq_shape = np.array([.9 + .1j, 1.2 - .2j, .75 + .15j])
    pure = win.columns(truth) @ freq_shape
    power = np.mean(abs(win.sample(pure)) ** 2)
    noise = (rng.normal(size=pure.shape) + 1j * rng.normal(size=pure.shape)) * np.sqrt(power / 2)
    raw = np.zeros((*pure.shape[:2], N), dtype=complex)
    raw[:, :, win.bins] = pure + noise
    return raw, float(10 * np.log10(power / np.mean(abs(win.sample(noise)) ** 2)))


def exact_check(tx):
    win = Window(tx[:2], np.array([0, 10]), (30., 145.))
    for position in [(30., 145.), (29., 146., 47.)]:
        lag = path_cm(win.tx, win.ids, position) / CM
        exact = np.exp(2j*np.pi*(lag[..., None, None]*(1-freq) + win.bins[None,None,:,None]*freq)) @ splines / N
        approx = win.columns(position)
        exact *= win.weights[..., None, None]
        assert np.max(abs(approx - exact)) / np.max(abs(exact)) < .001


def certify_line(tx, ids, coords):
    rows = []
    for rec in coords:
        if rec['case'] != 'real' or rec['model'] != 'line':
            continue
        xy = rec['x_cm'], rec['y_cm']
        d_t = np.hypot(xy[0] - tx[:, None], xy[1])
        d_r = np.hypot(xy[0] - tx[:, None] - X[RX[ids]], xy[1])
        z = TX_Z + Z[RX[ids]] * d_t / (d_t + d_r)
        predicted = path_cm(tx, ids, xy)
        differences = []
        for i, j in np.ndindex(predicted.shape):
            z_r = TX_Z + Z[RX[ids[j]]]
            opt = minimize_scalar(lambda h: np.hypot(d_t[i, 0], h - TX_Z) +
                                   np.hypot(d_r[i, j], h - z_r),
                                  bounds=(0, 100), method='bounded')
            differences.append(abs(opt.fun - predicted[i, j]))
        r1, r8 = (z[:, RX[ids] // 8 == row] for row in (0, 7))
        rows.append(dict(target=rec['target'], row1_stationary_z_cm_range=[r1.min(), r1.max()],
                         row8_stationary_z_cm_range=[r8.min(), r8.max()],
                         max_formula_vs_numerical_cm=max(differences), ray_count=len(differences)))
    (HERE / '竖线几何复核.json').write_text(json.dumps(rows, indent=2) + '\n')


def main():
    attach = next((ROOT / '竞赛题目').glob('A*/附件'))
    calib = ROOT / 'A题实跑/问题一/结果/改进验证/calibration_model.npz'
    spec, tx, inventory = read_scene(attach, dict(np.load(calib)), 'metal')
    real = np.fft.ifft(spec, axis=-1)
    exact_check(tx)
    tr, te = split_ids(len(tx))
    inner = np.flatnonzero((RX // 8 > 0) & (RX // 8 < 7))
    outer = np.flatnonzero((RX // 8 == 0) | (RX // 8 == 7))
    rng = np.random.default_rng(20261126)
    scores, coordinates = [], []
    for kind, xy in [('pillar', (30., 145.)), ('shovel', (95., 80.))]:
        cases = [('real', real, None)]
        for source in ('point', 'line'):
            waveform, snr = synthetic(tx, xy, source, rng)
            cases.append(('synthetic_' + source, waveform, snr))
        for case, wave, snr in cases:
            train_win, train_data = part(tx, wave, tr, inner, xy)
            for model in ('point', 'line'):
                position, coeff, loss = fit(model, train_win, train_data, xy)
                coordinates.append(dict(target=kind, case=case, model=model,
                                        x_cm=position[0], y_cm=position[1],
                                        z_cm=position[2] if model=='point' else '', train_nmse=loss,
                                        synthetic_snr_db=snr if snr is not None else '',
                                        coefficients=str(coeff.tolist())))
                for label, ids in [('inner', inner), ('outer', outer)]:
                    win, obs = part(tx, wave, te, ids, xy)
                    pred = win.contrast(win.columns(position)) @ coeff
                    err = abs(obs-pred) ** 2
                    eng = abs(obs) ** 2
                    groups = [(label, err, eng)]
                    if label == 'outer':
                        for row in (1, 8):
                            mask = (RX[ids] // 8 + 1) == row
                            groups.append((f'row{row}', err[:, mask], eng[:, mask]))
                        groups.extend((f'station{int(j)+1}', err[k], eng[k]) for k, j in enumerate(te))
                    for name, e, energy in groups:
                        scores.append(dict(target=kind, case=case, model=model, group=name,
                                           error_energy=float(e.sum()), observed_energy=float(energy.sum()),
                                           nmse=float(e.sum()/energy.sum())))
                print(kind,case,model, np.round(position,3),round(loss,6),
                      round(next(r['nmse'] for r in reversed(scores) if r['group']=='outer'),6),flush=True)
    for fn, rows in [('全部波形评分.csv',scores), ('训练拟合.csv',coordinates)]:
        with (HERE/fn).open('w', newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    certify_line(tx[te], outer, coordinates)
    (HERE/'输入指纹.json').write_text(json.dumps(dict(calibration_sha256=hashlib.sha256(calib.read_bytes()).hexdigest(),
        scans=len(tx), rows=len(inventory), raw_sha256_in_scan_row_order=[r['sha256'] for r in inventory],
        train_stations=(tr+1).tolist(), test_stations=(te+1).tolist()),indent=2)+'\n')

if __name__=='__main__':
    main()
