"""Pair reciprocal Fresnel measurements and validate relative source corrections."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = Path.home() / 'Datasets/数学建模公开基准/SingleTX-EISP'


def write_csv(name, rows):
    with (HERE / name).open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def edges(n):
    angle = np.arange(n) * (360 // n)
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            dtheta = (angle[j] - angle[i]) % 360
            if 60 <= dtheta <= 300:
                pairs.append((i, j, dtheta - 60, 360 - dtheta - 60))
    return np.array(pairs).T


def read_pairs(fields, geometry):
    i, j, rx_j, rx_i = geometry
    return np.stack([fields[..., rx_j, i], fields[..., rx_i, j]], axis=-1)


def fit(data, geometry, n, keep):
    # Express c[-1] = n - sum(c[:-1]) to impose mean(c) = 1.
    i, j = geometry[:2, keep]
    data = data[keep]
    a = np.zeros((len(i), n), complex)
    a[np.arange(len(i)), i] = data[:, 0]
    a[np.arange(len(j)), j] = -data[:, 1]
    a0 = a[:, -1:]
    coeff, _, rank, _ = np.linalg.lstsq(a[:, :-1] - a0, -n * a0[:, 0], rcond=None)
    assert rank == n - 1
    return np.append(coeff, n - coeff.sum())


def relative_residual(data, axis=None):
    diff = np.abs(data[:, 0] - data[:, 1]) ** 2
    ref = np.mean(np.abs(data) ** 2, axis=1)
    return np.sqrt(diff.sum(axis=axis) / ref.sum(axis=axis))


def validate(train, test, geom, n):
    n_edges = test.shape[0]
    anchors = geom[:2].T
    estimates = np.stack([fit(train, geom, n, np.arange(n_edges) != k) for k in range(n_edges)])
    factors = estimates[np.arange(n_edges)[:, None], anchors]
    corrected = test * factors
    before, after = relative_residual(test), relative_residual(corrected)
    raw_edge = np.abs(test[:, 0] - test[:, 1]) / np.sqrt(np.mean(np.abs(test) ** 2, axis=1))
    corrected_edge = np.abs(corrected[:, 0] - corrected[:, 1]) / np.sqrt(np.mean(np.abs(corrected) ** 2, axis=1))
    summary = dict(edges=n_edges, raw=before, corrected=after, relative_reduction=1-after/before,
                   improved=int(np.sum(corrected_edge < raw_edge)))
    return summary, np.column_stack((raw_edge, corrected_edge)), estimates


def injected(n):
    theta = np.arange(n) * 2 * np.pi / n
    return np.exp(0.20*np.cos(theta) + 0.35j*np.sin(theta))


def test_analytic(n):
    theta = np.arange(n)*2*np.pi/n
    tx = np.column_stack([np.cos(theta), np.sin(theta)]) * 1.67
    angle = theta + np.deg2rad(np.arange(60,301))[:,None]
    rx = np.stack([np.cos(angle), np.sin(angle)], axis=-1)*1.67
    p = np.array([0.030,-0.017])
    lengths = np.linalg.norm(tx-p,axis=-1) + np.linalg.norm(rx-p,axis=-1)
    field = np.exp(1j*104.8*lengths)
    geom = edges(n)
    assert geom.shape[1] == {8:20,18:117}[n]
    assert relative_residual(read_pairs(field, geom)) < 1e-11
    gain = injected(n)
    data = read_pairs(field*gain,geom)
    summary, _, estimates = validate(data,data,geom,n)
    expected = (1/gain)/(1/gain).mean()
    np.testing.assert_allclose(estimates,np.broadcast_to(expected,estimates.shape),atol=1e-10)
    assert summary['corrected'] < 1e-11


def main():
    real = {}
    checks, individual, simulated, gains, files = [], [], [], [], []
    for case,n in (('FDE',8),('FDI',8),('FTD',18)):
        folder = BASE/'data/test/IF'/case
        paths = [folder / f'E_s_{part}.npy' for part in ('real','imag')]
        real[case] = read_pairs((np.load(paths[0])[0]+1j*np.load(paths[1])[0]).astype(complex), edges(n))
        files.extend(paths)
    for n in (8,18):
        test_analytic(n)
        geom = edges(n)
        path = BASE/'calibration'/f'train{n}_first16.npz'
        files.append(path)
        with np.load(path) as a:
            f = (a['E_s_real'] + 1j*a['E_s_imag']).astype(complex)
        gain = injected(n)
        expected = (1/gain)/(1/gain).mean()
        clean = read_pairs(f,geom)
        corrupt = read_pairs(f*gain,geom)
        for obj in range(len(clean)):
            other = (obj+1)%len(clean)
            row, _, estimates = validate(corrupt[other],corrupt[obj],geom,n)
            simulated.append(dict(n=n,calibration_object=other,test_object=obj,
                                  clean=relative_residual(clean[obj]),
                                  gain_rel_error=np.linalg.norm(estimates-expected)/np.linalg.norm(np.broadcast_to(expected,estimates.shape)),
                                  **row))
    write_csv('合成正对照.csv',simulated)
    for fit_case,test_case in [('FDE','FDE'),('FDI','FDI'),('FTD','FTD'),('FDE','FDI'),('FDI','FDE')]:
        n = 18 if fit_case == 'FTD' else 8
        geom = edges(n)
        row, edge_score, _ = validate(real[fit_case],real[test_case],geom,n)
        checks.append(dict(fit_case=fit_case,test_case=test_case,**row))
        for (i,j,rxj,rxi),(raw,corr),vals in zip(geom.T,edge_score,real[test_case]):
            individual.append(dict(fit_case=fit_case,test_case=test_case,tx_i=i,tx_j=j,rx_j_index=rxj,rx_i_index=rxi,
                                   i_to_j_real=vals[0].real,i_to_j_imag=vals[0].imag,
                                   j_to_i_real=vals[1].real,j_to_i_imag=vals[1].imag,
                                   raw_residual=raw,corrected_residual=corr))
    for case,data in real.items():
        n=18 if case=='FTD' else 8
        c=fit(data,edges(n),n,np.ones(len(data),dtype=bool))
        for i,v in enumerate(c):
            gains.append(dict(case=case,tx=i,magnitude=abs(v),phase_deg=np.angle(v,deg=True),real=v.real,imag=v.imag))
    write_csv('实测留边.csv',checks)
    write_csv('逐对实测.csv',individual)
    write_csv('全边相对乘子.csv',gains)
    fingerprints={str(path.relative_to(BASE)):hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    fingerprints['protocol']=hashlib.sha256((HERE/'试前约定.md').read_bytes()).hexdigest()
    (HERE/'输入指纹.json').write_text(json.dumps(fingerprints,indent=2)+'\n')
    for row in checks: print(row)


if __name__ == '__main__':
    main()
