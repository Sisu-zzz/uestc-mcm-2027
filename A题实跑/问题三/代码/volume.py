"""3D bistatic migration, retaining disjoint aperture partitions for evaluation."""

import numpy as np
from scene import CM, RX, TX_Z, UPS, N, X, Z
from scipy import fft


def focus(spec, tx, width, step=2.5, axes_x=None):
    x = np.arange(tx[0], tx[-1] + 0.1, step) if axes_x is None else axes_x
    y = np.arange(0, 250.1, step)
    z = np.arange(20, 80.1, step)
    # Equal spatial scan steps allow travel times to be reused at translated array positions.
    dx = np.arange(x[0] - tx[-1], x[-1] - tx[0] + 0.1, step)[:, None, None]
    yy = y[None, :, None]
    zz = z[None, None, :] - TX_Z
    rt = np.sqrt(dx**2 + yy**2 + zz**2)
    dims = (3, 2, len(x), len(y), len(z))
    sums = np.zeros(dims, "c8")
    powers = np.zeros(dims, "f4")
    ws = np.zeros(dims, "f4")
    env = np.zeros(dims, "f4")
    traces = (fft.ifft(spec, n=N * UPS, axis=-1) * UPS).astype("c8")
    for k, i in enumerate(RX):
        d = (rt + np.sqrt((dx - X[i]) ** 2 + yy**2 + (zz - Z[i]) ** 2)) / CM
        q = d * UPS
        ind = q.astype("i4")
        rem = (q - ind).astype("f4")
        w = np.exp(-0.5 * ((dx - X[i] / 2) / (width * np.maximum(yy, 18))) ** 2).astype(
            "f4"
        )
        phase = (np.exp(-2j * np.pi * d) * w).astype("c8")
        for j, t in enumerate(tx):
            offset = round((tx[-1] - t) / step)
            sl = slice(offset, offset + len(x))
            iq = ind[sl]
            f = rem[sl]
            a = traces[j, k]
            val = a[iq] + f * (a[iq + 1] - a[iq])
            mag = abs(val)
            group = (j % 3, int(i // 8 >= 4))
            sums[group] += val * phase[sl]
            powers[group] += w[sl] * mag**2
            ws[group] += w[sl]
            env[group] += w[sl] * mag
    return (x, y, z), (sums, powers, ws, env)


def make_maps(parts, folds, halves=(0, 1)):
    arrays = [v[np.ix_(folds, halves)].sum(axis=(0, 1)) for v in parts]
    a, p, w, env = arrays
    den = np.maximum(w, 1e-12)
    das = abs(a) / den
    cf = np.clip(abs(a) ** 2 / np.maximum(w * p, 1e-20), 0, 1)
    return {
        "das": das,
        "soft": das * (0.25 + 0.75 * np.sqrt(cf)),
        "envelope": env / den,
    }


def partitions(parts):
    return {
        k: make_maps(parts, f, h)
        for k, f, h in [
            ("train", [0, 1], [0, 1]),
            ("holdout", [2], [0, 1]),
            ("all", [0, 1, 2], [0, 1]),
            ("upper", [0, 1, 2], [0]),
            ("lower", [0, 1, 2], [1]),
            ("fold0", [0], [0, 1]),
            ("fold1", [1], [0, 1]),
        ]
    }
