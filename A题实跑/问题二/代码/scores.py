import numpy as np
from planes import CENTER
from profiles import CM, GRID_X, GRID_Y, TX_X, UPS, N, X, Z
from scipy import fft
from scipy.signal import find_peaks

TRAIN = np.flatnonzero(np.arange(1, 34) % 3 != 0)
TEST = np.flatnonzero(np.arange(1, 34) % 3 == 0)
ALL = np.arange(33)
BEAMS = ["das", "soft_cf", "sqrt_cf", "cf"]


def db(x):
    return 20 * np.log10(np.maximum(x, 1e-14))


def gain_curve(exponent, lower):
    return np.clip((np.maximum(GRID_Y, lower) / lower) ** exponent, 1, 10 ** (12 / 20))


def local_support(im, line):
    b, a = line[:2]
    center = b + a * (GRID_X - CENTER)
    delta = abs(GRID_Y[None, :] - center[:, None])
    target = np.where(delta <= 6, im, 0).max(axis=1)
    flank = np.nanpercentile(
        np.where((delta >= 14) & (delta <= 38), im, np.nan), 90, axis=1
    )
    relative = db(target / target.max())
    contrast = db(target / np.maximum(flank, 1e-15))
    valid = (relative >= -14) & (contrast >= 3)
    return {
        "relative_db": relative,
        "contrast_db": contrast,
        "valid": valid,
        "target": target,
    }


def intervals(mask):
    bounds = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [(float(GRID_X[i]), float(GRID_X[j - 1])) for i, j in bounds.reshape(-1, 2)]


def metrics(im, lines):
    prof = im.mean(axis=0)
    front_gate = (GRID_Y >= 20) & (GRID_Y <= 110)
    rear_depth = lines[1][0]
    wall = abs(GRID_Y - rear_depth) <= 10
    other = (GRID_Y >= 115) & (GRID_Y <= 242) & (abs(GRID_Y - rear_depth) >= 22)
    peaks = [np.flatnonzero(v)[prof[v].argmax()] for v in (front_gate, wall, other)]
    f, b, c = prof[peaks]
    sa, sb = [local_support(im, line) for line in lines]
    return {
        "rear_front_db": db(b / f),
        "rear_rival_db": db(b / c),
        "rear_cm": GRID_Y[peaks[1]],
        "rival_cm": GRID_Y[peaks[2]],
        "front_support": sa["valid"].mean(),
        "rear_support": sb["valid"].mean(),
        "rear_middle_support": sb["valid"][54:107].mean(),
    }


def plane_null(votes, line, ids, seed=20261126):
    _, _, _, i, k = line
    z = votes[ids, i, k]
    observed = abs(z.mean())
    rng = np.random.default_rng(seed)
    rotation = np.exp(2j * np.pi * rng.random((3999, len(z))))
    shuffled = abs(rotation @ z) / len(z)
    return {
        "n": len(z),
        "observed": observed,
        "null_median": np.median(shuffled),
        "relative_db": db(observed / np.median(shuffled)),
        "permutation_p": (1 + sum(shuffled >= observed)) / 4000,
    }


def raw_peak_evidence(row, packets, lines):
    # The observed winner is selected over the whole near or far search interval, before matching a prediction.
    local = int(np.flatnonzero(row.ant % 8 == 3)[0])
    i = row.ant[local]
    baseline = np.hypot(X[i], Z[i])
    q = np.arange(0, N * UPS // 2) / UPS
    dist = 0.5 * np.sqrt(np.maximum(0, (q * CM) ** 2 - baseline**2))
    reports = []
    for j in TEST:
        spec = row.spectra(packets[j], "reference")[:, local, :]
        waves = abs(fft.ifft(spec, n=N * UPS, axis=-1)[:, : len(q)])
        p = waves.mean(axis=0)
        for name, line, lo, hi in zip(
            ["front", "rear"], lines, [20.0, 115.0], [110.0, 238.0]
        ):
            b, a = line[:2]
            dtx = (b + a * (TX_X[j] - CENTER)) / np.sqrt(1 + a * a)
            drx = (b + a * (TX_X[j] + X[i] - CENTER)) / np.sqrt(1 + a * a)
            predicted = np.sqrt(max(0, dtx * drx))
            mask = (dist >= lo) & (dist <= hi)
            peaks = find_peaks(p, distance=max(1, int(8 * UPS / CM * 2)))[0]
            peaks = peaks[mask[peaks]]
            if len(peaks):
                best = sorted(peaks, key=lambda k: -p[k])
                location = dist[best[0]]
                margin = db(p[best[0]] / p[best[1]]) if len(best) > 1 else np.nan
                residual = location - predicted
                strength = db(
                    p[best[0]] / max(p[np.flatnonzero((dist >= 20) & (dist <= 238))])
                )
                match = abs(residual) <= 6
                status = "consistent" if match else "different_peak"
            else:
                location = margin = residual = strength = np.nan
                match = False
                status = "no_peak"
            reports.append(
                {
                    "scan": j + 1,
                    "x_cm": TX_X[j],
                    "wall": name,
                    "predicted_equivalent_cm": predicted,
                    "observed_winner_cm": location,
                    "error_cm": residual,
                    "margin_db": margin,
                    "relative_db": strength,
                    "agrees_within_6cm": int(match),
                    "status": status,
                }
            )
    return reports
