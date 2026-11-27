"""Fractional row registration on the direct pulse and cross-fitted aperture corrections."""

import numpy as np
from scipy import fft
from capture import F, N, U, RX, X, Z
from estimators import fit, BAND, qips_channel_ranges

DELAYS = np.linspace(-0.9, 0.9, 19)
GATE = (U >= -7) & (U <= 2)
VALID = np.isin(np.arange(64), RX).reshape(8, 8)
x = X[RX] / 25
z = Z[RX] / 25
r2 = x * x + z * z
APERTURE = np.column_stack([np.ones(len(RX)), x, z, r2 - r2.mean()])


def register_packets(obs, empty_mean, probe=None):
    """Estimate a shared fractional time shift and phase from the early direct arrival in each row."""
    shifted = fft.ifft(fft.fft(empty_mean)[None, :, :] * np.exp(-2j * np.pi * DELAYS[:, None, None] * F))
    ref = shifted[:, :, GATE]
    norm = np.linalg.norm(ref, axis=-1)
    registered = []
    delays = []
    reference_probe = []
    for packet in obs:
        win = packet[:, GATE]
        cross = np.sum(win[None, :, :] * ref.conj(), axis=-1) / np.maximum(
            norm * np.linalg.norm(win, axis=-1), 1e-20
        )
        cross = cross.reshape(len(DELAYS), 8, 8) * VALID
        best = np.sum(abs(cross) ** 2, axis=-1).argmax(axis=0)
        shift = DELAYS[best]
        phase = np.angle(cross[best, np.arange(8)].sum(axis=-1))
        correction = np.exp(2j * np.pi * shift[:, None] * F - 1j * phase[:, None])
        registered.append(fft.ifft(fft.fft(packet.reshape(8, 8, N)) * correction[:, None]).reshape(64, N))
        if probe is not None:
            reference_probe.append(
                fft.ifft(fft.fft(probe.reshape(8, 8, N)) * correction[:, None]).reshape(64, N)
            )
        delays.append(shift)
    if probe is not None:
        return np.stack(registered), np.stack(reference_probe)
    return np.stack(registered), np.stack(delays)


def measure_aperture(trace, kind, model):
    _, _, corr, templates = model
    cross = (fft.fft(trace) * corr * templates[kind].conj())[RX]
    cross[:, ~BAND] = 0
    _, dist = qips_channel_ranges(cross)
    center = np.median(dist)
    residual = dist - center
    coeff = np.zeros(4)
    for _ in range(5):
        weight = np.sqrt(np.minimum(1, 0.22 / np.maximum(abs(residual - APERTURE @ coeff), 0.0001)))
        coeff = np.linalg.lstsq(APERTURE * weight[:, None], residual * weight, rcond=None)[0]
    # Constant, two slopes and curvature. The deployed model uses only the first three.
    return float(center), np.array(
        [1.0, coeff[1], coeff[2], coeff[3], np.median(abs(residual)), (center - 75) / 45]
    )


CANDIDATES = {
    "median": [],
    "scale": [0, 5],
    "slope": [0, 1, 2],
    "curvature": [0, 3],
    "slope_curvature": [0, 1, 2, 3],
    "slope_curvature_scale": [0, 1, 2, 3, 5],
}


def fit_residuals(features, residuals, method):
    columns = CANDIDATES[method]
    result = np.zeros(6)
    if columns:
        design = features[:, columns]
        penalty = np.array([2, 0.5, 0.5, 0.5, 1, 1])[columns]
        beta = np.linalg.solve(design.T @ design + np.diag(penalty), design.T @ residuals)
        result[columns] = np.clip(beta, -1.1, 1.1)
    return result


def learn(clean, labels, materials, train, cache=None):
    """Fit on calibration groups only. A group never contributes to its own residual-regression feature."""

    def held_out_measure(j):
        subset = tuple(g for g in train if g != j)
        key = (j, subset)
        if cache is not None and key in cache:
            return cache[key]
        cal = fit(clean, labels, materials, np.array(subset))
        value = measure_aperture(clean[j], materials[j], cal)
        if cache is not None:
            cache[key] = value
        return value

    oof = [held_out_measure(j) for j in train]
    feats = np.stack([t[1] for t in oof])
    err = labels[train] - np.array([t[0] for t in oof])
    return fit(clean, labels, materials, train), {
        name: fit_residuals(feats, err, name) for name in CANDIDATES
    }


def calibration_span(labels, materials, train, kind):
    values = labels[train[materials[train] == kind]]
    return np.array([values.min(), values.max()])


def support_weight(distance, span):
    # Fade over one nominal range resolution beyond the observed same-material interval.
    resolution_cm = 299792458 * 100 / (2 * 1.4e9)
    excess = max(span[0] - distance, distance - span[1], 0.0)
    return float(np.clip(1 - excess / resolution_cm, 0.0, 1.0))


def corrected_range(trace, kind, model, coeff, span):
    base, feat = measure_aperture(trace, kind, model)
    return base + support_weight(base, span) * float(feat @ coeff)
