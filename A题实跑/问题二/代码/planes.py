"""Plane-mirror consistency on the calibrated, single-row complex echoes."""

import numpy as np
from profiles import CM, TX_X, UPS, N, X, Z
from scipy import fft

CENTER = 60.0
DEPTH = np.arange(16.0, 242.01, 0.5)
SLOPE = np.arange(-0.55, 0.551, 0.005)


def plane_votes(spec, ant, ids, depth=DEPTH, slope=SLOPE):
    """For every candidate plane, retain the complex support at each scan position."""
    traces = fft.ifft(spec, n=N * UPS, axis=-1) * UPS
    a = slope[:, None]
    b = depth[None, :]
    den = np.sqrt(1 + a * a)
    out = []
    for j in ids:
        tx = TX_X[j]
        dt = (b + a * (tx - CENTER)) / den
        station = np.zeros((len(slope), len(depth)), complex)
        for k, i in enumerate(ant):
            dr = (b + a * (tx + X[i] - CENTER)) / den
            lag = np.sqrt(np.maximum(0, X[i] ** 2 + Z[i] ** 2 + 4 * dt * dr)) / CM
            q = lag * UPS
            ix = q.astype(int)
            f = q - ix
            v = traces[j, k]
            station += (
                ((1 - f) * v[ix] + f * v[ix + 1])
                * np.exp(-2j * np.pi * lag)
                * (dt > 0)
                * (dr > 0)
            )
        out.append(station / len(ant))
    return np.array(out, dtype="c8")


def strength(votes, ids):
    # Beamformed plane amplitude across stations and station-coherent energy, no per-image peak scaling.
    z = votes[ids]
    return abs(z.mean(axis=0))


def best_lines(votes, ids, wide_rear=False):
    power = strength(votes, ids)
    found = []
    for lo, hi in ((20, 110), (115, 238)):
        ranks = power
        if lo > 100 and wide_rear:
            left = ids[ids < 11]
            right = ids[ids >= 22]
            if min(len(left), len(right)) < 2:
                raise ValueError("two flanks are needed for a wide-wall estimate")
            ranks = np.sqrt(strength(votes, left) * strength(votes, right))
        peaks = []
        surface = np.where((DEPTH >= lo) & (DEPTH <= hi), ranks, -1).copy()
        for _ in range(4):
            r, d = np.unravel_index(surface.argmax(), surface.shape)
            peaks.append((DEPTH[d], SLOPE[r], ranks[r, d], r, d))
            surface[:, abs(DEPTH - DEPTH[d]) < 12] = -1
        found.append(peaks)
    return found
