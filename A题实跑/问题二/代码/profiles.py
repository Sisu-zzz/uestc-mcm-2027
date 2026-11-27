"""Wall-only 2D radar profiles. The main image reads a single receiver row at each scan."""

import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import fft

Q1 = Path(__file__).resolve().parents[2] / "问题一" / "代码"
sys.path.insert(0, str(Q1))
from capture import CM, PERIOD, F, N, U, X, Z, chirp_filter, packets

BAND = (F >= 0.3 / 4) & (F <= 1.7 / 4)
GRID_X = np.arange(-20, 141, 1.0)
GRID_Y = np.arange(0, 251, 1.0)
TX_X = np.arange(-20, 141, 5.0)
DELAYS = np.linspace(-0.9, 0.9, 19)
GATE = (U >= -7) & (U <= 2)
UPS = 8
FILE = re.compile(r"^(\d{4}(?:-\d{2}){5})_16000_([0-7])\.dat$")


def inventory(folder):
    scans = defaultdict(dict)
    for p in folder.glob("*.dat"):
        m = FILE.fullmatch(p.name)
        if not m:
            raise ValueError(p.name)
        scans[m[1]][int(m[2])] = p
    if len(scans) != 33 or any(len(s) != 8 for s in scans.values()):
        raise ValueError("expected 33 complete scans")
    return sorted(scans.items())


class ReceiverRow:
    def __init__(self, model, row):
        self.row = row
        self.ix = np.arange(8 * (row - 1), 8 * row)
        self.valid = self.ix != 27
        self.ant = self.ix[self.valid]
        ri = row - 1
        self.filter = chirp_filter(1)
        self.anchor = fft.fft(model["anchor"][ri]).conj()
        self.centers = model["registration_centers"][self.ix]
        self.ref = model["fractional_reference"][self.ix]
        self.bank = model["empty_templates"][:, self.ix]
        self.eq = model["window_equalizer"][self.ix]
        self.template = model["wall_template"][self.ix]
        self.offset = float(model["offset_samples"][28])
        self.taper = 0.5 * (1 + np.cos(np.pi * np.clip((abs(U) - 3) / 4, 0, 1)))
        ref = fft.ifft(
            fft.fft(self.ref)[None, :, :]
            * np.exp(-2j * np.pi * DELAYS[:, None, None] * F)
        )
        self.subsample_ref = ref[:, :, GATE]

    def compressed(self, signal):
        pulse = fft.ifft(fft.fft(signal) * self.filter)
        cc = fft.ifft((fft.fft(pulse) * self.anchor)[self.valid].sum(axis=0))
        shift = abs(cc).argmax()
        old = np.take_along_axis(
            pulse, (self.centers[:, None] + U + shift) % PERIOD, axis=-1
        ) * np.exp(-1j * np.angle(cc[shift]))
        win = old[:, GATE]
        h = self.subsample_ref
        cross = (win * h.conj()).sum(axis=-1) / np.maximum(
            np.linalg.norm(win, axis=-1) * np.linalg.norm(h, axis=-1), 1e-20
        )
        best = (abs(cross[:, self.valid]) ** 2).sum(axis=-1).argmax()
        factor = np.exp(
            2j * np.pi * DELAYS[best] * F - 1j * np.angle(cross[best, self.valid].sum())
        )
        return fft.ifft(fft.fft(old) * factor)

    def subtract(self, signal, bank=None):
        bank = self.bank if bank is None else bank
        a = bank[:, :, abs(U) <= 3]
        b = signal[:, abs(U) <= 3]
        power = (abs(a) ** 2).sum(-1)
        coeff = (a.conj() * b).sum(-1) / np.maximum(power, 1e-20)
        coeff = np.clip(abs(coeff), 0.65, 1.50) * np.exp(1j * np.angle(coeff))
        loss = (abs(b - a * coeff[:, :, None]) ** 2).sum(-1) / np.maximum(
            (abs(b) ** 2).sum(-1), 1e-20
        )
        pick = np.median(loss[:, self.valid], axis=1).argmin()
        mean = bank.mean(axis=0)
        forecast = mean + self.taper * (bank[pick] * coeff[pick, :, None] - mean)
        return signal - forecast

    def load(self, path):
        pp = packets(path)
        sigs = [self.subtract(self.compressed(pp[i])) for i in sorted(pp)]
        return np.asarray(sigs)

    def spectra(self, signals, mode):
        spec = fft.fft(signals) * self.eq
        if mode == "reference":
            # Range zero is defined by the independently calibrated wall waveform.
            h = self.template
            spec *= h.conj() / np.maximum(
                abs(h), 0.18 * np.max(abs(h[:, BAND]), axis=1, keepdims=True)
            )
        elif mode == "inverse":
            h = self.template
            peak = np.max(abs(h[:, BAND]), axis=1, keepdims=True)
            spec *= h.conj() * peak / (abs(h) ** 2 + (0.2 * peak) ** 2)
        elif mode == "pulse":
            spec *= np.exp(2j * np.pi * F * (-U[0] + self.offset))
        else:
            raise ValueError(mode)
        return np.where(BAND, spec, 0)[..., self.valid, :]


def focus_parts(spec, ant, x=GRID_X, y=GRID_Y, angular_width=0.8):
    """Keep individual scan contributions for true held-out images and controls."""
    xx, yy = np.meshgrid(x, y, indexing="ij")
    h = Z[ant[0]]
    impulse = fft.ifft(spec, n=N * UPS, axis=-1) * UPS
    # Q1 already equalizes the receivers. No normalization is estimated on held-out scans.
    parts = []
    for j, tx in enumerate(TX_X):
        a = np.zeros_like(xx, dtype=complex)
        b = np.zeros_like(xx)
        w = np.zeros_like(xx)
        en = np.zeros_like(xx)
        for k, i in enumerate(ant):
            dt = np.sqrt((xx - tx) ** 2 + yy**2 + h**2)
            dr = np.hypot(xx - tx - X[i], yy)
            lag = (dt + dr) / CM
            idx = lag * UPS
            left = idx.astype(int)
            frac = idx - left
            stream = impulse[j, k]
            val = ((1 - frac) * stream[left] + frac * stream[left + 1]) * np.exp(
                -2j * np.pi * lag
            )
            weight = np.exp(
                -0.5
                * ((xx - tx - X[i] / 2) / (angular_width * np.maximum(yy, 18))) ** 2
            )
            a += weight * val
            b += weight * abs(val) ** 2
            w += weight
            en += weight * abs(val)
        parts.append((a.astype("c8"), b.astype("f4"), w.astype("f4"), en.astype("f4")))
    return tuple(np.stack(v) for v in zip(*parts))


def image(parts, ids, mode="das", sign=None):
    a, b, w, en = parts
    if sign is None:
        z = np.sum(a[ids], axis=0)
    else:
        z = np.einsum("i,ijk->jk", sign, a[ids])
    weight = w[ids].sum(axis=0)
    amp = abs(z) / np.maximum(weight, 1e-18)
    cf = abs(z) ** 2 / np.maximum(weight * b[ids].sum(axis=0), 1e-18)
    if mode == "das":
        return amp
    if mode == "sqrt_cf":
        return amp * np.sqrt(np.clip(cf, 0, 1))
    if mode == "cf":
        return amp * np.clip(cf, 0, 1)
    if mode == "soft_cf":
        return amp * (0.25 + 0.75 * np.sqrt(np.clip(cf, 0, 1)))
    if mode == "envelope":
        return en[ids].sum(axis=0) / np.maximum(weight, 1e-18)
    raise ValueError(mode)
