"""Reference-echo estimators for a fixed parallel plane, with group-level fitting."""

import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter1d
from capture import RX, REF, U, N, F, SEP, CM, X, Z
from upstream.estimator import qips, linear_phase_interpolation

BAND = (F >= 0.3 / 4) & (F <= 1.7 / 4)
CORE = (F >= 0.55 / 4) & (F <= 1.45 / 4)
RANGE = np.arange(25, 160.001, 0.05)
LGRID = np.hypot(2 * RANGE[None, :], SEP[RX, None]) / CM
UPS = 12
INDEX = LGRID * UPS
LOW = INDEX.astype(int)
FRAC = INDEX - LOW
IX = np.arange(len(RX))[:, None]


def parabolic(values, peaks):
    ch = np.arange(len(peaks))
    k = np.clip(peaks, 1, values.shape[1] - 2)
    a, b, c = values[ch, k - 1], values[ch, k], values[ch, k + 1]
    den = a - 2 * b + c
    shift = np.divide(0.5 * (a - c), den, out=np.zeros_like(b), where=abs(den) > 1e-15)
    return k + np.clip(shift, -0.5, 0.5)


def local_qips(values, peaks):
    # A constrained-ROI boundary may be on a slope. Interpolate only valid local maxima.
    rows = np.arange(len(peaks))
    interior = (values[rows, peaks] >= values[rows, peaks - 1]) & (
        values[rows, peaks] > values[rows, peaks + 1]
    )
    out = peaks.astype(float)
    if np.any(interior):
        out[interior] = qips(values[interior], peaks[interior], 0.19)
    return out


def target_peaks(trace, distance=None, offsets=None):
    env = abs(trace)
    if distance is not None:
        expected = np.hypot(2 * distance, SEP) / CM
        allowed = abs(U[None, :] - expected[:, None]) <= 7
    else:
        low = np.hypot(50, SEP) / CM + offsets
        high = np.hypot(320, SEP) / CM + offsets
        allowed = (U[None, :] >= low[:, None]) & (U[None, :] <= high[:, None])
    k = np.where(allowed, env, -1).argmax(axis=-1)
    return U[0] + parabolic(env, k)


def plane_spectra(trace, distance, offsets):
    path = np.hypot(2 * distance, SEP)
    lag = path / CM
    gate = 0.5 * (
        1 + np.cos(np.pi * np.minimum(abs(U[None, :] - lag[:, None] - offsets[:, None]) / 9, 1))
    )
    return (
        fft.fft(trace * gate) * np.exp(-2j * np.pi * lag[:, None] * (1 - F)) * (path / path[REF])[:, None]
    )


def fit(clean, y, mat, train, magnitude="robust", phase_method="unit"):
    offsets = np.median(
        [target_peaks(clean[j], y[j]) - np.hypot(2 * y[j], SEP) / CM for j in train], axis=0
    )
    spectra = np.asarray([plane_spectra(clean[j], y[j], offsets) for j in train])
    ref = spectra[:, REF : REF + 1]
    energy = np.mean(abs(ref[:, :, CORE]) ** 2, axis=-1, keepdims=True)
    num = gaussian_filter1d(np.mean(spectra * ref.conj() / energy, axis=0), 1, axis=-1)
    den = gaussian_filter1d(np.mean(abs(ref) ** 2 / energy, axis=0), 1, axis=-1)
    response = num / np.maximum(den, 1e-12)
    if phase_method != "power":
        unit = np.exp(1j * np.angle(spectra * ref.conj()))
        phase = np.angle(np.mean(unit, axis=0))
        if phase_method == "circular":
            phase += np.median(np.angle(unit * np.exp(-1j * phase)), axis=0)
        phase = np.angle(gaussian_filter1d(np.exp(1j * phase), 1, axis=-1))
        response = abs(response) * np.exp(1j * phase)
    if magnitude == "robust":
        # Cross power loses magnitude when phases fluctuate. Estimate log gain independently.
        log_ratio = np.log(np.maximum(abs(spectra), 1e-12)) - np.log(np.maximum(abs(ref), 1e-12))
        gain = np.exp(gaussian_filter1d(np.median(log_ratio, axis=0), 1, axis=-1))
        response = gain * np.exp(1j * np.angle(response))
    response[REF] = 1
    correction = np.ones_like(response)
    correction[:, BAND] = np.exp(-1j * np.angle(response[:, BAND])) / np.clip(
        abs(response[:, BAND]), 0.25, 4
    )
    correction[27] = 0
    templates = {}
    for kind in ["plate", "wall"]:
        s = spectra[mat[train] == kind] * correction
        s /= np.sqrt(np.mean(abs(s[:, RX, :][:, :, CORE]) ** 2, axis=(1, 2)))[:, None, None]
        f = s[:, RX, :][:, :, CORE].reshape(len(s), -1)
        _, ev = np.linalg.eigh(f @ f.conj().T)
        # Set a common phase while preserving the average phase of the labelled calibration runs.
        rot = np.exp(-1j * np.angle(ev[:, -1]))
        rot *= np.exp(-1j * np.angle(rot.sum()))
        templates[kind] = np.mean(s * rot[:, None, None], axis=0)
    return offsets, response, correction, templates


def interpolate_spectrum(spec):
    # Only the excited analytic bins are retained; positive-frequency zero padding refines time.
    impulse = fft.ifft(spec, n=N * UPS, axis=-1)
    return (1 - FRAC) * impulse[IX, LOW] + FRAC * impulse[IX, LOW + 1]


def range_peak(curve):
    k = curve.argmax()
    if k in (0, len(RANGE) - 1) or not np.all(np.isfinite(curve[k - 1 : k + 2])):
        return float(RANGE[k])
    index = parabolic(curve[None, :], np.array([k]))[0]
    return float(RANGE[0] + index * (RANGE[1] - RANGE[0]))


def fs_gcc(cp):
    # Port of the frequency-sliding / SVD construction (Cobos et al.) to analytic radar echoes.
    # Remove inactive frequencies, use a phase-invariant mode magnitude for a complex reference.
    phase = np.exp(1j * np.angle(cp))
    width, hop = 16, 4
    center = np.arange(
        np.flatnonzero(BAND)[0] + width // 2, np.flatnonzero(BAND)[-1] - width // 2 + 1, hop
    )
    delta = np.arange(-width // 2, width // 2)
    tap = np.hanning(width + 1)[:-1]
    bins = phase[:, center[:, None] + delta] * tap
    _, evec = np.linalg.eigh(bins @ bins.conj().transpose(0, 2, 1))
    dominant = np.einsum("cb,cbd->cd", evec[:, :, -1].conj(), bins)
    full = np.zeros((len(RX), N * UPS), complex)
    full[:, delta % (N * UPS)] = dominant
    corr = abs(fft.ifft(full))
    curve = (1 - FRAC) * corr[IX, LOW] + FRAC * corr[IX, LOW + 1]
    return range_peak(np.median(curve / np.maximum(curve.max(axis=1, keepdims=True), 1e-15), axis=0))


def qips_channel_ranges(cross):
    """Envelope and carrier-refined perpendicular distances on each receiving antenna."""
    k = np.arange(N)
    cc = fft.ifft(cross)
    allowed = (k >= np.hypot(50, SEP[RX, None]) / CM) & (k <= np.hypot(320, SEP[RX, None]) / CM)
    peak = np.where(allowed, abs(cc), -1).argmax(axis=1)
    lag = local_qips(abs(cc), peak)
    envelope = np.sqrt(np.maximum(0, (CM * lag) ** 2 - SEP[RX] ** 2)) / 2
    fc = 0.25
    phase = linear_phase_interpolation(np.angle(cc * np.exp(-2j * np.pi * fc * k)), lag)
    lag += np.angle(np.exp(1j * (phase - 2 * np.pi * (1 - fc) * lag))) / (2 * np.pi * (1 - fc))
    refined = np.sqrt(np.maximum(0, (CM * lag) ** 2 - SEP[RX] ** 2)) / 2
    return envelope, refined


def estimate(trace, kind, model, extras=True):
    offsets, _, corr, templates = model
    corrected = fft.fft(trace) * corr
    time = fft.ifft(corrected)
    common = np.full(64, offsets[REF])
    peaks = target_peaks(time, offsets=common)
    path = (peaks[RX] - offsets[REF]) * CM
    simple = np.median(0.5 * np.sqrt(np.maximum(0, path**2 - SEP[RX] ** 2)))
    cross = (corrected * templates[kind].conj())[RX]
    cross[:, ~BAND] = 0
    m = interpolate_spectrum(cross)
    a = abs(m)
    norm = np.maximum(a.max(axis=1, keepdims=True), 1e-15)
    wave = m / norm
    coherent = np.mean(wave * np.exp(-2j * np.pi * LGRID), axis=0)
    coarse = range_peak(abs(coherent))
    env = range_peak(np.median(abs(wave), axis=0))
    local = abs(RANGE - coarse) <= 2.5
    carrier = range_peak(np.where(local, coherent.real, -np.inf))
    center = np.flatnonzero(RX == REF)[0]
    phase_curves = wave * np.exp(-2j * np.pi * LGRID)
    single_coarse = range_peak(abs(wave[center]))
    single = range_peak(np.where(abs(RANGE - single_coarse) <= 2.5, phase_curves[center].real, -np.inf))
    local_channel = np.where(abs(RANGE - coarse) <= 2.5, phase_curves.real, -np.inf)
    ranges = np.array([range_peak(c) for c in local_channel])
    channel_range = np.median(ranges)
    plane = np.column_stack([np.ones(len(RX)), X[RX], Z[RX]])
    beta = np.linalg.lstsq(plane, ranges, rcond=None)[0]
    for _ in range(3):
        deviation = ranges - plane @ beta
        weight = np.sqrt(np.minimum(1, 0.3 / np.maximum(abs(deviation), 1e-12)))
        beta = np.linalg.lstsq(plane * weight[:, None], ranges * weight, rcond=None)[0]
    pred = {
        "quadratic": simple,
        "reference_envelope": env,
        "bistatic": coarse,
        "carrier": carrier,
        "single_carrier": single,
        "median_carrier": float(channel_range),
        "tilt_plane": float(beta[0]),
    }
    if extras:
        # Upstream QIPS interpolates on the original sample grid. The recording uses a Hamming chirp.
        wanted = (U[None, :] >= np.hypot(50, SEP[RX, None]) / CM + offsets[REF]) & (
            U[None, :] <= np.hypot(320, SEP[RX, None]) / CM + offsets[REF]
        )
        values = abs(time[RX])
        peaks = np.where(wanted, values, -1).argmax(axis=1)
        location = local_qips(values, peaks)
        delays = U[0] + location - offsets[REF]
        pred["upstream_qips"] = float(
            np.median(np.sqrt(np.maximum(0, (CM * delays) ** 2 - SEP[RX] ** 2)) / 2)
        )

        # Single-channel envelope peak plus carrier-cycle unwrapping, then combine antenna distances.
        # Demodulating the interpolant to the baseband center makes local pulse phase smooth.
        envelope_ranges, phase_ranges = qips_channel_ranges(cross)
        pred["qips_template_envelope"] = float(np.median(envelope_ranges))
        pred["qips_phase"] = float(np.median(phase_ranges))
        fc = 0.25
        # Independent lower/upper-frequency estimates with the full-band coarse distance fixing the cycle.
        bands = []
        for half in (F < fc, F >= fc):
            sub = interpolate_spectrum(cross * half)
            sub /= np.maximum(abs(sub).max(axis=1, keepdims=True), 1e-15)
            curve = np.mean(sub * np.exp(-2j * np.pi * LGRID), axis=0).real
            bands.append(range_peak(np.where(local, curve, -np.inf)))
        pred["two_band"] = float(np.mean(bands))
        phase = np.zeros_like(cross)
        phase[:, BAND] = np.exp(1j * np.angle(cross[:, BAND]))
        phat = abs(interpolate_spectrum(phase))
        pred["gcc_phat"] = range_peak(
            np.median(phat / np.maximum(phat.max(axis=1, keepdims=True), 1e-12), axis=0)
        )
        pred["fs_gcc"] = fs_gcc(cross)
    return pred
