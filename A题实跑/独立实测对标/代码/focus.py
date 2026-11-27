"""Monochromatic circular-aperture transfer of coherent DAS and frozen soft CF."""
import numpy as np

RADIUS = 1.67
WAVENUMBER = 2 * np.pi * 5e9 / 299792458


def focus(fields, x, y, signs, views):
    """Complex fields (objects, receivers, source angles), angles relative to first TX."""
    rx_direction, tx_direction, phase_sign = signs
    nr, ntx = fields.shape[1:]
    if nr != 241:
        raise ValueError('This geometry expects 241 uniformly sampled receiver positions')
    out_shape = (x.size, fields.shape[0])
    das = np.zeros(out_shape)
    soft = np.zeros(out_shape)
    xy = np.column_stack((x.ravel(), y.ravel())).astype(float)
    for tx in views:
        phi = tx_direction * 2 * np.pi * tx / ntx
        theta = phi + rx_direction * np.deg2rad(np.arange(60, 301))
        receivers = RADIUS * np.column_stack((np.cos(theta), np.sin(theta)))
        source = RADIUS * np.array((np.cos(phi), np.sin(phi)))
        tx_distance = np.linalg.norm(xy - source, axis=1)
        rx_distance = np.hypot(xy[:, 0, None] - receivers[:, 0],
                               xy[:, 1, None] - receivers[:, 1])
        relative_path = tx_distance[:, None] + rx_distance - 2 * RADIUS
        phasor = np.exp(1j * phase_sign * WAVENUMBER * relative_path).astype(np.complex64)
        data = fields[:, :, tx].T.copy()
        envelope = np.abs(phasor @ data) / nr
        rms = np.sqrt(np.mean(np.abs(data) ** 2, axis=0))
        sqrt_cf = np.clip(envelope / np.maximum(rms, 1e-20), 0, 1)
        das += envelope
        soft += envelope * (0.25 + 0.75 * sqrt_cf)
    return tuple((a.T / len(views)).reshape(-1, *x.shape) for a in (das, soft))


def as_complex(arrays):
    return arrays['E_s_real'] + 1j * arrays['E_s_imag']
