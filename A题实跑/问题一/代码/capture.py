"""Read synchronized packets and register each acquisition to a common empty scene."""

import re
import struct
import numpy as np
from scipy import fft

RATE = 4e9
PERIOD = 4000
U = np.arange(-64, 128)
N = len(U)
F = np.fft.fftfreq(N)
RX = np.delete(np.arange(64), 27)
REF = 28
ROW, COL = np.indices((8, 8)).reshape(2, -1)
X = -(2 * COL + ROW % 2 - 7) * 3.5
Z = (3 - ROW) * 7.0
SEP = np.hypot(X, Z)
CM = 299792458 * 100 / RATE
HEADER = struct.Struct("<IIIfIII")


def packets(path):
    data = path.read_bytes()
    pos = 0
    result = {}
    while pos < len(data):
        if pos + HEADER.size > len(data):
            raise ValueError(f"partial header in {path}")
        magic, total, kind, _, number, samples, width = HEADER.unpack_from(data, pos)
        if (magic, total, kind, samples, width) != (963072, 256020, 102, 16000, 16) or number in result:
            raise ValueError(f"invalid packet at {pos} in {path}")
        pos += HEADER.size
        signal = np.frombuffer(data, dtype="<i2", count=samples * 8, offset=pos)
        result[number] = signal.reshape(4, PERIOD, 8).mean(axis=0, dtype=np.float32).T
        pos += samples * width
    return result


def synchronized(group):
    files = sorted(group.glob("*.dat"))
    if [p.stem.rsplit("_", 1)[1] for p in files] != list(map(str, range(8))):
        raise ValueError(f"incomplete acquisition {group}")
    rows = [packets(f) for f in files]
    numbers = sorted(set.intersection(*(set(r) for r in rows)))
    if not numbers:
        raise ValueError(f"no common packet numbers in {group}")
    return (
        numbers,
        [np.stack([r[n] for r in rows]) for n in numbers],
        sum(len(r) - len(numbers) for r in rows),
    )


def chirp_filter(exponent):
    t = np.arange(PERIOD) / RATE
    ref = fft.fft(np.hamming(PERIOD) * np.cos(2 * np.pi * (0.3e9 * t + 0.5 * 1.4e15 * t * t)))
    filt = ref.conj() / np.maximum(abs(ref), 0.12 * abs(ref).max()) ** exponent
    filt[PERIOD // 2 :] = 0
    return filt.astype("complex64")


def align_one(signal, filt, anchor, centers):
    pulse = fft.ifft(fft.fft(signal) * filt)
    pair = fft.fft(pulse) * fft.fft(anchor).conj()
    pair.reshape(64, PERIOD)[27] = 0
    corr = fft.ifft(pair.sum(axis=1))
    shifts = abs(corr).argmax(axis=-1)
    phase = np.angle(corr[np.arange(8), shifts])
    samples = (centers[:, :, None] + U + shifts[:, None, None]) % PERIOD
    win = np.take_along_axis(pulse, samples, axis=-1) * np.exp(-1j * phase[:, None, None])
    return win.reshape(64, N).astype("complex64")


def ingest(root, exponent):
    folders = sorted(
        [p for p in root.glob("*/*") if p.is_dir()],
        key=lambda p: (
            p.parent.name != "空场数据",
            p.parent.name,
            int(re.match(r"data(\d+)", p.name)[1]),
        ),
    )
    filt = chirp_filter(exponent)
    _, a, _ = synchronized(folders[0])
    anchor = fft.ifft(fft.fft(a[0]) * filt)
    centers = abs(anchor).argmax(axis=-1)
    obs = []
    ids = []
    material = []
    number = []
    distance = []
    dropped = []
    counters = []
    for idx, p in enumerate(folders):
        sync, signals, missing = synchronized(p)
        obs.extend(align_one(sig, filt, anchor, centers) for sig in signals)
        ids.extend([idx] * len(sync))
        counters.extend(sync)
        dropped.append(missing)
        name = p.parent.name
        material.append({"空场数据": "empty", "墙体数据": "wall", "金属板数据": "plate"}[name])
        number.append(int(re.match(r"data(\d+)", p.name)[1]))
        distance.append(float(p.name.split("-")[1][:-2]) if "-" in p.name else np.nan)
    return dict(
        obs=np.stack(obs),
        groups=np.array(ids),
        counters=np.array(counters),
        centers=centers.ravel(),
        material=np.array(material),
        number=np.array(number),
        distance=np.array(distance),
        dropped=np.array(dropped),
    )


def average_groups(values, groups):
    return np.stack([values[groups == g].mean(axis=0) for g in np.unique(groups)])


def process_background(data, mode, exclude_empty=None):
    obs = data["obs"]
    ids = data["groups"]
    by_group = average_groups(obs, ids)
    use = (data["material"] == "empty") & (np.arange(len(by_group)) != exclude_empty)
    empty = by_group[use]
    return subtract_templates(obs, empty, mode)


def subtract_templates(obs, empty, mode):
    mean = empty.mean(axis=0)
    if mode == "mean":
        return obs - mean, np.broadcast_to(mean, obs.shape)
    # Match a template and fit a bounded complex scale using only the direct arrival.
    gate = np.flatnonzero(abs(U) <= 3)
    models = []
    for sig in obs:
        a = empty[:, :, gate]
        b = sig[:, gate]
        scale = np.sum(a.conj() * b, axis=-1) / np.maximum(np.sum(abs(a) ** 2, axis=-1), 1e-20)
        scale = np.clip(abs(scale), 0.65, 1.50) * np.exp(1j * np.angle(scale))
        error = np.sum(abs(b - a * scale[:, :, None]) ** 2, axis=-1) / np.maximum(
            np.sum(abs(b) ** 2, axis=-1), 1e-20
        )
        picked = np.argmin(np.median(error[:, RX], axis=1))
        models.append(empty[picked] * scale[picked, :, None])
    models = np.stack(models)
    if mode == "gated":
        # Confine target-dependent fitting to the direct path. Beyond lag 7 use the fixed mean.
        taper = 0.5 * (1 + np.cos(np.pi * np.clip((abs(U) - 3) / 4, 0, 1)))
        models = mean + taper * (models - mean)
    elif mode != "adaptive":
        raise ValueError(mode)
    return obs - models, models
