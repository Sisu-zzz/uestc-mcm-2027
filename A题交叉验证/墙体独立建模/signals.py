"""Single-channel processing for static-wall measurements, matching get_data_iq.m."""
from pathlib import Path
import re
import struct

import numpy as np
from scipy.signal import find_peaks

RAW = Path(__file__).resolve().parents[2] / "竞赛题目" / "A 题：单发多收下的雷达信号处理及成像问题" / "附件"
ROW = 2
CHANNEL = 4
N = 4000
C = 29.9792458   # cm/ns
DZ = 14.0
UP = 8
DT = 0.25 / UP
t = np.arange(N, dtype=float) * .25    # ns
chirp = np.hamming(N) * np.cos(2 * np.pi * (.3*t + .5 * 1.4/1000 * t**2))
TX = np.fft.rfft(chirp)


def packets(path, channel=CHANNEL):
    values = []
    with path.open('rb') as f:
        while data := f.read(4):
            if struct.unpack('<I', data)[0] != 963072:
                continue
            length, kind = struct.unpack('<II', f.read(8))
            if kind != 102:
                f.seek(length - 4, 1)
                continue
            _, _, num, size = struct.unpack('<fIII', f.read(16))
            payload = f.read(num*size)
            if len(payload) != num*size:
                raise ValueError(f'Truncated packet in {path}')
            trace = np.frombuffer(payload, '<i2').reshape(-1, 8)[:, channel-1]
            if len(trace) % N != 0:
                raise ValueError(f'Unexpected period count in {path}')
            values.append(trace.reshape(-1, N).astype(float).mean(axis=0))
    if not values:
        raise ValueError(f'No sampling packets in {path}')
    return np.asarray(values)


def paths(raw=RAW):
    scan = sorted((raw/'附件3-成像数据'/'墙体').glob(f'*_{ROW-1}.dat'))
    if len(scan) != 33:
        raise ValueError(f'Expected 33 scan positions, found {len(scan)}')
    empty_root = raw/'附件2-测距数据'/'空场数据'
    empty = [next((empty_root/f'data{j}').glob(f'*_{ROW-1}.dat')) for j in range(1,11)]
    walls = []
    for directory in (raw/'附件2-测距数据'/'墙体数据').glob('data*-*cm'):
        match = re.fullmatch(r'data(\d+)-(\d+)cm',directory.name)
        j, dist = map(int,match.groups())
        if j % 2:
            walls.append((j,dist,next(directory.glob(f'*_{ROW-1}.dat'))))
    return scan, empty, sorted(walls)


def compressed(path):
    # A positive DFT frequency represents the conjugated RF component in this alias zone.
    # The analytic circular matched filter envelope is invariant to that carrier phase.
    traces = packets(path)
    freq = np.fft.rfft(traces,axis=1)
    spec = freq * TX.conj()
    return np.fft.ifft(spec, n=UP*N,axis=1)

def direct_aligned(path):
    # Align each compressed packet and normalize its complex direct maximum.
    windows = []
    idx = np.arange(-8*32,40*32+1)
    for wave in compressed(path):
        anchor = np.argmax(abs(wave))
        windows.append(wave[(anchor+idx) % len(wave)]/wave[anchor])
    return np.mean(windows,axis=0)

TIMES = np.arange(-8*32,40*32+1) * DT

def background(empty):
    aligned = np.array([direct_aligned(p) for p in empty])
    return np.median(aligned.real,axis=0) + 1j*np.median(aligned.imag,axis=0)
