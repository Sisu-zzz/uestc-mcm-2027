"""A 题附件 2 的平面目标测距基线，需要 Python 3 和 NumPy。

python a_ranging_probe.py "竞赛题目/A 题：单发多收下的雷达信号处理及成像问题/附件/附件2-测距数据"
只读附件，每个行文件使用第一个采样包。标准输出为分组结果与误差统计。
"""
import argparse
import re
import struct
from pathlib import Path

import numpy as np

N = 4000
WINDOW = np.arange(-64, 128)
RANGES_CM = np.arange(25, 160.01, 0.25)
CM_PER_SAMPLE = 299792458 * 100 / 4e9
SLOT_TX = (3, 3)  # zero based row, zero based column within the row


def group_id(folder):
    return int(re.match(r'data(\d+)', folder.name)[1])


def label_cm(folder):
    return int(re.search(r'-(\d+)cm$', folder.name)[1])


def make_reference():
    t = np.arange(N) / 4e9
    chirp = np.hamming(N) * np.cos(2 * np.pi * (0.3e9 * t + 0.5 * 1.4e15 * t ** 2))
    reference = np.fft.fft(chirp).conj()
    reference[N // 2:] = 0
    return reference


def load_first_packets(folder, reference):
    rows = []
    files = folder.glob('*.dat') if isinstance(folder, Path) else folder
    for row_index, filename in enumerate(sorted(files)):
        if not filename.stem.endswith(f'_{row_index}'):
            raise ValueError(f'Unexpected row index: {filename}')
        with filename.open('rb') as stream:
            header = struct.unpack('<IIIfIII', stream.read(28))
            if header[:3] != (963072, 256020, 102) or header[5:] != (16000, 16):
                raise ValueError(f'Unexpected packet format: {filename}')
            samples = np.frombuffer(stream.read(256000), dtype='<i2').reshape(4, N, 8)
        averaged = samples.mean(axis=0).T
        pulse = np.fft.ifft(np.fft.fft(averaged) * reference)
        rows.append(pulse.astype(np.complex64))
    if len(rows) != 8:
        raise ValueError(f'Expected eight files: {folder}')
    return np.stack(rows)


def aligned_window(folder, reference, anchor, centers):
    pulse = load_first_packets(folder, reference)
    cross = np.fft.fft(pulse) * np.fft.fft(anchor).conj()
    correlation = np.fft.ifft(cross.sum(axis=1))
    shifts = np.abs(correlation).argmax(axis=-1)
    peaks = correlation[np.arange(8), shifts]
    # Estimate one acquisition offset and phase rotation per row file.
    aligned = np.stack([
        np.roll(pulse[row], -shifts[row], axis=-1) * np.exp(-1j * np.angle(peaks[row]))
        for row in range(8)
    ]).astype(np.complex64)
    return np.take_along_axis(aligned, (centers[..., None] + WINDOW) % N, axis=-1)


def fit_offsets(training, envelopes, baselines):
    offsets = np.arange(-12, 12.01, 0.25)
    energy = np.zeros((8, 8, len(offsets)))
    for folder in training:
        expected = np.hypot(2 * label_cm(folder), baselines) / CM_PER_SAMPLE
        envelope = envelopes[folder]
        for row, channel in np.ndindex(8, 8):
            trace = envelope[row, channel]
            aligned = np.interp(expected[row, channel] + offsets, WINDOW, trace)
            energy[row, channel] += aligned / (np.max(trace[70:115]) + 1e-9)
    return offsets[energy.argmax(axis=-1)]


def predict(envelope, baselines, offsets):
    # Image-source path length for specular reflection at a parallel plane.
    path_cm = np.hypot(2 * RANGES_CM, baselines[..., None])
    delays = path_cm / CM_PER_SAMPLE + offsets[..., None]
    scores = []
    for row, channel in np.ndindex(8, 8):
        if (row, channel) == SLOT_TX:
            continue
        curve = np.interp(delays[row, channel], WINDOW, envelope[row, channel])
        scores.append(curve / (np.max(curve) + 1e-9))
    return RANGES_CM[np.argmax(np.median(scores, axis=0))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_directory', type=Path)
    parser.add_argument('--split', choices=['odd', 'even', 'near'], default='odd',
                        help='Fit on odd groups, even groups, or distances up to 75 cm.')
    args = parser.parse_args()
    root = args.data_directory
    empty = sorted((root / '空场数据').glob('data*'), key=group_id)
    groups = sorted([*root.glob('墙体数据/data*'), *root.glob('金属板数据/data*')],
                    key=lambda p: (p.parent.name, group_id(p)))
    if len(groups) != 40 or len(empty) != 10:
        raise ValueError('Expected 40 labelled groups and ten background groups.')
    reference = make_reference()
    anchor = load_first_packets(empty[0], reference)
    centers = np.abs(anchor).argmax(axis=-1)
    windows = {p: aligned_window(p, reference, anchor, centers) for p in empty + groups}
    background = np.mean([windows[p] for p in empty], axis=0)
    envelopes = {p: np.abs(windows[p] - background) for p in groups}
    rows, columns = np.indices((8, 8))
    baselines = np.hypot((2 * columns + rows % 2 - 7) * 3.5, (rows - 3) * 7)
    if args.split == 'near':
        training = [p for p in groups if label_cm(p) <= 75]
    else:
        parity = 1 if args.split == 'odd' else 0
        training = [p for p in groups if group_id(p) % 2 == parity]
    testing = [p for p in groups if p not in training]
    offsets = fit_offsets(training, envelopes, baselines)
    errors = {}
    print('material,group,actual_cm,predicted_cm,error_cm')
    for p in testing:
        prediction = predict(envelopes[p], baselines, offsets)
        actual = label_cm(p)
        error = prediction - actual
        print(f'{p.parent.name},{group_id(p)},{actual},{prediction:.2f},{error:.2f}')
        errors.setdefault(p.parent.name, []).append(abs(error))
    for name, values in errors.items():
        print(f'{name}: n={len(values)}, MAE={np.mean(values):.2f} cm, max={max(values):.2f} cm')
    print(f'Combined MAE={np.mean([e for group in errors.values() for e in group]):.2f} cm')


if __name__ == '__main__':
    main()
