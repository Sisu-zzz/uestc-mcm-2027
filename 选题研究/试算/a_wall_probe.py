"""Reproduce the single-row wall-profile feasibility check for 2027 UESTC A.

Dependencies: numpy, scipy, and matplotlib when --figure is supplied.
The dashed wall coordinates in the plot come from Figure 5(b) of the problem.
They are annotations and are never used by backprojection.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import struct

import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter1d
from scipy.stats import theilslopes


SAMPLE_RATE = 4e9
SAMPLES_PER_PERIOD = 4000
SAMPLES_PER_PACKET = 16000
SAMPLE_PATH_LENGTH = 299792458.0 / SAMPLE_RATE
UPSAMPLE = 8
RECORD_LENGTH = SAMPLES_PER_PERIOD * UPSAMPLE
TX = 27
RX = np.delete(np.arange(64), TX)
POSITIONS = np.array([
    [(8 - (2 * (antenna + 1) - (1 - row % 2))) * 0.035, 0, 0.755 - row * 0.07]
    for row in range(8)
    for antenna in range(8)
])
BASELINES = np.linalg.norm(POSITIONS - POSITIONS[TX], axis=1)
SHORT_BASELINES = RX[BASELINES[RX] < 0.15]
CHANNELS = np.arange(len(RX))
SECOND_ROW = np.flatnonzero(RX // 8 == 1)
PROFILE_Z = POSITIONS[RX[SECOND_ROW[0]], 2]
SCAN_X = np.arange(-0.20, 1.401, 0.05)
GRID_X = np.arange(-0.20, 1.401, 0.02)
GRID_Y = np.arange(0.00, 2.501, 0.02)
PIXEL_X, PIXEL_Y = np.meshgrid(GRID_X, GRID_Y)
DELAY_COORD = np.arange(-10 * UPSAMPLE, 85 * UPSAMPLE)
GAIN = 1 + (np.clip(GRID_Y, 0.05, 2.25) / 0.70) ** 1.6
HEADER = struct.Struct("<IIIfIII")
FILENAME = re.compile(r"^(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})_16000_([0-7])\.dat$")


def group_measurements(directory):
    groups = defaultdict(dict)
    for file in directory.glob("*.dat"):
        match = FILENAME.fullmatch(file.name)
        if not match:
            raise ValueError(f"Unexpected data file name: {file}")
        timestamp, row = match.groups()
        groups[timestamp][int(row)] = file
    return dict(sorted(groups.items()))


def read_packets(file):
    data = file.read_bytes()
    position = 0
    packets = {}
    while position + HEADER.size <= len(data):
        magic, _, kind, _, counter, samples, bytes_per_sample = HEADER.unpack_from(data, position)
        if (magic, kind, samples, bytes_per_sample) != (963072, 102, SAMPLES_PER_PACKET, 16):
            raise ValueError(f"Unexpected packet header at byte {position} in {file}")
        position += HEADER.size
        packets[counter] = np.frombuffer(
            data, dtype="<i2", count=samples * bytes_per_sample // 2, offset=position
        ).reshape(samples, 8)
        position += samples * bytes_per_sample
    if position != len(data) or not packets:
        raise ValueError(f"Truncated or empty packet data: {file}")
    return packets


def fold_periods(group):
    if set(group) != set(range(8)):
        raise ValueError(f"Expected all eight array rows, got {sorted(group)}")
    rows = [read_packets(group[row]) for row in range(8)]
    common = set.intersection(*(set(row) for row in rows))
    if not common:
        raise ValueError(f"No shared packet counter: {group[0]}")
    counter = min(common)
    samples = np.concatenate([row[counter] for row in rows], axis=1)
    return samples.reshape(4, SAMPLES_PER_PERIOD, 64).mean(axis=0).T


def pulse_compression_filter():
    time = np.arange(SAMPLES_PER_PERIOD) / SAMPLE_RATE
    frequency = fft.rfftfreq(SAMPLES_PER_PERIOD, 1 / SAMPLE_RATE)
    phase = 2 * np.pi * (0.3e9 * time + 0.5 * 1.4e15 * time**2)
    reference = fft.rfft(np.hamming(SAMPLES_PER_PERIOD) * np.cos(phase))
    amplitude = np.maximum(np.abs(reference), 0.10 * np.abs(reference).max())
    taper = np.exp(-0.5 * ((frequency - 1e9) / 0.5e9) ** 2)
    weight = reference.conj() / amplitude**1.5 * taper
    weight[(frequency <= 0.35e9) | (frequency >= 1.65e9)] = 0
    return weight


def compress(group, weight):
    signal = fft.rfft(fold_periods(group))
    response = fft.ifft(signal * weight, n=RECORD_LENGTH) * UPSAMPLE
    peaks = np.abs(response[SHORT_BASELINES]).argmax(axis=1)
    histogram = np.bincount(peaks, minlength=RECORD_LENGTH).astype(float)
    center = gaussian_filter1d(histogram, UPSAMPLE, mode="wrap").argmax()
    return response[RX][:, (DELAY_COORD + center) % RECORD_LENGTH]


def subtract_empty(wall, empty):
    # Search direct arrivals around the geometric start over the empty records.
    direct = (BASELINES[RX] / SAMPLE_PATH_LENGTH * UPSAMPLE).astype(int) + 10 * UPSAMPLE
    search = np.arange(-4 * UPSAMPLE, 9 * UPSAMPLE)
    template_mean = np.abs(empty).mean(axis=0)
    peaks = template_mean[CHANNELS[:, None], direct[:, None] + search]
    direct += search[peaks.argmax(axis=1)]

    strength = np.abs(empty[:, CHANNELS, direct]).mean(axis=0)
    strong = strength > np.quantile(strength, 0.35)
    gate = np.clip(direct[:, None] + np.arange(-10, 11), 0, len(DELAY_COORD) - 1)
    templates = empty[:, CHANNELS[:, None], gate]
    template_energy = np.sum(np.abs(templates)**2, axis=2)
    delays = np.arange(-2 * UPSAMPLE, 2 * UPSAMPLE + 1)
    coordinates = np.arange(len(DELAY_COORD))
    clean = []
    suppression = []
    for record in wall:
        scores = []
        for delay in delays:
            window = record[CHANNELS[:, None], gate + delay]
            inner_product = np.sum(window * templates.conj(), axis=2)
            energy = np.sum(np.abs(window)**2, axis=1) * template_energy
            correlation = np.abs(inner_product)**2 / np.clip(energy, 1e-12, None)
            scores.append(correlation[:, strong].mean(axis=1))
        lag, index = np.unravel_index(np.argmax(scores), np.shape(scores))
        aligned = record[:, np.clip(coordinates + delays[lag], 0, len(coordinates) - 1)]
        window = aligned[CHANNELS[:, None], gate]
        scale = np.sum(window * templates[index].conj(), axis=1)
        scale /= np.clip(template_energy[index], 1e-14, None)
        residual = aligned - scale[:, None] * empty[index]
        ratio = np.linalg.norm(residual[CHANNELS[:, None], gate], axis=1) / np.linalg.norm(window, axis=1)
        suppression.append(20 * np.log10(np.median(ratio)))
        clean.append(residual)
    return np.stack(clean), direct, float(np.median(suppression))


def backproject(data, direct, indices):
    image = np.zeros_like(PIXEL_X)
    weights = np.zeros_like(PIXEL_X)
    for j in indices:
        tx_x = SCAN_X[j]
        tx_range = np.sqrt((PIXEL_X - tx_x)**2 + PIXEL_Y**2 + (PROFILE_Z - POSITIONS[TX, 2])**2)
        for i in SECOND_ROW:
            antenna = RX[i]
            rx_x = tx_x + POSITIONS[antenna, 0]
            rx_range = np.hypot(PIXEL_X - rx_x, PIXEL_Y)
            excess_path = tx_range + rx_range - BASELINES[antenna]
            delay = excess_path * UPSAMPLE / SAMPLE_PATH_LENGTH + direct[i]
            valid = (delay >= 0) & (delay < len(DELAY_COORD) - 1)
            delay = delay.clip(0, len(DELAY_COORD) - 2)
            sample = delay.astype(int)
            fraction = delay - sample
            trace = data[j, i]
            echo = (1 - fraction) * trace[sample] + fraction * trace[sample + 1]
            aperture_midpoint = (tx_x + rx_x) / 2
            aperture = 0.80 * np.maximum(PIXEL_Y, 0.18)
            weight = np.exp(-0.5 * ((PIXEL_X - aperture_midpoint) / aperture)**2) * valid
            image += weight * np.abs(echo)
            weights += weight
    return image / np.maximum(weights, 1e-9)


def band_indices(lower, upper):
    return np.flatnonzero((GRID_Y >= lower - 1e-9) & (GRID_Y <= upper + 1e-9))


def local_peaks_cm(image):
    profile = image.mean(axis=1)
    peaks = np.flatnonzero((profile[1:-1] > profile[2:]) & (profile[1:-1] >= profile[:-2])) + 1
    return np.round((100 * GRID_Y[peaks[np.argsort(profile[peaks])[::-1]]])).astype(int).tolist()


def summarize(image, gained, odd, even):
    x_cm = 100 * GRID_X
    y_cm = 100 * GRID_Y
    front = band_indices(0.28, 0.85)
    rear = band_indices(1.84, 2.18)
    columns = np.arange(len(GRID_X))
    front_indices = front[image[front].argmax(axis=0)]
    rear_indices = rear[image[rear].argmax(axis=0)]
    front_strength = image[front_indices, columns]
    high = front_strength > 0.70 * front_strength.max()
    interior = (x_cm >= -18.0001) & (x_cm <= 138.0001)
    front_slope = theilslopes(y_cm[front_indices][high], x_cm[high]).slope
    rear_slope = theilslopes(y_cm[rear_indices][interior], x_cm[interior]).slope
    attained = [
        20 * np.log10(result[rear].mean(axis=1).max() / result[front].mean(axis=1).max())
        for result in (image, gained)
    ]
    late = GRID_Y >= 1.45
    return {
        "profile_height_cm": round(PROFILE_Z * 100, 2),
        "strong_front_ridge_x_cm_min_max": np.round([x_cm[high].min(), x_cm[high].max()], 2).tolist(),
        "strong_front_ridge_y_cm_min_max": np.round(
            [y_cm[front_indices][high].min(), y_cm[front_indices][high].max()], 2
        ).tolist(),
        "front_slope_degrees": round(float(np.degrees(np.arctan(front_slope))), 2),
        "rear_gate_cm": [184, 218],
        "rear_ridge_y_cm_p10_median_p90": np.round(
            np.quantile(y_cm[rear_indices][interior], [0.1, 0.5, 0.9]), 2
        ).tolist(),
        "rear_slope_degrees": round(float(np.degrees(np.arctan(rear_slope))), 2),
        "mean_depth_profile_peaks_cm_descending": local_peaks_cm(image),
        "gained_depth_profile_peaks_cm_descending": local_peaks_cm(gained),
        "rear_to_front_peak_db_before_after_gain": np.round(attained, 2).tolist(),
        "odd_even_depth_profile_peaks_cm_descending": [local_peaks_cm(part) for part in (odd, even)],
        "odd_even_gained_profile_peaks_cm_descending": [
            local_peaks_cm(part * GAIN[:, None]) for part in (odd, even)
        ],
        "odd_even_image_pearson_r": round(float(np.corrcoef(odd.ravel(), even.ravel())[0, 1]), 4),
        "odd_even_late_image_pearson_r": round(float(np.corrcoef(odd[late].ravel(), even[late].ravel())[0, 1]), 4),
    }


def plot_profile(image, gained, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, panels = plt.subplots(1, 2, figsize=(7.3, 5.6), sharex=True, sharey=True, constrained_layout=True)
    reference = max(image.max(), gained.max())
    for panel, values, title in zip(panels, (image, gained),
                                    ("Aligned empty-scene subtraction", "With range-dependent gain")):
        amplitude_db = 20 * np.log10(np.maximum(values / reference, 1e-8))
        colors = panel.pcolormesh(GRID_X * 100, GRID_Y * 100, amplitude_db, shading="nearest",
                                  cmap="magma", vmin=-35, vmax=0)
        panel.plot([25, 106], [37, 56], linestyle="--", linewidth=0.9, color="#57f0de",
                   label="Reference front faces")
        panel.axhline(200, linestyle="--", linewidth=0.9, color="#57f0de")
        panel.set(title=title, xlabel="x (cm)", aspect="equal", xlim=(-20, 140), ylim=(0, 250))
    panels[0].set_ylabel("y (cm)")
    panels[1].legend(loc="lower right", fontsize=7, framealpha=0.8)
    figure.colorbar(colors, ax=panels, shrink=0.77, label="Relative amplitude (dB, shared scale)")
    figure.suptitle("Wall scene · row 2 · 33 scan positions")
    figure.savefig(destination, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attachments", type=Path, help="A problem's attachment directory")
    parser.add_argument("--figure", type=Path, help="Optional output path for the before-and-after image")
    args = parser.parse_args()

    empty_root = args.attachments / "附件2-测距数据" / "空场数据"
    empty_folders = sorted((folder for folder in empty_root.iterdir() if folder.is_dir()),
                           key=lambda folder: int(folder.name.removeprefix("data")))
    empty_groups = [group for folder in empty_folders for group in group_measurements(folder).values()]
    wall_groups = group_measurements(args.attachments / "附件3-成像数据" / "墙体")
    if len(empty_groups) != 10 or len(wall_groups) != len(SCAN_X):
        raise ValueError(f"Expected 10 empty and 33 wall groups, got {len(empty_groups)} and {len(wall_groups)}")

    weight = pulse_compression_filter()
    empty = np.stack([compress(group, weight) for group in empty_groups])
    wall = np.stack([compress(group, weight) for group in wall_groups.values()])
    data, direct, suppression = subtract_empty(wall, empty)
    indices = range(len(wall_groups))
    image = backproject(data, direct, indices)
    gained = image * GAIN[:, None]
    odd = backproject(data, direct, indices[::2])
    even = backproject(data, direct, indices[1::2])
    metrics = {
        "empty_groups": len(empty_groups),
        "wall_groups": len(wall_groups),
        "wall_scene_median_direct_window_residual_db": round(suppression, 2),
        **summarize(image, gained, odd, even),
    }
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    if args.figure:
        plot_profile(image, gained, args.figure)


if __name__ == "__main__":
    main()
