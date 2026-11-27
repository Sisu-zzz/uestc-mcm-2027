"""Fit one early-wave slab index and freeze it before projecting a layer delay into wall images."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import fft
from scipy.ndimage import uniform_filter1d

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MAIN = ROOT / "A题实跑"
sys.path.insert(0, str(MAIN / "墙体与晚到回波复核/代码"))
from wall_contrast import front_end
from profiles import BAND, CM, F, GRID_X, GRID_Y, N, TX_X, UPS, X, Z, inventory
from scores import TRAIN, TEST, gain_curve, local_support, metrics

SUMMARY = json.loads((MAIN / "问题二/结果/summary.json").read_text())
FRONT, REAR = [
    (SUMMARY[k]["y_at_60_cm"], SUMMARY[k]["slope"]) for k in ("front", "rear")
]
B, A = FRONT
C = B - 60 * A
NORM = np.array([-A, 1.0]) / np.hypot(1, A)
TANGENT = np.array([1.0, A]) / np.hypot(1, A)
P0 = np.array([25.0, C + 25 * A])
LENGTH = 81 * np.hypot(1, A)
H = 10.5
RATES = np.round(np.arange(1, 3.01, 0.1), 1)
BANDS = {"full": BAND, "low_rf": BAND & (F > 0.25), "high_rf": BAND & (F <= 0.25)}
ALL = np.arange(33)


def write(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def inputs():
    (scan_folder,) = ROOT.glob("竞赛题目/A*/附件/*成像*/墙体")
    with np.load(MAIN / "问题一/结果/改进验证/calibration_model.npz") as d:
        model = dict(d)
    return inventory(scan_folder), model


def geometry(tx, ant):
    # Mirror the transmitter in the infinite vertical first interface.
    t = np.array([tx, 0.0])
    r = np.array([tx + X[ant], 0.0])
    mirror = t + 2 * ((P0 - t) @ NORM) * NORM
    u = r - mirror
    hit = mirror + u * (((P0 - mirror) @ NORM) / (u @ NORM))
    length = np.hypot(np.linalg.norm(u), Z[ant])
    cs = abs(u @ NORM) / length
    return hit[0], length / CM, 1 - cs**2


def sample(w, lag):
    ix = lag * UPS
    floor = np.floor(ix).astype(int)
    return w[floor % len(w)] * (1 - (ix - floor)) + w[(floor + 1) % len(w)] * (
        ix - floor
    )


def fit_planes(scans, model, row, ids, band):
    spec, ants = front_end(scans, model, row, ids)
    omega = BANDS[band]
    local_t = np.arange(-4, 13.01, 0.25)
    shift = np.arange(-1, 1.001, 0.25)
    obs = fft.ifft(spec * omega, n=N * UPS, axis=-1) * UPS
    hw = model["wall_template"][ants]
    plate = (
        model["plate_template"][ants]
        * hw.conj()
        / np.maximum(abs(hw), 0.18 * np.max(abs(hw[:, BAND]), axis=1, keepdims=True))
    )
    pulse = fft.ifft(plate * omega, n=N * UPS, axis=-1) * UPS
    single = []
    double = []
    used = set()
    for j in ids:
        for k, i in enumerate(ants):
            xi, lag, sin2 = geometry(TX_X[j], i)
            if not 35 <= xi <= 96:
                continue
            used.add(j)
            v = sample(obs[j, k], lag + local_t)
            vn = np.sum(abs(v) ** 2)
            v = v / np.sqrt(max(vn, 1e-40))
            p = sample(pulse[k], local_t[None, :] - shift[:, None])
            p = p / np.linalg.norm(p, axis=-1)[:, None]
            a = (p.conj() * v).sum(axis=-1)
            e = 1 - abs(a) ** 2
            delay = 2 * H * np.sqrt(RATES**2 - sin2) / CM
            tail = sample(
                pulse[k],
                local_t[None, None, :] - shift[None, :, None] - delay[:, None, None],
            )
            ortho = (
                tail
                - (p[None, :, :].conj() * tail).sum(axis=-1)[:, :, None] * p[None, :, :]
            )
            ortho /= np.maximum(np.linalg.norm(ortho, axis=-1)[:, :, None], 1e-15)
            two = np.maximum(
                0, e[None, :] - abs((ortho.conj() * v).sum(axis=-1)) ** 2
            ).min(axis=1)
            single.append(e.min())
            double.append(two)
    pooled = np.median(double, axis=0)
    return [
        dict(
            row=row,
            band=band,
            n=float(n),
            stations=len(used),
            traces=len(double),
            single=np.median(single),
            double=loss,
        )
        for n, loss in zip(RATES, pooled)
    ]


def fit():
    sc, m = inputs()
    rows = fit_planes(sc, m, 2, TRAIN, "full")
    best = min(rows, key=lambda r: r["double"])
    (HERE / "冻结折射率.json").write_text(json.dumps(best, indent=2) + "\n")
    write("训练双界面.csv", rows)
    print(best, flush=True)


def extra(sx, sz, xx, yy, zz, rate):
    slope = A
    dx, dy, dz = xx - sx, yy, zz - sz
    total = np.sqrt(dx**2 + dy**2 + dz**2)
    v = dx * NORM[0] + dy * NORM[1]
    along = dx * TANGENT[0] + dy * TANGENT[1]
    t0 = (sx - P0[0]) * TANGENT[0] - P0[1] * TANGENT[1]
    n0 = (sx - P0[0]) * NORM[0] - P0[1] * NORM[1]

    def clip(x0, s, limit):
        safe = np.where(abs(s) > 1e-10, s, 1.0)
        lo = np.minimum(-x0 / safe, (limit - x0) / safe)
        hi = np.maximum(-x0 / safe, (limit - x0) / safe)
        parallel = abs(s) <= 1e-10
        return np.where(
            parallel, np.where((x0 >= 0) & (x0 <= limit), -np.inf, np.inf), lo
        ), np.where(parallel, np.inf, hi)

    al, au = clip(t0, along, LENGTH)
    bl, bu = clip(n0, v, H)
    span = np.maximum(
        0, np.minimum(np.minimum(au, bu), 1.0) - np.maximum(np.maximum(al, bl), 0.0)
    )
    cos = np.clip(abs(v) / np.maximum(total, 1e-20), 0, 1)
    delta = span * abs(v) * (np.sqrt(np.maximum(0, rate**2 - (1 - cos**2))) - cos)
    return np.where(v + n0 >= H, delta, 0)


def render(spec, ants, ids, x, y, z, rate, emit_dax=True, width=0.25):
    xx, yy = np.meshgrid(x, y, indexing="ij")
    sums = np.zeros((2, len(x), len(y)), complex)
    power = np.zeros_like(xx)
    wgt = np.zeros((2, *xx.shape))
    wave = fft.ifft(spec, n=N * UPS, axis=-1) * UPS
    for s, j in enumerate(ids):
        tx = TX_X[j]
        dt = np.sqrt((xx - tx) ** 2 + yy**2 + (z - 54.5) ** 2)
        deltat = extra(tx, 54.5, xx, yy, z, rate) if rate != 1 else 0.0
        for k, i in enumerate(ants):
            rx = tx + X[i]
            rz = 54.5 + Z[i]
            dr = np.sqrt((xx - rx) ** 2 + yy**2 + (z - rz) ** 2)
            deltar = extra(rx, rz, xx, yy, z, rate) if rate != 1 else 0.0
            lag = (dt + dr + deltat + deltar) / CM
            val = sample(wave[s, k], lag) * np.exp(-2j * np.pi * lag)
            w = np.exp(
                -0.5 * ((xx - (tx + rx) / 2) / (width * np.maximum(yy, 18))) ** 2
            )
            side = int(i % 2)
            sums[side] += val * w
            wgt[side] += w
            power += w * abs(val) ** 2
    a = sums.sum(axis=0)
    w = wgt.sum(axis=0)
    das = abs(a) / np.maximum(w, 1e-18)
    cf = np.clip(abs(a) ** 2 / np.maximum(w * power, 1e-20), 0.0, 1.0)
    im = das * (0.25 + 0.75 * np.sqrt(cf))
    if emit_dax:
        even, odd = sums / np.maximum(wgt, 1e-10)
        smooth = lambda v: uniform_filter1d(v, 11, axis=1, mode="nearest")
        rho = smooth((even * odd.conj()).real) / np.sqrt(
            np.maximum(smooth(abs(even) ** 2) * smooth(abs(odd) ** 2), 1e-20)
        )
        im *= 0.5 + 0.5 * np.maximum(0.001, np.clip(rho, 0, 1))
    return im


def eval2d(sc, m, rate):
    gain = gain_curve(
        SUMMARY["gain_fit"]["exponent"], SUMMARY["gain_fit"]["min_calibration_cm"]
    )
    details = []
    column_table = []
    cubes = {}
    tests = []
    for row in (2, 6):
        spec, ants = front_end(sc, m, row, TEST)
        for band, mask in BANDS.items():
            fit_rows = fit_planes(sc, m, row, TEST, band)
            chosen = min(fit_rows, key=lambda r: r["double"])
            frozen = next(r for r in fit_rows if r["n"] == rate)
            tests.append(
                dict(
                    row=row,
                    band=band,
                    n_unconstrained=chosen["n"],
                    frozen_n=rate,
                    n_stations=chosen["stations"],
                    n_traces=chosen["traces"],
                    single_error=chosen["single"],
                    frozen_double_error=frozen["double"],
                    fraction_reduction=1 - frozen["double"] / chosen["single"],
                )
            )
            for name, n in [("air", 1), ("layer", rate)]:
                im = render(
                    spec[TEST] * mask, ants, TEST, GRID_X, GRID_Y, 54.5 + Z[ants[0]], n
                )
                out = metrics(im * gain, (FRONT, REAR))
                front, rear = [
                    local_support(im, line)["valid"] for line in [FRONT, REAR]
                ]
                select = rear & ((GRID_X <= 25) | (GRID_X >= 112))
                idx = np.flatnonzero(select)
                ix = np.flatnonzero(abs(GRID_Y - REAR[0]) <= 10)
                b, a = (
                    np.polyfit(
                        GRID_X[idx] - 60, GRID_Y[ix[im[idx][:, ix].argmax(axis=1)]], 1
                    )[::-1]
                    if len(idx) > 1
                    else [np.nan, np.nan]
                )
                details.append(
                    dict(
                        row=row,
                        band=band,
                        method=name,
                        rear_peak_cm=out["rear_cm"],
                        rear_angle_deg=np.rad2deg(np.arctan(a)),
                        rear_center_cm=b,
                        rear_rival_db=out["rear_rival_db"],
                        front_cols=int(front.sum()),
                        rear_cols=int(rear.sum()),
                        rear_middle=int(rear[54:107].sum()),
                    )
                )
                for k, x in enumerate(GRID_X):
                    column_table.append(
                        dict(
                            row=row,
                            band=band,
                            method=name,
                            x_cm=x,
                            front=int(front[k]),
                            rear=int(rear[k]),
                        )
                    )
                if band == "full":
                    cubes[f"row{row}_{name}"] = im.astype("f4")
            print("row-band", row, band, flush=True)
    write("留出界面辨识.csv", tests)
    write("双行成像评分.csv", details)
    write("双行可见列.csv", column_table)
    np.savez_compressed(HERE / "双行整带图.npz", **cubes)
    cross = []

    def pick(row, b, m, wall):
        return np.array(
            [
                r[wall]
                for r in column_table
                if (r["row"], r["band"], r["method"]) == (row, b, m)
            ],
            bool,
        )

    for row in (2, 6):
        for side, axis, wall in [
            ("front", np.ones(len(GRID_X), bool), "front"),
            ("rear_left", GRID_X <= 25, "rear"),
            ("rear_right", GRID_X >= 112, "rear"),
        ]:
            a = pick(row, "full", "air", wall) & axis
            c = pick(row, "full", "layer", wall) & axis
            cross.append(
                dict(
                    group=f"row{row}_{side}",
                    base=int(a.sum()),
                    candidate=int(c.sum()),
                    overlap=int((a & c).sum()),
                    added=int((c & ~a).sum()),
                    retained=float((a & c).sum() / a.sum()) if a.sum() else None,
                )
            )
    center = (GRID_X >= 34) & (GRID_X <= 86)
    both = {}
    for method in ("air", "layer"):
        both[method] = center & np.logical_and.reduce(
            [pick(row, b, method, "rear") for row in (2, 6) for b in BANDS]
        )
    a, c = both["air"], both["layer"]
    cross.append(
        dict(
            group="both_rows_all_bands_center",
            base=int(a.sum()),
            candidate=int(c.sum()),
            overlap=int((a & c).sum()),
            added=int((c & ~a).sum()),
            retained=None,
        )
    )
    write("重复支持检验.csv", cross)


def eval3d(sc, m, rate):
    # A depth strip at multiple elevations formed from all 63 receivers and the 11 same stations.
    channels = []
    spectra = []
    for row in range(1, 9):
        spec, ant = front_end(sc, m, row, TEST)
        channels.extend(ant)
        spectra.append(spec[TEST])
    spec = np.concatenate(spectra, axis=1)
    ant = np.array(channels)
    x = np.arange(-20, 140.1, 2.5)
    # Full y range is needed for identical 14..38 cm local flank scoring.
    y = np.arange(0, 250.1, 2.5)
    rows = []
    for z in (35.0, 55.0, 75.0):
        for name, n in [("air", 1), ("layer", rate)]:
            im = render(spec, ant, TEST, x, y, z, n, emit_dax=False)
            center = REAR[0] + REAR[1] * (x - 60)
            d = abs(y[None, :] - center[:, None])
            target = np.where(d <= 6, im, 0).max(axis=1)
            bg = np.nanpercentile(
                np.where((d >= 14) & (d <= 38), im, np.nan), 90, axis=1
            )
            ok = (20 * np.log10(target / target.max()) >= -14) & (
                20 * np.log10(target / np.maximum(bg, 1e-14)) >= 3
            )
            for xx, good in zip(x, ok):
                rows.append(dict(z_cm=z, method=name, x_cm=xx, visible=int(good)))
    write("三维三高度逐列.csv", rows)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        fit()
    else:
        frozen = json.loads((HERE / "冻结折射率.json").read_text())
        s, m = inputs()
        if sys.argv[1] == "evaluate":
            eval2d(s, m, frozen["n"])
        if sys.argv[1] == "volume":
            eval3d(s, m, frozen["n"])
