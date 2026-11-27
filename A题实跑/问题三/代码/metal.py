"""Full-volume peak search, exact frequency-domain checks and a matched ideal point response."""

import numpy as np
from scene import BAND, CM, RX, TX_Z, UPS, F, N, X, Z, split_ids, write
from scipy import fft, optimize
from scipy.ndimage import maximum_filter


def peaks(v, axes, count=8):
    x, y, z = axes
    proj = np.max(v, axis=2)
    maxima = np.argwhere(proj == maximum_filter(proj, size=7))
    out = []
    for i, j in sorted(maxima, key=lambda u: -proj[tuple(u)]):
        k = int(np.argmax(v[i, j]))
        p = np.array([x[i], y[j], z[k]])
        if any(np.linalg.norm(p[:2] - q[:2]) < 25 for _, q in out):
            continue
        out.append((float(proj[i, j]), p))
        if len(out) == count:
            break
    return out


def interval(profile, loc, z):
    i = loc
    j = loc
    while i > 0 and profile[i - 1] >= profile[loc] * 10 ** (-3 / 20):
        i -= 1
    while j < len(z) - 1 and profile[j + 1] >= profile[loc] * 10 ** (-3 / 20):
        j += 1
    return z[i], z[j]


class PointModel:
    def __init__(self, spec, tx):
        self.spec = spec
        self.tx = tx[:, None]
        self.wave = fft.ifft(spec, n=N * UPS, axis=-1) * UPS
        self.ij = np.arange(len(tx))[:, None]
        self.ic = np.arange(63)[None, :]

    def geometry(self, point):
        x, y, z = point
        dx = x - self.tx
        h = z - TX_Z
        lag = (
            np.sqrt(dx * dx + y * y + h * h)
            + np.sqrt((dx - X[RX]) ** 2 + y * y + (h - Z[RX]) ** 2)
        ) / CM
        w = np.exp(-0.5 * ((dx - X[RX] / 2) / (0.8 * max(y, 18))) ** 2)
        return lag, w

    def values(self, point, exact=False):
        d, w = self.geometry(point)
        if exact:
            f = F[BAND]
            val = (
                self.spec[:, :, BAND] * np.exp(-2j * np.pi * d[:, :, None] * (1 - f))
            ).sum(axis=-1) / N
        else:
            q = d * UPS
            ix = q.astype(int)
            frac = q - ix
            v = self.wave
            val = (
                v[self.ij, self.ic, ix] * (1 - frac)
                + v[self.ij, self.ic, ix + 1] * frac
            ) * np.exp(-2j * np.pi * d)
        return val, w

    def weighted(self, point, ids, exact=False):
        v, w = self.values(point, exact)
        return abs((v * w)[ids].sum()) / w[ids].sum()

    def refine(self, point, ids):
        spans = np.array([4.0, 4.0, 6.0])
        bounds = list(
            zip(
                np.maximum(point - spans, [0, 0, 20]),
                np.minimum(point + spans, [130, 250, 80]),
            )
        )
        opt = optimize.minimize(
            lambda q: -self.weighted(q, ids),
            point,
            method="Nelder-Mead",
            bounds=bounds,
            options={
                "initial_simplex": np.vstack(
                    (point, point + np.diag([0.65, 0.65, 0.75]))
                ),
                "xatol": 0.015,
                "fatol": 0.001,
                "maxiter": 180,
            },
        )
        return opt.x


def point_tests(work, out, axes, vol, old=None):
    d = np.load(work / "metal_spectra.npz")
    spec, tx = d["spec"], d["tx"]
    tr, te = split_ids(len(tx))
    allids = np.arange(len(tx))
    pm = PointModel(spec, tx)
    gridpeaks = {}
    rankrows = []
    stats = []
    variants = {k: vol[k] for k in vol if k not in "xyz"}
    with np.load(work / "metal_no_stationary_subtraction.npz") as v:
        for split in ("train", "holdout", "all"):
            variants[split + "_raw_das"] = v[split + "_das"]
    if old:
        with np.load(old) as o:
            for k, field in [
                ("archive_das", "coherent"),
                ("archive_envelope", "envelope"),
            ]:
                variants[k] = abs(o[field])
    for name, im in variants.items():
        pk = peaks(im, axes)
        gridpeaks[name] = pk
        for rank, (s, q) in enumerate(pk, 1):
            rankrows.append(
                {
                    "method": name,
                    "rank": rank,
                    "x_cm": q[0],
                    "y_cm": q[1],
                    "z_cm": q[2],
                    "db_to_first": 20 * np.log10(s / pk[0][0]),
                }
            )
    top = sorted([q for _, q in gridpeaks["train_soft"][:3]], key=lambda q: q[1])
    labels = ["near", "middle", "late"]
    direct = []
    psf_rows = []
    coords = {}
    zgrid = axes[2]
    xgrid, ygrid = axes[:2]
    for name, im in variants.items():
        pk = gridpeaks[name]
        for label, q in zip(labels, top):
            best = min(
                range(len(pk)), key=lambda j: np.linalg.norm(pk[j][1][:2] - q[:2])
            )
            val, p = pk[best]
            i, j, k = [int(np.argmin(abs(a - v))) for a, v in zip(axes, p)]
            lo, hi = interval(im[i, j, :], k, zgrid)
            # Off-peak floor excludes the three 25-cm horizontal neighborhoods.
            mask = np.ones((len(xgrid), len(ygrid)), bool)
            for landmark in top:
                mask &= (xgrid[:, None] - landmark[0]) ** 2 + (
                    ygrid[None, :] - landmark[1]
                ) ** 2 > 25**2
            noise = np.percentile(im[mask], 99)
            stats.append(
                {
                    "method": name,
                    "candidate": label,
                    "global_rank": best + 1,
                    "x_cm": p[0],
                    "y_cm": p[1],
                    "z_cm": p[2],
                    "xy_offset_from_train_cm": np.linalg.norm(p[:2] - q[:2]),
                    "z3db_low": lo,
                    "z3db_high": hi,
                    "peak_over_offpeak_p99_db": 20 * np.log10(val / noise),
                }
            )
    for label, q in zip(labels, top):
        coords[label] = {}
        for name, ids in [("train", tr), ("holdout", te), ("all", allids)]:
            seed = min(
                gridpeaks[name + "_soft"],
                key=lambda entry: np.linalg.norm(entry[1][:2] - q[:2]),
            )[1]
            p = pm.refine(seed, ids)
            coords[label][name] = p.tolist()
        pred = np.array(coords[label]["train"])
        v, w = pm.values(pred, True)
        groups = (v * w).sum(axis=1)
        rng = np.random.default_rng(361 + labels.index(label))
        observed = abs(groups[te].sum())
        null = abs(np.exp(2j * np.pi * rng.random((3999, len(te)))) @ groups[te])
        direct.append(
            {
                "candidate": label,
                "heldout_exact_amplitude": pm.weighted(pred, te, True),
                "interpolated_vs_exact_db": 20
                * np.log10(pm.weighted(pred, te) / pm.weighted(pred, te, True)),
                "phase_p": (1 + np.sum(null >= observed)) / 4000,
                "off_grid_train_test_drift_cm": np.linalg.norm(
                    pred - np.array(coords[label]["holdout"])
                ),
            }
        )
        # Ideal point uses the competition bandwidth with the averaged measured magnitude spectrum.
        # It tests this geometry's vertical point response, not a model of the object's dimensions.
        truth = np.array(coords[label]["all"])
        lag, _ = pm.geometry(truth)
        spec_mag = np.mean(abs(spec[tr]), axis=(0, 1)) * BAND
        ideal = spec_mag[None, None, :] * np.exp(2j * np.pi * lag[:, :, None] * (1 - F))
        sim = PointModel(ideal.astype("c8"), tx)
        real = []
        ideal_z = []
        for z in np.arange(20.0, 80.01, 0.5):
            p = [truth[0], truth[1], z]
            real.append(pm.weighted(p, allids))
            ideal_z.append(sim.weighted(p, allids))
        zz = np.arange(20.0, 80.01, 0.5)
        for z, r, s in zip(
            zz, np.array(real) / max(real), np.array(ideal_z) / max(ideal_z)
        ):
            psf_rows.append(
                {
                    "candidate": label,
                    "z_cm": z,
                    "measured_db": 20 * np.log10(r),
                    "ideal_point_db": 20 * np.log10(s),
                }
            )
    write(out / "metal_global_peaks.csv", rankrows)
    write(out / "metal_comparison.csv", stats)
    write(out / "metal_heldout_evidence.csv", direct)
    write(out / "metal_vertical_psf.csv", psf_rows)
    return coords
