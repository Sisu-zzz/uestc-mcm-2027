"""Test whether a vertical inclination is actually identifiable in this wall scan."""

import numpy as np
from scene import CM, RX, TX_Z, UPS, N, X, Z, split_ids, write
from scipy import fft, optimize


class MirrorScan:
    def __init__(self, spec, tx):
        self.v = fft.ifft(spec, n=N * UPS, axis=-1) * UPS
        self.tx = tx[:, None]
        self.ix = np.arange(len(tx))[:, None]
        self.k = np.arange(len(RX))[None, :]

    def echoes(self, b, a, c):
        dt = b + a * (self.tx - 60)
        dr = dt + a * X[RX] + c * Z[RX]
        lag = (
            np.sqrt(
                np.maximum(
                    0, X[RX] ** 2 + Z[RX] ** 2 + 4 * dt * dr / (1 + a * a + c * c)
                )
            )
            / CM
        )
        q = lag * UPS
        k = q.astype(int)
        s = self.v
        v = s[self.ix, self.k, k] * (1 - (q - k)) + s[self.ix, self.k, k + 1] * (q - k)
        return v * np.exp(-2j * np.pi * lag) * (dt > 0) * (dr > 0)

    def score(self, params, wall, ids, ants):
        v = self.echoes(*params)[:, ants].mean(axis=1)
        if wall == "A":
            return abs(v[ids].mean())
        return np.sqrt(abs(v[ids[ids < 11]].mean()) * abs(v[ids[ids >= 22]].mean()))

    def fit(self, start, wall, ids, ants, tilt):
        b0, a0 = start
        bounds = [(b0 - 14, b0 + 14), (a0 - 0.13, a0 + 0.13), (-0.65, 0.65)]

        def evaluate(p):
            return self.score(p, wall, ids, ants)

        seeds = []
        for b in b0 + np.arange(-12, 13, 3.0):
            for a in a0 + np.arange(-0.12, 0.1201, 0.04):
                for c in np.arange(-0.6, 0.601, 0.15) if tilt else [0.0]:
                    p = (b, a, c)
                    seeds.append((evaluate(p), p))
        best = None
        for _, seed in sorted(seeds, reverse=True)[:3]:
            use = 3 if tilt else 2

            def f(v):
                return -evaluate(v if tilt else [*v, 0.0])

            sol = optimize.minimize(
                f,
                seed[:use],
                bounds=bounds[:use],
                method="Nelder-Mead",
                options={
                    "initial_simplex": np.vstack(
                        [
                            seed[:use],
                            np.asarray(seed[:use]) + np.diag([0.6, 0.012, 0.025][:use]),
                        ]
                    ),
                    "xatol": 0.0002,
                    "fatol": 0.005,
                    "maxiter": 220,
                },
            )
            z = (float(-sol.fun), list(sol.x) if tilt else [*sol.x, 0.0])
            if best is None or z[0] > best[0]:
                best = z
        return best[1]


def fit_planes(work, out, axes, vol):
    dat = np.load(work / "walls_spectra.npz")
    ms = MirrorScan(dat["spec"], dat["tx"])
    tr, te = split_ids(33)
    variants = {
        "train": (tr, np.arange(63)),
        "holdout": (te, np.arange(63)),
        "all": (np.arange(33), np.arange(63)),
        "inner_fit": (tr[::2], np.arange(63)),
        "inner_check": (tr[1::2], np.arange(63)),
        "upper": (tr, np.flatnonzero(RX // 8 < 4)),
        "lower": (tr, np.flatnonzero(RX // 8 >= 4)),
    }
    table = []
    selection = []
    chosen = {}
    for wall, start in [("A", (47.0, 0.23)), ("B", (205.0, -0.005))]:
        fits = {}
        for name, (ids, ants) in variants.items():
            for tilt in (0, 1):
                co = ms.fit(start, wall, ids, ants, tilt)
                fits[name, tilt] = co
                table.append(
                    {
                        "wall": wall,
                        "split": name,
                        "free_vertical_slope": tilt,
                        "y_at_60_54_5": co[0],
                        "dy_dx": co[1],
                        "dy_dz": co[2],
                        "training_score": ms.score(co, wall, ids, ants),
                    }
                )
        p0, p1 = fits["train", 0], fits["train", 1]
        ratios = {
            s: 20
            * np.log10(
                ms.score(p1, wall, *variants[s]) / ms.score(p0, wall, *variants[s])
            )
            for s in ["train", "holdout", "upper", "lower"]
        }
        # Require a material gain on held stations and consistent sign across the aperture.
        inner = variants["inner_check"]
        inner_gain = 20 * np.log10(
            ms.score(fits["inner_fit", 1], wall, *inner)
            / ms.score(fits["inner_fit", 0], wall, *inner)
        )
        consistent = all(
            np.sign(fits[s, 1][2]) == np.sign(p1[2])
            for s in ["inner_fit", "inner_check", "upper", "lower"]
        )
        free = inner_gain >= 1 and consistent
        chosen[wall] = list(map(float, p1 if free else p0))
        selection.append(
            {
                "wall": wall,
                "model": "tilted" if free else "vertical",
                "inner_check_gain_db": inner_gain,
                "holdout_gain_db": ratios["holdout"],
                "train_gain_db": ratios["train"],
                "upper_gain_db": ratios["upper"],
                "lower_gain_db": ratios["lower"],
                "consistent_sign": int(consistent),
            }
        )
    write(out / "wall_plane_fits.csv", table)
    write(out / "wall_model_choice.csv", selection)
    x, y, z = axes
    masks = {}
    rows = []
    for wall, (b, a, c) in chosen.items():
        d = y[None, :, None] - (
            b + a * (x[:, None, None] - 60) + c * (z[None, None, :] - TX_Z)
        )
        for key in ("train", "holdout", "all"):
            im = vol[key + "_soft"]
            target = np.max(np.where(abs(d) <= 7.5, im, 0.0), axis=1)
            base = np.nanpercentile(
                np.where((abs(d) >= 15) & (abs(d) <= 37.5), im, np.nan), 90, axis=1
            )
            valid = (target >= target.max() * 10 ** (-14 / 20)) & (
                target >= base * 10 ** (3 / 20)
            )
            masks[wall + "_" + key] = valid
        agree = masks[wall + "_train"] & masks[wall + "_holdout"]
        masks[wall + "_agreement"] = agree
        for h, layer in zip(z, agree.T):
            edges = np.where(np.diff(np.r_[False, layer, False]))[0]
            intervals = " | ".join(
                f"{x[i]:g}..{x[j - 1]:g}" for i, j in edges.reshape(-1, 2)
            )
            rows.append(
                {
                    "wall": wall,
                    "z_cm": h,
                    "n_x": int(layer.sum()),
                    "x_intervals_cm": intervals,
                }
            )
    np.savez_compressed(out / "wall_support.npz", x=x, z=z, **masks)
    write(out / "wall_visible_layers.csv", rows)
    return chosen
