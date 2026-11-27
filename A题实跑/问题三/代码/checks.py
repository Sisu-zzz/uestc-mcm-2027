import numpy as np
from metal import PointModel, peaks
from scene import BAND, CM, RX, UPS, F, N, X, Z, split_ids, write
from scipy import fft
from scipy.optimize import minimize, minimize_scalar
from volume import focus, make_maps


def upstream_check(work, out, coords):
    from pylops import Spread

    dat = np.load(work / "metal_spectra.npz")
    spec = dat["spec"]
    tx = dat["tx"]
    _, ids = split_ids(len(tx))
    pm = PointModel(spec, tx)
    # PyLops applies ordinary linear interpolation. Upsampling first permits the RF phase
    # rotation to be placed on the traces, independently of the main interpolation routine.
    fac = 32
    nt = 88 * fac
    waves = fft.ifft(spec[ids], n=fac * N, axis=-1)[:, :, :nt].astype("c16") * fac
    waves *= np.exp(-2j * np.pi * np.arange(nt) / fac)
    tab = []
    for name, d in coords.items():
        p = np.array(d["train"])
        heights = np.arange(20.0, 80.1, 2.5)
        dists = [pm.geometry([*p[:2], z])[0][ids].flatten() for z in heights]
        t = fac * np.array(dists)[:, None, :]
        wf = pm.geometry(p)[1][ids]
        assert np.min(t) >= 0 and t.max() < nt - 1
        op = Spread(
            (len(heights), 1),
            (wf.size, nt),
            table=np.floor(t),
            dtable=t - np.floor(t),
            engine="numpy",
            dtype="complex128",
        )
        public = abs((op.H @ (waves * wf[:, :, None]).flatten()).ravel()) / wf.sum()
        reference = np.array([pm.weighted([*p[:2], z], ids, True) for z in heights])
        for z, u, v in zip(heights, public, reference):
            tab.append(
                {
                    "candidate": name,
                    "z_cm": z,
                    "pylops_amplitude": u,
                    "exact_fourier_amplitude": v,
                    "difference_db": 20 * np.log10(u / v),
                }
            )
    write(out / "pylops_heldout.csv", tab)


def competing_paths(work, out, coords):
    dat = np.load(work / "metal_spectra.npz")
    tx = dat["tx"]
    tr, te = split_ids(len(tx))
    late = coords["late"]["train"]
    mid = coords["middle"]["train"]
    results = []
    for data in ["raw", "spec"]:
        pm = PointModel(dat[data], tx)
        lag_late, w = pm.geometry(late)
        lag_mid, _ = pm.geometry(mid)

        def amplitude(lag, ids, pm=pm, w=w):
            q = lag * UPS
            ix = q.astype(int)
            fr = q - ix
            v = pm.wave
            vals = (
                v[pm.ij, pm.ic, ix] * (1 - fr) + v[pm.ij, pm.ic, ix + 1] * fr
            ) * np.exp(-2j * np.pi * lag)
            return abs((vals * w)[ids].sum()) / w[ids].sum()

        def plane(p):
            b, a = p
            dt = b + a * (tx[:, None] - 60)
            dr = dt + a * X[RX]
            return np.sqrt((X[RX] ** 2 + Z[RX] ** 2) + 4 * dt * dr / (1 + a * a)) / CM

        def shifted(delta, lag_mid=lag_mid):
            return lag_mid + 2 * delta / CM

        D = np.arange(45, 75.1, 0.5)
        i = np.argmax([amplitude(shifted(d), tr) for d in D])
        d = D[i]
        fit = minimize_scalar(
            lambda v: -amplitude(shifted(v), tr),
            bounds=(d - 0.5, d + 0.5),
            method="bounded",
        )
        best = max(
            (amplitude(plane([b, a]), tr), b, a)
            for b in np.arange(180, 231, 2.0)
            for a in np.arange(-0.32, 0.321, 0.04)
        )
        pl = minimize(
            lambda p: -amplitude(plane(p), tr),
            best[1:],
            bounds=[(180, 230), (-0.35, 0.35)],
            method="Nelder-Mead",
            options={
                "initial_simplex": np.array(
                    [best[1:], [best[1] + 0.6, best[2]], [best[1], best[2] + 0.01]]
                )
            },
        )
        models = [
            ("deep_point", lag_late, "training peak"),
            ("middle_plus_constant", shifted(fit.x), f"one-way extra {fit.x:.2f} cm"),
            ("vertical_plane", plane(pl.x), f"b={pl.x[0]:.2f} a={pl.x[1]:.4f}"),
        ]
        for name, lag, params in models:
            results.append(
                {
                    "data": data,
                    "hypothesis": name,
                    "parameters": params,
                    "train_amp": amplitude(lag, tr),
                    "holdout_amp": amplitude(lag, te),
                    "holdout_db_vs_deep_point": 20
                    * np.log10(amplitude(lag, te) / amplitude(lag_late, te)),
                }
            )
    write(out / "late_echo_hypotheses.csv", results)


def synthetic(work, out):
    dat = np.load(work / "metal_spectra.npz")
    tx = dat["tx"]
    spec = dat["spec"]
    tr, _ = split_ids(len(tx))
    truth = np.array([67.8, 120.8, 61.3])
    rng = np.random.default_rng(261126)
    pm = PointModel(spec, tx)
    lag, _ = pm.geometry(truth)
    h = np.mean(abs(spec[tr]), axis=(0, 1)) * BAND
    signal = h[None, None, :] * np.exp(2j * np.pi * lag[:, :, None] * (1 - F))
    noise = (
        (rng.normal(size=signal.shape) + 1j * rng.normal(size=signal.shape)) * h * 0.6
    )
    axes, parts = focus((signal + noise).astype("c8"), tx, 0.8)
    rows = []
    for name, folds in [("train", [0, 1]), ("holdout", [2])]:
        im = make_maps(parts, folds)["soft"]
        _, p = peaks(im, axes, 1)[0]
        rows.append(
            {
                "case": "single_offgrid_with_noise",
                "split": name,
                "truth_x": truth[0],
                "truth_y": truth[1],
                "truth_z": truth[2],
                "grid_x": p[0],
                "grid_y": p[1],
                "grid_z": p[2],
                "error_cm": np.linalg.norm(truth - p),
            }
        )
    write(out / "synthetic_control.csv", rows)


def wall_metrics(out, work, wall):
    src = np.load(out / "walls_primary.npz")
    bro = np.load(work / "walls_broad.npz")
    y = src["y"]
    z = src["z"]
    b = wall["B"][0]
    g = np.clip((np.maximum(y, 42) / 42) ** 0.595050873528954, 1, 10**0.6)
    rows = []
    for split in ["train", "holdout", "all"]:
        for nm, d, key, gain in [
            ("broad_DAS", bro, "das", 1),
            ("broad_DAS_gain", bro, "das", g),
            ("narrow_DAS_gain", src, "das", g),
            ("narrow_soft_gain", src, "soft", g),
        ]:
            im = d[split + "_" + key]
            for name, prof in [
                ("volume_mean", im.mean(axis=(0, 2))),
                ("z55", im[:, :, np.argmin(abs(z - 55))].mean(axis=0)),
            ]:
                v = prof * gain
                sel = abs(y - b) <= 10
                other = (y >= 115) & (y <= 242) & (abs(y - b) >= 22)
                rows.append(
                    {
                        "split": split,
                        "projection": name,
                        "method": nm,
                        "rear_peak_cm": y[sel][v[sel].argmax()],
                        "rival_cm": y[other][v[other].argmax()],
                        "rear_over_rival_db": 20
                        * np.log10(v[sel].max() / v[other].max()),
                    }
                )
    write(out / "wall_volume_contrast.csv", rows)


def known_planes(attachments, model_file, out):
    from capture import packets
    from scene import ReceiverRow

    model = dict(np.load(model_file))
    cal = next(attachments.glob("附件2*"))
    results = []
    # Scan the same full depth interval for each stationary capture, without a label-dependent gate.
    depth = np.arange(15.0, 130.01, 0.1)
    lag = np.sqrt(4 * depth[:, None] ** 2 + X[RX] ** 2 + Z[RX] ** 2) / CM
    q = lag * UPS
    i = q.astype(int)
    f = q - i
    ch = np.arange(63)[None, :]
    for material, sub, template in [
        ("wall", "墙体数据", "wall_template"),
        ("plate", "金属板数据", "plate_template"),
    ]:
        rows = [ReceiverRow(model, r + 1) for r in range(8)]
        for r in rows:
            r.template = model[template][r.ix]
        for folder in sorted((cal / sub).glob("data*-*cm")):
            group, dist = folder.name[4:].split("-")
            if int(group) % 2:
                continue
            files = sorted(folder.glob("*.dat"))
            assert len(files) == 8
            raw = [packets(p) for p in files]
            ids = sorted(set.intersection(*(set(d) for d in raw)))
            vv = []
            for row, pack in zip(rows, raw):
                wave = np.mean(
                    [row.subtract(row.compressed(pack[k])) for k in ids], axis=0
                )
                with np.errstate(invalid="ignore"):
                    vv.append(row.spectra(wave, "reference"))
            spec = np.concatenate(vv)
            assert np.isfinite(spec).all()
            trace = fft.ifft(spec, n=N * UPS, axis=-1) * UPS
            response = abs(
                (
                    ((1 - f) * trace[ch, i] + f * trace[ch, i + 1])
                    * np.exp(-2j * np.pi * lag)
                ).mean(axis=1)
            )
            pred = depth[np.argmax(response)]
            truth = float(dist[:-2])
            results.append(
                {
                    "material": material,
                    "group": int(group),
                    "truth_cm": truth,
                    "estimated_cm": pred,
                    "error_cm": pred - truth,
                }
            )
    write(out / "known_plane_check.csv", results)


def omit_metal_blocks(work, out, coords):
    from scene import remove_stationary

    ds = np.load(work / "metal_spectra.npz")
    tx = ds["tx"]
    raw = ds["raw"]
    j = np.arange(len(tx))
    rows = []
    for k, block in enumerate(np.array_split(j, 5)):
        keep = np.setdiff1d(j, block)
        cleaned = remove_stationary(raw, keep)
        # Zeros omit measurements on those scans; count normalization remains spatially varying
        # if zero scans are simply passed into focus. Instead focus the retained positions and
        # use the full contest x range via axes_x below when an end block has been removed.
        axes, parts = focus(
            cleaned[keep], tx[keep], 0.8, step=5.0, axes_x=np.arange(0, 130.1, 5.0)
        )
        full = make_maps(parts, [0, 1, 2])
        pk = peaks(full["soft"], axes)
        pm = PointModel(cleaned, tx)
        for label, est in coords.items():
            cand = np.array(est["train"])
            m = min(
                range(len(pk)), key=lambda i: np.linalg.norm(cand[:2] - pk[i][1][:2])
            )
            peak = pk[m][1]
            q = pm.refine(peak, keep)
            rows.append(
                {
                    "dropped_first": int(block[0] + 1),
                    "dropped_last": int(block[-1] + 1),
                    "candidate": label,
                    "global_rank": m + 1,
                    "x_cm": q[0],
                    "y_cm": q[1],
                    "z_cm": q[2],
                    "delta_vs_full_cm": np.linalg.norm(q - est["all"]),
                }
            )
    write(out / "metal_omit_blocks.csv", rows)
