"""Measure held-out channel residuals, direct-path suppression and target-gate preservation."""

import numpy as np
from scipy import fft
from capture import CM, COL, F, REF, ROW, RX, SEP, U, average_groups, subtract_templates
from estimators import BAND, CORE, plane_spectra


def db(x):
    return 20 * np.log10(np.maximum(x, 1e-20))


def ratio_db(a, b, mask):
    return db(
        np.linalg.norm((a * mask)[RX], axis=-1)
        / np.maximum(np.linalg.norm((b * mask)[RX], axis=-1), 1e-20)
    )


def characterize(d, resid, bg, clean, model, test, out, write, include_injections=True):
    offsets, h, corr, _ = model
    grp = d["groups"]
    mat = d["material"]
    no = d["number"]
    y = d["distance"]
    apply = lambda v: fft.ifft(fft.fft(v) * corr)
    raw = average_groups(d["obs"], grp)
    freqs = 4 * F[BAND]
    robust_band = CORE[BAND]
    raw_response = h * np.exp(-2j * np.pi * (d["centers"] - d["centers"][REF])[:, None] * F)
    channels = []
    bins = []
    for i in RX:
        phase = np.unwrap(np.angle(raw_response[i, BAND]))
        slope = np.polyfit(freqs[robust_band], phase[robust_band], 1)[0]
        delay = -slope / (2 * np.pi)
        residual = np.angle(np.exp(1j * (phase - slope * freqs)), deg=True)
        info = dict(row=ROW[i] + 1, element=COL[i] + 1, array_column=2 * COL[i] + 1 + ROW[i] % 2)
        channels.append(dict(**info, relative_delay_ns=delay, delay_to_apply_ns=-delay))
        for k, q in enumerate(np.flatnonzero(BAND)):
            bins.append(
                dict(
                    **info,
                    digital_ghz=4 * F[q],
                    rf_ghz=4 * (1 - F[q]),
                    core=int(CORE[q]),
                    relative_gain_db=db(abs(h[i, q])),
                    gain_applied_db=db(abs(corr[i, q])),
                    residual_phase_deg=residual[k],
                    residual_correction_deg=-residual[k],
                    window_equalizer_real=corr[i, q].real,
                    window_equalizer_imag=corr[i, q].imag,
                )
            )
    write(out / "channel_delays.csv", channels)
    write(out / "channel_frequency.csv", bins)
    values = np.stack([plane_spectra(clean[j], y[j], offsets) for j in test])
    independent_rx = RX[RX != REF]
    channel_scores = []
    for band_name, band in [("core", CORE), ("working", BAND), ("edges", BAND & ~CORE)]:
        for stage, v in [("before", values), ("after", values * corr)]:
            ratio = v[:, independent_rx, :][:, :, band] / v[:, REF : REF + 1, :][:, :, band]
            ph = abs(np.angle(ratio, deg=True))
            gain = abs(db(abs(ratio)))
            channel_scores.append(
                dict(
                    band=band_name,
                    stage=stage,
                    channel_bin_group_count=ratio.size,
                    median_phase_deg=np.median(ph),
                    p90_phase_deg=np.quantile(ph, 0.9),
                    median_gain_db=np.median(gain),
                    p90_gain_db=np.quantile(gain, 0.9),
                )
            )
    write(out / "calibration_validation.csv", channel_scores)
    delays = []
    core_freq = 4 * F[CORE]
    x = core_freq - core_freq.mean()
    center_phase = np.exp(-2j * np.pi * (d["centers"] - d["centers"][REF])[:, None] * F)
    for stage, factors in [("before", center_phase), ("after", corr)]:
        v = values * factors
        ratio = v[:, independent_rx, :][:, :, CORE] / v[:, REF : REF + 1, :][:, :, CORE]
        delay = -np.sum(np.unwrap(np.angle(ratio), axis=-1) * x, axis=-1) / (2 * np.pi * np.sum(x * x))
        for j, row in zip(test, delay):
            for i, t in zip(independent_rx, row):
                delays.append(
                    dict(
                        stage=stage,
                        material=mat[j],
                        group=no[j],
                        row=ROW[i] + 1,
                        element=COL[i] + 1,
                        residual_delay_ns=t,
                    )
                )
    write(out / "delay_validation.csv", delays)
    difference = apply(average_groups(d["obs"] - bg, grp)) - apply(raw) + apply(average_groups(bg, grp))
    scale = np.max(abs(apply(raw)))
    if np.max(abs(difference)) / scale > 1e-5:
        raise ValueError("linearity check failed")
    suppression = []
    for j in test:
        gate = abs(U[None, :] - (np.hypot(2 * y[j], SEP) / CM + offsets[REF])[:, None]) <= 3
        before, after = apply(raw[j]), apply(clean[j])
        direct = ratio_db(after, before, abs(U) <= 3)
        return_change = ratio_db(after, before, gate)
        a = (after * gate)[RX]
        b = (before * gate)[RX]
        similarity = abs(np.sum(a.conj() * b, axis=1)) / (
            np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        )
        suppression.append(
            dict(
                material=mat[j],
                group=no[j],
                truth_cm=y[j],
                direct_db=np.median(direct),
                echo_gate_db=np.median(return_change),
                echo_gate_shape_cosine=np.median(similarity),
            )
        )
        if mat[j] == "plate" and no[j] == 2:
            reps = np.array([REF, 17, 56])
            np.savez_compressed(
                out / "representative.npz",
                indices=reps,
                frequencies=4 * F,
                band=BAND,
                u=U,
                before_spectra=values[np.flatnonzero(test == j)[0], reps],
                after_spectra=(values[np.flatnonzero(test == j)[0]] * corr)[reps],
                with_direct=before[reps],
                after_subtraction=after[reps],
                gate=gate[reps],
            )
    write(out / "suppression_validation.csv", suppression)

    if not include_injections:
        return

    # Use each of the nine non-anchor empty acquisitions as an unseen recording.
    # Add an isolated real odd-group echo to registered data, before subtraction and equalization.
    empties = np.flatnonzero(mat == "empty")
    examples = [
        np.flatnonzero((mat == k) & (no == n))[0] for k, n in [("plate", 3), ("wall", 1), ("wall", 7)]
    ]
    checks = []
    for j in empties[1:]:
        bank = raw[empties[empties != j]]
        blank = d["obs"][grp == j]
        blank_res, _ = subtract_templates(blank, bank, "gated")
        blank_ratio = np.median(
            ratio_db(apply(blank_res.mean(axis=0)), apply(blank.mean(axis=0)), abs(U) <= 3)
        )
        for src in examples:
            delay = np.hypot(2 * y[src], SEP) / CM + offsets
            window = 0.5 * (1 + np.cos(np.pi * np.minimum(abs(U[None, :] - delay[:, None]) / 8, 1)))
            for amp in (1.0, 0.25):
                injection = clean[src] * window * amp
                gate = abs(U[None, :] - (np.hypot(2 * y[src], SEP) / CM + offsets[REF])[:, None]) <= 3
                added, _ = subtract_templates(blank + injection, bank, "gated")
                ideal = apply(injection)
                observed = apply(added.mean(axis=0))
                marginal = observed - apply(blank_res.mean(axis=0))
                gain = np.median(ratio_db(marginal, ideal, gate))
                recovered = np.median(-ratio_db(observed - ideal, ideal, gate))
                checks.append(
                    dict(
                        empty_group=no[j],
                        injected_material=mat[src],
                        injected_source_group=no[src],
                        source_distance_cm=y[src],
                        relative_amplitude=amp,
                        blank_direct_db=blank_ratio,
                        injected_change_db=gain,
                        reconstruction_snr_db=recovered,
                    )
                )
    write(out / "empty_injection.csv", checks)
