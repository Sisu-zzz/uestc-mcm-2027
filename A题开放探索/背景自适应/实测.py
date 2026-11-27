"""Test a row-specific nuisance background against the original fixed sensor calibration."""

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np
from scipy import fft

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = next((ROOT / "竞赛题目").glob("A*/附件/附件2-测距数据"))
MAIN = ROOT / "A题实跑/问题一"
PUBLISHED = MAIN / "结果/改进验证"
sys.path.insert(0, str(MAIN / "代码"))
from capture import (
    CM,
    REF,
    RX,
    SEP,
    U,
    align_one,
    chirp_filter,
    subtract_templates,
    synchronized,
)
from diagnostics import ratio_db
from refinement import corrected_range, register_packets

GATE = abs(U) <= 3
TAPER = 0.5 * (1 + np.cos(np.pi * np.clip((abs(U) - 3) / 4, 0, 1)))
MATERIALS = {"wall": "墙体数据", "plate": "金属板数据", "empty": "空场数据"}
SOURCES = [("wall", 1), ("plate", 3), ("wall", 7)]
NAMES = ["baseline", "row_mix", "row_one"]


def write(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load(wanted, weights):
    groups, truth = {}, {}
    filt = chirp_filter(1)
    centers = weights["registration_centers"].reshape(8, 8)
    for material, folder in MATERIALS.items():
        for f in (DATA / folder).glob("data*"):
            match = re.fullmatch(r"data(\d+)(?:-(\d+)cm)?", f.name)
            group = int(match[1])
            key = material, group
            if material != "empty" and not wanted(key):
                continue
            _, packets, _ = synchronized(f)
            groups[key] = np.stack(
                [align_one(p, filt, weights["anchor"], centers) for p in packets]
            )
            if match[2]:
                truth[key] = int(match[2])
    return groups, truth


def library(bank, nums):
    # Original position and equal group weighting are retained for the late-time mean.
    batches = (np.asarray(nums) - 1) // 2
    centers = np.stack([bank[batches == b].mean(axis=0) for b in np.unique(batches)])
    return centers, bank.mean(axis=0)


def row_filter(obs, context, method, crossfit=False):
    templates, mean = context
    short = templates[:, :, GATE]
    rx_valid = np.isin(np.arange(64), RX)
    outputs = []
    for sig in obs:
        target = sig[:, GATE]
        scale = np.sum(short.conj() * target[None, :, :], axis=-1) / np.maximum(
            np.sum(abs(short) ** 2, axis=-1), 1e-20
        )
        scale = np.clip(abs(scale), 0.65, 1.50) * np.exp(1j * np.angle(scale))
        fit = short * scale[:, :, None]
        norm = np.maximum(np.sum(abs(target) ** 2, axis=1), 1e-20)
        err = np.sum(abs(target - fit) ** 2, axis=-1) / norm
        replacement = np.empty_like(sig)
        for row in range(8):
            ids = np.arange(8 * row, 8 * row + 8)
            # Optional diagnostic infers the state from alternating elements to check on the rest.
            halves = (0, 1) if crossfit else (None,)
            for half in halves:
                evaluated = ids if half is None else ids[ids % 2 == half]
                source = (
                    ids[rx_valid[ids]]
                    if half is None
                    else ids[(ids % 2 != half) & rx_valid[ids]]
                )
                ranks = np.argsort(np.median(err[:, source], axis=1), kind="stable")
                first, second = ranks[:2]
                local = templates[first, evaluated] * scale[first, evaluated, None]
                if method == "row_mix":
                    first_fit = fit[first, source]
                    delta = fit[second, source] - first_fit
                    weight = np.clip(
                        np.sum(
                            (delta.conj() * (target[source] - first_fit)).real
                            / norm[source, None]
                        )
                        / max(np.sum(abs(delta) ** 2 / norm[source, None]), 1e-20),
                        0,
                        1,
                    )
                    other = (
                        templates[second, evaluated] * scale[second, evaluated, None]
                    )
                    local += weight * (other - local)
                replacement[evaluated] = local
        outputs.append(sig - (mean + TAPER * (replacement - mean)))
    return np.stack(outputs)


def filtered(obs, bank, nums, mode, crossfit=False):
    if mode == "baseline":
        return subtract_templates(obs, bank, "gated")[0]
    return row_filter(obs, library(bank, nums), mode, crossfit)


def target_evaluation(groups, truth, weights, scored, crossfit=False):
    offsets, response = weights["offset_samples"], weights["response"]
    eq = weights["window_equalizer"]
    model = (
        offsets,
        response,
        eq,
        {k: weights[k + "_template"] for k in ("wall", "plate")},
    )
    table = []
    bank = weights["empty_templates"]
    for k, n in scored:
        obs, _ = register_packets(groups[k, n], weights["fractional_reference"])
        raw = fft.ifft(fft.fft(obs.mean(axis=0)) * eq)
        y = truth[k, n]
        gate = (
            abs(U[None, :] - (np.hypot(2 * y, SEP) / CM + offsets[REF])[:, None]) <= 3
        )
        for method in NAMES:
            clean = filtered(
                obs, bank, np.arange(1, 11), method, crossfit=crossfit
            ).mean(axis=0)
            result = fft.ifft(fft.fft(clean) * eq)
            a, b = (result * gate)[RX], (raw * gate)[RX]
            similarity = abs(np.sum(a.conj() * b, axis=1)) / (
                np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
            )
            distance = corrected_range(
                clean, k, model, weights["aperture_coeff"], weights[k + "_span"]
            )
            table.append(
                dict(
                    material=k,
                    group=n,
                    method=method,
                    direct_supp_db=-np.median(ratio_db(result, raw, GATE)),
                    echo_gate_db=np.median(ratio_db(result, raw, gate)),
                    shape=np.median(similarity),
                    truth_cm=y,
                    predicted_cm=distance,
                    abs_error_cm=abs(distance - y),
                )
            )
    return table


def injection_evaluation(groups, truth, weights):
    offsets, eq = weights["offset_samples"], weights["window_equalizer"]
    numbers = np.arange(1, 11)
    means = np.stack([groups["empty", n].mean(axis=0) for n in numbers])
    sources = []
    for key in SOURCES:
        coarse = subtract_templates(groups[key], means, "gated")[0].mean(axis=0)
        lag = np.hypot(2 * truth[key], SEP) / CM
        taper = 0.5 * (
            1
            + np.cos(
                np.pi
                * np.minimum(abs(U[None, :] - lag[:, None] - offsets[:, None]) / 8, 1)
            )
        )
        gate = abs(U[None, :] - lag[:, None] - offsets[REF]) <= 3
        sources.append((key, 0.25 * coarse * taper, gate))
    rows = []
    for n in numbers[1:]:
        for scheme in ("one", "pair"):
            allowed = (
                numbers[numbers != n]
                if scheme == "one"
                else numbers[(numbers - 1) // 2 != (n - 1) // 2]
            )
            ref = means[allowed - 1].mean(axis=0)
            bank = np.stack(
                [
                    register_packets(groups["empty", a], ref)[0].mean(axis=0)
                    for a in allowed
                ]
            )
            blank = groups["empty", n]
            for (material, source_number), pulse, gate in sources:
                _, probes = register_packets(blank, ref, probe=pulse)
                mixed, _ = register_packets(blank + pulse, ref)
                expected = fft.ifft(fft.fft(probes.mean(axis=0)) * eq)
                for method in NAMES:
                    cleaned = filtered(mixed, bank, allowed, method).mean(axis=0)
                    recovered = fft.ifft(fft.fft(cleaned) * eq)
                    rows.append(
                        dict(
                            scheme=scheme,
                            empty_group=n,
                            source_material=material,
                            source_number=source_number,
                            method=method,
                            recovery_snr_db=np.median(
                                -ratio_db(recovered - expected, expected, gate)
                            ),
                        )
                    )
    return rows


def target_stats(rows):
    out = []
    for material in ("all", "wall", "plate"):
        for method in NAMES:
            selected = [
                r for r in rows if (material == "all" or r["material"] == material)
            ]
            cur = [r for r in selected if r["method"] == method]
            ref = [r for r in selected if r["method"] == "baseline"]
            assert [(r["material"], r["group"]) for r in cur] == [
                (r["material"], r["group"]) for r in ref
            ]
            keys = ("direct_supp_db", "echo_gate_db", "shape", "abs_error_cm")
            direct, echo, shape, mae = [np.array([r[k] for r in cur]) for k in keys]
            base_echo = np.array([r["echo_gate_db"] for r in ref])
            out.append(
                dict(
                    material=material,
                    method=method,
                    n=len(cur),
                    direct_supp_db=np.median(direct),
                    echo_gate_db=np.median(echo),
                    median_abs_echo_diff_db=np.median(abs(echo - base_echo)),
                    shape=np.median(shape),
                    mae_cm=mae.mean(),
                    max_abs_cm=mae.max(),
                )
            )
    return out


def verify(rows):
    baseline = {
        (r["material"], r["group"]): r for r in rows if r["method"] == "baseline"
    }
    for r in read(PUBLISHED / "held_out_ranges.csv"):
        assert (
            abs(
                float(r["estimated_cm"])
                - baseline[r["material"], int(r["group"])]["predicted_cm"]
            )
            < 1e-8
        )
    for r in read(PUBLISHED / "suppression_validation.csv"):
        cur = baseline[r["material"], int(r["group"])]
        assert abs(float(r["direct_db"]) + cur["direct_supp_db"]) < 1e-8
        assert abs(float(r["echo_gate_db"]) - cur["echo_gate_db"]) < 1e-8
        assert abs(float(r["echo_gate_shape_cosine"]) - cur["shape"]) < 1e-8


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["train", "test", "diagnostic"])
    phase = parser.parse_args().phase
    with np.load(PUBLISHED / "calibration_model.npz") as file:
        weights = dict(file)
    parity = 1 if phase == "train" else 0
    groups, truth = load(
        lambda key: key[1] % 2 == parity or (phase == "test" and key in SOURCES),
        weights,
    )
    scored = sorted(key for key in truth if key[1] % 2 == parity)
    assert len(scored) == 20
    rows = target_evaluation(
        groups, truth, weights, scored, crossfit=(phase == "diagnostic")
    )
    if phase != "train":
        verify(rows)
    stats = target_stats(rows)
    write(phase + "_targets.csv", rows)
    write(phase + "_summary.csv", stats)
    print(*[r for r in stats if r["material"] == "all"], sep="\n")
    if phase == "test":
        injections = injection_evaluation(groups, truth, weights)
        ref = {
            (r["empty_group"], r["source_material"], r["source_number"]): r
            for r in injections
            if r["scheme"] == "one" and r["method"] == "baseline"
        }
        for r in read(PUBLISHED / "injections.csv"):
            if float(r["scale"]) == 0.25:
                assert (
                    abs(
                        float(r["recovery_snr_db"])
                        - ref[
                            int(r["empty_group"]), r["material"], int(r["source_group"])
                        ]["recovery_snr_db"]
                    )
                    < 1e-7
                )
        write("弱回波.csv", injections)
        for scheme in ("one", "pair"):
            for method in NAMES:
                v = [
                    r["recovery_snr_db"]
                    for r in injections
                    if r["scheme"] == scheme and r["method"] == method
                ]
                print(scheme, method, np.median(v), min(v))
