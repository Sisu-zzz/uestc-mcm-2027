"""Inspect filename times and vary the calibration bank for the published weak-injection experiment."""
import csv
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import re
import sys

import numpy as np
from scipy import fft

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = next((ROOT / "竞赛题目").glob("A*/附件/附件2-测距数据"))
MAIN = ROOT / "A题实跑/问题一"
REVIEW = ROOT / "A题交叉验证/独立评测/测距改进版复核/逐组对照.csv"
OUT = MAIN / "结果/改进验证"
sys.path.insert(0, str(MAIN / "代码"))
from capture import CM, REF, SEP, U, average_groups, ingest, process_background, subtract_templates
from diagnostics import ratio_db
from refinement import register_packets

KINDS = {"墙体数据": "wall", "金属板数据": "plate", "空场数据": "empty"}
TARGETS = [("wall", 1), ("plate", 3), ("wall", 7)]


def write(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def read_times():
    inventory = []
    for folder in DATA.glob("*/*"):
        if not folder.is_dir():
            continue
        material = KINDS[folder.parent.name]
        group, distance = re.fullmatch(r"data(\d+)(?:-(\d+)cm)?", folder.name).groups()
        files = sorted(folder.glob("*.dat"))
        stamps = {f.name.split("_")[0] for f in files}
        assert len(stamps) == 1 and [f.stem.rsplit("_", 1)[1] for f in files] == list(map(str, range(8)))
        stamp = datetime.strptime(stamps.pop(), "%Y-%m-%d-%H-%M-%S")
        inventory.append(dict(material=material, group=int(group), nominal_cm=distance or "", time=stamp))
    inventory.sort(key=lambda r: r["time"])
    assert len(inventory) == 50
    for material in KINDS.values():
        rows = [row for row in inventory if row["material"] == material]
        for rank, row in enumerate(rows, 1):
            row["time_rank_in_material"] = rank
            row["prev_gap_s"] = (row["time"] - rows[rank-2]["time"]).total_seconds() if rank > 1 else ""
            if material != "empty" and row["group"] % 2 == 0:
                row["nearest_odd_s"] = min(abs((row["time"] - alt["time"]).total_seconds()) for alt in rows if alt["group"] % 2)
            else:
                row["nearest_odd_s"] = ""
    write("50组采集时间.csv", inventory)
    return inventory


def half_scores(inventory):
    scored = {(r["material"], int(r["group"])): r for r in read(REVIEW)}
    records = []
    for material in ["plate", "wall"]:
        held = [r for r in inventory if r["material"] == material and r["group"] % 2 == 0]
        assert len(held) == 10
        for label, part in [("first", held[:5]), ("second", held[5:])]:
            each = [scored[(material,r["group"])] for r in part]
            records.append(dict(material=material, half=label, groups="/".join(str(r["group"]) for r in part),
                    previous_mae_cm=np.mean([float(r["old_abs_error_cm"]) for r in each]),
                    new_mae_cm=np.mean([float(r["new_abs_error_cm"]) for r in each]),
                    mean_improvement_cm=np.mean([float(r["abs_error_reduction_cm"]) for r in each])))
    write("前后半段.csv", records)


def pair_experiment(inventory):
    empties = [r for r in inventory if r["material"] == "empty"]
    partners = {r["group"]: min((s for s in empties if s != r), key=lambda s: abs(s["time"]-r["time"]))["group"] for r in empties}
    assert all(partners[other] == group for group, other in partners.items())
    data = ingest(DATA, 1)
    mats, groups, nums = (data[key] for key in ["material", "groups", "number"])
    empty = np.flatnonzero(mats == "empty")
    obs = data["obs"]
    means = average_groups(obs, groups)
    coarse = average_groups(process_background(data, "gated")[0], groups)
    with np.load(OUT / "calibration_model.npz") as weights:
        offsets = weights["offset_samples"]
        eq = weights["window_equalizer"]

    def calibrated(s):
        return fft.ifft(fft.fft(s) * eq)

    sources = []
    for material, num in TARGETS:
        target, = np.flatnonzero((mats == material) & (nums == num))
        lag = np.hypot(2 * data["distance"][target], SEP) / CM
        taper = 0.5 * (1 + np.cos(np.pi * np.minimum(abs(U[None, :] - lag[:, None] - offsets[:, None]) / 8, 1)))
        gate = abs(U[None, :] - lag[:, None] - offsets[REF]) <= 3
        pulse = 0.25 * coarse[target] * taper
        sources.append((material, num, pulse, gate))

    result = []
    for j in empty[1:]:
        for drop in [0] + list(nums[empty[empty != j]]):
            allowed = empty[(empty != j) & (nums[empty] != drop)]
            reference = means[allowed].mean(axis=0)
            keep = np.isin(groups, allowed)
            reg, _ = register_packets(obs[keep], reference)
            bank = average_groups(reg, groups[keep])
            blank = obs[groups == j]
            kind = "original" if drop == 0 else ("twin" if drop == partners[nums[j]] else "control")
            for material, num, pulse, gate in sources:
                registered, probe = register_packets(blank, reference, probe=pulse)
                mixed, _ = register_packets(blank + pulse, reference)
                pure, _ = subtract_templates(registered, bank, "gated")
                with_target, _ = subtract_templates(mixed, bank, "gated")
                expected = calibrated(probe.mean(axis=0))
                rec = calibrated(with_target.mean(axis=0))
                bg = calibrated(pure.mean(axis=0))
                snr = np.median(-ratio_db(rec - expected, expected, gate))
                direct = np.median(ratio_db(bg, calibrated(registered.mean(axis=0)), abs(U) <= 3))
                result.append(dict(empty_group=nums[j], extra_removed=drop, variant=kind, material=material,
                                   source_group=num, recovery_snr_db=snr, residual_blank_direct_db=direct))
    write("弱注入逐项.csv", result)
    released = {(int(r["empty_group"]),r["material"],int(r["source_group"])):r for r in read(OUT / "injections.csv") if float(r["scale"]) == .25}
    cells = defaultdict(list)
    for row in result:
        cells[(row["empty_group"],row["material"],row["source_group"])].append(row)
    compared = []
    for key, rows in cells.items():
        assert len(rows) == 10
        by_kind = {r["variant"]: r for r in rows if r["variant"] != "control"}
        record = dict(empty_group=key[0], material=key[1], source_group=key[2])
        for metric in ["recovery_snr_db", "residual_blank_direct_db"]:
            original = by_kind["original"][metric]
            reference = float(released[key][metric])
            assert abs(original-reference) < 1e-5, (original, reference)
            twin = by_kind["twin"][metric]
            control = np.median([r[metric] for r in rows if r["variant"] == "control"])
            record.update({f"original_{metric}":original, f"twin_{metric}":twin, f"control_median_{metric}":control,
                           f"twin_minus_control_{metric}":twin-control, f"replay_difference_{metric}":original-reference})
        compared.append(record)
    assert len(compared) == len(released) == 27 and len(result) == 270
    write("27个配对比较.csv", compared)


if __name__ == "__main__":
    inventory = read_times()
    half_scores(inventory)
    pair_experiment(inventory)
