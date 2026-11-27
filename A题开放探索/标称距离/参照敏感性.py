"""固定两组预测，枚举绝对误差差值的折点，计算共同参照下的锐界。"""
import csv
import hashlib
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "A题交叉验证/独立评测/测距改进版复核/逐组对照.csv"
FINGERPRINT = "ee0577f30f4279f008bb31917fdceac1b9ae778fafec51eea5578035ba848996"
STRUCTURES = ("共同零点", "按材料", "逐组")


@dataclass(frozen=True)
class Pair:
    material: str
    group: int
    old: float
    new: float

    def gain(self, shift):
        return abs(self.old - shift) - abs(self.new - shift)


def read_pairs():
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != FINGERPRINT:
        raise ValueError("来源表与冻结版本不同")
    with SOURCE.open(encoding="utf-8-sig", newline="") as f:
        return [Pair(row["material"], int(row["group"]),
                     float(row["old_prediction_cm"]) - float(row["nominal_cm"]),
                     float(row["new_prediction_cm"]) - float(row["nominal_cm"]))
                for row in csv.DictReader(f)]


def grouped(pairs, structure):
    groups = defaultdict(list)
    for p in pairs:
        key = {"共同零点": "all", "按材料": p.material, "逐组": (p.material, p.group)}[structure]
        groups[key].append(p)
    return groups


def extrema(group, radius):
    # 两两绝对误差之差为连续折线，其和的极值在边界或两版预测的残差折点处取得。
    candidates = {-radius, radius, 0.0}
    candidates.update(e for p in group for e in (p.old, p.new) if abs(e) <= radius)
    scored = [(math.fsum(p.gain(d) for p in group), d) for d in candidates]
    return min(scored), max(scored)


def bounds(groups, radius):
    n = sum(map(len, groups.values()))
    lows, highs = zip(*(extrema(g, radius) for g in groups.values()))
    return math.fsum(x for x, _ in lows) / n, math.fsum(x for x, _ in highs) / n


def critical_radius(groups):
    # 假设零名义增益时半径为零。越过所有折点后，扩大区间不再改变两端值。
    start = bounds(groups, 0)[0]
    if start <= 0:
        return 0.0
    left = 0.0
    right = max(abs(e) for g in groups.values() for p in g for e in (p.old, p.new))
    if bounds(groups, right)[0] > 1e-12:
        return None
    for _ in range(58):
        mid = (left + right) / 2
        if bounds(groups, mid)[0] > 1e-14:
            left = mid
        else:
            right = mid
    return right


def write_csv(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    pairs = read_pairs()
    assert len(pairs) == len({(p.material, p.group) for p in pairs}) == 20
    ranges, thresholds, witness = [], [], []
    for scope in ("all", *sorted({p.material for p in pairs})):
        sub = [p for p in pairs if scope == "all" or p.material == scope]
        for structure in STRUCTURES:
            groups = grouped(sub, structure)
            for radius in (0, 0.05, 0.10, 0.25, 0.50):
                lo, hi = bounds(groups, radius)
                ranges.append(dict(scope=scope, structure=structure, n=len(sub),
                                   radius_cm=radius, low_cm=lo, high_cm=hi))
            radius = critical_radius(groups)
            thresholds.append(dict(scope=scope, structure=structure, n=len(sub),
                                   critical_radius_cm=radius))
            if radius is None:
                continue
            for key, group in groups.items():
                score, shift = extrema(group, radius)[0]
                witness.append(dict(scope=scope, structure=structure, shared_key=str(key),
                                    n=len(group), radius_cm=radius, shift_cm=shift,
                                    total_gain_cm=score))
    write_csv("敏感性范围.csv", ranges)
    write_csv("首次打平半径.csv", thresholds)
    write_csv("打平实例.csv", witness)


if __name__ == "__main__":
    main()
