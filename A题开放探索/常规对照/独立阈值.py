"""用十进制数逐块枚举所有折点，计算容许范围内最小总绝对误差差。"""
import csv
from decimal import Decimal as D, getcontext
from pathlib import Path

getcontext().prec = 45
here = Path(__file__).resolve().parent
source = here.parents[1] / 'A题交叉验证/独立评测/测距改进版复核/逐组对照.csv'
with source.open(encoding='utf-8-sig') as handle:
    observations = list(csv.DictReader(handle))


def errors(row):
    nominal = D(row['nominal_cm'])
    return D(row['old_prediction_cm']) - nominal, D(row['new_prediction_cm']) - nominal


def difference(block, shift):
    return sum(abs(old - shift) - abs(new - shift) for old, new in block)


def minimum(blocks, radius, direction=0):
    low = D(0) if direction == 1 else -radius
    high = D(0) if direction == -1 else radius
    total = D(0)
    positions = []
    for block in blocks:
        candidates = {low, high, D(0)}
        candidates.update(p for pair in block for p in pair if low < p < high)
        value, shift = min((difference(block, p), p) for p in candidates)
        total += value
        positions.append(shift)
    return total, positions


def critical(blocks, direction=0):
    low = D(0)
    high = max(abs(x) for block in blocks for pair in block for x in pair)
    if minimum(blocks, high, direction)[0] > 0:
        return None
    for _ in range(75):
        mid = (low + high) / 2
        if minimum(blocks, mid, direction)[0] > 0:
            low = mid
        else:
            high = mid
    return high, minimum(blocks, high, direction)[1]


all_rows = [errors(row) for row in observations]
plates, walls = ([errors(row) for row in observations if row['material'] == material]
                 for material in ('plate', 'wall'))
for name, blocks, direction in [
    ('all_common', [all_rows], 0), ('all_common_positive', [all_rows], 1),
    ('all_common_negative', [all_rows], -1), ('by_material_plate_wall', [plates, walls], 0),
    ('by_acquisition', [[pair] for pair in all_rows], 0), ('wall_common', [walls], 0),
]:
    result = critical(blocks, direction)
    if result is None:
        print(name, 'never ties')
        continue
    radius, witness = result
    print(name, f'{radius:.12f}', 'witness:', *(f'{s:.12f}' for s in witness))
    delta = D('0.0000001')
    assert minimum(blocks, radius - delta, direction)[0] > 0
    assert minimum(blocks, radius + delta, direction)[0] <= 0
