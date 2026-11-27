"""固定发布模型和预测，测量一组采集对 MAE 改善的影响。"""
import csv
from pathlib import Path
from statistics import mean

here = Path(__file__).resolve().parent
root = here.parents[1]
source = root / 'A题交叉验证/独立评测/测距改进版复核/逐组对照.csv'
with source.open(encoding='utf-8-sig') as handle:
    rows = list(csv.DictReader(handle))

samples = {}
for row in rows:
    key = row['material'], int(row['group'])
    assert key not in samples
    nominal = float(row['nominal_cm'])
    old = abs(float(row['old_prediction_cm']) - nominal)
    new = abs(float(row['new_prediction_cm']) - nominal)
    samples[key] = old - new

assert set(samples) == {(m, g) for m in ('wall', 'plate') for g in range(2, 21, 2)}
header = ['subset', 'omitted_material', 'omitted_group', 'n_remaining', 'mae_reduction_cm']
with (here / '逐组删除结果.csv').open('w', newline='') as handle:
    table = csv.writer(handle)
    table.writerow(header)
    for subset in ('all', 'wall', 'plate'):
        group = {key: gain for key, gain in samples.items() if subset == 'all' or key[0] == subset}
        for key in sorted(group):
            remaining = [gain for other, gain in group.items() if other != key]
            table.writerow([subset, *key, len(remaining), f'{mean(remaining):.9f}'])
