"""事前约定中的选样和评分分两次运行。脚本仅用 Python 标准库。"""
import argparse
import csv
import hashlib
import itertools
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / 'A题实跑/问题一/结果/改进验证/fold_predictions.csv'
CHOICES = HERE / '先行选择.csv'
STRATEGIES = ('range_ends', 'disagreement')


@dataclass(frozen=True)
class BlindPrediction:
    token: str
    old: float
    new: float


def token_for(row):
    identity = f"measurement/{row['material']}/{row['group']}"
    return hashlib.sha256(identity.encode()).hexdigest()[:12]


def write_table(path, rows):
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def select_two(predictions, strategy):
    if strategy == 'range_ends':
        ordered = sorted(predictions, key=lambda p: (p.new, p.token))
        return ordered[0].token, ordered[-1].token
    if strategy == 'disagreement':
        ordered = sorted(predictions, key=lambda p: (-abs(p.new - p.old), p.token))
        return ordered[0].token, ordered[1].token
    raise ValueError(strategy)


def select():
    pools = defaultdict(list)
    with SOURCE.open(encoding='utf-8-sig') as handle:
        for row in csv.DictReader(handle):
            observation = BlindPrediction(token_for(row), float(row['previous_cm']), float(row['improved_cm']))
            pools[row['split'], row['material']].append(observation)
    choices = []
    assert len(pools) == 12
    for (split, material), rows in sorted(pools.items()):
        assert len(set(p.token for p in rows)) == len(rows) >= 2
        for strategy in STRATEGIES:
            first, second = select_two(rows, strategy)
            assert first != second
            choices.append(dict(split=split, material=material, strategy=strategy,
                                first=first, second=second))
    write_table(CHOICES, choices)


def score():
    pools = defaultdict(dict)
    with SOURCE.open(encoding='utf-8-sig') as handle:
        for row in csv.DictReader(handle):
            error = abs(float(row['improved_cm']) - float(row['truth_cm']))
            pools[row['split'], row['material']][token_for(row)] = int(row['group']), error
    for material in ('wall', 'plate'):
        odd = set(pools['odd_to_even', material])
        even = set(pools['even_to_odd', material])
        assert not odd & even and len(odd | even) == 20
    with CHOICES.open(encoding='utf-8') as handle:
        choices = {(r['split'], r['material'], r['strategy']): [r['first'], r['second']]
                   for r in csv.DictReader(handle)}
    assert len(choices) == 2 * len(pools)
    results = []
    for (split, material), pool in sorted(pools.items()):
        errors = [value for _, value in pool.values()]
        worst = max(errors)
        worst_groups = sorted(i for i, e in pool.values() if e == worst)
        row = dict(split=split, material=material, n=len(pool), worst_groups='/'.join(map(str, worst_groups)),
                   max_error_cm=worst)
        for strategy in STRATEGIES:
            observations = [pool[token] for token in choices[split, material, strategy]]
            row[strategy + '_groups'] = '/'.join(str(i) for i, _ in observations)
            row[strategy + '_regret_cm'] = worst - max(e for _, e in observations)
        row['uniform_regret_cm'] = mean(worst - max(pair) for pair in itertools.combinations(errors, 2))
        results.append(row)
    write_table(HERE / '全部评分.csv', results)
    for name, rows in [('main', [r for r in results if r['split'] in ('even_to_odd', 'odd_to_even')]),
                       ('even_to_odd', [r for r in results if r['split'] == 'even_to_odd']),
                       ('stress', [r for r in results if r['split'] not in ('even_to_odd', 'odd_to_even')])]:
        print(name, {s: round(mean(r[s + '_regret_cm'] for r in rows), 6)
                     for s in (*STRATEGIES, 'uniform')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['select', 'score'])
    args = parser.parse_args()
    (select if args.stage == 'select' else score)()
