"""Enumerate matchings using only blank waveform distances before looking up the recorded times."""
import csv
import json
from itertools import combinations

import numpy as np
from 复算 import DATA, HERE
from capture import RX, U, average_groups, ingest

TOL = 1e-12


def matchings(items):
    if not items:
        yield ()
        return
    first, *rest = items
    for index, second in enumerate(rest):
        for other in matchings(rest[:index] + rest[index + 1:]):
            yield ((first, second),) + other


def read_waveforms():
    data = ingest(DATA, 1)
    traces = average_groups(data["obs"], data["groups"])
    blank = data["material"] == "empty"
    selected = traces[blank][:, RX][:, :, abs(U) <= 3].astype(np.complex128)
    norm = np.linalg.norm(selected, axis=-1, keepdims=True)
    assert norm.min() > 0
    vectors = selected / norm
    return {int(number): vector for number, vector in zip(data["number"][blank], vectors)}


def time_pairs():
    with (HERE / "50组采集时间.csv").open() as fp:
        blank = sorted((r for r in csv.DictReader(fp) if r["material"] == "empty"),
                       key=lambda r: r["time"])
    order = [int(r["group"]) for r in blank]
    return tuple(sorted(tuple(sorted(p)) for p in zip(order[::2], order[1::2])))


def rank(candidates, truth):
    observed = next(cost for cost, pairs in candidates if pairs == truth)
    optimum = min(cost for cost, pairs in candidates)
    winners = [pairs for cost, pairs in candidates if abs(cost-optimum) <= TOL]
    return dict(
        num_matchings=len(candidates),
        true_cost=observed,
        true_rank=1 + sum(cost < observed - TOL for cost, pairs in candidates),
        num_tied_at_true_cost=sum(abs(cost-observed) <= TOL for cost, pairs in candidates),
        median_cost=float(np.median([cost for cost, pairs in candidates])),
        optimum_cost=optimum,
        optimum_matchings=winners,
        overlaps=[len(set(pairs) & set(truth)) for pairs in winners],
    )


if __name__ == "__main__":
    waves = read_waveforms()
    ids = sorted(waves)
    distances = {}
    for a, b in combinations(ids, 2):
        similarity = abs(np.sum(waves[a].conj() * waves[b], axis=-1))
        distances[a, b] = float(np.median(1 - similarity))
    candidates = [(sum(distances[p] for p in pairs), pairs) for pairs in matchings(ids)]
    assert len(candidates) == len(set(pairs for _, pairs in candidates)) == 945
    truth = time_pairs()
    restricted = [(cost, pairs) for cost, pairs in candidates if (1, 2) in pairs]
    assert len(restricted) == 105 and (1, 2) in truth
    results = dict(true_pairs=truth, all=rank(candidates, truth),
                   with_pair_1_2=rank(restricted, truth),
                   waveform_distances={f"{a}-{b}": d for (a,b),d in distances.items()})
    encoded = json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False)
    (HERE / "波形配对结果.json").write_text(encoded + "\n")
    print(json.dumps({k: v for k, v in results.items() if k != "waveform_distances"}, ensure_ascii=False))
