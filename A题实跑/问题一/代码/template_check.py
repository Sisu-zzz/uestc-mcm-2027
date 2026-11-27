"""Does calibrating nearer the estimated distance improve the material template?"""

from pathlib import Path
import argparse
import numpy as np
from capture import average_groups, process_background
from estimators import estimate, fit
from evaluate import load_capture, write_csv, metrics, splits


def check(data, out):
    g = data["groups"]
    m = data["material"]
    y = data["distance"]
    num = data["number"]
    ids = np.flatnonzero(m != "empty")
    clean = average_groups(process_background(data, "gated")[0], g)
    rows = []
    for split, k, te in splits(ids, num, y):
        if split not in ("odd_to_even", "even_to_odd", "group_block"):
            continue
        tr = np.setdiff1d(ids, te)
        global_model = fit(clean, y, m, tr)
        cache = {}
        for j in te:
            base = estimate(clean[j], m[j], global_model)
            p = base["qips_phase"]
            for n in (4, 8):
                candidates = tr[m[tr] == m[j]]
                nearby = candidates[np.argsort(abs(y[candidates] - p), kind="stable")[:n]]
                subset = tuple(sorted([*nearby, *tr[m[tr] != m[j]]]))
                if subset not in cache:
                    cache[subset] = fit(clean, y, m, np.array(subset))
                other = estimate(clean[j], m[j], cache[subset])["qips_phase"]
                rows.append(
                    dict(
                        split=split,
                        fold=k,
                        group=num[j],
                        material=m[j],
                        truth_cm=y[j],
                        nearby_count=n,
                        global_error_cm=p - y[j],
                        local_error_cm=other - y[j],
                    )
                )
    write_csv(out / "local_reference_check.csv", rows)
    for split in ("odd_to_even", "even_to_odd", "group_block"):
        for n in (4, 8):
            r = [v for v in rows if v["split"] == split and v["nearby_count"] == n]
            print(
                split,
                n,
                *[
                    round(metrics(np.array([v[k] for v in r]))["mae_cm"], 4)
                    for k in ("global_error_cm", "local_error_cm")
                ],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cache", type=Path)
    args = p.parse_args()
    check(load_capture(args.data, 1, args.cache), args.out)
