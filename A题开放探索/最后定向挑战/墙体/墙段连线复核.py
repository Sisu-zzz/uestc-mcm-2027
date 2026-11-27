"""Count how often held-out echoes support a gap filled between two wall segments."""

import csv
import sys
from pathlib import Path

import numpy as np


def score(x, train, holdout):
    added = np.zeros_like(train, dtype=bool)
    eligible = 0
    distances = []
    for height in range(train.shape[1]):
        observed = train[:, height]
        left = x[observed & (x <= 25)]
        right = x[observed & (x >= 112)]
        if left.size and right.size:
            eligible += 1
            added[:, height] = (left.max() < x) & (x < right.min()) & ~observed
            for confirmed_x in x[added[:, height] & holdout[:, height]]:
                distances.append(np.min(np.abs(x[observed] - confirmed_x)))

    middle = (34 <= x) & (x <= 86)
    confirmed = added & holdout
    return (
        eligible, added.sum(), confirmed.sum(), added[middle].sum(),
        confirmed[middle].sum(), (train & holdout).sum(),
        (holdout & ~train).sum(), max(distances, default=None),
    )


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow((
        "model", "eligible_heights", "new_cells", "new_seen_heldout",
        "new_center", "new_center_seen_heldout", "observed_in_both",
        "heldout_only", "max_confirmed_distance_to_training_cm",
    ))
    with np.load(Path(__file__).with_name("三维正式掩膜.npz")) as data:
        for model in ("air", "layer"):
            train = data[f"{model}_B_train"].astype(bool)
            holdout = data[f"{model}_B_holdout"].astype(bool)
            writer.writerow((model, *score(data["x"], train, holdout)))
