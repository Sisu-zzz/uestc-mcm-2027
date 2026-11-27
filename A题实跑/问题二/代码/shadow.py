"""Test whether a delayed wall return is supported in the central third of the scan."""

import numpy as np
from planes import plane_votes
from profiles import TX_X, F
from scores import ALL, TEST, TRAIN, db


def test_shadow(spec, ant, row, line):
    b, a = line[:2]
    delta = np.arange(-21, 21.01, 0.5)
    positive = np.flatnonzero(delta >= 0)
    negative = np.flatnonzero(delta <= 0)
    central = (TX_X >= 34) & (TX_X <= 86)
    outer = (TX_X < 25) | (TX_X > 110)
    tr = TRAIN[central[TRAIN]]
    te = TEST[central[TEST]]
    result = []
    for tag, band in [("full", 1), ("low_rf", F > 0.25), ("high_rf", F <= 0.25)]:
        z = plane_votes(spec * band, ant, ALL, depth=b + delta, slope=np.array([a]))[
            :, 0
        ]
        train = abs(z[tr].mean(0))
        test = abs(z[te].mean(0))
        k = positive[train[positive].argmax()]
        idx = positive[test[positive].argmax()]
        outside = abs(z[TEST[outer[TEST]]].mean(0))[np.flatnonzero(delta == 0)[0]]
        result.append(
            {
                "row": row,
                "band": tag,
                "n_train": len(tr),
                "n_heldout": len(te),
                "train_depth_cm": b + delta[k],
                "heldout_peak_cm": b + delta[idx],
                "frozen_vs_mirrored_window_db": db(test[k] / test[negative].max()),
                "frozen_vs_outer_rear_db": db(test[k] / outside),
            }
        )
    return result
