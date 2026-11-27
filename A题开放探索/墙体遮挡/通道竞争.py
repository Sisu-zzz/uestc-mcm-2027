"""Train one within-station receiver-contrast coefficient per row and test the spatial explanation."""
import argparse
from pathlib import Path
import numpy as np
from 遮挡复核 import HERE, ends, read, write


def compare(folder):
    raw = read(folder / "逐通道实测.csv")
    a, _, inward, _ = ends()
    min_x = a[0] + 10.5 * inward[0]
    scores, details = [], []
    for row in (2, 6):
        rr = sorted([r for r in raw if int(r["row"]) == row], key=lambda r: (int(r["station"]), int(r["channel"])))
        def unpack(name):
            return np.array([float(r[name]) for r in rr]).reshape(33, 8)
        values = unpack("rear_to_rival_db")
        y = values - values.mean(axis=1, keepdims=True)
        mid = unpack("mirror_x_cm")
        features = {"station_only": np.zeros_like(y), "midpoint_front_edge": (mid >= 25) & (mid <= 106),
                    "midpoint_footprint": (mid >= min_x) & (mid <= 106), "ray_either_leg": unpack("crossings") > 0}
        train = np.arange(1,34) % 3 != 0
        mixed = np.stack([h.max(1) != h.min(1) for h in features.values()]).any(0)
        for name, h in features.items():
            z = h - h.mean(axis=1, keepdims=True)
            beta = np.sum(z[train] * y[train]) / np.sum(z[train]**2) if np.any(z[train]) else 0
            sqerr = (y - beta*z)**2
            for sample, mask in (("all_holdout", ~train), ("any_mixed_holdout", ~train & mixed), ("all_train", train)):
                scores.append(dict(row=row, method=name, sample=sample, stations=sum(mask),
                                   beta_db=beta, within_station_rmse_db=np.sqrt(sqerr[mask].mean())))
            for st in np.flatnonzero(~train & mixed):
                details.append(dict(row=row, method=name, station=st+1, tx_x_cm=-20+5*st,
                                    within_station_rmse_db=np.sqrt(sqerr[st].mean())))
    write(folder / "通道解释模型比较.csv", scores)
    write(folder / "通道解释逐站误差.csv", details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    compare(parser.parse_args().out)
