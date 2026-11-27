"""Refine homogeneous interiors with material values inferred from each predicted image."""

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter, minimum_filter, maximum_filter

HERE = Path(__file__).resolve().parent
SIBLING = HERE.parent / "变换起始方位"
sys.path.insert(0, str(SIBLING))
from 变换试验 import CASES, REFERENCE, Metrics, metric_tensor, table

sys.path.insert(0, str(REFERENCE / "代码"))
from compare import average_precision


def uniform_labels(labels):
    return minimum_filter(labels, 3, mode="nearest") == maximum_filter(
        labels, 3, mode="nearest"
    )


def material(image):
    high = image[image > 1.1]
    if high.size < 2:
        return image.copy(), np.array([1.0, 1.0, 1.0])
    values = np.r_[1.0, np.quantile(high, [0.25, 0.85])]
    for _ in range(10):
        labels = np.argmin(abs(image[..., None] - values), axis=2)
        core = uniform_labels(labels)
        updated = values.copy()
        for i in (1, 2):
            selected = core & (labels == i)
            if selected.any():
                updated[i] = np.median(image[selected])
        if np.all(updated == values):
            break
        values = updated
    labels = np.argmin(abs(image[..., None] - values), axis=2)
    core = uniform_labels(labels)
    return np.where(core, values[labels], image), values


def observed_images():
    for case, n in CASES.items():
        for count in (n, 1):
            file = SIBLING / f"{case}_{count}.npz"
            if file.exists():
                yield case, count, 0, np.load(file)["s1_k0"]
        if n == 8:
            for j in (2, 4, 6):
                yield (
                    case,
                    1,
                    360 * j // n,
                    np.load(SIBLING / f"换向_{case}_{j}.npz")["official"],
                )


def predict(out):
    calibration = []
    for case, count, angle, raw in observed_images():
        pred, centers = material(raw)
        local = median_filter(raw, 3, mode="nearest")
        residual = raw - local
        mad = np.median(abs(residual - np.median(residual)))
        spread = maximum_filter(raw, 3, mode="nearest") - minimum_filter(
            raw, 3, mode="nearest"
        )
        unknown = np.where(spread <= max(0.03, 2 * 1.4826 * mad), local, raw)
        np.savez_compressed(
            out / f"{case}-{count}-{angle}.npz",
            official=raw,
            median=local,
            inferred=pred,
            local=unknown,
            air_only=np.where(pred == 1.0, 1.0, raw),
        )
        calibration.append(
            dict(
                case=case,
                count=count,
                angle=angle,
                air=1.0,
                foam=centers[1],
                core=centers[2],
                changed=int(np.sum(abs(pred - raw) > 1e-6)),
            )
        )
    table(out / "估计材料常数.csv", calibration)


def score(out):
    rows = []
    for case, count, angle, _ in observed_images():
        truth = np.load(REFERENCE / "结果" / f"{case}_N{CASES[case]}_maps.npz")["truth"]
        images = np.load(out / f"{case}-{count}-{angle}.npz")
        for key in images:
            pred = images[key]
            m = Metrics(truth.shape)
            m.update(metric_tensor(pred), metric_tensor(truth))
            rows.append(
                dict(
                    case=case,
                    count=count,
                    angle=angle,
                    method=key,
                    **m.result(),
                    ap_all=average_precision(pred, truth > 1.2),
                    ap_core=average_precision(pred, truth > 2.0),
                )
            )
    table(out / "逐个结果.csv", rows)
    for key in ["official", "median", "local", "inferred", "air_only"]:
        r = [v for v in rows if v["count"] > 1 and v["method"] == key]
        print(
            key,
            [round(v["rrmse"], 5) for v in r],
            np.round(
                [np.mean([v[k] for v in r]) for k in ["rrmse", "ap_all", "ap_core"]], 5
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["predict", "score"])
    p.add_argument("--out", type=Path, default=HERE)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    {"predict": predict, "score": score}[args.phase](args.out)
