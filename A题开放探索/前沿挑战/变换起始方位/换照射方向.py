"""Test the one-illumination mirror on new exact-grid illumination directions."""

import argparse
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import convolve
from 变换试验 import (
    HERE,
    BASE,
    CASES,
    REFERENCE,
    FrozenNetwork,
    Metrics,
    action,
    metric_tensor,
    original_frame,
    table,
)


def predict(out):
    torch.set_num_threads(2)
    for case, n in CASES.items():
        folder = BASE / "data/test/IF" / case
        x, y = (np.load(folder / f"{k}_dom.npy") for k in ("x", "y"))
        fields = (
            np.load(folder / "E_s_real.npy") + 1j * np.load(folder / "E_s_imag.npy")
        )[0]
        model = FrozenNetwork(8, 1, x, y)
        for j in range(n):
            if 4 * j % n or (n == 8 and j == 0):
                continue
            f = fields[:, j : j + 1]
            plain = model(f)
            mirrored = original_frame(model(f[::-1]), x, y, action(n, 0, -1))

            def restore(img):
                return original_frame(img, x, y, action(n, -j, 1))

            np.savez_compressed(
                out / f"换向_{case}_{j}.npz",
                official=restore(plain),
                smooth=restore(
                    convolve(
                        plain,
                        np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]]) / 8,
                        mode="constant",
                        cval=1.0,
                    )
                ),
                mirror=restore((plain + mirrored) / 2),
            )


def score(out):
    entries = []
    for case, n in CASES.items():
        gt = np.load(REFERENCE / "结果" / f"{case}_N{n}_maps.npz")["truth"]
        for fn in sorted(out.glob(f"换向_{case}_*.npz")):
            j = int(fn.stem.split("_")[-1])
            with np.load(fn) as imgs:
                if j == 0 and n == 8:
                    raise ValueError("Discovery illumination in confirmation")
                for key in imgs:
                    m = Metrics(gt.shape)
                    m.update(metric_tensor(imgs[key]), metric_tensor(gt))
                    entries.append(
                        dict(
                            case=case,
                            tx=j,
                            angle_deg=360 * j / n,
                            method=key,
                            **m.result(),
                        )
                    )
    table(out / "换向评分.csv", entries)
    for case in CASES:
        for key in ("official", "smooth", "mirror"):
            sel = [
                r["rrmse"] for r in entries if r["case"] == case and r["method"] == key
            ]
            print(case, key, round(np.mean(sel), 6), np.round(sel, 4).tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["predict", "score"])
    p.add_argument("--out", type=Path, default=HERE)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    {"predict": predict, "score": score}[a.phase](a.out)
