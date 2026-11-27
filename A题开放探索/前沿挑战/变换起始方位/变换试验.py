"""Re-index a Fresnel circular array under exact square-grid symmetries."""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import convolve

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
BASE = Path.home() / "Datasets/数学建模公开基准/SingleTX-EISP"
AUTHOR = BASE / "SingleTX-EISP-772d6eb81269353d7396c85fefa8c0a6d5091477"
REFERENCE = PROJECT / "A题实跑/独立实测对标"
sys.path.insert(0, str(AUTHOR))
from engine import load_weights, read_checkpoint
from model import NeRF, encode_coordinates
from metrics import Metrics

CASES = {"FDE": 8, "FDI": 8, "FTD": 18}


def action(available, shift, sense):
    angle = 2 * np.pi * shift / available
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -sense * s], [s, sense * c]])


def reindex(field, shift, sense):
    n = field.shape[-1]
    old = (sense * (np.arange(n) - shift)) % n
    return field[::sense, :][:, old]


def original_frame(image, x, y, mat):
    mapped = mat @ np.stack([x.ravel(), y.ravel()])
    ix = np.rint((mapped[0] - x[0, 0]) / (x[0, 1] - x[0, 0])).astype(int)
    iy = np.rint((mapped[1] - y[0, 0]) / (y[1, 0] - y[0, 0])).astype(int)
    np.testing.assert_allclose([x[iy, ix], y[iy, ix]], mapped, atol=2e-8)
    return image[iy, ix].reshape(x.shape)


def point_fields(available, point):
    angles = np.arange(available) * 2 * np.pi / available
    theta = np.deg2rad(np.arange(60, 301))[:, None] + angles
    rx = 1.67 * np.stack([np.cos(theta), np.sin(theta)], axis=-1)
    tx = 1.67 * np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    length = np.linalg.norm(rx - point, axis=-1) + np.linalg.norm(tx - point, axis=-1)
    return np.exp(1j * 103 * length)


def assert_geometry(available, shift, sense, x, y):
    point = np.array([0.032, -0.017])
    mat = action(available, shift, sense)
    a = reindex(point_fields(available, point), shift, sense)
    np.testing.assert_allclose(a, point_fields(available, mat @ point), atol=2e-12)
    before = x + 3 * y
    inv = mat.T @ np.stack([x.ravel(), y.ravel()])
    after = (inv[0] + 3 * inv[1]).reshape(x.shape)
    np.testing.assert_allclose(original_frame(after, x, y, mat), before, atol=2e-8)


class FrozenNetwork:
    def __init__(self, available, count, x, y):
        weights = BASE / "runs" / f"if{available}_noise00_N{count}" / "last.pt"
        payload = read_checkpoint(weights)
        self.conf = payload["config"]
        self.net = NeRF(**payload["model_spec"]).eval()
        load_weights(self.net, payload)
        coords = np.stack((x.ravel(order="F"), y.ravel(order="F")), axis=-1)
        self.code = encode_coordinates(
            torch.tensor(coords, dtype=torch.float32), self.conf["encoding_levels"]
        )
        self.shape = x.shape

    @torch.inference_mode()
    def __call__(self, field):
        ordered = np.concatenate((field.real, field.imag), axis=0).T.flatten()
        values = (
            torch.tensor(ordered, dtype=torch.float32) * self.conf["measurement_scale"]
        )
        features = torch.cat((values.expand(len(self.code), -1), self.code), dim=1)
        out = self.net(features)[:, 0]
        if (
            self.conf["output_lower"] is not None
            or self.conf["output_upper"] is not None
        ):
            out = out.clamp(
                min=self.conf["output_lower"], max=self.conf["output_upper"]
            )
        return out.numpy().reshape(self.shape, order="F")


def predict(out):
    torch.set_num_threads(2)
    runtimes = []
    for case, available in CASES.items():
        folder = BASE / "data/test/IF" / case

        def load(key):
            return np.load(folder / f"{key}.npy")

        x, y = load("x_dom"), load("y_dom")
        fields = (load("E_s_real") + 1j * load("E_s_imag"))[0]
        for count in [available, 1]:
            if not (
                BASE / "runs" / f"if{available}_noise00_N{count}" / "last.pt"
            ).exists():
                continue
            network = FrozenNetwork(available, count, x, y)
            shifts = [k for k in range(count) if (4 * k) % available == 0]
            maps = {}
            for sense in [1, -1]:
                for k in shifts:
                    assert_geometry(available, k, sense, x, y)
                    field = reindex(fields, k, sense)[:, :count]
                    start = time.perf_counter()
                    image = network(field)
                    runtimes.append(
                        dict(
                            case=case,
                            count=count,
                            shift=k,
                            sense=sense,
                            seconds=time.perf_counter() - start,
                        )
                    )
                    maps[f"s{sense}_k{k}"] = original_frame(
                        image, x, y, action(available, k, sense)
                    )
            np.savez_compressed(out / f"{case}_{count}.npz", **maps)
    table(out / "推理耗时.csv", runtimes)


def metric_tensor(image):
    return torch.tensor(image.flatten(order="F").copy())[None].float()


def table(file, rows):
    with file.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def score(out):
    sys.path.insert(0, str(REFERENCE / "代码"))
    from compare import evaluate

    rows = []
    for case, available in CASES.items():
        for count in [available, 1]:
            file = out / f"{case}_{count}.npz"
            if not file.exists():
                continue
            with (
                np.load(file) as maps,
                np.load(REFERENCE / "结果" / f"{case}_N{count}_maps.npz") as truth,
            ):
                base = maps["s1_k0"]
                np.testing.assert_allclose(base, truth["network"], atol=3e-5, rtol=2e-5)
                smooth = convolve(
                    base,
                    np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]]) / 8,
                    mode="constant",
                    cval=1.0,
                )
                rotations = [maps[s] for s in maps.files if s.startswith("s1_")]
                variants = {
                    "official": base,
                    "smooth": smooth,
                    "rotation": np.mean(rotations, axis=0),
                    "mirror": (base + maps["s-1_k0"]) / 2,
                    "group": np.mean([maps[s] for s in maps.files], axis=0),
                }
                gt = truth["truth"]

                for method, img in variants.items():
                    m = Metrics(gt.shape)
                    m.update(metric_tensor(img), metric_tensor(gt))
                    values = evaluate(img, gt, truth["x"], truth["y"])
                    rows.append(
                        dict(
                            case=case,
                            count=count,
                            regime="multi" if count > 1 else "single",
                            method=method,
                            **m.result(),
                            ap_all=values["ap_all"],
                            ap_core=values["ap_core"],
                        )
                    )
    table(out / "逐件评分.csv", rows)
    summary = []
    for regime in ["multi", "single"]:
        for method in ("official", "smooth", "mirror", "rotation", "group"):
            sel = [r for r in rows if r["regime"] == regime and r["method"] == method]
            summary.append(
                dict(
                    regime=regime,
                    method=method,
                    n=len(sel),
                    **{
                        k: np.mean([r[k] for r in sel])
                        for k in ("rrmse", "ssim", "psnr", "iou", "ap_all", "ap_core")
                    },
                )
            )
    table(out / "平均评分.csv", summary)
    for r in summary:
        print(
            r["regime"],
            r["method"],
            *(round(r[k], 5) for k in ("rrmse", "ssim", "ap_all")),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["predict", "score"])
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    {"predict": predict, "score": score}[args.phase](args.out)
