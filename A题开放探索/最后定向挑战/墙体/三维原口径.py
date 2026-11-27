"""Apply the frozen single-layer delay to the primary 3.1 volume and its original masks."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy import fft

import 墙层检验 as trial

HERE = Path(__file__).resolve().parent
Q3 = trial.MAIN / "问题三"
sys.path.insert(0, str(Q3 / "代码"))
from scene import CM, N, RX, TX_Z, UPS, X, Z, read_scene
from volume import make_maps

SPLITS = {"train": [0, 1], "holdout": [2], "all": [0, 1, 2]}
SCOPES = {
    "all": lambda x: np.ones(x.shape, dtype=bool),
    "left": lambda x: x <= 25,
    "middle": lambda x: (x >= 34) & (x <= 86),
    "right": lambda x: x >= 112,
}


def focus_primary(wave, tx, axes, n):
    """Main volume's width, aperture partition, operations and weights, with one added delay."""
    x, y, z = axes
    xx, yy, zz = x[:, None, None], y[None, :, None], z[None, None, :]
    shape = (3, 2, x.size, y.size, z.size)
    accum = np.zeros(shape, "c8")
    power = np.zeros(shape, "f4")
    weights = np.zeros_like(power)
    # Only soft is consumed. A fourth array fulfills the unused envelope branch of make_maps.
    # Group additions retain the antenna-then-station ordering used by the released reconstruction.
    tx_dist = []
    tx_correction = []
    for sx in tx:
        tx_dist.append(np.sqrt((xx - sx) ** 2 + yy**2 + (zz - TX_Z) ** 2))
        tx_correction.append(trial.extra(sx, TX_Z, xx, yy, zz, n) if n != 1 else 0.0)
    for k, i in enumerate(RX):
        height = TX_Z + Z[i]
        for j, sx in enumerate(tx):
            rx = sx + X[i]
            rr = np.sqrt((xx - rx) ** 2 + yy**2 + (zz - height) ** 2)
            correction = trial.extra(rx, height, xx, yy, zz, n) if n != 1 else 0.0
            d = (tx_dist[j] + rr + tx_correction[j] + correction) / CM
            q = d * UPS
            ind = q.astype("i4")
            f = (q - ind).astype("f4")
            w = np.exp(
                -0.5 * ((xx - sx - X[i] / 2) / (0.25 * np.maximum(yy, 18))) ** 2
            ).astype("f4")
            phase = (np.exp(-2j * np.pi * d) * w).astype("c8")
            s = wave[j, k]
            val = s[ind] + f * (s[ind + 1] - s[ind])
            g = (j % 3, int(i // 8 >= 4))
            accum[g] += val * phase
            power[g] += w * np.abs(val) ** 2
            weights[g] += w
    parts = (accum, power, weights, weights)
    return {name: make_maps(parts, folds)["soft"] for name, folds in SPLITS.items()}


def wall_masks(vol, axes, planes):
    x, y, z = axes
    masks = {}
    for wall, (b, a, c) in planes.items():
        d = abs(
            y[None, :, None]
            - (b + a * (x[:, None, None] - 60) + c * (z[None, None, :] - TX_Z))
        )
        for name, im in vol.items():
            target = np.max(np.where(d <= 7.5, im, 0.0), axis=1)
            base = np.nanpercentile(
                np.where((d >= 15) & (d <= 37.5), im, np.nan), 90, axis=1
            )
            masks[wall + "_" + name] = (target >= target.max() * 10 ** (-14 / 20)) & (
                target >= base * 10 ** (3 / 20)
            )
        masks[wall + "_agreement"] = masks[wall + "_train"] & masks[wall + "_holdout"]
    return masks


def compare(before, after, x, z_axis):
    records = []
    layers = []
    for key in before:
        b, a = before[key], after[key]
        for region, select in SCOPES.items():
            inside = select(x)
            old = b[inside]
            new = a[inside]
            records.append(
                dict(
                    mask=key,
                    region=region,
                    original=int(old.sum()),
                    corrected=int(new.sum()),
                    common=int((old & new).sum()),
                    added=int((new & ~old).sum()),
                    lost=int((old & ~new).sum()),
                )
            )
        if not key.endswith("agreement"):
            continue
        for k, z in enumerate(z_axis):
            center = SCOPES["middle"](x)

            def positions(mask):
                return " ".join(f"{v:g}" for v in x[mask])

            layers.append(
                dict(
                    wall=key.split("_")[0],
                    z_cm=z,
                    original_all=int(b[:, k].sum()),
                    corrected_all=int(a[:, k].sum()),
                    middle_original=positions(b[:, k] & center),
                    middle_corrected=positions(a[:, k] & center),
                    middle_added=positions(a[:, k] & ~b[:, k] & center),
                )
            )
    trial.write("三维正式支持计数.csv", records)
    trial.write("三维正式跨组逐高.csv", layers)


if __name__ == "__main__":
    with np.load(Q3 / "结果/walls_primary.npz") as data:
        AXES = tuple(data[key] for key in ("x", "y", "z"))
        released_vol = {name: data[name + "_soft"] for name in SPLITS}
    planes = json.loads((Q3 / "结果/wall_model.json").read_text())
    n = json.loads((HERE / "冻结折射率.json").read_text())["n"]
    (attachments,) = trial.ROOT.glob("竞赛题目/A*/附件")
    model = dict(np.load(trial.MAIN / "问题一/结果/改进验证/calibration_model.npz"))
    spec, tx, manifest = read_scene(attachments, model, "walls")
    wave = (fft.ifft(spec, n=N * UPS, axis=-1) * UPS).astype("c8")
    print("raw spectra", spec.shape, "volume", [len(t) for t in AXES], flush=True)
    base = focus_primary(wave, tx, AXES, 1)
    before = wall_masks(base, AXES, planes)
    with np.load(Q3 / "结果/wall_support.npz") as frozen:
        pixel_diff = {k: int((v != frozen[k]).sum()) for k, v in before.items()}
    relative = {
        k: float(
            np.linalg.norm((v - released_vol[k]).ravel().astype("f8"))
            / np.linalg.norm(released_vol[k].ravel().astype("f8"))
        )
        for k, v in base.items()
    }
    check = dict(
        raw_stations=len(tx),
        raw_receivers=spec.shape[1],
        raw_spectra_records=len(manifest),
        grid=[len(t) for t in AXES],
        planes=planes,
        n=n,
        soft_air_relative_l2=relative,
        released_mask_disagreements=pixel_diff,
    )
    (HERE / "三维原体复现.json").write_text(json.dumps(check, indent=2) + "\n")
    print("air check", check, flush=True)
    if max(pixel_diff.values()) != 0 or max(relative.values()) > 1e-5:
        raise ValueError("air replay differs from the frozen 3.1 surface")
    corrected = focus_primary(wave, tx, AXES, n)
    after = wall_masks(corrected, AXES, planes)
    compare(before, after, AXES[0], AXES[2])
    np.savez_compressed(
        HERE / "三维正式掩膜.npz",
        x=AXES[0],
        z=AXES[2],
        **{"air_" + k: v for k, v in before.items()},
        **{"layer_" + k: v for k, v in after.items()},
    )
    print("complete", flush=True)
