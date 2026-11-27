"""Keep network priors fixed while changing only the alignment of the synthetic measurements."""

import gc
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation
from 物理修正 import (
    BASE,
    HERE,
    Forward,
    Objective,
    load_matrices,
    optimize_prior,
    write,
)


def rrmse(x, y):
    return np.sqrt(np.mean(((x - y) / y) ** 2))


def priors(d, case, nt, scratch):
    source = BASE / "SingleTX-EISP-772d6eb81269353d7396c85fefa8c0a6d5091477"
    folder = scratch / f"inputs{nt}"
    folder.mkdir()
    for k in ("E_s_real", "E_s_imag", "epsilon_gt", "x_dom", "y_dom"):
        np.save(
            folder / f"{k}.npy", d[k][8:11] if k not in ("x_dom", "y_dom") else d[k]
        )
    out = scratch / f"predictions{nt}"
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(source / "test.py"),
            "--config",
            str(source / f"config/IF_{case}_noise00_N{nt}.yaml"),
            "--test-data",
            str(folder),
            "--checkpoint",
            str(BASE / f"runs/if{nt}_noise00_N{nt}/last.pt"),
            "--device",
            "cpu",
            "--output",
            str(out),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    imgs = {}
    for file in sorted((out / "predictions").glob("*.npz")):
        with np.load(file) as batch:
            for idx, arr in zip(batch["object_index"], batch["eps_pred"]):
                imgs[int(idx) + 8] = arr.reshape((64, 64), order="F")
    assert set(imgs) == {8, 9, 10}
    return imgs


def shift_x(truth, x_grid):
    axis = int(np.argmax([np.max(abs(np.diff(x_grid, axis=i))) for i in (0, 1)]))
    step = np.mean(np.diff(x_grid, axis=axis))
    direction = int(np.sign(step))
    out = np.roll(truth, direction, axis=axis)
    edge = [slice(None), slice(None)]
    edge[axis] = 0 if direction > 0 else -1
    out[tuple(edge)] = 1.0
    assert np.allclose(np.sum(out), np.sum(truth))
    return out, 1000 * abs(step)


def main():
    rows = []
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        for case, nt in (("FDE", 8), ("FTD", 18)):
            data, q = load_matrices(case)
            with np.load(BASE / f"calibration/train{nt}_first16.npz") as d:
                guesses = priors(d, case, nt, Path(tmp))
                for k, initial in guesses.items():
                    nominal = d["epsilon_gt"][k].astype(float)
                    recorded = d["E_s_real"][k] + 1j * d["E_s_imag"][k]
                    displaced, shift = shift_x(nominal, d["x_dom"])
                    simulated = displaced.ravel(order="F") - 1
                    s_ids = np.flatnonzero(abs(simulated) > 1e-10)
                    changed = Forward(data, q, s_ids).solve(simulated[s_ids])[0]
                    chi = np.maximum(0, initial.astype(float) - 1.0)
                    support = binary_dilation(chi > 0.1, iterations=1)
                    ids = np.flatnonzero(support.ravel(order="F"))
                    anchor = chi.ravel(order="F")[ids]
                    fw = Forward(data, q, ids)
                    for variant, obs, physical in [
                        ("matched", recorded, nominal),
                        ("one_cell_x_shift", changed, displaced),
                    ]:
                        obj = Objective(fw, obs, anchor, support, "F")
                        steps, best, imp, adopt = optimize_prior(
                            obj, anchor, variant, []
                        )
                        flat = np.ones(4096, float)
                        flat[ids] += steps[best][0]
                        selected = (
                            flat.reshape((64, 64), order="F") if adopt else initial
                        )
                        rows.append(
                            dict(
                                angles=nt,
                                synthetic_index=k,
                                condition=variant,
                                step_mm=shift,
                                chosen_step=best,
                                adopt=int(adopt),
                                relative_hold_gain=imp,
                                initial_nominal_rrmse=rrmse(initial, nominal),
                                selected_nominal_rrmse=rrmse(selected, nominal),
                                initial_physical_rrmse=rrmse(initial, physical),
                                selected_physical_rrmse=rrmse(selected, physical),
                            )
                        )
                    print(nt, k, flush=True)
            del data, fw, obj
            gc.collect()
    write("合成失配逐件.csv", rows)


if __name__ == "__main__":
    main()
