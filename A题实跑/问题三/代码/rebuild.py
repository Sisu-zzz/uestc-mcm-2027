"""Build the fixed-scene volumes from the original contest attachments."""

import argparse
from pathlib import Path

import numpy as np
from scene import read_scene, remove_stationary, split_ids, write
from volume import focus, partitions


def build(root, model_path, out, work):
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    model = dict(np.load(model_path))
    inventory = []
    for scene in ("walls", "metal"):
        raw, tx, rows = read_scene(root, model, scene)
        inventory.extend(rows)
        train, _ = split_ids(len(tx))
        spec = remove_stationary(raw, train) if scene == "metal" else raw
        np.savez(work / (scene + "_spectra.npz"), spec=spec, raw=raw, tx=tx)
        options = [("primary", 0.25 if scene == "walls" else 0.8, spec)]
        options.append(
            ("broad", 0.8, spec)
            if scene == "walls"
            else ("no_stationary_subtraction", 0.8, raw)
        )
        for label, width, v in options:
            print(scene, label, "focusing", flush=True)
            axes, parts = focus(v, tx, width)
            groups = partitions(parts)
            data = dict(zip(("x", "y", "z"), axes))
            for name, maps in groups.items():
                for method, im in maps.items():
                    if label == "primary" or name in ("all", "train", "holdout"):
                        data[name + "_" + method] = im
            np.savez_compressed(
                (out if label == "primary" else work) / (scene + "_" + label + ".npz"),
                **data,
            )
            del parts, groups, data
    write(out / "input_manifest.csv", inventory)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ["attachments", "model", "out", "work"]:
        p.add_argument(key, type=Path)
    a = p.parse_args()
    build(a.attachments, a.model, a.out, a.work)
