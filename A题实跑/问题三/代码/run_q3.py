"""Replay both 3D classroom scenes and all comparisons from the competition attachments."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from checks import (
    competing_paths,
    known_planes,
    omit_metal_blocks,
    synthetic,
    upstream_check,
    wall_metrics,
)
from draw_q3 import draw
from metal import point_tests
from rebuild import build
from walls import fit_planes


def evaluate(attach, model, out, work, baseline):
    walls = dict(np.load(out / "walls_primary.npz"))
    axes = [walls[k] for k in "xyz"]
    planes = fit_planes(work, out, axes, walls)
    (out / "wall_model.json").write_text(json.dumps(planes, indent=2))
    wall_metrics(out, work, planes)
    metal = dict(np.load(out / "metal_primary.npz"))
    axes = [metal[k] for k in "xyz"]
    coords = point_tests(work, out, axes, metal, baseline)
    (out / "metal_coordinates.json").write_text(json.dumps(coords, indent=2))
    competing_paths(work, out, coords)
    upstream_check(work, out, coords)
    omit_metal_blocks(work, out, coords)
    synthetic(work, out)
    known_planes(attach, model, out)
    draw(out)


if __name__ == "__main__":
    here = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser()
    p.add_argument("attachments", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--model",
        type=Path,
        default=here / "问题一/结果/改进验证/calibration_model.npz",
    )
    p.add_argument("--baseline", type=Path, default=here / "结果/metal_volume.npz")
    a = p.parse_args()
    with TemporaryDirectory(prefix="mcm-q3-") as temp:
        work = Path(temp)
        build(a.attachments, a.model, a.output, work)
        evaluate(a.attachments, a.model, a.output, work, a.baseline)
