"""Equal-size aperture check in global coordinates, with two separately ranked search domains."""

from itertools import combinations
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "A题实跑/问题三/代码"))
from metal import PointModel
from scene import read_scene, remove_stationary
from volume import focus, make_maps

SEGMENTS = {
    "left13": np.arange(13),
    "right13": np.arange(14, 27),
    "left9": np.arange(9),
    "middle9": np.arange(9, 18),
    "right9": np.arange(18, 27),
    "interlace1": np.arange(0, 27, 3),
    "interlace2": np.arange(1, 27, 3),
    "interlace3": np.arange(2, 27, 3),
}
GROUPS = {
    "halves13": ["left13", "right13"],
    "continuous9": ["left9", "middle9", "right9"],
    "interlaced9": ["interlace1", "interlace2", "interlace3"],
}
TARGETS = {"spade": ("near", 79), "column": ("middle", 146)}
DOMAINS = ("official", "extended")


def write(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def nms(volume, axes):
    xx, yy, zz = axes
    pref = volume.max(axis=2)
    maxima = np.argwhere(pref == maximum_filter(pref, size=7))
    candidates = sorted(maxima, key=lambda ij: -float(pref[tuple(ij)]))
    seeds = []
    for i, j in candidates:
        xy = np.array([xx[i], yy[j]])
        if any(np.linalg.norm(xy - p[:2]) < 25 for _, p in seeds):
            continue
        k = np.argmax(volume[i, j])
        seeds.append((float(pref[i, j]), np.array([*xy, zz[k]])))
        if len(seeds) == 8:
            break
    return seeds


def refine(seed, point_model, count, xmin, xmax):
    directions = np.array([0.65, 0.65, 0.75])
    low = np.maximum(seed - [4, 4, 6], [xmin, 0, 20])
    high = np.minimum(seed + [4, 4, 6], [xmax, 250, 80])
    ids = np.arange(count)
    result = minimize(
        lambda q: -point_model.weighted(q, ids),
        seed,
        method="Nelder-Mead",
        bounds=list(zip(low, high)),
        options={
            "initial_simplex": np.vstack([seed, seed + np.diag(directions)]),
            "xatol": 0.015,
            "fatol": 0.001,
            "maxiter": 180,
        },
    )
    return result.x


def rebuild():
    with np.load(ROOT / "A题实跑/问题一/结果/改进验证/calibration_model.npz") as model:
        raw, tx, _ = read_scene(
            next((ROOT / "竞赛题目").glob("A*/附件")), dict(model), "metal"
        )
    rows = []
    for group, ids in SEGMENTS.items():
        assert np.array_equal(tx[ids], 5 * ids)
        origin = tx[ids[0]]
        xx = np.arange(origin - 130, origin + 130.1, 2.5)
        spec = remove_stationary(raw[ids], np.arange(len(ids)))
        axes, parts = focus(spec, tx[ids], 0.8, axes_x=xx)
        maps = make_maps(parts, [0, 1, 2])
        del parts
        point_model = PointModel(spec, tx[ids])
        refined = {}
        for domain in DOMAINS:
            mask = (
                (xx >= 0) & (xx <= 130)
                if domain == "official"
                else np.ones(len(xx), bool)
            )
            x = xx[mask]
            for method in ("soft", "das"):
                seeds = nms(maps[method][mask], (x, *axes[1:]))
                for rank, (a, p) in enumerate(seeds, 1):
                    key = (domain, *p)
                    if key not in refined:
                        refined[key] = refine(
                            p, point_model, len(ids), x.min(), x.max()
                        )
                    loc = refined[key]
                    rows.append(
                        dict(
                            group=group,
                            domain=domain,
                            method=method,
                            n=len(ids),
                            x_first=tx[ids[0]],
                            x_last=tx[ids[-1]],
                            step_cm=tx[ids[1]] - tx[ids[0]],
                            rank=rank,
                            x_grid=p[0],
                            y_grid=p[1],
                            z_grid=p[2],
                            x=loc[0],
                            y=loc[1],
                            z=loc[2],
                            strength=a,
                            relative_db=20 * np.log10(a / seeds[0][0]),
                        )
                    )
        print(group, flush=True)
    write("双域全图峰.csv", rows)
    return rows


def score(rows):
    coords = json.loads(
        (ROOT / "A题实跑/问题三/结果/metal_coordinates.json").read_text()
    )
    matches = []
    score = {}
    for name in SEGMENTS:
        for domain in DOMAINS:
            for method in ("soft", "das"):
                for label, (alias, depth) in TARGETS.items():
                    subset = [
                        r
                        for r in rows
                        if (r["group"], r["domain"], r["method"])
                        == (name, domain, method)
                    ]
                    candidates = [r for r in subset if abs(r["y_grid"] - depth) <= 15]
                    best = (
                        min(candidates, key=lambda r: r["rank"]) if candidates else None
                    )
                    rank = best["rank"] if best else None
                    point = (
                        np.array([best[k] for k in ("x", "y", "z")]) if best else None
                    )
                    offset = (
                        float(np.linalg.norm(point[:2] - coords[alias]["all"][:2]))
                        if best
                        else None
                    )
                    top3 = best is not None and rank <= 3
                    matches.append(
                        dict(
                            group=name,
                            domain=domain,
                            method=method,
                            target=label,
                            best_depth_rank_in_top8=rank,
                            within_top3=int(top3),
                            x=point[0] if best else None,
                            y=point[1] if best else None,
                            z=point[2] if best else None,
                            xy_offset_full_cm=offset,
                            within_20cm_xy=(int(offset <= 20) if best else None),
                        )
                    )
                    if top3:
                        score[name, domain, method, label] = (rank, point)
    write("目标归属与排名.csv", matches)
    summaries = []
    pairwise = []
    for layout, windows in GROUPS.items():
        for domain in DOMAINS:
            for method in ("soft", "das"):
                for label in TARGETS:
                    detections = {
                        name: score[name, domain, method, label]
                        for name in windows
                        if (name, domain, method, label) in score
                    }
                    distances = []
                    for a, b in combinations(windows, 2):
                        result = dict(
                            layout=layout,
                            domain=domain,
                            method=method,
                            target=label,
                            first=a,
                            second=b,
                            left_rank=detections.get(a, (None,))[0],
                            right_rank=detections.get(b, (None,))[0],
                            dx=None,
                            dy=None,
                            dz=None,
                            distance_cm=None,
                        )
                        if a in detections and b in detections:
                            diff = detections[a][1] - detections[b][1]
                            d = float(np.linalg.norm(diff))
                            result.update(
                                dx=diff[0], dy=diff[1], dz=diff[2], distance_cm=d
                            )
                            distances.append(d)
                        pairwise.append(result)
                    complete = len(detections) == len(windows)
                    summaries.append(
                        dict(
                            layout=layout,
                            domain=domain,
                            method=method,
                            target=label,
                            hits=len(detections),
                            total=len(windows),
                            ranks="/".join(
                                str(detections[n][0]) if n in detections else "—"
                                for n in windows
                            ),
                            z_range_cm=np.ptp([p[2] for _, p in detections.values()])
                            if complete
                            else None,
                            max_pair_3d_cm=max(distances) if complete else None,
                        )
                    )
    write("等站数汇总.csv", summaries)
    write("逐段坐标差.csv", pairwise)
    legacy = list(csv.DictReader((ROOT / "A题开放探索/分视角检验/视角差.csv").open()))
    checks = []
    for r in pairwise:
        if r["layout"] != "halves13" or r["domain"] != "extended":
            continue
        old = next(
            q
            for q in legacy
            if q["left"] == "left13"
            and q["right"] == "right13"
            and q["method"] == r["method"]
            and q["candidate"] == r["target"]
        )
        row = dict(
            method=r["method"],
            target=r["target"],
            left_rank=r["left_rank"],
            right_rank=r["right_rank"],
        )
        assert [int(old[k]) for k in ("left_rank", "right_rank")] == [
            r["left_rank"],
            r["right_rank"],
        ]
        for key, old_key in [
            ("dx", "dx_residual_cm"),
            ("dy", "dy_cm"),
            ("dz", "dz_cm"),
            ("distance_cm", "closure_cm"),
        ]:
            row.update(
                {
                    key: r[key],
                    key + "_difference_from_parent": r[key] - float(old[old_key]),
                }
            )
        checks.append(row)
    write("左右十三站独立比对.csv", checks)


if __name__ == "__main__":
    score(rebuild())
