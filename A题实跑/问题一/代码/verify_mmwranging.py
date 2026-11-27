"""Run the pinned authors' example on each published reflector, then export its computed errors."""

import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REVISION = "1c969d467d73bce131b71bc155b8f0e8a7a41fa0"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkout", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    repo, out = args.checkout.resolve(), args.output.resolve()
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip() != REVISION:
        raise ValueError("Please check out the pinned upstream revision")
    src = (repo / "examples/ranging.py").read_text()
    sys.path.insert(0, str(repo))
    os.chdir(repo / "examples")
    out.mkdir(exist_ok=True, parents=True)
    with (out / "external_mmwranging.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["mode", "diameter_mm", "position_id", "estimated_m", "relative_error_um", "repeat_std_nm"]
        )
        for diameter in (20, 30, 40, 50):
            for phase in (True, False):
                code = src.replace("target_diameter = 20 ", f"target_diameter = {diameter} ")
                if not phase:
                    code = code.replace("use_phase=True,", "use_phase=False,")
                ctx = {"__name__": "__main__"}
                exec(compile(code, "upstream/examples/ranging.py", "exec"), ctx)
                w.writerows(
                    ("phase" if phase else "envelope", diameter, i, r, e * 1e6, s * 1e9)
                    for i, (r, e, s) in enumerate(
                        zip(ctx["mean_dist"], ctx["error"], ctx["random_error"])
                    )
                )
                e = ctx["error"] * 1e6
                print(phase, diameter, len(e), np.mean(abs(e)), np.max(abs(e)), flush=True)
                plt.close("all")
                ctx.clear()


if __name__ == "__main__":
    main()
