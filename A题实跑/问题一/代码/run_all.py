"""Recreate the local contest results with a fresh capture cache."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    src = Path(__file__).resolve().parent
    data, out = args.data.resolve(), args.out.resolve()
    with tempfile.TemporaryDirectory() as cache:
        for name in ("evaluate", "select_phase", "template_check", "uncertainty", "evaluate_refinement"):
            subprocess.run(
                [sys.executable, src / (name + ".py"), data, out, "--cache", cache], check=True
            )
    subprocess.run([sys.executable, src / "figures.py", out], check=True)
    subprocess.run([sys.executable, src / "verify_outputs.py", data, out], check=True)
    subprocess.run([sys.executable, src / "refined_charts.py", out / "改进验证"], check=True)


if __name__ == "__main__":
    main()
