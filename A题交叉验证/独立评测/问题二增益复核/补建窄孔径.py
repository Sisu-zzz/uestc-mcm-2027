"""Replay only the row-2 held-out scans at the published narrow aperture."""

import argparse
import csv
import io
import json
import sys
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from 复算 import score_contrast


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RELEASE = ROOT / "A题实跑" / "问题二实测与复现.zip"
MODEL = "问题一/结果/改进验证/calibration_model.npz"


def replay(workdir, scans, folder, row_number, width, beam, model):
    sys.path.insert(0, str(workdir / "问题二/代码"))
    import profiles

    receiver = profiles.ReceiverRow(model, row_number)
    station_indices = np.array([int(scan["scan"]) - 1 for scan in scans])
    positions = profiles.TX_X[station_indices]
    np.testing.assert_array_equal(positions, [float(scan["x_cm"]) for scan in scans])
    signals = []
    packet_count = 0
    for scan in scans:
        path = folder / f'{scan["timestamp"]}_16000_{row_number - 1}.dat'
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != scan["sha256"]:
                raise ValueError(f"DAT checksum mismatch: {path}")
        packets = receiver.load(path)
        if len(packets) != int(scan["packets"]):
            raise ValueError(f"Packet count mismatch: {path}")
        packet_count += len(packets)
        signals.append(packets.mean(axis=0))
    spectra = receiver.spectra(np.stack(signals), "reference")

    # The release iterates its global station coordinates. Substitute only the verified holdout positions.
    with patch.object(profiles, "TX_X", positions):
        parts = profiles.focus_parts(spectra, receiver.ant, angular_width=width)
    indices = np.arange(len(scans))
    das = profiles.image(parts, indices, "das")
    final = profiles.image(parts, indices, beam)
    return profiles.GRID_X, profiles.GRID_Y, das, final, packet_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="path for the narrow-aperture NPZ")
    args = parser.parse_args()
    plan = json.loads((HERE / "评分约定.json").read_text(encoding="utf-8"))
    row_number = plan["receiver_row"]
    release_bytes = RELEASE.read_bytes()
    if sha256(release_bytes).hexdigest() != plan["release_sha256"]:
        raise ValueError("The source archive does not match the frozen release")
    folders = list(ROOT.glob("竞赛题目/A 题*/附件/附件3*/墙体"))
    if len(folders) != 1:
        raise ValueError("Expected exactly one attachment directory for the raw wall scans")

    with ZipFile(io.BytesIO(release_bytes)) as release, TemporaryDirectory(prefix="q2_replay_") as tmp:
        workdir = Path(tmp)
        for name in ("问题二/代码/profiles.py", "问题一/代码/capture.py"):
            release.extract(name, workdir)
        summary = json.loads(release.read("问题二/结果/summary.json"))
        width, beam = summary["angular_width"], summary["beam_choice"]
        if width != 0.25 or beam != "soft_cf":
            raise ValueError("Unexpected aperture or coherence mode")
        inventory = csv.DictReader(
            io.StringIO(release.read("问题二/结果/inputs.csv").decode("utf-8-sig"))
        )
        row_scans = {int(scan["scan"]): scan for scan in inventory if int(scan["row"]) == row_number}
        scans = [row_scans[j] for j in plan["held_out_stations"]]

        model_bytes = release.read(MODEL)
        if sha256(model_bytes).hexdigest() != summary["q1_model_sha256"]:
            raise ValueError("Calibration model checksum mismatch")
        with np.load(io.BytesIO(model_bytes)) as source:
            model = dict(source)
        x, y, das, final, packets = replay(workdir, scans, folders[0], row_number, width, beam, model)
        with np.load(io.BytesIO(release.read("问题二/结果/sections.npz"))) as sections:
            np.testing.assert_array_equal(x, sections["x"])
            np.testing.assert_array_equal(y, sections["y"])
            gain = sections["gain"][None, :]
            narrow_gain = das * gain
            final_gain = final * gain
            published_final = sections["holdout_after"]
            np.testing.assert_allclose(final_gain, published_final, rtol=1e-7, atol=1e-12)
    difference = abs(final_gain - published_final)

    gate = plan["contrast"]
    score, rear, rival = score_contrast(
        narrow_gain.mean(axis=0, dtype=np.float64), y, summary["rear"]["y_at_60_cm"],
        gate["baseline_wall_halfwidth_cm"], gate["baseline_rival_exclusion_cm"], gate["rival_depth_range_cm"],
    )
    np.savez_compressed(args.output, x=x, y=y, station_ids=plan["held_out_stations"],
                        angular_width=width, holdout_narrow_gain=narrow_gain)
    print(f"Verified {len(scans)} DAT files and {packets} packets")
    print(f"Narrow DAS + fitted gain: {score:.9f} dB, rear/rival {rear:g}/{rival:g} cm")
    print(f"Final matrix: {np.count_nonzero(difference)}/{difference.size} differing pixels,"
          f" max absolute difference {difference.max():.12g}")


if __name__ == "__main__":
    main()
