"""Range one unknown static plate or wall using an exported odd-group calibration."""

import argparse
import json
from pathlib import Path
import numpy as np
from capture import align_one, chirp_filter, subtract_templates, synchronized
from estimators import estimate
from refinement import register_packets, corrected_range


def predict(folder, material, model_path):
    counters, signals, dropped = synchronized(folder)
    with np.load(model_path) as d:
        filt = chirp_filter(1)
        registered = np.stack(
            [
                align_one(signal, filt, d["anchor"], d["registration_centers"].reshape(8, 8))
                for signal in signals
            ]
        )
        upgraded = "fractional_reference" in d.files
        if upgraded:
            registered, _ = register_packets(registered, d["fractional_reference"])
        clean, _ = subtract_templates(registered, d["empty_templates"], "gated")
        model = (
            d["offset_samples"],
            d["response"],
            d["window_equalizer"],
            {m: d[m + "_template"] for m in ("wall", "plate")},
        )
        trace = clean.mean(axis=0)
        pred = estimate(trace, material, model)
        distance = (
            corrected_range(trace, material, model, d["aperture_coeff"], d[material + "_span"])
            if upgraded
            else pred["qips_phase"]
        )
    return dict(
        distance_cm=distance,
        joint_check_cm=pred["carrier"],
        common_packets=len(counters),
        unmatched_row_records=dropped,
    )


def default_model():
    results = Path(__file__).resolve().parents[1] / "结果"
    updated = results / "改进验证" / "calibration_model.npz"
    return updated if updated.is_file() else results / "calibration_model.npz"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, help="one folder with eight binary row files")
    p.add_argument("--material", choices=["wall", "plate"], required=True)
    p.add_argument("--model", type=Path, default=default_model())
    args = p.parse_args()
    print(json.dumps(predict(args.folder, args.material, args.model), indent=2))
