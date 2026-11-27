"""Check numerical repeatability of independent inference and analysis runs."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('first', type=Path)
    parser.add_argument('repeat', type=Path)
    args = parser.parse_args()
    root, other = args.first, args.repeat
    files = ['paired.csv', 'summary.csv', 'network_metrics.csv', 'calibration.csv',
             'convention.json', '实物对照.png', 'legacy_single.csv', 'legacy_summary.csv',
             'legacy_network_metrics.csv', '单发实物对照.png']
    checksums = {}
    for key in files:
        original = (root / key).read_bytes()
        if original != (other / key).read_bytes():
            raise AssertionError(key)
        checksums[key] = hashlib.sha256(original).hexdigest()
    count = 0
    maps = sorted(root.glob('*_maps.npz')) + sorted(root.glob('*_legacy_N1.npz'))
    batches = sorted(root.glob('官方推理/*/predictions/*.npz'))
    for path in maps + batches:
        with np.load(path) as a, np.load(other / path.relative_to(root)) as b:
            assert set(a.files) == set(b.files)
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key])
                count += 1
    report = dict(byte_identical=checksums, map_archives=len(maps),
                  prediction_batches=len(batches), identical_arrays=count)
    (root / 'replay.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(len(files), len(maps), len(batches), count)


if __name__ == '__main__':
    main()
