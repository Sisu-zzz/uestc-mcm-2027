"""Run the unmodified authors' test script with the matching released weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from fetch_fresnel import DEFAULT

COMMIT = '772d6eb81269353d7396c85fefa8c0a6d5091477'
CASES = {'FDE': 8, 'FDI': 8, 'FTD': 18}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=DEFAULT)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = args.root / f'SingleTX-EISP-{COMMIT}'
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, OMP_NUM_THREADS='4', VECLIB_MAXIMUM_THREADS='4')
    records = []
    for case, available in CASES.items():
        for count in (1, available):
            name = f'{case}_N{count}'
            weights = args.root / 'runs' / f'if{available}_noise00_N{count}' / 'last.pt'
            config = source / 'config' / f'IF_{case}_noise00_N{count}.yaml'
            record = dict(case=case, count=count, weights=weights.parent.name)
            records.append(record)
            if not weights.is_file():
                record['status'] = 'missing published checkpoint'
                continue
            run = out / name
            command = [sys.executable, str(source / 'test.py'), '--config', str(config),
                       '--test-data', str(args.root / 'data/test/IF' / case),
                       '--checkpoint', str(weights), '--device', 'cpu', '--output', str(run)]
            record['sha256'] = hashlib.sha256(weights.read_bytes()).hexdigest()
            start = time.perf_counter()
            with (out / (name + '.log')).open('w') as log:
                subprocess.run(command, cwd=source, env=environment, check=True,
                               stdout=log, stderr=subprocess.STDOUT)
            record.update(status='ok', elapsed_seconds=time.perf_counter() - start)
    (out / 'runs.json').write_text(json.dumps(records, indent=2) + '\n')


if __name__ == '__main__':
    main()
