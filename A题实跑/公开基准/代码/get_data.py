"""Download pinned public inputs and verify the authors' git object IDs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1
import json
from pathlib import Path
import time
from urllib.request import urlopen

DEFAULT = Path.home() / "Datasets/数学建模公开基准"
MANIFEST = Path(__file__).with_name("sources.json")


def fetch(record, root):
    p = root / record["dataset"] / record["path"]

    def valid(b):
        return (
            sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest()
            == record["blob_sha1"]
        )

    if p.exists() and valid(p.read_bytes()):
        return
    url = "https://raw.githubusercontent.com/{repo}/{commit}/{path}".format(**record)
    for trial in range(3):
        try:
            with urlopen(url, timeout=45) as f:
                b = f.read()
            if not valid(b):
                raise ValueError("checksum " + str(p))
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b)
            return
        except OSError:
            if trial == 2:
                raise
            time.sleep(1 + trial)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DEFAULT)
    root = p.parse_args().data
    records = json.loads(MANIFEST.read_text())
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda r: fetch(r, root), records))
    print("verified", len(records), "files")
