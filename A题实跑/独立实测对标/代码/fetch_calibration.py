"""Read 16 independent synthetic calibration objects from official split ZIP members."""
import io
import json
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from fetch_fresnel import DEFAULT, FILES, RemoteZip

INDEX = json.loads(Path(__file__).with_name('train_archive_index.json').read_text())


def read_prefix(name):
    entry = INDEX['entries'][name]
    disk, offset = divmod(entry['offset'], INDEX['partsize'])
    key = f'train{disk}'
    FILES[key] = INDEX['parts'][disk]
    remote = RemoteZip(key)
    length = min(550000, entry['compressed'] + 500)
    assert offset + length <= remote.size
    block = remote.range(offset, length)
    assert block.startswith(b'PK\x03\x04')
    filename_len, extra_len = struct.unpack_from('<HH', block, 26)
    assert block[30:30 + filename_len].decode() == name
    start = 30 + filename_len + extra_len
    stream = zlib.decompressobj(-15)
    prefix = stream.decompress(block[start:start + entry['compressed']], 600000)
    reader = io.BytesIO(prefix)
    assert np.lib.format.read_magic(reader) == (1, 0)
    shape, fortran, dtype = np.lib.format.read_array_header_1_0(reader)
    assert not fortran
    target_shape = (16, *shape[1:]) if len(shape) == 3 else shape
    arr = np.frombuffer(prefix, dtype=dtype, count=int(np.prod(target_shape)),
                        offset=reader.tell()).reshape(target_shape)
    return Path(name).stem, arr


def main():
    out = DEFAULT / 'calibration'
    out.mkdir(exist_ok=True)
    for count in [8, 18]:
        prefix = f'train/if_inc{count}/'
        with ThreadPoolExecutor(3) as pool:
            arrays = dict(pool.map(read_prefix, [s for s in INDEX['entries'] if s.startswith(prefix)]))
        np.savez_compressed(out / f'train{count}_first16.npz', **arrays)
        print(count, [(k, v.shape) for k, v in arrays.items()], flush=True)


if __name__ == '__main__':
    main()
