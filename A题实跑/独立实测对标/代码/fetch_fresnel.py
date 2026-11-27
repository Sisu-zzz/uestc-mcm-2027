"""Fetch selected Institut Fresnel data and weights from the authors' public ZIPs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import time
from urllib.parse import urlencode
from urllib.request import getproxies
import zipfile
import zlib

DEFAULT = Path.home() / 'Datasets/数学建模公开基准/SingleTX-EISP'
FILES = {
    'test': '1OQ8ttg6ALSo49xycsLx3tLgDvslgsyQn',
    'models': '1b6QHOsn7EUg-X01pTMkEX0brAg5ztIcG',
    'models3d': '1A_1-voijmRRpGIUAPt2aL4VxpuutS7w6',
    'legacy': '1m_76tn2uw8Sd8NZvGURp4lBDpLoMtdk0',
    'legacytest': '1Lqp7uqJ5Dix-6tAFecIHwV0d7dVHeIem',
}


class RemoteZip(io.RawIOBase):
    """Seekable read-only Google Drive file. The proxy may cache ranges by URL."""
    def __init__(self, key):
        self.key = key
        self.pos = self.size = 0
        self.range(0, 1)

    def range(self, offset, length):
        if length == 0:
            return b''
        end = offset + length - 1
        query = urlencode(dict(id=FILES[self.key], export='download', confirm='t',
                               range_start=offset, range_len=length))
        url = 'https://drive.usercontent.google.com/download?' + query
        for attempt in range(7):
            with tempfile.TemporaryDirectory() as folder:
                headers, body = (Path(folder) / name for name in ('headers', 'body'))
                cmd = ['curl', '--http1.1', '-fsSL', '--connect-timeout', '8', '--max-time', '70',
                       '-D', str(headers), '-o', str(body), '--range', f'{offset}-{end}']
                proxy = getproxies().get('https')
                if proxy:
                    cmd.extend(['--proxy', proxy])
                result = subprocess.run([*cmd, url], capture_output=True)
                header = headers.read_text(errors='replace') if headers.exists() else ''
                match = re.search(r'(?im)^content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)', header)
                if result.returncode == 0 and body.exists():
                    size = body.stat().st_size
                    if match and tuple(map(int, match.groups()[:2])) == (offset, end) and size == length:
                        self.size = int(match[3])
                        return body.read_bytes()
                    if not match and size > end:
                        with body.open('rb') as stream:
                            if stream.read(2) == b'PK':
                                self.size = size
                                stream.seek(offset)
                                return stream.read(length)
                error = result.stderr.decode(errors='replace')[:160] or 'unexpected HTTP range'
            time.sleep(min(4, attempt + 1))
        raise OSError(f'{self.key} range {offset}+{length}: {error}')

    def seek(self, offset, whence=os.SEEK_SET):
        position = {os.SEEK_SET: 0, os.SEEK_CUR: self.pos, os.SEEK_END: self.size}[whence] + offset
        if position < 0:
            raise OSError('Negative seek')
        self.pos = position
        return position

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def read(self, n=-1):
        available = max(0, self.size - self.pos)
        length = available if n < 0 else min(n, available)
        data = self.range(self.pos, length)
        self.pos += len(data)
        return data


def matches_crc(path, info):
    if not path.is_file() or path.stat().st_size != info.file_size:
        return False
    crc = 0
    with path.open('rb') as source:
        for block in iter(lambda: source.read(2**20), b''):
            crc = zlib.crc32(block, crc)
    return crc == info.CRC


def extract_one(remote, info, root):
    path = root / info.filename
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError('Archive path outside requested directory')
    if matches_crc(path, info):
        return
    header = remote.range(info.header_offset, 30)
    if header[:4] != b'PK\x03\x04':
        raise ValueError(f'Invalid local header for {info.filename}')
    name_length, extra_length = struct.unpack_from('<HH', header, 26)
    start = info.header_offset + 30 + name_length + extra_length
    chunk = (4 if info.compress_size > 50 * 2**20 else 1) * 2**20
    slices = [(start + i, min(chunk, info.compress_size - i))
              for i in range(0, info.compress_size, chunk)]
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise ValueError(f'Unsupported compression {info.compress_type}')
    decoder = zlib.decompressobj(-15) if info.compress_type == zipfile.ZIP_DEFLATED else None
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temp = Path(output.name)
    try:
        with ThreadPoolExecutor(4) as pool, temp.open('wb') as out:
            for payload in pool.map(lambda bounds: remote.range(*bounds), slices):
                out.write(decoder.decompress(payload) if decoder else payload)
            if decoder:
                out.write(decoder.flush())
        if not matches_crc(temp, info):
            raise ValueError(f'Size/CRC mismatch for {info.filename}')
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    print('verified', info.filename, info.file_size, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('key', choices=FILES)
    parser.add_argument('--extract', action='store_true')
    parser.add_argument('--root', type=Path, default=DEFAULT)
    args = parser.parse_args()
    remote = RemoteZip(args.key)
    weight_files = {'model/FTD/FTD_0.pth', 'model/FDI/FDI_0.pth'}
    with zipfile.ZipFile(remote) as archive:
        members = [i for i in archive.infolist() if not i.is_dir()
                   and not i.filename.startswith('__MACOSX')
                   and (re.search(r'(^|/)IF/|if(?:8|18)_', i.filename, re.I)
                        or i.filename in weight_files)]
    roots = {'test': args.root / 'data', 'legacy': args.root / 'legacy', 'legacytest': args.root / 'legacy'}
    print('size', remote.size, 'matched', len(members), flush=True)
    for member in members:
        print(member.filename, member.file_size, flush=True)
        if args.extract:
            extract_one(remote, member, roots.get(args.key, args.root))


if __name__ == '__main__':
    main()
