"""检验空场组之间是否共享完全相同的原始采样负载，并冻结本次输入。"""
import hashlib
import json
import struct
from collections import Counter, defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
(RAW,) = (ROOT / "竞赛题目").glob("A*/附件/附件2-测距数据")
HEADER = struct.Struct("<IIIfIII")


def main():
    counts = Counter()
    files = defaultdict(set)
    packets = defaultdict(set)
    fingerprint = hashlib.sha256()
    for path in sorted(RAW.glob("*/*/*.dat")):
        blob = path.read_bytes()
        rel = path.relative_to(RAW)
        digest = hashlib.sha256(blob).hexdigest()
        fingerprint.update((rel.as_posix() + "\t" + digest + "\n").encode())
        counts["range_dat_files"] += 1
        if rel.parts[0] != "空场数据":
            continue
        files[digest].add(rel.parts[1])
        counts["empty_files"] += 1
        start = 0
        while start < len(blob):
            magic, total, kind, _, number, samples, width = HEADER.unpack_from(blob, start)
            assert (magic, total, kind, samples, width) == (963072, 256020, 102, 16000, 16)
            start += HEADER.size
            end = start + samples * width
            assert end <= len(blob)
            key = hashlib.sha256(blob[start:end]).hexdigest()
            packets[key].add(rel.parts[1])
            counts["empty_row_packet_payloads"] += 1
            start = end
    counts["unique_empty_file_hashes"] = len(files)
    counts["unique_empty_row_packet_hashes"] = len(packets)
    counts["file_hashes_shared_between_empty_groups"] = sum(len(v) > 1 for v in files.values())
    counts["packet_hashes_shared_between_empty_groups"] = sum(len(v) > 1 for v in packets.values())
    doc = dict(counts=counts, ordered_relative_name_tab_sha256_lf=fingerprint.hexdigest(),
               shared_packet_groups=[sorted(v) for v in packets.values() if len(v) > 1])
    (HERE / "采样包核对.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
