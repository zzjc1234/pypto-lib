#!/usr/bin/env python3
"""Compare approved 1017 files with the pto-filepin groups."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path

CACHE = Path("/mnt/pto-cache/shared")
WEIGHTS = Path("/data/disk2/shared/DeepSeek-V4.1-Flash-1017-lowlat-tp8")
ENGRAM = Path(__file__).resolve().parents[2] / "wave5-tp8-e2e/packed/engram"
PREFIX = "ds41f-q8-u1023-1217b-"
BLOCK = 1024 * 1024


def compare(source, cached, expected, full):
    with source.open("rb") as a, cached.open("rb") as b:
        if os.fstat(a.fileno()).st_size != expected or os.fstat(b.fileno()).st_size != expected:
            raise ValueError(f"Size mismatch for {cached}")
        window = min(expected, BLOCK)
        offsets = sorted({0, (expected - window) // 2, expected - window})
        samples = []
        for offset in offsets:
            a.seek(offset)
            b.seek(offset)
            data, mirror = a.read(window), b.read(window)
            if data != mirror or len(data) != window:
                raise ValueError(f"Sample mismatch at {offset} in {cached}")
            samples.append({"offset": offset, "bytes": window, "sha256": hashlib.sha256(data).hexdigest()})
        result = {"file": cached.name, "bytes": expected, "samples": samples}
        if full:
            a.seek(0)
            b.seek(0)
            digest = hashlib.sha256()
            offset = 0
            while data := a.read(8 * BLOCK):
                if b.read(len(data)) != data:
                    raise ValueError(f"Full comparison differs in {cached} at or after {offset}")
                digest.update(data)
                offset += len(data)
            if offset != expected or b.read(1):
                raise ValueError(f"Extent changed during comparison for {cached}")
            result["sha256"] = digest.hexdigest()
        print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--engram", action="store_true")
    args = parser.parse_args()
    if args.engram:
        entries = [(ENGRAM / source.name, CACHE / "dsv41-engram-slabs" / source.name, source.stat().st_size)
                   for source in sorted(ENGRAM.glob("rank-*.slab"))]
        manifest = ENGRAM / "manifest.json"
        entries.append((manifest, CACHE / "dsv41-engram-slabs/manifest.json", manifest.stat().st_size))
    else:
        sizes = {entry["file"]: entry["nbytes"] for entry in
                 json.loads((WEIGHTS / "manifest.json").read_text())["tensors"].values()}
        entries = []
        missing = []
        for filename, size in sorted(sizes.items()):
            group = {"routed_w13.bin": "up", "routed_w2.bin": "down"}.get(filename, "rest")
            cached = CACHE / (PREFIX + group) / filename
            if cached.is_file():
                entries.append((WEIGHTS / filename, cached, size))
            else:
                missing.append(filename)
        print(json.dumps({"cache_files": len(entries), "disk_files": missing}), flush=True)
    with ThreadPoolExecutor(max_workers=3) as workers:
        for future in [workers.submit(compare, *entry, args.full) for entry in entries]:
            future.result()


if __name__ == "__main__":
    main()
