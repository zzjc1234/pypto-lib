#!/usr/bin/env python3
"""Compare every raw AgentX receipt byte to its pinned Slot 444 counterpart."""
import argparse
import json
from pathlib import Path

STEPS = {"warmup-a": 2, "mode-a-pair": 1, "mode-a": 6}
RECEIPT_BYTES = 192


def compare(capture, golden):
    checks = []
    for phase, steps in STEPS.items():
        for rank in range(8):
            expected = bytes.fromhex(golden[phase][str(rank)])
            observed = (capture / phase / f"rank{rank}" / "steps.bin").read_bytes()
            expected_count = steps * RECEIPT_BYTES
            if len(expected) != expected_count or len(observed) != expected_count:
                raise ValueError(f"{phase} rank {rank}: invalid receipt length")
            changed = [i for i, (a, b) in enumerate(zip(expected, observed, strict=True)) if a != b]
            row = {"phase": phase, "rank": rank, "bytes": expected_count,
                   "different_bytes": len(changed)}
            if changed:
                offset = changed[0]
                word = offset // 4 * 4
                row.update(first_byte=offset, first_step=offset // RECEIPT_BYTES,
                           first_word=offset % RECEIPT_BYTES // 4,
                           expected_word=int.from_bytes(expected[word:word+4], "little"),
                           observed_word=int.from_bytes(observed[word:word+4], "little"))
            checks.append(row)
    return {"slot444_receipt_parity": all(row["different_bytes"] == 0 for row in checks),
            "rank_phases": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("golden", type=Path)
    parser.add_argument("--target-ms", type=float)
    args = parser.parse_args()
    report = compare(args.capture, json.loads(args.golden.read_text()))
    if args.target_ms is not None:
        meta = json.loads((args.capture / "diagnostic-result.json").read_text())
        perf = meta.get("mode_a_ms_per_step")
        report.update(mode_a_ms=perf, target_ms=args.target_ms,
                      meets_timing_gate=bool(meta.get("complete") and meta.get("paired_trajectory_match")
                                             and perf is not None and perf <= args.target_ms))
    print(json.dumps(report, indent=2))
    if not report["slot444_receipt_parity"]:
        raise SystemExit("AgentX raw receipts differ from Slot 444")
    if args.target_ms is not None and not report["meets_timing_gate"]:
        raise SystemExit("AgentX matched Mode A missed the frozen timing gate")


if __name__ == "__main__":
    main()
