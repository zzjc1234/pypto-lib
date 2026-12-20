#!/usr/bin/env python3
"""Decode Target MLA phase timing and exact Wave 2 producer coverage."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
from struct import Struct

EVENT = Struct("<QIHH")
STATUS = Struct("<III52x")
STEP = Struct("<QQ4i8i8QIII52x")


def span(events):
    return (max(e[2] for e in events) - min(e[1] for e in events)) / 1000 if events else 0.0


def review(path, baseline):
    meta = json.loads((path / "diagnostic-result.json").read_text())
    assert meta["initial_position"] == 16384 and meta["ranks"] == 8 and meta["mode_b_steps"] == 1
    ranks = []
    for rank in range(8):
        directory = path / "mode-b" / f"rank{rank}"
        statuses = list(STATUS.iter_unpack((directory / "lanes.bin").read_bytes()))
        assert len(statuses) == 96 and all(fault == 0 and retired == 1 for fault, _, retired in statuses)
        step, = STEP.iter_unpack((directory / "steps.bin").read_bytes())
        assert not step[-2] and step[-1] == 8 and step[-3] > 0
        stride = meta["trace_cap_per_core"] * EVENT.size
        trace = memoryview((directory / "trace.bin").read_bytes())
        assert len(trace) == 96 * stride
        events = defaultdict(list)
        for lane in range(96):
            for tick, elapsed, stage, aux in EVENT.iter_unpack(trace[lane * stride:(lane + 1) * stride]):
                if not tick or not elapsed:
                    continue
                if stage == 1:
                    break
                layer, phase = aux & 255, aux >> 8
                if layer < 40 and stage in (3, 4, 5, 6, 11, 12, 17):
                    events[layer, stage, phase].append((lane, tick, tick + elapsed))
            else:
                raise ValueError(f"Slot rank {rank}, lane {lane} has no completed step")
        layers = []
        for layer in range(40):
            get = lambda stage, *codes: [e for code in codes for e in events[layer, stage, code]]
            front = get(3, 0x60, 0x65)
            attend = get(4, 0x60, 0x61)
            back = get(5, 0x61, 0x62, 0x63, 0x64)
            assert len(front) == 96 and len(attend) == 96 and back, (rank, layer)
            lanes = lambda stage, code: sorted(e[0] for e in events[layer, stage, code])
            want = (
                (3, 0x77, list(range(16)) + list(range(24, 32))),
                (3, 0x78, list(range(16, 24))),
                (3, 0x79, list(range(32, 72, 2))),
                (5, 0x67, list(range(16))),
                (5, 0x68, list(range(16, 32))),
                (5, 0x69, list(range(32, 64, 2))),
                (5, 0x64, list(range(32))),
            )
            mismatch = [{"stage":stage, "phase":code, "actual":lanes(stage,code), "expected":expected}
                        for stage, code, expected in want if not baseline and lanes(stage, code) != expected]
            source = span(get(12, 0))
            checkpoint = {"layer":layer, "front_us":span(front), "attend_us":span(attend),
                          "back_us":span(back), "source_us":source,
                          "exclusive_mla_us":span(get(17, 0))-source,
                          "prefetched_aic":sum(e[0] < 32 for e in get(3,0x65)),
                          "phase_coverage_errors":mismatch}
            for code, label in ((0x70,"input_rms"), (0x71,"raw"), (0x72,"raw_acquire"), (0x73,"qnorm"),
                                (0x74,"qb_rope")):
                g = get(3, code)
                if g:
                    checkpoint[label + "_span_us"] = span(g)
            for code, label in ((0x61,"merge"), (0x62,"oa"), (0x63,"oa_release"), (0x64,"ob")):
                checkpoint[label + "_span_us"] = span(get(5, code))
            layers.append(checkpoint)
        total = {k:sum(layer[k] for layer in layers)
                 for k in ("front_us","attend_us","back_us","source_us","exclusive_mla_us")}
        ranks.append({"rank":rank, "position_after_commit":step[3], "active_u_sum":step[-3],
                      "covered_layers":sum(not layer["phase_coverage_errors"] for layer in layers) if not baseline else None,
                      "total":total, "layers":layers})
    prefix_file = path / "first-step-parity.json"
    prefix = json.loads(prefix_file.read_text())["modes"] if prefix_file.is_file() else {}
    prefix_match = bool(prefix) and all(
        len(prefix.get(mode, ())) == 8 and all(r["valid"] and r["first_305_match"] and r["accepted_prefix_match"]
                                             for r in prefix[mode])
        for mode in ("A", "B"))
    return {"diagnostic":meta, "first_step_prefix_match":prefix_match, "ranks":ranks}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("capture", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--baseline", action="store_true")
    args = ap.parse_args()
    report = review(args.capture, args.baseline)
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    r0 = report["ranks"][0]
    print("R0", {k:round(v,3) for k,v in r0["total"].items()})
    print("Across ranks", {k:round(median(r["total"][k] for r in report["ranks"]),3) for k in r0["total"]})
    if not args.baseline and (not report["first_step_prefix_match"] or
                              any(r["covered_layers"] != 40 for r in report["ranks"])):
        raise SystemExit("Wave 2 coverage or 1017 prefix check failed; the trace and report are preserved")


if __name__ == "__main__":
    main()
