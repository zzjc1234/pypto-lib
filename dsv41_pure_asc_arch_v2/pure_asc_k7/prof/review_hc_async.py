#!/usr/bin/env python3
"""Check the actual Target HC producer and consumer edges in an AgentX capture."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

from export_swimlane import decode_ranks

LAYERS = set(range(40))
SPECIAL_H1 = {0, 13, 39}
CARRY_H1 = LAYERS - SPECIAL_H1
CARRY_INPUT = {layer + 1 for layer in CARRY_H1}
BASELINE_MS = 5.263850212097168
TARGET_MODE_A_MS = 4.950


def review_rank(rank, wave2=False):
    early = rank.get("t8_gate_frontier", False)
    events = defaultdict(dict)
    durations = defaultdict(list)
    for lane, records in enumerate(rank["lanes"]):
        seen = Counter()
        for start, duration, kind, detail in records:
            layer, phase = detail & 255, detail >> 8
            if kind in (6, 8, 23, 28, 48, 56, 75, 76, 77, 82, 86, 94, 95, 107, 108, 109, 115) or (kind, phase) in (
                (5, 0x64), (46, 1), (74, 0), (91, 0x91)
            ):
                seen[kind, layer, phase] += 1
                events[kind, layer, phase][lane] = (start, start + duration)
                if kind in (94, 95, 107, 108, 109, 115):
                    durations[kind, 0 if kind == 115 else phase].append((duration / 1000, lane))
        wanted = Counter()
        publisher = {0} if lane == 3 else {1} if lane == 39 else set()
        wanted.update((28, layer, half) for layer in LAYERS for half in publisher)
        wanted.update((23, layer, 1) for layer in SPECIAL_H1)
        wanted.update((94, layer, int(lane < 32)) for layer in LAYERS)
        wanted.update((94, layer, 3) for layer in CARRY_H1)
        if lane >= 32:
            wanted.update((94, layer, 2) for layer in LAYERS)
            wanted.update((95, layer, 0) for layer in CARRY_H1)
            if wave2:
                wanted.update((95, layer, phase) for layer in CARRY_H1 for phase in (1, 2))
            else:
                wanted.update((95, layer, 2) for layer in CARRY_INPUT)
                if lane in range(32, 48, 2):
                    wanted.update((95, layer, 1) for layer in CARRY_INPUT)
        else:
            wanted.update((56, layer, 1) for layer in LAYERS)
        if early:
            if lane >= 32:
                worker = lane - 32
                if worker >= 48:
                    row = (worker-48)*2 if worker<56 else (worker-56)*2+17
                elif worker not in range(0,16,2) and worker not in range(17,32,2):
                    row = worker
                else:
                    row = None
                if row is not None:
                    wanted.update((115, layer, row) for layer in LAYERS)
                wanted.update((107, layer, 0) for layer in LAYERS)
                wanted.update((109, layer, 0) for layer in CARRY_H1)
            elif lane < 18:
                wanted.update((108, layer, 0) for layer in LAYERS)
        filtered = Counter({key: count for key, count in seen.items()
                            if key[0] in (23, 28, 94, 95, 107, 108, 109, 115) or key[0] == 56 and key[2] == 1})
        if filtered != wanted:
            raise ValueError(f"rank {rank['rank']} lane {lane}: missing {wanted-filtered}, extra {filtered-wanted}")

    gate_overlap = []
    shared_overlap = []
    u = rank["active_u"][0]
    for layer in sorted(LAYERS):
        for half, writers in ((0, events[5, layer, 0x64]), (1, events[86, layer, u[layer]])):
            pub = events[28, layer, half]
            if len(writers) != 32 or max(t[1] for t in writers.values()) > next(iter(pub.values()))[1]:
                raise ValueError(f"rank {rank['rank']} layer {layer} half {half}: incomplete publication")
        norm = events[46, layer, 1]
        gate = events[74, layer, 0]
        if set(norm) != set(range(32, 96)) or set(gate) != set(range(18, 30)):
            raise ValueError(f"rank {rank['rank']} layer {layer}: normalized producers or Gate owners missing")
        for lane, (start, end) in gate.items():
            if early:
                bf = events[107, layer, 0]
                if (start < max(t[1] for t in bf.values()) or end > events[94, layer, 1][lane][1]
                        or start < events[6, layer, 0][lane][0] or end > events[6, layer, 0][lane][1]):
                    raise ValueError(f"rank {rank['rank']} layer {layer}: BF16->Gate order on Cube {lane}")
            elif start < max(t[1] for t in norm.values()) or start < events[94, layer, 1][lane][1]:
                raise ValueError(f"rank {rank['rank']} layer {layer}: late Gate admission {lane}")
            if end > events[56, layer, 1][lane][0]:
                raise ValueError(f"rank {rank['rank']} layer {layer}: Gate/HC projection order on Cube {lane}")
        coeff = events[48, layer, 1]
        shared = events[76, layer, 0]
        if set(coeff) != set(range(33, 49, 2)) or set(shared) != set(range(49, 59, 2)):
            raise ValueError(f"rank {rank['rank']} layer {layer}: Shared or coefficient owner mismatch")
        if early:
            for lane, (b,e) in events[107, layer, 0].items():
                n = norm[lane]
                if not n[0] <= b < e <= n[1]:
                    raise ValueError("BF16 release outside normalization")
            proj = events[108, layer, 0]
            for lane, (b,e) in proj.items():
                if (b < max(t[1] for t in norm.values()) or b < events[94, layer, 1][lane][1]
                        or e > events[6, layer, 0][lane][1] or e > events[56, layer, 1][lane][0]):
                    raise ValueError(f"rank {rank['rank']} layer {layer}: FP8->Shared {lane}")
            for row in range(48):
                front = events[115, layer, row]
                if (len(front) != 1 or
                    next(iter(front.values()))[1] > events[8,layer,97][32][0]):
                    raise ValueError(f"rank {rank['rank']} layer {layer}: W13 input row {row}")
            select = events[8, layer, 96]
            compact = events[8, layer, 97]
            if (set(select) != set(range(32,48,2)) or set(compact) != {32}
                    or min(b for b,e in select.values()) < max(e for b,e in gate.values())
                    or compact[32][0] < max(e for b,e in select.values())
                    or min(e for b,e in shared.values()) < max(e for b,e in proj.values())
                    or min(e for b,e in events[75, layer, 0].values()) <
                       max(compact[32][1],max(e for b,e in shared.values()))):
                raise ValueError(f"rank {rank['rank']} layer {layer}: select/compact/Shared frontier")
            gate_overlap.append(max(0, min(max(e for b,e in gate.values()),
                max(e for b,e in events[94,layer,0].values())) - min(b for b,e in gate.values())))
            shared_overlap.append(max(0, min(max(e for b,e in gate.values()),max(e for b,e in proj.values()))
                - max(min(b for b,e in proj.values()),min(b for b,e in gate.values()))))
        w13 = min(t[0] for t in events[77, layer, 0].values())
        ready_end = events[28, layer, 1][39][1]
        for lane, (start, end) in coeff.items():
            if start < max(w13, events[82, layer, u[layer]][lane][1]) or end > ready_end:
                raise ValueError(f"rank {rank['rank']} layer {layer}: deferred coefficient order on lane {lane}")

    midpoints = defaultdict(list)
    for layer in sorted(CARRY_H1):
        ready = events[95, layer, 0]
        if wave2:
            # All 16 writers of this row pair must have stored their
            # partials before any of that pair's 16 panel readers.
            for lane, (begin, _) in events[95, layer, 2].items():
                pair = (lane - 32) % 4
                last_writer = max(ready[owner][1] for owner in range(32 + pair, 96, 4))
                if begin < last_writer or begin < events[95, layer, 1][lane][1]:
                    raise ValueError(f"rank {rank['rank']} layer {layer}: premature RMS read {lane}")
            stats_end = max(t[1] for t in ready.values())
            rms_end = max(t[1] for t in events[95, layer, 2].values())
            qa_end = max(t[1] for t in events[91, layer+1, 0x91].values())
            if early:
                releases = events[109, layer, 0]
                if (any(b < events[95,layer,2][lane][1] for lane,(b,e) in releases.items())
                        or max(e for b,e in releases.values()) > min(e for b,e in events[91,layer+1,0x91].values())):
                    raise ValueError(f"rank {rank['rank']} layer {layer}: QA before H1 release")
            if not stats_end <= rms_end <= qa_end:
                raise ValueError(f"rank {rank['rank']} layer {layer}: H1 to QA ordering")
            midpoints["row_statistics_to_rms"].append((rms_end - stats_end) / 1000)
            midpoints["rms_to_qa"].append((qa_end - rms_end) / 1000)
            continue
        for lane, (start, _) in events[95, layer + 1, 1].items():
            pair = ((lane - 32) // 2) // 2
            last_writer = max(ready[owner][1] for owner in range(32 + pair, 96, 4))
            if start < last_writer:
                raise ValueError(f"rank {rank['rank']} layer {layer}: carry row {pair} read before producer release")
        statistics_end = max(t[1] for t in events[95, layer + 1, 1].values())
        rms_end = max(t[1] for t in events[95, layer + 1, 2].values())
        qa_end = max(t[1] for t in events[91, layer + 1, 0x91].values())
        if not statistics_end <= rms_end <= qa_end:
            raise ValueError(f"rank {rank['rank']} layer {layer}: row statistics/RMS/QA completion order")
        midpoints["row_statistics_to_rms"].append((rms_end - statistics_end) / 1000)
        midpoints["rms_to_qa"].append((qa_end - rms_end) / 1000)

    return {"rank": rank["rank"], "mode_b_u_sum": sum(u), "h0_norm_lanes": 40 * 64,
            "h1_ready_lanes": 40 * 64, "h1_carry_lanes": 37 * 64, "carry_reducer_rows": 0 if wave2 else 37 * 8,
            "special_h1_layers": sorted(SPECIAL_H1), "fallback": 0,
            "bf16_gate_before_full_release_us": sum(gate_overlap)/1000,
            "gate_shared_overlap_us": sum(shared_overlap)/1000,
            "consumer_edges_us": {key: {"min": min(times), "p50": median(times), "max": max(times),
                                         "sum": sum(times), "layers": len(times)}
                                  for key, times in midpoints.items()},
            "phase_us": {f"{kind}:{phase}": {
                "min": min(t for t, _ in timings),
                "p50": median(t for t, _ in timings),
                "max": max(t for t, _ in timings),
                "active_cores": len({lane for _, lane in timings}),
                "events": len(timings),
            } for (kind, phase), timings in sorted(durations.items())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    meta = json.loads((args.capture / "diagnostic-result.json").read_text())
    one_paired_step = bool(meta.get("target_hc_async_r3"))
    if not (meta.get("target_hc_async_r1") and meta.get("target_hc_ring_slots") == 80
            and meta.get("complete") and meta.get("initial_position") == 16384
            and meta.get("paired_trajectory_match") and meta.get("mode_b_steps") == 1
            and (one_paired_step or meta.get("mode_b_steady_steps") == 6)):
        raise ValueError("The asynchronous HC80 image needs a complete, matched 1017 AgentX capture")
    ranks = decode_ranks(args.capture / "mode-b", 8, meta["trace_cap_per_core"], target_hc_ring=True)
    for r in ranks:
        r["t8_gate_frontier"] = meta.get("t8_gate_frontier", False)
    paired_a = decode_ranks(args.capture / "mode-a-pair", 8)
    if any(a["steps"] != b["steps"] for a, b in zip(paired_a, ranks)):
        raise ValueError("Mode A and Mode B rank receipts disagree")
    if not one_paired_step:
        steady_a = decode_ranks(args.capture / "mode-a", 8)
        steady_b = decode_ranks(args.capture / "mode-b-steady", 8, meta["trace_cap_per_core"], target_hc_ring=True)
        if any(a["steps"] != b["steps"] for a, b in zip(steady_a, steady_b)):
            raise ValueError("Six-step Mode A and Mode B rank receipts disagree")
    evidence = [review_rank(rank, meta.get("t8_wave2", False)) for rank in ranks]
    mode_a = meta["mode_a_ms_per_step"]
    diagnostic_gain = (BASELINE_MS - mode_a) * 1000
    print(json.dumps({"coverage_pass": True, "numeric_parity": meta["numeric_parity"],
                      "baseline_diagnostic_mode_a_ms": BASELINE_MS,
                      "mode_a_ms": mode_a, "mode_b_ms": meta["mode_b_ms_per_step"],
                      "probe_overhead_ms": meta["probe_overhead_ms"],
                      "steady_probe_overhead_ms": meta.get("steady_probe_overhead_ms"),
                      "diagnostic_gain_us": diagnostic_gain,
                      "reference_correct_absolute_target_met":
                          bool(meta["numeric_parity"] and mode_a <= TARGET_MODE_A_MS),
                      "ranks": evidence}, indent=2))


if __name__ == "__main__":
    main()
