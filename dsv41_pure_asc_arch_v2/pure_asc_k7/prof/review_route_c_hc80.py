#!/usr/bin/env python3
"""Check every Route C cross-core and preload boundary from the Mode B capture."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from export_swimlane import FREQUENCY_HZ, decode_ranks


def span(events):
    return min(start for start, _ in events), max(end for _, end in events)


def review_rank(rank):
    buckets = defaultdict(list)
    early_projection = any(stage == 90 for lane in rank["lanes"] for _, _, stage, _ in lane)
    deferred_coefficients = rank.get("target_hc_async_r1", False)
    shared_first = 8 if deferred_coefficients else 6
    for lane, records in enumerate(rank["lanes"]):
        cluster = lane if lane < 32 else (lane - 32) // 2
        role = 0 if lane < 32 else 1 + (lane - 32) % 2
        expected = Counter({(event, layer, 0): 1 for layer in range(40) for event in (75, 77)})
        for layer in range(40):
            if early_projection and role != 0:
                expected[90, layer, 0] = 1
            if role == 0:
                expected[73, layer, 0] = 1
                if cluster < 30:
                    expected[72, layer, int(cluster >= 18)] = 1
                if 18 <= cluster < 30:
                    expected[74, layer, 0] = 1
            if role == 2 and shared_first <= cluster < shared_first + 5:
                expected[76, layer, 0] = 1
            if role == 1 and cluster < 8:
                expected[8, layer, 0x60] = 1
            if role == 1 and cluster == 0:
                expected[8, layer, 0x61] = 1
            if role == 2 and cluster < 8:
                expected[48, layer, 1] = 1
        actual = Counter()
        local = defaultdict(list)
        for start, duration, stage, detail in records:
            layer, aux = detail & 255, detail >> 8
            if layer >= 40:
                continue
            interval = start, start + duration
            local[stage, layer, aux].append(interval)
            buckets[stage, layer, aux].append(interval)
            if 72 <= stage <= 77 or stage == 90 or stage == 8 and aux in (0x60, 0x61) or stage == 48 and aux == 1:
                actual[stage, layer, aux] += 1
        if actual != expected:
            raise ValueError(f"rank {rank['rank']} lane {lane}: missing {expected-actual}, extra {actual-expected}")
        if role == 0:
            for layer in range(40):
                h0_start, h0_end = local[6, layer, 0][0]
                ready = h0_start
                if cluster < 30:
                    preload = local[72, layer, int(cluster >= 18)][0]
                    ob_end = local[5, layer, 0x64][0][1]
                    if not (ob_end <= h0_start <= preload[0] < preload[1] <= h0_end):
                        raise ValueError(f"rank {rank['rank']} lane {lane} layer {layer}: preload escaped H0 after OB")
                    ready = preload[1]
                if cluster < 8 and (local[45, layer, 4] or local[68, layer, 0]):
                    raise ValueError(f"rank {rank['rank']} lane {lane} layer {layer}: legacy bank waits remain")
                if early_projection:
                    projection = local[56, layer, 1]
                    if len(projection) != 1 or not (ready <= projection[0][0] < projection[0][1] <= h0_end):
                        raise ValueError(f"rank {rank['rank']} lane {lane} layer {layer}: FFN projection order")
    result = []
    early_overlap_ticks = []
    for layer in range(40):
        h0, _ = span(buckets[6, layer, 0])
        _, h1 = span(buckets[11, layer, 0])
        compact = buckets[8, layer, 0x61][0][1]
        _, coeff = span(buckets[48, layer, 1])
        top6, _ = span(buckets[8, layer, 0x60])
        if early_projection:
            releases = buckets[90, layer, 0]
            project = buckets[56, layer, 1]
            norm = buckets[46, layer, 1]
            if len(releases) != 64 or len(project) != 32 or len(norm) != 64:
                raise ValueError(f"rank {rank['rank']} layer {layer}: incomplete early projection")
            project_begin, project_end = span(project)
            rms_begin, rms_end = span(norm)
            if not max(begin for begin, _ in releases) <= project_begin < project_end <= top6:
                raise ValueError(f"rank {rank['rank']} layer {layer}: residual FIFOs must release before projection")
            early_overlap_ticks.append(max(0, min(project_end, rms_end) - max(project_begin, rms_begin)))
        first_w13, _ = span(buckets[77, layer, 0])
        plan = buckets[75, layer, 0]
        if len(plan) != 96 or any(a[1] < a[0] for a in plan):
            raise ValueError(f"rank {rank['rank']} layer {layer}: incomplete common W13 handoff")
        if not deferred_coefficients and coeff > first_w13:
            raise ValueError(f"rank {rank['rank']} layer {layer}: W13 dispatched before HC coefficients retired")
        result.append((h1 - h0, max(0, coeff - compact), top6 - h0, first_w13 - h0))
    to_us = 1e6 / FREQUENCY_HZ
    return {
        "rank": rank["rank"],
        "h0_early_projection_layers": len(early_overlap_ticks),
        "h0_projection_rms_overlap_us": sum(early_overlap_ticks) * to_us,
        "h0_projection_rms_overlap_layers": sum(ticks > 0 for ticks in early_overlap_ticks),
        "h0_to_h1_us": sum(row[0] for row in result) * to_us,
        "coefficient_after_compact_us": sum(row[1] for row in result) * to_us,
        "h0_to_top6_us": sum(row[2] for row in result) * to_us,
        "h0_to_w13_dispatch_us": sum(row[3] for row in result) * to_us,
        "gate_preloads": 40 * 12, "shared_preloads": 40 * 18, "hc_projection_barrier": 40 * 32,
        "top6_rows": 40 * 8, "compact_plans": 40, "hc_coefficient_rows": 40 * 8,
        "shared_activation_lanes": 40 * 5,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    capture = parser.parse_args().capture
    meta = json.loads((capture / "diagnostic-result.json").read_text())
    if not meta["complete"] or meta["initial_position"] != 16384:
        raise ValueError("Expected a complete 1017 AgentX 16K capture")
    if meta.get("target_hc_ring_slots") != 80 or meta.get("onehop_lease_lanes") != 0:
        raise ValueError("Expected 80-slot Target HC without per-hop retirement")
    ranks = decode_ranks(capture / "mode-b", 8, meta["trace_cap_per_core"],
                         onehop_lease_lanes=0, target_hc_ring=True)
    for rank in ranks:
        rank["target_hc_async_r1"] = bool(meta.get("target_hc_async_r1"))
    results = [review_rank(rank) for rank in ranks]
    print(json.dumps({
        "ranks": results, "fallback": 0,
        "mode_a_ms": meta["mode_a_ms_per_step"], "mode_b_ms": meta["mode_b_ms_per_step"],
        "numeric_parity": meta["numeric_parity"], "probe_overhead_ms": meta["probe_overhead_ms"],
    }, indent=2))


if __name__ == "__main__":
    main()
