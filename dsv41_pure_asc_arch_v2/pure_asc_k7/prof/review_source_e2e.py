"""Validate one-pass Source offers and identify staged scan panels on all eight ranks."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics

from export_swimlane import decode_ranks, FREQUENCY_HZ, SOURCE_LAYERS


SOURCE_PHASES = {
    24: "projection", 25: "prepare", 26: "scan", 49: "local_top", 27: "peer", 50: "remap",
}


def interval(spans):
    return min(begin for begin, _ in spans), max(end for _, end in spans)


def intersection_us(spans, boundary):
    merged = []
    for begin, end in sorted(spans):
        if merged and merged[-1][1] >= begin:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([begin, end])
    lo, hi = boundary
    return sum(max(0, min(hi, end) - max(lo, begin)) for begin, end in merged) * 1e6 / FREQUENCY_HZ


def report(root, ranks=None):
    diag = json.loads((root / "diagnostic-result.json").read_text())
    if ranks is None:
        ranks = decode_ranks(root / "mode-b", 8, diag["trace_cap_per_core"], target_hc_ring=True)
    fine_lanes = set(range(32, 48, 2))
    tails_by_layer = Counter()
    panels_by_layer = defaultdict(Counter)
    refine_by_layer = defaultdict(list)
    source_by_rank = {}
    stage_by_rank = {}
    coarse_rows = Counter()
    windows_by_rank = {}
    fused_envelope_by_rank = {}
    source_front_by_phase = defaultdict(list)
    front_live_by_rank = {}
    # The coarse merge is on AIV0 of clusters M..M+rows (16..23).
    coarse_lanes = range(64, 80, 2)
    errors = []
    full_reads = 0
    offered_rows = 0
    panel_receipts = 0
    for rank in ranks:
        envelopes = defaultdict(list)
        phase_spans = defaultdict(list)
        windows = defaultdict(list)
        front = defaultdict(list)
        work_started = defaultdict(list)
        for lane, events in enumerate(rank["lanes"]):
            seen = defaultdict(Counter)
            for tick, duration, stage, meta in events:
                layer, aux = meta & 255, meta >> 8
                if stage == 91 and aux >= 0xa0:
                    seen[91][layer, aux] += 1
                    source_front_by_phase[f"{aux:#x}"].append(duration * 1e6 / FREQUENCY_HZ)
                if stage == 3 and aux in (0x60, 0x65) and layer in SOURCE_LAYERS:
                    front[layer].append((tick, tick + duration))
                if stage == 26:
                    work_started[layer].append(tick)
                if stage == 12:
                    envelopes[layer].append((tick, tick + duration))
                if stage in SOURCE_PHASES:
                    phase_spans[layer, stage].append((tick, tick + duration))
                if stage == 4 and 0x80 <= aux <= 0x9f and layer in SOURCE_LAYERS:
                    windows[layer].append((tick, tick + duration))
                if stage == 92:
                    panels_by_layer[layer]["rolling_history"] += aux
                if stage == 93:
                    coarse_rows[aux] += 1
                    if aux not in (1, 2):
                        errors.append(f"rank {rank['rank']} lane {lane} unexpected coarse mode {aux}")
                if stage in (26, 51, 52, 87, 88, 89, 92, 93):
                    seen[stage][layer] += 1
                if stage == 52:
                    full_reads += aux == 2
                    refine_by_layer[layer].append(duration * 1e6 / FREQUENCY_HZ)
                if stage in (26, 52, 87) and aux != 1:
                    errors.append(f"rank {rank['rank']} lane {lane} layer {layer} stage {stage}: aux={aux}")
                if stage == 87:
                    offered_rows += 1
                if stage == 88:
                    tails_by_layer[layer] += bool(aux)
                if stage == 89:
                    panel_receipts += 1
                    entry = panels_by_layer[layer]
                    entry["packed_history"] += aux & 15
                    entry["staged"] += aux >> 4
                    entry["empty_lanes"] += aux == 0
            if lane < 32:
                required_front = Counter((layer, phase) for layer in SOURCE_LAYERS
                                         for phase in (0xa0, 0xa1, 0xa2))
            elif lane % 2:
                required_front = Counter((layer, 0xa3) for layer in SOURCE_LAYERS)
            elif lane < 48:
                required_front = Counter((layer, 0xa4) for layer in SOURCE_LAYERS if layer > 20)
            else:
                required_front = Counter()
            if seen[91] != required_front:
                errors.append(f"rank {rank['rank']} lane {lane} Source front receipts: {dict(seen[91])}")
            site_set = Counter(SOURCE_LAYERS)
            for stage, expected in ((26, site_set), (51, Counter()),
                                    (52, site_set if lane in fine_lanes else Counter()),
                                    (87, site_set if lane in fine_lanes else Counter()),
                                    (88, site_set if lane in fine_lanes else Counter()),
                                    (89, site_set if lane < 32 else Counter()),
                                    (92, site_set if lane < 32 else Counter()),
                                    (93, Counter({20: 1}) if lane in coarse_lanes else Counter())):
                if seen[stage] != expected:
                    errors.append(f"rank {rank['rank']} lane {lane} stage {stage}: {dict(seen[stage])}")
        if set(envelopes) != set(SOURCE_LAYERS):
            errors.append(f"rank {rank['rank']} Source layers: {sorted(envelopes)}")
        durations = Counter()
        window_total = window_peer = 0.0
        fused_total = early_scan_window = 0
        for layer, spans in envelopes.items():
            begin, end = interval(spans)
            durations["source"] += end - begin
            if front[layer]:
                window_end = max((stop for _, stop in windows[layer]), default=end)
                fused_total += max(end, window_end) - min(begin, interval(front[layer])[0])
            if phase_spans[layer, 25] and work_started[layer]:
                early_scan_window += max(0, interval(phase_spans[layer, 25])[1] - min(work_started[layer]))
            window_total += intersection_us(windows[layer], (begin, end))
            if phase_spans[layer, 27]:
                window_peer += intersection_us(windows[layer], interval(phase_spans[layer, 27]))
            for stage, name in SOURCE_PHASES.items():
                segment = phase_spans[layer, stage]
                if not segment:
                    errors.append(f"rank {rank['rank']} missing layer {layer} phase {name}")
                    continue
                finish = max(stop for _, stop in segment)
                durations[name] += finish - begin
                begin = finish
        source_by_rank[rank["rank"]] = durations["source"] * 1e6 / FREQUENCY_HZ
        stage_by_rank[rank["rank"]] = {name: value * 1e6 / FREQUENCY_HZ for name, value in durations.items()}
        windows_by_rank[rank["rank"]] = (window_total, window_peer)
        fused_envelope_by_rank[rank["rank"]] = fused_total * 1e6 / FREQUENCY_HZ
        front_live_by_rank[rank["rank"]] = early_scan_window * 1e6 / FREQUENCY_HZ

    parity = diag["numeric_parity"] and diag["paired_trajectory_match"]
    passed = not errors and full_reads == 0 and offered_rows == 512 and panel_receipts == 2048
    rolling = sum(entry["rolling_history"] for entry in panels_by_layer.values())
    stages = {name: statistics.median(values[name] for values in stage_by_rank.values())
              for name in ("source", *SOURCE_PHASES.values())}
    median = statistics.median(source_by_rank.values())
    slowest = max(source_by_rank.values())
    mode_a = diag["mode_a_ms_per_step"]
    reference_mode_a = 5.263850212097168
    diagnostic_delta_us = (reference_mode_a - mode_a) * 1000
    return {
        "topology": "1017 AgentX 16K K7 TP8",
        "numeric_parity": parity,
        "paired_trajectory_match": diag["paired_trajectory_match"],
        "mode_a_ms": mode_a,
        "slot444_reference_mode_a_ms": reference_mode_a,
        "diagnostic_mode_a_delta_vs_slot444_us": diagnostic_delta_us,
        "minimum_150_us_e2e_gain_met": parity and passed and diagnostic_delta_us >= 150,
        "mode_b_ms": diag["mode_b_ms_per_step"],
        "probe_overhead_ms": diag["probe_overhead_ms"],
        "direct_source_rows": offered_rows,
        "single_pass_full_offer_rows": offered_rows,
        "full_reads": full_reads,
        "legacy_prefix_would_miss_rows": sum(tails_by_layer.values()),
        "legacy_prefix_would_miss_rows_by_layer": dict(tails_by_layer),
        "wide_scan_panels_by_layer": dict(panels_by_layer),
        "wide_scan_lane_receipts": panel_receipts,
        "rolling_history_panels": rolling,
        "rolling_target_path_hit": all(panels_by_layer[layer]["rolling_history"] > 0
                                       for layer in (24, 28, 32, 36)),
        "coarse_compact_rows": coarse_rows[1],
        "coarse_fallback_rows": coarse_rows[2],
        "source_stage_boundary_us_median": stages,
        "front_source_window_us_by_rank": fused_envelope_by_rank,
        "front_source_window_us_median": statistics.median(fused_envelope_by_rank.values()),
        "scan_entry_ahead_of_last_prepare_us": statistics.median(front_live_by_rank.values()),
        "source_front_per_lane_us": {
            phase: {"min": min(times), "p50": statistics.median(times), "max": max(times),
                    "events": len(times)} for phase, times in sorted(source_front_by_phase.items())},
        "window_overlap_us_median": statistics.median(value[0] for value in windows_by_rank.values()),
        "peer_window_overlap_us_median": statistics.median(value[1] for value in windows_by_rank.values()),
        "source_mode_b_us_by_rank": source_by_rank,
        "source_mode_b_median_us": median,
        "source_mode_b_slowest_rank_us": slowest,
        "global_top_lane_median_us_by_layer": {layer: statistics.median(durations)
                                              for layer, durations in refine_by_layer.items()},
        "coverage_pass": passed,
        "coverage_errors": errors,
        "source_budget_met": parity and passed and slowest <= 180,
        "e2e_budget_met": parity and passed and mode_a <= 5.15,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    path = parser.parse_args().capture
    result = report(path)
    output = json.dumps(result, indent=2) + "\n"
    (path / "t5-source-e2e-coverage.json").write_text(output)
    print(output, end="")
    if not result["coverage_pass"]:
        raise SystemExit("Source one-pass/wide-scan trace coverage failed")
    if not result["rolling_target_path_hit"] or not result["coarse_compact_rows"]:
        raise SystemExit("Source rolling archive or compact coarse path missed the target workload")
