"""Check Route F v6 coverage and the inherited TP8 graph on the same trace."""
import argparse
import json
from pathlib import Path
from statistics import median

from export_swimlane import SOURCE_LAYERS, decode_ranks
from review_mega_v5 import review_rank as review_v5

LAYERS = range(40)
EARLY_O = tuple(layer for layer in LAYERS if layer >= 2 and layer not in SOURCE_LAYERS)
FRESH = {0, 1, 14}


def review_rank(rank):
    result = review_v5(rank)
    all_primed = rank.get("t8_prime_clusters") == 32
    wait_us = []
    layer_coverage = {}
    for lane, events in enumerate(rank["lanes"]):
        cluster = lane if lane < 32 else (lane - 32) // 2
        front = [(detail & 255, detail >> 8) for _, _, stage, detail in events
                 if stage == 3 and detail >> 8 in (0x60, 0x65)]
        expected = [(layer, 0x65 if layer not in FRESH and (all_primed or cluster >= 8) else 0x60) for layer in LAYERS]
        if front != expected:
            raise ValueError(f"rank {rank['rank']} lane {lane}: incorrect QA/KV prefetch owner")
        o_wait = [(detail & 255, dur) for _, dur, stage, detail in events if stage == 4 and detail >> 8 == 0x6f]
        if tuple(layer for layer, _ in o_wait) != (EARLY_O if lane < 32 else ()):
            raise ValueError(f"rank {rank['rank']} lane {lane}: incomplete rebound O coverage")
        for layer, duration in o_wait:
            layer_coverage[layer] = layer_coverage.get(layer, 0) + 1
            wait_us.append(duration / 1000)
    result["route_f_o_weight_wait"] = {
        "layers": list(EARLY_O), "active_cubes": min(layer_coverage.values()),
        "min_us": min(wait_us), "p50_us": median(wait_us), "max_us": max(wait_us),
        "events": len(wait_us),
    }
    return result


def main(path):
    meta = json.loads((path / "diagnostic-result.json").read_text())
    if not (meta["complete"] and meta["initial_position"] == 16384 and meta["mode_b_steps"] == 1 and
            meta.get("target_hc_ring_slots") == 80):
        raise ValueError("Expected steady Mode B AgentX 16K on TP8 HC80")
    ranks = decode_ranks(path / "mode-b", 8, meta["trace_cap_per_core"], target_hc_ring=True)
    return {
        "ranks": [review_rank(report) for report in ranks], "fallback": 0,
        "mode_a_ms": meta["mode_a_ms_per_step"], "mode_b_ms": meta["mode_b_ms_per_step"],
        "numeric_parity": meta["numeric_parity"], "probe_overhead_ms": meta["probe_overhead_ms"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    print(json.dumps(main(parser.parse_args().capture), indent=2))
