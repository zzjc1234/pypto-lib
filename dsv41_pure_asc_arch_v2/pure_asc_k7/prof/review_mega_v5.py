"""Verify steady TP8 HC80, Source remap, and the seven table-backed Markov rounds."""
import argparse
import json
from collections import Counter
from pathlib import Path

from export_swimlane import SOURCE_LAYERS, decode_ranks
from review_route_c_hc80 import review_rank as review_route_c


def stage_details(events, wanted):
    return [(detail & 255, detail >> 8) for _, _, stage, detail in events if stage == wanted]


def review_rank(rank):
    result = review_route_c(rank)
    endpoints = [(layer, ffn) for layer in range(40) for ffn in range(2)]
    async_ready = any(stage == 94 for lane in rank["lanes"] for _, _, stage, _ in lane)
    source = [(layer, 1) for layer in SOURCE_LAYERS]
    for lane, events in enumerate(rank["lanes"]):
        stages = Counter(stage for _, _, stage, _ in events)
        actual = {
            28: stage_details(events, 28),
            60: stage_details(events, 60),
            50: stage_details(events, 50),
            78: stage_details(events, 78),
        }
        publish = endpoints if lane == 3 else []
        if async_ready:
            publish = [(layer, int(lane == 39)) for layer in range(40)] if lane in (3, 39) else []
        expected = {
            28: publish,
            60: [(39, 1)] if lane == 3 else [],
            50: source,
            78: [(step, 0) for step in range(7)] if lane == 33 else [],
        }
        if actual != expected:
            raise ValueError(f"rank {rank['rank']} lane {lane} invalid HC80, remap or Markov coverage")
        if stages[68] or any(aux in (3, 4) for _, aux in stage_details(events, 45)):
            raise ValueError(f"rank {rank['rank']} lane {lane} issued a legacy bank wait")
    result.update(hc80_pulls=80 * 64, hc80_ready=80, hc80_done=1,
                  source_vector_plan_invocations=len(SOURCE_LAYERS) * 64, markov_table_rounds=7)
    return result


def main(archive):
    meta = json.loads((archive / "diagnostic-result.json").read_text())
    if not (meta["complete"] and meta["initial_position"] == 16384 and meta["mode_b_steps"] == 1 and
            meta.get("target_hc_ring_slots") == 80 and meta.get("onehop_stage_ids") == [67, 28, 60] and
            meta.get("onehop_lease_lanes") == 0):
        raise ValueError("Unexpected steady 1017 TP8 capture")
    ranks = decode_ranks(archive / "mode-b", 8, meta["trace_cap_per_core"], target_hc_ring=True)
    reports = [review_rank(rank) for rank in ranks]
    return {
        "ranks": reports, "fallback": 0,
        "mode_a_ms": meta["mode_a_ms_per_step"], "mode_b_ms": meta["mode_b_ms_per_step"],
        "numeric_parity": meta["numeric_parity"], "probe_overhead_ms": meta["probe_overhead_ms"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    print(json.dumps(main(parser.parse_args().capture), indent=2))
