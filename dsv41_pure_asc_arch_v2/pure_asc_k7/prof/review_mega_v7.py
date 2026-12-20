"""Validate the Hybrid Target leaf and every inherited v6r1 phase."""
import argparse
from collections import Counter
import json
from pathlib import Path

from export_swimlane import decode_ranks
from review_mega_v6 import review_rank as review_route_f

CUBE_STAGES = (79, 80, 81, 82, 83, 84, 85)
ROLE0_STAGES = (82, 86)
ROLE1_STAGES = (82,)
HYBRID_STAGES = set(CUBE_STAGES + ROLE0_STAGES + ROLE1_STAGES)


def review_rank(rank):
    report = review_route_f(rank)
    related = Counter()
    active_u, = rank["active_u"]
    for lane, records in enumerate(rank["lanes"]):
        role_stages = CUBE_STAGES if lane < 32 else ROLE0_STAGES if (lane - 32) % 2 == 0 else ROLE1_STAGES
        wanted = Counter((stage, layer, active_u[layer]) for stage in role_stages for layer in range(40))
        events = Counter((stage, detail & 255, detail >> 8) for _, _, stage, detail in records
                         if stage in HYBRID_STAGES)
        if events != wanted:
            raise ValueError(f"rank {rank['rank']} lane {lane}: incorrect Hybrid phase counts and U")
        related.update({stage: sum(count for (event, _, _), count in events.items() if event == stage)
                        for stage in role_stages})
    report["hybrid_phase_events"] = dict(related)
    return report


def main(path):
    meta = json.loads((path / "diagnostic-result.json").read_text())
    if not (meta["complete"] and meta["initial_position"] == 16384 and meta["mode_b_steps"] == 1 and
            meta.get("target_hc_ring_slots") == 80 and meta.get("onehop_stage_ids") == [67, 28, 60]):
        raise ValueError("Invalid 1017 AgentX 16K steady-state metadata")
    ranks = decode_ranks(path / "mode-b", 8, meta["trace_cap_per_core"], target_hc_ring=True)
    results = [review_rank(rank) for rank in ranks]
    wanted = 40 if meta.get("target_h0_projection_ahead") else 0
    if any(rank["h0_early_projection_layers"] != wanted for rank in results):
        raise ValueError("H0 projection coverage contradicts engine metadata")
    return {"ranks": results, "fallback": 0,
            "mode_a_ms": meta["mode_a_ms_per_step"], "mode_b_ms": meta["mode_b_ms_per_step"],
            "numeric_parity": meta["numeric_parity"], "probe_overhead_ms": meta["probe_overhead_ms"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    print(json.dumps(main(parser.parse_args().capture), indent=2))
