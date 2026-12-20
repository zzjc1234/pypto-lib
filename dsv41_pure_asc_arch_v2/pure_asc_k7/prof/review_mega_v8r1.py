"""Verify QNorm/RoPE and Window coverage on the original Target input path."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

from export_swimlane import SOURCE_LAYERS, decode_ranks
from review_mega_v7 import review_rank as review_inherited

MLA_FRONT = 91
WINDOW_HISTORY = 0x97


def check_lane(lane, records, mla_v13, source_front):
    cube = lane < 32
    phases = (0x90, 0x91, 0x92, 0x93, 0x94, 0x96) if cube else (0x90, 0x92, 0x93, 0x95, 0x96)
    expected = Counter((layer, phase) for layer in range(40) for phase in phases)
    if cube and mla_v13:
        expected.update((layer, 0x98) for layer in range(40))
    if not cube and (lane - 32) % 2 == 0:
        expected.update((layer, WINDOW_HISTORY) for layer in range(40)
                        if layer not in SOURCE_LAYERS or (source_front and lane >= (48 if layer > 20 else 64)))
    actual = Counter((detail & 255, detail >> 8) for _, _, stage, detail in records
                     if stage == MLA_FRONT and detail >> 8 < 0xa0)
    if actual != expected:
        raise ValueError(f"lane {lane}: missing {expected - actual}, extra {actual - expected}")


def review_rank(rank, early_h0, mla_v13):
    inherited = review_inherited(rank)
    if inherited["h0_early_projection_layers"] != (40 if early_h0 else 0):
        raise ValueError(f"rank {rank['rank']}: incomplete H0 projection coverage")
    phases = defaultdict(list)
    cores = defaultdict(set)
    envelopes = defaultdict(list)
    source_front = any(stage == MLA_FRONT and detail >> 8 == 0xa0
                       for _, _, stage, detail in rank["lanes"][0])
    for lane, records in enumerate(rank["lanes"]):
        try:
            check_lane(lane, records, mla_v13, source_front)
        except ValueError as error:
            raise ValueError(f"rank {rank['rank']} {error}") from error
        for tick, duration, stage, detail in records:
            layer, phase = detail & 255, detail >> 8
            if stage == MLA_FRONT:
                label = ("aic" if lane < 32 else "aiv", f"{phase:#x}")
                phases[label].append(duration / 1000)
                cores[label].add(lane)
            elif stage == 2 and phase == 0:
                envelopes[layer, "attention_hc"].append((tick, tick + duration))
            elif stage == 3 and phase in (0x60, 0x65):
                envelopes[layer, "front"].append((tick, tick + duration))
    inherited["mla_front_phases"] = {
        f"{role}:{phase}": {"min_us": min(times), "p50_us": median(times), "max_us": max(times),
                            "active_cores": len(cores[role, phase]), "events": len(times)}
        for (role, phase), times in sorted(phases.items())
    }
    for name in ("attention_hc", "front"):
        bounds = [envelopes[layer, name] for layer in range(40)]
        if any(len(bound) != 96 for bound in bounds):
            raise ValueError(f"rank {rank['rank']}: incomplete {name} timing")
        inherited[f"{name}_us"] = sum(max(end for _, end in bound) -
                                      min(start for start, _ in bound) for bound in bounds) / 1000
    inherited["attention_hc_plus_front_us"] = inherited["attention_hc_us"] + inherited["front_us"]
    return inherited


def main(path, early_h0, mla_v13):
    meta = json.loads((path / "diagnostic-result.json").read_text())
    if not (meta["complete"] and meta["initial_position"] == 16384 and meta["mode_b_steps"] == 1 and
            meta.get("target_hc_ring_slots") == 80 and meta.get("onehop_stage_ids") == [67, 28, 60] and
            bool(meta.get("target_h0_projection_ahead")) == early_h0):
        raise ValueError("Expected the frozen 1017 AgentX 16K TP8 mode and H0 selection")
    ranks = decode_ranks(path / "mode-b", 8, meta["trace_cap_per_core"], target_hc_ring=True)
    for rank in ranks:
        rank["target_hc_async_r1"] = bool(meta.get("target_hc_async_r1"))
        rank["t8_prime_clusters"] = meta.get("t8_prime_clusters")
    return {"ranks": [review_rank(rank, early_h0, mla_v13) for rank in ranks], "fallback": 0,
            "mode_a_ms": meta["mode_a_ms_per_step"], "mode_b_ms": meta["mode_b_ms_per_step"],
            "numeric_parity": meta["numeric_parity"], "probe_overhead_ms": meta["probe_overhead_ms"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--no-early-h0", action="store_true")
    parser.add_argument("--mla-v13", action="store_true")
    args = parser.parse_args()
    print(json.dumps(main(args.capture, not args.no_early_h0, args.mla_v13), indent=2))
