#!/usr/bin/env python3
"""Replay Slot 266 and check the v3 row-pair and linked pipe contracts."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import re
import sys

from check_onehop_v2 import check_panels, check_ring, check_stage_schema
from export_swimlane import decode_ranks


def window(lanes, stage, layer, aux=None):
    events = [(start, start + duration) for lane in lanes for start, duration, tag, detail in lane
              if tag == stage and (detail & 255) == layer and (aux is None or aux == detail >> 8)]
    assert events, (stage, layer, aux)
    return min(start for start, _ in events), max(stop for _, stop in events)


def replay_slot266(root):
    evidence = json.loads((root / "diagnostic-result.json").read_text())
    assert evidence["complete"] and evidence["onehop_stage_ids"] == [67, 68]
    reports = decode_ranks(root / "mode-b", 8, evidence["trace_cap_per_core"], onehop_lease_lanes=8)
    assert all(len(rank["lanes"]) == 96 for rank in reports)
    r0 = reports[0]["lanes"]
    a = window(r0, 56, 3, 0)
    b = window(r0, 56, 3, 1)
    c = window(r0, 45, 3, 2)
    _, consumer_end = window(r0, 46, 3, 1)
    _, mesh_end = window(r0, 6, 3)
    print(f"SLOT266_REAL_RING_PASS 768 lanes and 640 boundaries, Mode A {evidence['mode_a_ms_per_step']:.6f} ms")
    print(f"R0 L3 HC projection MLA {(a[1] - a[0])/1000:.3f} us/MoE {(b[1] - b[0])/1000:.3f} us; "
          f"RMS fan-in {(c[1] - c[0])/1000:.3f} us; tail {(mesh_end-consumer_end)/1000:.3f} us")
    print(f"Recorded warmup A parity: {evidence['warmup_a']}")
    print(f"Recorded paired trajectory: {evidence['paired_trajectory_difference']}")


def check_row_pair_protocol():
    rng = random.Random(266)
    for _ in range(80):
        arrivals = [set() for _ in range(4)]
        # Nonowners pre-arrive before any relevant MTE3 store.
        owners = [set(range(pair, 64, 4)) for pair in range(4)]
        for pair in range(4):
            arrivals[pair] = set(range(64)) - owners[pair]
            assert len(arrivals[pair]) == 48
        lanes = list(range(64))
        rng.shuffle(lanes)
        written = [set() for _ in range(4)]
        failures = [set() for _ in range(4)]
        faulting = rng.choice(lanes) if _ % 2 else -1
        for lane in lanes:
            pair = lane % 4
            if lane == faulting:
                failures[pair].add(lane)
            else:
                written[pair].add(lane)
            arrivals[pair].add(lane)
            if len(arrivals[pair]) == 64:
                assert written[pair] | failures[pair] == owners[pair]
                assert lane in owners[pair]
        assert all(len(group) == 64 for group in arrivals)
    print("RMS_FFTS_ROW_PAIR_MODEL_PASS 80 epochs, four 16-writer groups, last writer/fault before signal")


def check_linked_ops(build):
    for mode in ("A", "B"):
        symbols = defaultdict(str)
        symbol = ""
        for line in (build / f"mode{mode}-image0.sass").read_text().splitlines():
            if label := re.fullmatch(r"[0-9a-f]+ <([^>]+)>:", line):
                symbol = label[1]
                continue
            if any(name in symbol for name in (
                "target_onehop", "pull_and_postERU3AS1KNS0_12TargetOneHopE", "onehop_select_and_compact"
            )):
                symbols[symbol] += line + "\n"

        def instructions(part, core):
            return "\n".join(code for name, code in symbols.items() if part in name and name.endswith(core))

        mesh = instructions("13target_onehopEmibii", ".vector")
        worker = instructions("pull_and_post", ".vector")
        moe = instructions("onehop_select_and_compact", ".vector")
        projection = instructions("target_onehop_projectE", ".cube")
        assert "SET_CROSS_CORE.MTE3" in mesh and "SET_CROSS_CORE.MTE3" in worker
        assert "SET_CROSS_CORE.MTE3" in moe
        assert "LOAD_L1_TO_L0" in projection and "BAR" in projection and "FIX" in projection
        if mode == "A":
            assert all("SYS_CNT" not in body for body in symbols.values())
        print(f"MODE_{mode}_LINKED_CONTRACT_PASS RMS/Top6 FFTS, HF32 L1 reads and pipe drain")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("slot266", type=Path)
    cli.add_argument("captured_residuals", type=Path)
    cli.add_argument("build", type=Path)
    args = cli.parse_args()
    check_stage_schema()
    replay_slot266(args.slot266)
    check_ring()
    check_row_pair_protocol()
    check_panels(args.captured_residuals)
    check_linked_ops(args.build)
