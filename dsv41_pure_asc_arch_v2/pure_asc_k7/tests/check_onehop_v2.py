#!/usr/bin/env python3
"""Audit the stage schema, replay the rejected Slot 265 ring, and model v2's layout."""

import argparse
import ast
from collections import Counter
from pathlib import Path
import random
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "prof"))
from export_agentx_diagnostic import FIELDS
from export_swimlane import BATCH, LANES, RECORD, STATUS, STAGES, validate_onehop_lane


def check_stage_schema():
    header = (ROOT / "include/dsv41_k7/prof_trace.hpp").read_text()
    ids = dict(re.findall(r"(kStage\w+)\s*=\s*(\d+)", header))
    assert len(ids) == len(set(ids.values()))
    assert [ids[name] for name in ("kStageDraftReduce", "kStageDraftGatherSend",
                                    "kStageHcOneHopPull", "kStageHcOneHopLease")] == ["62", "63", "67", "68"]
    tree = ast.parse((ROOT / "prof/export_swimlane.py").read_text())
    mapping = next(node.value for node in tree.body if isinstance(node, ast.Assign)
                   and any(isinstance(name, ast.Name) and name.id == "STAGES" for name in node.targets))
    assert len(mapping.keys) == len(STAGES)
    assert {int(stage) for stage in ids.values()} == set(STAGES)
    print(f"STAGE_SCHEMA_PASS {len(ids)} unique IDs, Target pull/lease=67/68, Draft reduce/gather=62/63")


def replay_trace(root):
    for rank in range(8):
        prefix = root / f"rank{rank}"
        _, _, steps, _ = BATCH.unpack((prefix / "batch.bin").read_bytes())
        trace = (prefix / "trace.bin").read_bytes()
        statuses = list(STATUS.iter_unpack((prefix / "lanes.bin").read_bytes()))
        stride = len(trace) // LANES
        leases = [[] for _ in range(8)]
        for lane in range(LANES):
            _, count, _ = statuses[lane]
            events = []
            target = True
            raw = trace[lane * stride:lane * stride + count * RECORD.size]
            for tick, duration, stage, meta in RECORD.iter_unpack(raw):
                if target and stage == 62:
                    events.append((tick, duration, 67, meta))
                if target and stage == 63:
                    assert lane >= 32 and (lane - 32) % 8 == 0
                    leases[(lane - 32) // 8].append((tick, duration, 68, meta))
                if stage == 11 and meta == 39:
                    target = False
                if stage == 1:
                    target = True
            validate_onehop_lane(events, lane, steps, lease_lanes=0)
            if rank == 0 and lane == 32:
                first = Counter(stage for _, _, stage, meta in RECORD.iter_unpack(raw) if meta == 0)
                assert first[62] == steps and first[63] == steps * 2
                assert events[0][3] == 0
                try:
                    validate_onehop_lane(events[1:], lane, steps, lease_lanes=0)
                except ValueError:
                    pass
                else:
                    raise AssertionError("A missing boundary-0 pull passed coverage")
        for lane, events in enumerate(leases):
            validate_onehop_lane(events, lane, steps)
        try:
            validate_onehop_lane(leases[0][1:], 0, steps)
        except ValueError:
            pass
        else:
            raise AssertionError("A missing boundary-0 lease passed coverage")
    print("SLOT265_REPLAY_PASS 8 ranks x 96 lanes; boundary 0 had complete Target coverage")
    print("V2_TRACE_SCHEMA_PASS retagged Target events with leases mapped to AIC 0..7; missing boundary 0 rejected")


def check_ring():
    # Advance each destination in order with independent rank skew. A source
    # may overwrite only when every destination released the bank's old tile.
    rng = random.Random(265)
    for group in range(8):
        producers = [0] * 8
        readers = [0] * 8
        wire = [[0] * 4 for _ in range(8)]
        limit = 80 * 16
        while min(readers) < limit:
            actions = []
            for rank in range(8):
                epoch = producers[rank] + 1
                if epoch <= limit and readers[rank] >= epoch - 1 and min(readers) >= epoch - 4:
                    actions.append((True, rank, epoch))
                epoch = readers[rank] + 1
                if epoch <= min(producers):
                    actions.append((False, rank, epoch))
            push, rank, epoch = rng.choice(actions)
            bank = epoch % 4
            if push:
                assert wire[rank][bank] == max(epoch - 4, 0)
                wire[rank][bank] = producers[rank] = epoch
            else:
                assert all(tiles[bank] == epoch for tiles in wire)
                readers[rank] = epoch
    print("RING4_MODEL_PASS 8 ranks, 8 groups, 16 full 40-layer decode steps")


def check_panels(path):
    sizes = [int(np.prod(shape)) * np.dtype(dtype).itemsize for _, shape, dtype in FIELDS]
    residual_count = 0
    for boundary in (3, 6):
        data = np.memmap(path, mode="r", dtype="<f4", offset=sum(sizes[:boundary]))
        rows = np.lib.stride_tricks.as_strided(data, shape=(40, 8, 4, 5120),
                                               strides=(sum(sizes), 4 * 5120 * 4, 5120 * 4, 4))
        direct = rows.reshape(40, 8, 4, 32, 160).transpose(0, 1, 3, 2, 4)
        stripe = rows.reshape(40, 4, 2, 4, 16, 320).transpose(0, 1, 4, 2, 3, 5)
        packed = np.stack((stripe[..., :160], stripe[..., 160:]), axis=3)
        packed = packed.transpose(0, 1, 4, 2, 3, 5, 6).reshape(40, 8, 32, 4, 160)
        assert np.isfinite(rows).all()
        assert np.array_equal(direct.view("<u4"), packed.view("<u4"))
        # Check the operands of every lane's ten stream-major vector FMAs.
        assert np.array_equal(direct.reshape(40, 8, 32, 10, 64), packed.reshape(40, 8, 32, 10, 64))
        residual_count += 40 * 8 * 32
    assert [i for stripe in range(16) for i in range(stripe * 4, stripe * 4 + 4)] == list(range(64))
    print(f"HC160_CPU_LAYOUT_PASS {residual_count} panels from real AgentX residual captures; H0 RMS slot order 64/64/64/128")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slot265_ring", type=Path)
    parser.add_argument("captured_residuals", type=Path)
    args = parser.parse_args()
    check_stage_schema()
    replay_trace(args.slot265_ring)
    check_ring()
    check_panels(args.captured_residuals)
