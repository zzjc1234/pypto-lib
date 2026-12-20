#!/usr/bin/env python3
"""Audit in-place 1017 Draft/LM bytes and the native K7 build using archived inputs."""

from contextlib import ExitStack
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
SPRINT = ROOT.parents[1]
SCRATCH = SPRINT.parent
TRACK1 = SPRINT / "track1-engine"
ARCHIVE = SCRATCH / "wave16-sol-cut345/p4v-v15a/forensics/slot71/frozen-first-draft-hidden.pt"
SLOT72 = SCRATCH / "wave16-sol-cut345/issues/simpler-3764-swimlanes/slot72-pure-tp8-v3full/pure-timing.json"
MODEL = SCRATCH / "wave16-sol-cut345/p4v-v15a/src"
sys.path.insert(0, str(TRACK1))
sys.path.insert(0, str(MODEL))
# The reference weight packer reads TP shape during module import.
sys.argv[1:] = ["--tp", "8"]

from tp8_weights import ROUTED_SHAPES, TP8Pack
from models.deepseek_v4_1_flash_lowlat.checkpoint_weights import Checkpoint, pack_routed_tp_shard
sys.path.insert(0, str(TRACK1.parent / "track3-moe-mla"))
from pack_weights import convert_expert, mx_b, open_weights

HIDDEN = 5120
VOCAB = 16160
PANEL = 128
FRAC = 16


def read_symbols(path, *, dynamic=False):
    flag = "--dyn-syms" if dynamic else "-s"
    return subprocess.check_output(("readelf", flag, "-W", path), text=True)


def audit_abi():
    result = {}
    for mode in ("a", "b"):
        image = ROOT / "build" / f"libtrack3_head_{mode}.so"
        symbol = f"launch_track3_head_{mode}"
        if symbol not in read_symbols(image, dynamic=True):
            raise ValueError(f"Missing direct native launcher {symbol}")
        result[mode] = {"file": image.name, "launch": symbol, "sha256": sha256(image.read_bytes()).hexdigest()}
    for source_name, symbol in (
        ("markov_k7_abi.o", "run_markov_k7"),
        ("control_k7_abi.o", "accept_k7"),
        ("control_k7_abi.o", "commit_k7"),
    ):
        native = set(subprocess.check_output(
            ("strings", TRACK1 / "build" / source_name), text=True).splitlines())
        for core in ("cube", "vec"):
            leaf = read_symbols(ROOT / "build" / f"control_{core}.o")
            expected = {line.split()[-1] for line in leaf.splitlines() if symbol in line and " UND " in line}
            arch = "cube" if core == "cube" else "vector"
            if len(expected) != 1 or not any(f"{name}.{arch}" in native for name in expected):
                raise ValueError(f"{core}: missing exact Track 1 symbol for {symbol}")
    result["markov_bytes"] = 536
    result["markov_offsets"] = {"score": 48, "confidence": 104, "select": 160, "embedding": 496, "receipt": 528}
    return result


def audit_draft_weights(pack):
    checkpoint = Checkpoint(pack.checkpoint)
    adaptive = open_weights(draft=True)
    result = {}
    for layer in range(3):
        count = 0
        compact_count = 0
        for expert in (0, 127):
            key = f"mtp.{layer}.ffn.experts.{expert}"
            with ExitStack() as stack:
                handles = {}
                stack.callback(lambda: [handle.close() for handle in handles.values()])
                raw = [checkpoint.read(f"{key}.{kind}.{field}", handles).view(torch.uint8).numpy()
                       for field in ("weight", "scale") for kind in ("w1", "w3", "w2")]
            for rank in range(8):
                actual = pack.routed_layer(rank, layer, draft=True)
                expected = pack_routed_tp_shard(*raw, rank)
                for name, array in zip(ROUTED_SHAPES, expected, strict=True):
                    size = prod(ROUTED_SHAPES[name][0])
                    with actual[name].view() as data:
                        offset = expert * size
                        if data[offset:offset + size] != memoryview(array.reshape(-1).view(np.uint8)):
                            raise ValueError(f"Draft weight mismatch in {key}, rank {rank}, {name}")
                    count += size
                # Bring-up consumes the original FP4/E8M0 coordinates.
                # Compare the device-ready compact bank with a direct view
                # of the model checkpoint, independent of the TP8 repacker.
                gate, up, down, sg, su, sd = raw
                begin, end = rank * 288, (rank + 1) * 288
                native13 = np.stack([wt[begin:end].reshape(288, 80, 32).transpose(1, 0, 2)
                                     for wt in (gate, up)])
                scale13 = np.stack([mx_b(scale[begin:end].T) for scale in (sg, su)])
                packed_down = down[:, begin // 2:end // 2].reshape(32, 160, 144)
                prefix_down = packed_down[..., :128].reshape(32, 160, 4, 32).transpose(0, 2, 1, 3)
                native2 = np.concatenate((prefix_down.reshape(32, 20480),
                                          packed_down[..., 128:].reshape(32, 2560)), axis=1)
                down_scales = sd[:, begin // 32:end // 32].reshape(32, 160, 9)
                scale2 = np.stack([np.concatenate((mx_b(owner[:, :8].T).reshape(-1), owner[:, 8]))
                                   for owner in down_scales])
                actual_bank = convert_expert(adaptive, rank, layer, expert, draft=True)
                for actual_bytes, expected_bytes in zip(
                    actual_bank, (native13, scale13, native2, scale2), strict=True
                ):
                    if not np.array_equal(actual_bytes, expected_bytes):
                        raise ValueError(f"Adaptive Draft bank mismatch in {key}, rank {rank}")
                    compact_count += actual_bytes.nbytes
        result[str(layer)] = {"published_bytes": count, "adaptive_bytes": compact_count}
    return result


def bf16_to_f32(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def project_chunked(x, weight):
    output = x[:, :PANEL] @ weight[:, :PANEL].T
    for begin in range(PANEL, HIDDEN, PANEL):
        end = begin + PANEL
        output += x[:, begin:end] @ weight[:, begin:end].T
    return output


def audit_lm_head(pack):
    checkpoint = Checkpoint(pack.checkpoint)
    raw = checkpoint.locate("head.weight")
    if raw.shape != (8 * VOCAB, HIDDEN):
        raise ValueError(f"Unexpected checkpoint LM head shape {raw.shape}")
    dense = np.memmap(raw.shard, mode="r", offset=raw.start, dtype=np.uint16, shape=raw.shape)
    weights = np.memmap(pack.path("lm_head_weight"), mode="r", dtype=np.uint16,
                        shape=(8, VOCAB // FRAC, HIDDEN // FRAC, FRAC, FRAC))

    captured = torch.load(ARCHIVE, mmap=True, weights_only=True)
    x = captured[0, 0].float().contiguous().numpy()
    if not np.isfinite(x).all():
        raise ValueError("non-finite archived Draft activations")
    winner = np.full(x.shape[0], -1, dtype=np.int32)
    winner_score = np.full(x.shape[0], -np.inf, dtype=np.float32)
    checked = 0
    for col in range(0, VOCAB, PANEL):
        end = min(col + PANEL, VOCAB)
        # Reconstruct only one N panel. Each 128-K copy consumes eight
        # consecutive BF16 fractals per N16 band of this immutable view.
        slabs = weights[0, col // FRAC:end // FRAC]
        from_pack = slabs.transpose(0, 3, 1, 2).reshape(end - col, HIDDEN)
        from_checkpoint = dense[col:end]
        if not np.array_equal(from_pack, from_checkpoint):
            raise ValueError(f"LM packed source mismatch at vocab panel {col}")
        candidate = project_chunked(x, bf16_to_f32(from_pack))
        reference = project_chunked(x, bf16_to_f32(from_checkpoint))
        if not np.array_equal(candidate.view(np.uint32), reference.view(np.uint32)):
            raise ValueError(f"LM CPU FP32 panel mismatch at {col}")
        slot = np.argmax(candidate, axis=1)
        score = candidate[np.arange(x.shape[0]), slot]
        better = score > winner_score
        winner_score[better] = score[better]
        winner[better] = col + slot[better]
        checked += candidate.size
    if (winner < 0).any():
        raise ValueError("missing LM winner")
    return {"archive": str(ARCHIVE), "live_rows": x.shape[0],
            "weights_identical_bytes": VOCAB * HIDDEN * 2,
            "fp32_logits_identical": checked, "rank0_winners": winner.tolist(),
            "winner_score_bits": winner_score.view(np.uint32).tolist()}


def audit_s8_receipt():
    timing = json.loads(SLOT72.read_text())
    rounds = timing["cold"]["rounds"] + [row for run in timing["runs"] for row in run["rounds"]]
    valid = [row for row in rounds if len(row.get("proposals", ())) == 8 and row["position"] > 16000]
    if not valid:
        raise ValueError("no genuine S8 Slot 72 receipts")
    if any(not (1 <= len(row["accepted"]) <= 8) or not all(0 <= token < 8 * VOCAB for token in row["proposals"])
           for row in valid):
        raise ValueError("malformed archived accept or proposal receipt")
    transitions = 0
    for run in [timing["cold"], *timing["runs"]]:
        for previous, current in zip(run["rounds"], run["rounds"][1:]):
            count = len(current["accepted"])
            if current["position"] != previous["position"] + count:
                raise ValueError("S8 acceptance position mismatch")
            if previous["proposals"][1:count] != current["accepted"][:-1]:
                raise ValueError("S8 acceptance prefix mismatch")
            transitions += 1
    return {"archive": str(SLOT72), "rounds": len(valid), "acceptance_prefix_transitions": transitions,
            "accept_lengths": sorted({len(row["accepted"]) for row in valid}),
            "full_sampled_logits_available": False}


def main():
    pack = TP8Pack()
    result = {
        "abi": audit_abi(),
        "draft_weight_bytes_verified_by_layer": audit_draft_weights(pack),
        "lm": audit_lm_head(pack),
        "slot72_state": audit_s8_receipt(),
        "onboard": {"eligible": False, "reason": "no real S8 hidden + three Draft KV/activation snapshots with matching Pure TP8 placement"},
    }
    path = ROOT / "evidence/cpu-audit.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
