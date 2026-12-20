#!/usr/bin/env python3
"""Prepare rank-zero LM/Markov golden rows from archived 1017 activations."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT.parent / "wave16-sol-cut345" / "p4v-v15a"
sys.path.insert(0, str(REF / "src"))
sys.argv, out_args = [sys.argv[0], "--tp", "8"], sys.argv[1:]

from models.deepseek_v4_1_flash_lowlat.checkpoint_weights import Checkpoint

sys.path.insert(0, str(ROOT / "track3-moe-mla"))
from pack_weights import convert_expert, open_weights

PACK = Path("/data/disk2/shared/DeepSeek-V4.1-Flash-1017-lowlat-tp8")
SLOT72 = REF.parent / "issues/simpler-3764-swimlanes/slot72-pure-tp8-v3full/pure-timing.json"
VOCAB, K, ROWS, PANEL = 16160, 5120, 7, 128


def as_float(bf16):
    return (np.asarray(bf16, dtype=np.uint32) << 16).view(np.float32)


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    source = json.loads((PACK / "manifest.json").read_text())["source_checkpoint"]
    ref = Checkpoint(Path(source))
    paths = [REF / "forensics/slot71/frozen-first-draft-hidden.pt",
             REF / "forensics/c6/repo-coding-16k-A-first-draft-hidden.pt"]
    rows = []
    for path in paths:
        data = torch.load(path, mmap=True, weights_only=True)[0, 0]
        if data.ndim != 2 or data.shape[1] != K or not torch.isfinite(data.float()).all():
            raise ValueError(f"Invalid archived activations at {path}")
        rows.append(data.contiguous().to(torch.bfloat16))
    values = torch.cat(rows)[:ROWS]
    if values.shape != (ROWS, K):
        raise ValueError("Expected seven archived real rows for a rank-local projection")
    values.view(torch.uint16).numpy().tofile(out / "hidden.bf16")
    x = values.float().numpy()
    raw_head = ref.locate("head.weight")
    raw = np.memmap(raw_head.shard, mode="r", offset=raw_head.start, dtype=np.uint16, shape=raw_head.shape)
    logits = np.empty((ROWS, VOCAB), dtype=np.float32)
    for col in range(0, VOCAB, PANEL):
        stop = min(col + PANEL, VOCAB)
        weight = as_float(raw[col:stop])
        scores = x[:, :PANEL] @ weight[:, :PANEL].T
        for k in range(PANEL, K, PANEL):
            scores += x[:, k:k + PANEL] @ weight[:, k:k + PANEL].T
        logits[:, col:stop] = scores
    logits.tofile(out / "lm.f32")

    def checkpoint_bits(name):
        t = ref.locate(name)
        return np.memmap(t.shard, mode="r", offset=t.start, dtype=np.uint16, shape=t.shape)

    w1 = checkpoint_bits("mtp.2.markov_head.embed.weight")
    w2 = as_float(checkpoint_bits("mtp.2.markov_head.head.weight")[:VOCAB])
    step = json.loads(SLOT72.read_text())["cold"]["rounds"][0]
    anchor = step["proposals"][0]
    predecessor = anchor
    ids = []
    for row in range(ROWS):
        adjusted = logits[row] + w2 @ as_float(w1[predecessor])
        predecessor = int(np.argmax(adjusted))
        ids.append(predecessor)
    np.array([anchor, *ids], dtype="<i4").tofile(out / "markov.i32")
    carrier = open_weights(draft=True)
    with (out / "experts.u8").open("wb") as stream:
        for layer in range(3):
            for expert in (0, 127):
                for bank in convert_expert(carrier, 0, layer, expert, draft=True):
                    bank.tofile(stream)
    (out / "sources.json").write_text(json.dumps({
        "mode": "single-rank independent LM and Markov operations",
        "weights": str(source),
        "activation_files": [str(path) for path in paths],
        "rows_used": [min(ROWS, len(rows[0])), max(0, ROWS - len(rows[0]))],
        "anchor_receipt": str(SLOT72),
        "position": step["position"],
    }, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(out_args[0]))
