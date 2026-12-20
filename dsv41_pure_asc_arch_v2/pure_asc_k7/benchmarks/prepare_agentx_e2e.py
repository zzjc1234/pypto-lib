#!/usr/bin/env python3
"""Materialize the real AgentX TP8 restore bundle for the native launcher."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = ROOT.parent
REQUEST = SCRATCH / "wave10b-tp8-881-integrate/inputs/agentx-sample0.pt"
REFERENCE = SCRATCH / "repro-pr2027/results/production-29/agentx-sample0"
CHECKPOINT = Path("/data/disk2/models/DeepSeek-V4.1-Flash-1017/model.safetensors.index.json")
IDENTITY = "b46a581365905b9247de54673933fb0998529d38f0bc044850f0c2e6353372cf"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    request = torch.load(REQUEST, mmap=True, weights_only=True)
    prompt = request["prompt"]
    digest = sha256(json.dumps(prompt, separators=(",", ":")).encode()).hexdigest()
    if digest != IDENTITY or len(prompt) != 16384 or request["state"]["state_meta"][:, 0, 3].tolist() != [16384] * 8:
        raise ValueError("Expected the committed 16K AgentX snapshot on all ranks")

    archive = [json.loads((REFERENCE / f"rank-{rank}.json").read_text()) for rank in range(8)]
    ids = archive[0]["ids"]
    for rank, record in enumerate(archive):
        if record["input_ids_sha256"] != digest or record["ids"] != ids or record["first_token"] != request["anchor"]:
            raise ValueError(f"Rank {rank} has a different AgentX token reference")
    if len(ids) < 160 or ids[0] != request["anchor"]:
        raise ValueError("Expected the real reference anchor and enough tokens for a 20-step batch")

    # Seed the eight verification lanes with reference tokens at the true
    # committed boundary. Subsequent proposals come from the native K7 tail.
    seed = args.out / "seed"
    seed.mkdir(parents=True, exist_ok=False)
    fixture = {"position": 16384, "context": 16384, "history": prompt[-3:], "proposals": ids[:8],
               "lineage": "committed_prefill_plus_recorded_verification_ids", "prompt_sha256": digest,
               "checkpoint_index": sha256(CHECKPOINT.read_bytes()).hexdigest()}
    (seed / "fixture.json").write_text(json.dumps(fixture, indent=2) + "\n")
    subprocess.run([sys.executable, "-B", str(ROOT / "track1-engine/prepare_k7_control_fixture.py"),
                    "--fixture", str(seed), "--request", str(REQUEST),
                    "--out", str(args.out / "prepare"), "--native-cache", str(args.out / "cache")], check=True)
    out = {"case": "agentx-sample0", "checkpoint": "DeepSeek-V4.1-Flash-1017",
           "checkpoint_index": fixture["checkpoint_index"], "prompt_sha256": digest,
           "position": 16384, "seed_verification_ids": ids[:8], "ids": ids,
           "source": str(REFERENCE), "ranks_checked": 8}
    temporary = args.out / "reference.json.new"
    temporary.write_text(json.dumps(out, indent=2) + "\n")
    temporary.replace(args.out / "reference.json")
    print(f"AGENTX_E2E_INPUTS_READY position=16384 ranks=8 reference_tokens={len(ids)} dir={args.out}")


if __name__ == "__main__":
    main()
