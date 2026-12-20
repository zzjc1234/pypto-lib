#!/usr/bin/env python3
"""Freeze independent Track 3 parity carriers from real Target experts."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "track3-moe-mla"))
from pack_weights import convert_expert, open_weights

EXPERTS = ((0, 0), (0, 383), (1, 17), (17, 128), (20, 255), (39, 0), (39, 383))

with Path(sys.argv[1]).open("wb") as output:
    weights = open_weights()
    for layer, expert in EXPERTS:
        payload, scales = convert_expert(weights, 0, layer, expert)[2:]
        payload.tofile(output)
        scales.tofile(output)
