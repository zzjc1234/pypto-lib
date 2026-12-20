#!/usr/bin/env python3
"""Freeze Track 3 reference carriers for the physical-card rank sweep."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "track3-moe-mla"))
from pack_weights import convert_expert, open_weights

TARGET = ((0, 0), (0, 383), (39, 0), (39, 383))
DRAFT = ((0, 0), (1, 64), (2, 127))

target, draft = open_weights(), open_weights(draft=True)
with Path(sys.argv[1]).open("wb") as output:
    for rank in range(8):
        for layer, expert in TARGET:
            for bank in convert_expert(target, rank, layer, expert)[:2]:
                bank.tofile(output)
        for layer, expert in DRAFT:
            for bank in convert_expert(draft, rank, layer, expert, draft=True):
                bank.tofile(output)
