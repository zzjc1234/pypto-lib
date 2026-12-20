"""Produce one in-memory adaptive-MoE bank from the read-only TP8 files."""

from dataclasses import dataclass
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pack_weights import convert_expert, open_weights


@dataclass(frozen=True)
class Bank:
    expert: int
    w13: object
    w13_scale: object
    w2: object
    w2_scale: object


def iter_draft_banks(rank, layer, expert_ids=range(128)):
    """Yield bytes to upload into the matching device bank offset.

    The four large 1017 files remain mapped read-only. Consume each bank
    before continuing to bound host staging memory to one expert.
    """
    weights = open_weights(draft=True)
    for expert in expert_ids:
        yield Bank(expert, *convert_expert(weights, rank, layer, expert, draft=True))
