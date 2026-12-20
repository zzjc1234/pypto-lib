#!/usr/bin/env python3
"""Check the Draft and Engram overlap events emitted by the Slot 249 descendant."""
import argparse
from collections import Counter
import json
from pathlib import Path

from export_swimlane import decode_ranks


def check(root, ranks=None):
    meta = json.loads((root / 'diagnostic-result.json').read_text())
    if ranks is None:
        ranks = decode_ranks(root / 'mode-b', 8, meta['trace_cap_per_core'],
                         onehop_lease_lanes=meta.get('onehop_lease_lanes', 0),
                         target_hc_ring=meta.get('target_hc_ring_slots') == 80)
    report = []
    for rank in ranks:
        observed = Counter()
        for lane, records in enumerate(rank['lanes']):
            for _, _, stage, detail in records:
                if stage in (69, 70, 71):
                    observed[lane, stage, detail & 255, detail >> 8] += 1
        expected = Counter({(lane, 69, layer, half): 1 for lane in range(32, 96)
                            for layer in range(3) for half in range(2)})
        for layer in (1, 14):
            for cluster in range(32):
                for role in (1, 2):
                    worker = (cluster if role == 2 else 15 + cluster) if cluster < 15 else 2 * cluster + role - 1
                    if worker < 48:
                        expected[32 + 2 * cluster + role - 1, 70, layer, 0] = 1
            for lane in range(32):
                expected[lane, 71, layer, 0] = 1
        if observed != expected:
            missing = list((expected - observed).items())[:8]
            excess = list((observed - expected).items())[:8]
            raise ValueError(f'Rank {rank["rank"]} coverage mismatch. Missing {missing}. Excess {excess}')
        report.append({'rank': rank['rank'], 'draft_onehop': 384, 'engram_lookup_ahead': 96,
                       'engram_project_ahead': 64})
    return {'coverage': report, 'numeric_parity': meta['numeric_parity'],
            'probe_overhead_ms': meta['probe_overhead_ms']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('agentx', type=Path)
    print(json.dumps(check(parser.parse_args().agentx), indent=2))
