#!/usr/bin/env python3
"""Fast (<1s) Draft 3L + Tail breakdown report from Mode B traces."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from export_swimlane import decode_ranks

STAGES = {
    20: "tail_total",
    29: "target_lm_head",
    30: "accept_context",
    31: "draft_3l",
    32: "draft_lm_head",
    33: "markov_commit",
    34: "draft_attn",
    35: "draft_h0",
    36: "draft_moe",
    37: "draft_h1",
    38: "target_norm",
    39: "target_project",
    40: "target_vocab",
    41: "verify_promote",
    42: "context",
    43: "markov",
    44: "commit",
    53: "draft_qkv",
    54: "draft_window",
    55: "draft_attn_out",
    69: "draft_onehop_pull",
    78: "markov_round",
    110: "draft_pipeline_gate",
    112: "draft_target_norm_ahead",
}


def summarize_tail(root: Path):
    meta = json.loads((root / "diagnostic-result.json").read_text())
    ranks = decode_ranks(root / "mode-b", 8, meta["trace_cap_per_core"], target_hc_ring=True)
    per_rank = []
    for r in ranks:
        # Aggregate max across lane 0 (Cube0) and lane 32 (AIV0) for outer stages
        # since Draft LM Head (#32) is Cube-dominant while AIV0 may lead/lag.
        lane0 = defaultdict(float)
        lane32 = defaultdict(float)
        layer_totals = defaultdict(lambda: defaultdict(float))
        for b, d, st, m in r["lanes"][0]:
            if st in STAGES:
                lane0[STAGES[st]] += d / 1000.0
        for b, d, st, m in r["lanes"][32]:
            if st in STAGES:
                name = STAGES[st]
                lane32[name] += d / 1000.0
                if st in (34, 35, 36, 37, 53, 54, 55):
                    layer_totals[f"L{m & 255}"][name] += d / 1000.0
        merged = {k: max(lane0.get(k, 0.0), lane32.get(k, 0.0)) for k in set(lane0) | set(lane32)}
        # Markov rounds (#78) are logged on cluster 0 role 2 (lane 33)
        markov_rounds = [d / 1000.0 for _, d, st, _ in r["lanes"][33] if st == 78]
        # Pull / gate max across AIV lanes (32..95)
        pull_by_hop = defaultdict(list)
        gate_by_hop = defaultdict(list)
        for lane in range(32, 96):
            for _, d, st, m in r["lanes"][lane]:
                if st == 69:
                    pull_by_hop[(m & 255, m >> 8)].append(d / 1000.0)
                elif st == 110:
                    gate_by_hop[(m & 255, m >> 8)].append(d / 1000.0)
        entry = {
            "rank": r["rank"],
            "stages_us": {k: round(v, 3) for k, v in sorted(merged.items())},
            "aiv0_stages_us": {k: round(v, 3) for k, v in sorted(lane32.items())},
            "cube0_stages_us": {k: round(v, 3) for k, v in sorted(lane0.items())},
            "layers_us": {l: {k: round(v, 3) for k, v in sorted(d.items())}
                          for l, d in sorted(layer_totals.items())},
            "markov_rounds_us": [round(x, 3) for x in markov_rounds],
            "markov_rounds_sum_us": round(sum(markov_rounds), 3),
            "draft_hc_sum_us": round(lane32["draft_h0"] + lane32["draft_h1"], 3),
            "pull_hop_max_sum_us": round(sum(max(v) for v in pull_by_hop.values()), 3),
            "gate_hop_max_sum_us": round(sum(max(v) for v in gate_by_hop.values()), 3),
        }
        per_rank.append(entry)

    worst_tail = max(per_rank, key=lambda x: x["stages_us"].get("tail_total", 0.0))
    worst_draft = max(per_rank, key=lambda x: x["stages_us"].get("draft_3l", 0.0))
    mode_a_ms = meta["mode_a_ms_per_step"]
    mode_b_ms = meta["mode_b_ms_per_step"]
    summary = {
        "baseline_slot508_mode_a_ms": 4.4934587478637695,
        "mode_a_ms": mode_a_ms,
        "mode_b_ms": mode_b_ms,
        "delta_us_vs_slot508": round((mode_a_ms - 4.4934587478637695) * 1000.0, 2),
        "worst_tail_rank": worst_tail["rank"],
        "worst_tail_us": worst_tail["stages_us"].get("tail_total", 0.0),
        "worst_draft3l_rank": worst_draft["rank"],
        "worst_draft3l_us": worst_draft["stages_us"].get("draft_3l", 0.0),
        "rank0": per_rank[0],
        "per_rank": per_rank,
    }
    (root / "draft3l-tail-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    r0 = per_rank[0]["stages_us"]
    print(
        f"DRAFT3L_SUMMARY modeA={mode_a_ms:.4f}ms ({summary['delta_us_vs_slot508']:+.1f}us vs 508) "
        f"modeB={mode_b_ms:.4f}ms | worstTail={summary['worst_tail_us']:.1f}us(r{summary['worst_tail_rank']}) "
        f"worstDraft3L={summary['worst_draft3l_us']:.1f}us(r{summary['worst_draft3l_rank']}) | "
        f"r0: tgtHead={r0.get('target_lm_head',0):.1f} accCtx={r0.get('accept_context',0):.1f} "
        f"(ver={r0.get('verify_promote',0):.1f} ctx={r0.get('context',0):.1f}) "
        f"draft3L={r0.get('draft_3l',0):.1f} (attn={r0.get('draft_attn',0):.1f} "
        f"moe={r0.get('draft_moe',0):.1f} hc={per_rank[0]['draft_hc_sum_us']:.1f}) "
        f"dftHead={r0.get('draft_lm_head',0):.1f} mkvCmt={r0.get('markov_commit',0):.1f} "
        f"(mkv7={per_rank[0]['markov_rounds_sum_us']:.1f} cmt={r0.get('commit',0):.1f})",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    summarize_tail(p.parse_args().root)
