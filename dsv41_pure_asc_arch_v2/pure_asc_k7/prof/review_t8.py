"""Fail closed on execution, peer, bank and trajectory errors for Target T8."""
import argparse
from collections import Counter, defaultdict
import json
import math
from functools import reduce
from operator import or_
from pathlib import Path
from statistics import median
import struct

from export_swimlane import RECEIPT, decode_ranks

PHASES = {"warmup-a": 2, "mode-a-pair": 1, "mode-a": 6, "warmup-b": 2, "mode-b": 1}
PREFIX = [284, 305, 5117, 277]
FRESH = {0, 1, 14}
LANE = struct.Struct("<IIII48x")


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def golden(root):
    return {phase: [(root / phase / f"rank{rank}/steps.bin").read_bytes().hex() for rank in range(8)]
            for phase in PHASES}


def check_receipts(root, reference):
    observed = golden(root)
    diffs, paths = {}, {}
    for phase, count in PHASES.items():
        by_rank = []
        diffs[phase] = []
        for rank in range(8):
            where = f"{phase}/rank{rank}"
            lanes = list(LANE.iter_unpack((root / where / "lanes.bin").read_bytes()))
            require(len(lanes) == 96 and all(not fault and retired == 1 and hc == count * 80
                    and bool(n) == phase.endswith("-b") for fault, n, retired, hc in lanes), where + " lane")
            raw = bytes.fromhex(observed[phase][rank])
            ref = bytes.fromhex(reference[phase][rank])
            require(len(raw) == len(ref) == RECEIPT.size * count, where + " extent")
            changes = [i for i, (x, y) in enumerate(zip(raw, ref)) if x != y]
            diffs[phase].append(dict(rank=rank, bytes=len(raw), different_bytes=len(changes),
                                     first_byte=changes[0] if changes else None))
            trajectory = []
            for step, r in enumerate(RECEIPT.iter_unpack(raw)):
                require(r[3] > 16384 and 1 <= r[4] <= 8 and r[-2:] == (0, 8) and
                        40 * 6 <= r[-3] <= 40 * 48 and all(0 <= v < 129280 for v in r[6:14]),
                        f"{where} invalid S8 receipt {step}")
                trajectory.append(r[2:14] + r[-3:])
            by_rank.append(trajectory)
        require(all(t == by_rank[0] for t in by_rank), phase + " cross-rank trajectory disagreement")
        paths[phase] = by_rank[0]
    for a, b in (("warmup-a", "warmup-b"), ("mode-a-pair", "mode-b")):
        require(paths[a] == paths[b], f"{a} and {b} disagree")
    before = [r[-3] for r in RECEIPT.iter_unpack(bytes.fromhex(reference["mode-a"][0]))]
    after = [r[-3] for r in paths["mode-a"]]
    require(len(after) == len(before) == 6, "incomplete steady trajectory")
    delta = [v-u for u, v in zip(before, after)]
    per_rank = []
    for rank in range(8):
        old = [r[-3] for r in RECEIPT.iter_unpack(bytes.fromhex(reference["mode-a"][rank]))]
        new = [r[-3] for r in RECEIPT.iter_unpack(bytes.fromhex(observed["mode-a"][rank]))]
        per_rank.append(dict(rank=rank, baseline=old, candidate=new, delta=[v-u for u,v in zip(old,new)]))
    return {"different_bytes_vs_520": diffs, "per_rank_sum_u": per_rank, "cross_rank_match": True, "paired_match": True,
            "comm_fault_mask": 0, "slot520_sum_u": before, "candidate_sum_u": after,
            "sum_u_delta": delta, "six_step_total": [sum(before), sum(after)],
            "u_review": "compare per-layer U and trajectory" if any(delta) else "unchanged"}


def lane_receipts(lane, records, counts, rank, v6=False):
    cube = lane < 32
    restore = not cube and lane % 2 == 0
    want = Counter()
    for layer in range(40):
        want[102, layer, int(layer > 0)] = 1
        for aux in (2, 3):
            want[101, layer, aux] = 1
        if cube and layer < 39 and layer + 1 not in FRESH:
            want[105, layer, 1] = 1
        # Fixed 16-part replay, role-aware plan coverage and W2 wire.
        if cube and layer >= 2:
            for phase in (0x6c, 0x6d):
                want[4, layer, phase] = 2
        if not cube:
            want[5, layer, 0x6e] = 1
            for half in (0, 1):
                peer = rank ^ (lane - 31 if lane < 39 else 0)
                want[103, layer, (half << 7) | peer] = 1
                want[104, layer, half] = 1
        if lane >= 33 and lane % 2:
            cluster = (lane - 32) // 2
            if not v6:
                for slot in range(cluster, counts[layer], 32):
                    want[99, layer, slot] = 1
            if 24 <= cluster <= 30:
                want[100, layer, cluster-24] = 1
        if v6 and cube:
            want[130,layer,0] = want[131,layer,0] = 1
            want[134,layer,counts[layer]] = 1
            if lane<3*counts[layer]:
                want[135,layer,counts[layer]] = 1
        if restore:
            if v6:
                want[132,layer,0] = want[133,layer,counts[layer]] = 1
            want[98, layer, 0] = 1
            for stage in (96,97,86):
                want[stage, layer, counts[layer]] = 1
            for slot in range(counts[layer]):
                want[106, layer, slot] = 1
    seen = Counter()
    sequences, times, restore_order = defaultdict(list), {}, defaultdict(list)
    for b, d, stage, m in records:
        l, a = m & 255, m >> 8
        if stage == 103:
            sequences[l, a >> 7].append((a & 7, b, b + d))
        if stage == 106:
            restore_order[l].append(a)
        if (stage in (86,96,97,98,99,100,101,102,103,104,105,106,130,131,132,133,134,135) or
                (stage == 4 and a in (0x6c,0x6d)) or (stage == 5 and a == 0x6e)):
            seen[stage, l, a] += 1
        if stage in (6, 11, 17, 18, 45, 67, 75, 77, 85, 86, 96, 97, 101, 104, 105):
            times[stage, l, a] = b, b + d
    require(want == seen, f"lane {lane} missing {want-seen} extra {seen-want}")
    require(len(sequences) == (0 if cube else 80), f"lane {lane} bad hop count")
    for (layer, half), row in sequences.items():
        a, b = times[45, layer, half]
        c, d = times[67, layer, half]
        lo, hi = times[104, layer, half]
        require(a <= row[0][1] < row[0][2] <= b <= c <= lo < hi <= d,
                f"lane {lane} pull issue outside peer gate {layer}/{half}")
    for layer in range(40):
        u = counts[layer]
        for stage, aux in ((75, 2), (18, 3)):
            b, e = times[stage, layer, u if stage == 18 else 0]
            lo, hi = times[101, layer, aux]
            require(b <= lo < hi <= e, f"lane {lane} handoff {aux} layer {layer}")
        if cube and layer < 39 and layer + 1 not in FRESH:
            b, e = times[85, layer, u]
            lo, hi = times[105, layer, 1]
            require(b <= lo < hi <= e, f"lane {lane} L1 issue outside W2 {layer}")
        if restore:
            require(times[96,layer,u][1] <= times[97,layer,u][1] <= times[86,layer,u][1],
                    f"lane {lane} W2 restore ordering {layer}")
            order = restore_order[layer]
            for bank in (0, 1):
                require([v for v in order if v % 2 == bank] == list(range(bank, u, 2)),
                        f"lane {lane} W2 bank reuse {layer}/{bank}")
    return sequences, restore_order


def summarize(ranks,v6=False):
    first, phases, active = Counter(), defaultdict(list), defaultdict(set)
    peer_count = w2_count = w2_reordered = 0
    for rank in ranks:
        for lane, records in enumerate(rank["lanes"]):
            seq, orders = lane_receipts(lane, records, rank["active_u"][0], rank["rank"],v6)
            for peers in seq.values():
                ids = [event[0] for event in peers]
                first[ids[0]] += 1
                peer_count += len(ids)
            for order in orders.values():
                w2_count += len(order)
                w2_reordered += order != sorted(order)
            for _, dur, ev, m in records:
                if ev in (101, 103, 104, 105, 106):
                    key = f"{'cube' if lane < 32 else 'vec'}.{ev}"
                    if ev in (101, 105):
                        key += f".{m>>8}"
                    phases[key].append(dur / 1000)
                    active[key].add(lane)
    require(peer_count == 8*64*80, "incomplete peer coverage")
    require(not w2_reordered, "W2 FIX producer sequence mismatch")
    return dict(early_issues=peer_count, first_peer=dict(first),
                w2_grants=w2_count, w2_reordered=w2_reordered, fallback=0, phases={
                    k: dict(events=len(v), active_cores=len(active[k]), min_us=min(v),
                            median_us=median(v), max_us=max(v)) for k, v in phases.items()})


def intervals(rank):
    # Same-rank timestamps. 105 denotes issue, not DMA completion.
    t = defaultdict(list)
    for lane, records in enumerate(rank["lanes"]):
        for begin, duration, stage, m in records:
            if stage in (85, 86, 105, 75, 77) or (stage, m >> 8) in ((91, 0x91), (5, 0x64)):
                t[m & 255, stage].append((begin, begin+duration))
    def end(layer, stage):
        return max(e for _, e in t[layer, stage])
    ordinary = sorted(set(range(39)) - {0, 13})
    leads = [end(l, 86) - min(s for s, _ in t[l, 105]) for l in ordinary]
    return dict(rank=rank["rank"], issued_before_last_restore=sum(v > 0 for v in leads),
                issue_to_last_restore=sum(leads)/1000,
                w2_to_qa=sum(end(l+1,91)-end(l,85) for l in ordinary)/1000,
                ob_to_plan=sum(end(l,75)-end(l,5) for l in range(40))/1000)


def save(root, name, value):
    (root / (name + ".json")).write_text(json.dumps(value, indent=2) + "\n")


def inherited(root, meta, ranks):
    from review_hc_async import review_rank as async_gate
    from review_mega_v8r1 import review_rank as target_gate
    from review_source_e2e import report
    from track6_cut350 import check
    from export_agentx_diagnostic import export_timing
    for rank in ranks:
        rank["target_hc_async_r1"] = meta.get("target_hc_async_r1", False)
        rank["t8_prime_clusters"] = meta.get("t8_prime_clusters")
        rank["t8_gate_frontier"] = meta.get("t8_gate_frontier", False)
    save(root, "hc-async-coverage", {"ranks": [async_gate(r, True) for r in ranks]})
    save(root, "mega-v8r1-coverage", {"ranks": [target_gate(r, False, True) for r in ranks]})
    save(root, "draft-engram-coverage", check(root, ranks))
    source = report(root, ranks)
    save(root, "t5-source-e2e-coverage", source)
    require(source["coverage_pass"] and source["rolling_target_path_hit"] and source["coarse_compact_rows"],
            "incomplete Source coverage")
    export_timing(root, meta, True, True, ranks)


def review(root, golden_file):
    meta = json.loads((root / "diagnostic-result.json").read_text())
    first = json.loads((root / "first-step-parity.json").read_text())
    require(meta["complete"] and meta["initial_position"] == 16384 and meta["ranks"] == 8
            and meta["mode_a_steps"] == 6 and meta["mode_b_steps"] == 1
            and meta["paired_trajectory_match"] and meta["t8_prime_clusters"] == 32
            and meta["t8_wave2"] and meta["t8_early_pull"] and meta["finite"] is True,
            "invalid T8 capture")
    require(first["first_305_match"] and first["accepted_prefix_match"], "first step")
    for mode in ("A", "B"):
        rows = first["modes"][mode]
        require([r["rank"] for r in rows] == list(range(8)) and all(
                r["valid"] and r["accepted_ids"][:4] == PREFIX and r["first_305_match"]
                and r["comm_fault_mask"] == 0 for r in rows), f"prefix {mode}")
    result = check_receipts(root, json.loads(golden_file.read_text()))
    save(root, "t8-receipts", result)
    print("T8 ΣU vs 520", result["per_rank_sum_u"], flush=True)
    a, pair, b = [meta[k] for k in ("mode_a_ms_per_step", "paired_mode_a_ms", "mode_b_ms_per_step")]
    require(all(math.isfinite(v) and v > 0 for v in (a, pair, b)) and
            math.isclose(b - pair, meta["probe_overhead_ms"], abs_tol=1e-6), "A/B timing")
    ranks = decode_ranks(root / "mode-b", 8, meta["trace_cap_per_core"], target_hc_ring=True)
    require(all(r["active_u"] == ranks[0]["active_u"] for r in ranks), "B per-layer U differs across ranks")
    v6=bool(meta.get("t8_moe_v6"))
    result.update(summarize(ranks,v6))
    if v6:
        from review_t8_v6 import review as check_moe
        v6_rows = [check_moe(rank) for rank in ranks]
        save(root,"t8-v6-layers",v6_rows)
        result["v6_rank_layers"]=sum(len(x["layers"]) for x in v6_rows)
    inherited(root, meta, ranks)
    if (golden_file.parent / "require-source-v7").is_file():
        from export_swimlane import SOURCE_LAYERS
        for r in ranks:
            for lane, events in enumerate(r["lanes"]):
                prefetch = [m & 255 for _,_,s,m in events if s==4 and m>>8==0x7d]
                require(prefetch == (list(SOURCE_LAYERS) if lane < 32 else []), "Source v7 missing prefetch")
        result["source_v7_prefetch"] = 8 * 32 * len(SOURCE_LAYERS)
    result["per_layer_u"] = [r["active_u"][0] for r in ranks]
    result["rank_intervals_us"] = [intervals(r) for r in ranks]
    from t8_frontier import report as frontier_report
    frontier = frontier_report(root,ranks)
    save(root,"t8-frontier",frontier)
    result["frontier_us"] = frontier["median_us"]
    result["boundary_target_met"] = frontier["median_us"]["boundaries"] <= 700
    pmu = json.loads((root / "pmu_summary.json").read_text())
    require((pmu["files"], pmu["aic_count"], pmu["aiv_count"]) == (8,8,8), "incomplete PMU")
    result["aiv_scalar_percent"] = pmu["aiv_median"]["scalar"]
    result["scalar_target"] = pmu["aiv_median"]["scalar"] <= 8.0
    result["aiv_imiss_percent"] = pmu["aiv_median"]["imiss"]
    result["aic_imiss_percent"] = pmu["aic_median"]["imiss"]
    result["baseline_mode_a_ms"] = 4.3620381355285645
    result["reference_slot"] = 520
    result["gate_frontier"] = bool(meta.get("t8_gate_frontier"))
    result["frontier_target_met"] = a < 4.0
    result["wave_roi_met"] = a <= result["baseline_mode_a_ms"] - 0.200
    result["mode_a_delta_us"] = (a - result["baseline_mode_a_ms"]) * 1000
    result.update(mode_a_ms=a, paired_a_ms=pair, mode_b_ms=b, probe_overhead_ms=b-pair,
                  first_305_match=True, prefix=PREFIX, finite=True,
                  external_reference_parity=meta["numeric_parity"], timing_target_met=a < 2.40)
    return result


def verify_wave3(root, frozen, result):
    meta = json.loads((root/"diagnostic-result.json").read_text())
    require(meta.get("comm_fault_mask")==0 and meta.get("tail_pipeline_single_candidate")
            and meta.get("tail_pipeline_coverage_ok") and meta.get("tail_pipeline_gate_hits")==3072
            and meta.get("tail_pipeline_w13_five_union_owner_hits")==240, "tail coverage")
    ref = json.loads((frozen/"slot520-receipts.json").read_text())
    cur = golden(root)
    history = []
    for phase in PHASES:
        for rank in range(8):
            a,b = [RECEIPT.iter_unpack(bytes.fromhex(data[phase][rank])) for data in (ref,cur)]
            for step,(x,y) in enumerate(zip(a,b,strict=True)):
                history.append(dict(phase=phase,rank=rank,step=step,positions=[x[3],y[3]],
                    accepted=[x[4],y[4]],proposal_diff=[i for i in range(8) if x[6+i]!=y[6+i]],
                    same_output=x[2:14]==y[2:14],u_delta=y[-3]-x[-3]))
    save(root,"vs-520",history)
    result["same_trajectory_520"] = all(x["same_output"] for x in history)
    warm = decode_ranks(root/"warmup-b",8,meta["trace_cap_per_core"],target_hc_ring=True)
    past = json.loads((frozen/"slot520-layer-u.json").read_text())
    changes = []
    for r in warm:
        rank=r["rank"]
        for i,row in enumerate(r["active_u"] + [result["per_layer_u"][rank]]):
            require(len(row)==40 and min(row)>=6 and max(row)<=48, "invalid U")
            changes.append(dict(rank=rank,step=i,values=row,reference=past[i],
                                delta=[x-y for x,y in zip(row,past[i],strict=True)]))
    save(root,"t8-layer-u",changes)
    result["matched_layer_u"] = all(not any(x["delta"]) for x in changes)
    hc = json.loads((root/"draft-hc-arrival-mode-b.json").read_text())
    require(len(hc)==48 and {(x["rank"],x["hop"]) for x in hc} ==
        {(r,h) for r in range(8) for h in range(6)} and all(x["finite"] and x["passed"]
        and 0 <= x["rel_l2"] <= 1e-4 and math.isfinite(x["cos"]) and x["cos"] >= 0.99999
        and 1<=len(x["arrival_masks"])<=2 and all(0 <= mask <= 255 for mask in x["arrival_masks"])
        and sum(x["arrival_masks"]) == reduce(or_, x["arrival_masks"]) == 255
        for x in hc), "draft same-wire HC")
    draft = json.loads((root/"draft-moe-mode-b.json").read_text())
    require(len(draft)==24 and {(x["rank"],x["layer"]) for x in draft} ==
        {(r,l) for r in range(8) for l in range(3)} and all(0 < x["router_u"] <= 21 and
        16*x["router_u"] <= x["packed_rows"] <= 336 and x["packed_rows"]%16 == 0
        and x["route_jobs"]==21 and x["w2_wire_writers"]==32 and x["geometry_ok"]
        and x["restore_ok"] and not x["tail_fault"] and not x["leaf_faults"] for x in draft),
        "draft MoE coverage")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("reference", type=Path)
    args = cli.parse_args()
    from export_agentx_diagnostic import export_first_step
    cache = json.loads((args.reference.parent/"cache-manifest.json").read_text())
    export_first_step(args.root, cache, args.reference.parent/"reference.json")
    # Persist numerical deltas even if the strict A/B gate below fails.
    comparison = []
    old = json.loads(args.reference.read_text())
    new = golden(args.root)
    for phase in PHASES:
        for rank in range(8):
            ref = list(RECEIPT.iter_unpack(bytes.fromhex(old[phase][rank])))
            cur = list(RECEIPT.iter_unpack(bytes.fromhex(new[phase][rank])))
            require(len(ref) == len(cur) == PHASES[phase], "step count")
            comparison.append(dict(rank=rank, phase=phase, baseline=[v[-3] for v in ref],
                measured=[v[-3] for v in cur], delta=[b[-3]-a[-3] for a,b in zip(ref,cur)],
                token_changes=[sum(x!=y for x,y in zip(a[6:14], b[6:14])) for a,b in zip(ref,cur)]))
    save(args.root, "t8-numerical-deltas", comparison)
    result = review(args.root, args.reference)
    require(result["gate_frontier"], "Wave 3 ticket metadata missing")
    verify_wave3(args.root, args.reference.parent, result)
    require(result.get("v6_rank_layers")==320,"incomplete V6 producers")
    result["all_bytes_match"] = all(v["different_bytes"]==0 for rows in result["different_bytes_vs_520"].values() for v in rows)
    result["cross_version_review_needed"] = (not result["all_bytes_match"] or not result["same_trajectory_520"] or
        not result["matched_layer_u"] or any(any(r["delta"]) or any(r["token_changes"]) for r in comparison))
    result["coverage_pass"] = True
    result["changed_reductions"] = []
    result["eligible_for_merge"] = not result["cross_version_review_needed"] and result["mode_a_delta_us"] < 0
    save(args.root, "t8-verdict", result)
    require(not result["cross_version_review_needed"], "unexplained drift with unchanged reductions")
    print("T8 MoE V6", {k:result[k] for k in ("mode_a_ms", "mode_b_ms", "paired_a_ms",
          "probe_overhead_ms", "aiv_scalar_percent", "early_issues", "w2_reordered", "u_review")})
