#!/usr/bin/env python3
"""Export the native 96-lane Mode B ring and compare equivalent Mode A/B batches."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
from struct import Struct

from target_stage_breakdown import export_breakdown

LANES = 96
LAYERS = 40
FREQUENCY_HZ = 1_000_000_000
BATCH = Struct("<QQII40x")
STATUS = Struct("<III52x")
RECEIPT = Struct("<QQ4i8i8QIII52x")
RECORD = Struct("<QIHH")
TRACE_SUFFIX = 255
ENGRAM_LAYERS = (1, 14)
SOURCE_LAYERS = (2, 8, 14, 20, 24, 28, 32, 36)
STAGES = {
    1: "step", 2: "hc_attn", 3: "mk1_gather", 4: "mk1_attend", 5: "mk1_back",
    6: "mesh0", 7: "hc_ffn", 8: "mk2_gate", 9: "mk2_routed", 10: "mk2_shared",
    11: "mesh1", 12: "source", 13: "engram", 14: "lm_head", 15: "draft",
    16: "accept", 17: "mk1", 18: "mk2", 19: "other", 20: "lm_markov_accept",
    21: "hc_wire", 22: "hc_consumer", 23: "hc_retire",
    24: "source_projection", 25: "source_prepare", 26: "source_scan", 27: "source_peer_merge", 28: "hc_rs_publish",
    29: "tail_target_head",
    30: "tail_accept_context",
    31: "tail_draft_layers",
    32: "tail_draft_head",
    33: "tail_markov_commit",
    34: "draft_attention",
    35: "draft_h0",
    36: "draft_moe",
    37: "draft_h1",
    38: "tail_target_norm",
    39: "tail_target_project",
    40: "tail_target_vocab",
    41: "tail_verify_promote",
    42: "tail_context",
    43: "tail_markov",
    44: "tail_commit",
    45: "hc_input_wait",
    46: "hc_consumer_exec",
    47: "hc_sidecar_wait",
    48: "hc_coeff",
    49: "source_local_top",
    50: "source_remap",
    51: "source_peer_prefix",
    52: "source_global_top",
    53: "draft_qkv",
    54: "draft_window",
    55: "draft_attention_out",
    56: "hc_projection",
    57: "hc_deferred_sidecar",
    58: "hc_post_compute",
    59: "hc_ag_publish",
    60: "hc_ag_receive",
    61: "draft_scatter_send",
    62: "draft_reduce",
    63: "draft_gather_send",
    64: "draft_hc_coefficients",
    65: "draft_gather_ready",
    66: "draft_hc_retire",
    67: "hc_onehop_pull",
    68: "hc_onehop_lease",
    69: "draft_onehop_pull",
    70: "engram_lookup_ahead",
    71: "engram_project_ahead",
    72: "route_c_preload",
    73: "route_c_projection_ready",
    74: "route_c_gate_ready",
    75: "route_c_plan_ready",
    76: "route_c_shared_activation",
    77: "route_c_w13_entry",
    78: "markov_table_round",
    79: "hybrid_shared_prefetch",
    80: "hybrid_cube_w13",
    81: "hybrid_shared_done",
    82: "hybrid_w13_retire",
    83: "hybrid_ready_aic",
    84: "hybrid_w2_inputs",
    85: "hybrid_w2",
    86: "hybrid_w2_wire",
    87: "source_peer_offers",
    88: "source_prefix_tail",
    89: "source_scan_panels",
    90: "h0_residual_release",
    91: "mla_front_v7",
    92: "source_rolling_panels",
    93: "source_coarse",
    94: "hc_async_event",
    95: "hc_async_carry",
    96: "moe_scatter_restore_start",
    97: "moe_scatter_restore_done",
    98: "moe_scatter_owner_plan",
    99: "moe_scatter_restore_plan",
    100: "moe_scatter_row_plan",
    101: "t8_handoff",
    102: "t8_dispatch",
    103: "t8_arrival_a",
    104: "t8_arrival_b",
    105: "t8_l1_prime",
    106: "t8_restore",
    107: "t8_gate_bf16",
    108: "t8_shared_projection",
    109: "t8_qa_release",
    110: "draft_pipeline_peer_gate",
    111: "draft_tap_project_with_vocab",
    112: "draft_target_norm_ahead",
    113: "draft_pull_burst",
    114: "markov_prime",
    115: "t8_w13_input",
    130: "t8_down_weights",
    131: "t8_x4_issue",
    132: "t8_x4_release",
    133: "t8_direct_restore",
    134: "t8_job_entry",
    135: "t8_first_job",
}
STAGE_COUNTS = {stage: LAYERS for stage in (2, 6, 7, 11, 17, 18)}
STAGE_COUNTS[12] = 8
STAGE_COUNTS[13] = 2
PMU_METRICS = ("PipeUtilization", "MemoryUB", "MemoryL0", "ResourceConflictRatio", "Memory")


def validate_onehop_lane(events, lane, steps, lease_lanes=8):
    expected = [(layer, half) for layer in range(LAYERS) for half in range(2)] * steps
    for stage, active in ((67, lane >= 32), (68, lane < lease_lanes)):
        seen = [(meta & 255, meta >> 8) for _, _, event, meta in events if event == stage]
        if seen != (expected if active else []):
            raise ValueError(f"lane {lane}: invalid {STAGES[stage]} coverage, including boundary 0")


def decode_ranks(root, expected_ranks, trace_cap=0, validate_steady=True, onehop_lease_lanes=0,
                 target_hc_ring=False):
    reports = []
    for rank in range(expected_ranks):
        prefix = root / f"rank{rank}"
        begin, end, nsteps, reserved = BATCH.unpack((prefix / "batch.bin").read_bytes())
        clock_valid = 0 < begin < end
        if not (0 < nsteps <= 64 and reserved == 0 and (clock_valid or (not trace_cap and begin == end == 0))):
            raise ValueError(f"{prefix}: invalid batch receipt")
        acl_path = prefix / "acl-batch-ms.json"
        acl_ms = None
        if acl_path.is_file():
            acl_ms = float(json.loads(acl_path.read_text())["elapsed_ms"])
            if not math.isfinite(acl_ms) or acl_ms <= 0:
                raise ValueError(f"{prefix}: invalid ACL event span")
        raw = (prefix / "steps.bin").read_bytes()
        if len(raw) != nsteps * RECEIPT.size:
            raise ValueError(f"{prefix}: wrong step receipt count")
        steps = []
        for entry in RECEIPT.iter_unpack(raw):
            position, accepted = entry[3:5]
            active_u_sum, comm_fault_mask, rows = entry[-3:]
            if comm_fault_mask or not 0 < active_u_sum <= LAYERS * 48 or not 0 < accepted <= rows <= 8:
                raise ValueError(f"{prefix}: communication, U, or acceptance failure")
            if validate_steady and (position <= 16000 or rows != 8):
                raise ValueError(f"{prefix}: expected a true steady S8 state")
            steps.append({"position": position, "accepted": accepted, "rows": rows,
                          "proposals": list(entry[6:14]), "active_u_sum": active_u_sum})
        statuses = list(STATUS.iter_unpack((prefix / "lanes.bin").read_bytes()))
        if len(statuses) != LANES or any(fault or retired != 1 for fault, _, retired in statuses):
            raise ValueError(f"{prefix}: an engine lane reported a fault or was absent")
        counts = [count for _, count, _ in statuses]
        if trace_cap and any(count == 0 or count > trace_cap for count in counts):
            raise ValueError(f"{prefix}: incomplete trace lanes")
        if not trace_cap and any(counts):
            raise ValueError(f"{prefix}: Mode A produced trace events")

        report = {"rank": rank, "begin": begin, "end": end, "steps": steps, "acl_ms": acl_ms}
        if trace_cap:
            raw_trace = (prefix / "trace.bin").read_bytes()
            if len(raw_trace) != LANES * trace_cap * RECORD.size:
                raise ValueError(f"{prefix}: invalid raw ring size")
            decoded = []
            for lane, count in enumerate(counts):
                offset = lane * trace_cap * RECORD.size
                stop = offset + count * RECORD.size
                events = list(RECORD.iter_unpack(raw_trace[offset:stop]))
                if any(not (begin <= tick < end and duration > 0 and stage in STAGES)
                       for tick, duration, stage, _ in events):
                    raise ValueError(f"{prefix}: invalid event on lane {lane}")
                if onehop_lease_lanes or target_hc_ring:
                    validate_onehop_lane(events, lane, nsteps, onehop_lease_lanes)
                coverage = Counter(stage for _, _, stage, _ in events)
                if coverage[1] != nsteps or any(coverage[k] != nsteps * v for k, v in STAGE_COUNTS.items()):
                    raise ValueError(f"{prefix}: incomplete Target or Engram stage coverage on lane {lane}")
                for stage, expected in ((12, SOURCE_LAYERS), (13, ENGRAM_LAYERS)):
                    actual = tuple(meta & 255 for _, _, tag, meta in events if tag == stage)
                    if actual != expected * nsteps:
                        raise ValueError(f"{prefix}: unexpected layer sequence on lane {lane}, stage {STAGES[stage]}")
                u_values = [meta >> 8 for _, _, stage, meta in events if stage == 18]
                layer_ids = [meta & 255 for _, _, stage, meta in events if stage == 18]
                if layer_ids != list(range(LAYERS)) * nsteps or any(not 0 < u <= 48 for u in u_values):
                    raise ValueError(f"{prefix}: missing true U records or invalid layer order")
                u_steps = [u_values[i:i + LAYERS] for i in range(0, len(u_values), LAYERS)]
                if [sum(values) for values in u_steps] != [step["active_u_sum"] for step in steps]:
                    raise ValueError(f"{prefix}: traced U disagrees with output receipts")
                if lane == 0:
                    report["active_u"] = u_steps
                elif u_steps != report["active_u"]:
                    raise ValueError(f"{prefix}: lane {lane} disagrees on per-layer U")
                decoded.append(events)
            report["lanes"] = decoded
        reports.append(report)
    return reports


def validate_capture(directory, expected_ranks):
    metadata = json.loads((directory / "capture.json").read_text())
    for key in ("checkpoint_index", "prompt_sha256"):
        digest = metadata.get(key, "")
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError(f"Missing source identity {key}")
    if (metadata.get("captured_variant") != "submission" or metadata.get("numeric_parity") is not True
            or metadata.get("finite") is not True or metadata.get("fallback_count") != 0
            or not isinstance(metadata.get("hit_count"), int) or metadata["hit_count"] <= 0
            or metadata.get("expected_ranks") != expected_ranks):
        raise ValueError("Capture failed the steady-state, parity, rank-count or fallback gate")
    if metadata["trace_cap_per_core"] <= 0 or metadata["trace_cap_per_core"] % (64 // RECORD.size):
        raise ValueError("Mode B must reserve a nonempty trace ring on every lane")
    metric_paths = metadata["metrics"]
    required = {"PipeUtilization"} if metadata.get("pmu_scope") == "first_slot" else set(PMU_METRICS)
    if set(metric_paths) != required:
        raise ValueError("Missing a PMU metric required by this capture")
    if metadata.get("checkpoint") != "DeepSeek-V4.1-Flash-1017":
        raise ValueError("Expected the 1017 production checkpoint")
    for key, value in metric_paths.items():
        path = (directory / value).resolve()
        if not path.is_relative_to(directory.resolve()):
            raise ValueError(f"PMU evidence escaped the capture directory for {key}")
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        devices = {row["Device_id"] for row in rows if row["Op Name"].startswith(("DsparkResidentDispatch", "DsparkK7Persistent"))}
        if len(devices) != expected_ranks:
            raise ValueError(f"Missing persistent-launch PMU rows for {key}")
    return metadata


def hw_util(metadata, ranks):
    # hw-util uses matched scope and the full device span. Use explicitly
    # supplied useful FLOPs and hardware bytes from this Mode B capture.
    samples = metadata.get("hw_util")
    if samples is None:
        return {"status": "missing useful FLOPs, matching Cube peak, or measured HBM bytes"}
    if len(samples) != len(ranks):
        raise ValueError("Expected one hardware utilization row per captured rank")
    result = []
    for rank, fields in zip(ranks, samples):
        flops = fields["useful_flops"]
        peak = fields["cube_peak_flops_per_s"]
        read = fields["measured_hbm_read_bytes"]
        write = fields["measured_hbm_write_bytes"]
        if (fields["rank"] != rank["rank"] or not fields["source"]
                or not all(isinstance(value, (int, float)) and math.isfinite(value) and value >= 0
                           for value in (flops, peak, read, write))
                or peak == 0 or fields["hbm_scope"] not in ("kernel-attributed", "exclusive-window")):
            raise ValueError("Invalid scope or numerator for hardware utilization")
        elapsed = (rank["end"] - rank["begin"]) / FREQUENCY_HZ
        read_rate, write_rate = read / elapsed, write / elapsed
        result.append({"rank": rank["rank"], "source": fields["source"], "hbm_scope": fields["hbm_scope"],
                       "mfu": flops / (peak * elapsed), "mbu": max(read_rate, write_rate) / 4e12,
                       "read_tb_s": read_rate / 1e12, "write_tb_s": write_rate / 1e12})
    return {"mode": "B", "per_rank": result}


def export(directory, expected_ranks):
    metadata = validate_capture(directory, expected_ranks)
    a = decode_ranks(directory / "mode-a", expected_ranks)
    b = decode_ranks(directory / "mode-b", expected_ranks, metadata["trace_cap_per_core"])
    trajectories = [rank["steps"] for rank in a + b]
    if any(steps != trajectories[0] for steps in trajectories):
        raise ValueError("Ranks or profiling modes diverged in position, proposals, acceptance or U")
    if any(rank["active_u"] != b[0]["active_u"] for rank in b):
        raise ValueError("TP8 ranks disagreed on per-layer active U")
    nsteps = len(trajectories[0])
    if all(rank["acl_ms"] is not None for rank in a + b):
        metric = "slowest-rank outer ACL event span divided by actual batch steps"
        span_a = max(rank["acl_ms"] for rank in a) / nsteps
        span_b = max(rank["acl_ms"] for rank in b) / nsteps
    elif all(rank["end"] > rank["begin"] for rank in a + b):
        metric = "slowest-rank outer device-counter span divided by actual batch steps"
        span_a = max(rank["end"] - rank["begin"] for rank in a) * 1e3 / FREQUENCY_HZ / nsteps
        span_b = max(rank["end"] - rank["begin"] for rank in b) * 1e3 / FREQUENCY_HZ / nsteps
    else:
        raise ValueError("Mode A/B require equivalent outer clock boundaries")

    events, waterfall = [], []
    for rank in b:
        pid = rank["rank"]
        origin = rank["begin"]
        events.append({"ph": "M", "name": "process_name", "pid": pid, "tid": 0,
                       "args": {"name": f"rank {pid} · timestamps relative to local batch start"}})
        for tid, lane in enumerate(rank["lanes"]):
            label = f"AIC {tid}" if tid < 32 else f"AIV {tid - 32}"
            events.append({"ph": "M", "name": "thread_name", "pid": pid, "tid": tid, "args": {"name": label}})
            for tick, duration, stage, aux in lane:
                detail = {"layer": None if aux & 255 == TRACE_SUFFIX else aux & 255, "aux": aux >> 8}
                start_us, span_us = ((tick - origin) * 1e6 / FREQUENCY_HZ, duration * 1e6 / FREQUENCY_HZ)
                events.append({"ph": "X", "name": STAGES[stage], "cat": "resident",
                               "pid": pid, "tid": tid, "ts": start_us, "dur": span_us, "args": detail})
                waterfall.append({"rank": pid, "lane": tid, "stage": STAGES[stage],
                                  "start_ms": start_us / 1000, "duration_ms": span_us / 1000, **detail})
    perf = {
        "metric": metric,
        "mode_a_ms_per_step": span_a,
        "mode_b_ms_per_step": span_b,
        "probe_overhead_ms": span_b - span_a,
        "steps": nsteps,
        "trajectory": trajectories[0],
        "active_u_rank0": b[0]["active_u"],
        "pmu": metadata["metrics"],
        "hw_util": hw_util(metadata, b),
    }
    if "PipeUtilization" in metadata["metrics"]:
        perf["verified_top_stages"] = export_breakdown(directory, b, directory / metadata["metrics"]["PipeUtilization"])
    for filename, data in (
        ("perfetto.json", {"traceEvents": events}),
        ("waterfall-ms.json", {"clock": "rank-local device counter", "spans": waterfall}),
        ("capture-summary.json", perf),
    ):
        (directory / filename).write_text(json.dumps(data, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--first-slot", type=Path, metavar="CACHE_MANIFEST")
    args = parser.parse_args()
    if args.first_slot:
        prepare_first_slot(args.directory, args.first_slot)
    export(args.directory, 8)


def prepare_first_slot(directory, cache_manifest):
    summary = json.loads((directory / "launch-result.json").read_text())
    cache = json.loads(cache_manifest.read_text())
    if (summary.get("case") != "agentx-sample0" or summary.get("comm_fault_mask") != 0 or
            summary.get("checkpoint") != "DeepSeek-V4.1-Flash-1017" or cache.get("position") != 16384):
        raise ValueError("Expected the verified AgentX first-slot receipt")
    raw = directory / "mode-b" / "rank0" / "trace.bin"
    cap, remainder = divmod(raw.stat().st_size, LANES * RECORD.size)
    if remainder or not cap:
        raise ValueError("Invalid first-slot trace ring")
    reports = sorted((directory / "PipeUtilization").glob("PROF_*/mindstudio_profiler_output/op_summary_*.csv"))
    if not reports:
        raise ValueError("The offline PipeUtilization operator summary has not been exported")
    rows = []
    fields = None
    for report in reports:
        with report.open(newline="") as handle:
            reader = csv.DictReader(handle)
            if fields is not None and fields != reader.fieldnames:
                raise ValueError("PipeUtilization summaries use different schemas")
            fields = reader.fieldnames
            rows.extend(reader)
    name = "first-slot-pipe-utilization.csv"
    with (directory / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    capture = {
        "checkpoint": summary["checkpoint"], "checkpoint_index": cache["checkpoint_index"],
        "prompt_sha256": cache["prompt_sha256"], "captured_variant": "submission",
        "numeric_parity": summary["numeric_parity"], "finite": summary["finite"],
        "fallback_count": summary["fallback_count"], "hit_count": summary["hit_count"],
        "expected_ranks": summary["ranks"], "trace_cap_per_core": cap,
        "pmu_scope": "first_slot", "metrics": {"PipeUtilization": name},
    }
    (directory / "capture.json").write_text(json.dumps(capture, indent=2) + "\n")


if __name__ == "__main__":
    main()
