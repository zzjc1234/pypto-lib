#!/usr/bin/env python3
"""Report the isolated AgentX diagnostic capture and CPU-reference differences."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from export_swimlane import decode_ranks, FREQUENCY_HZ, RECEIPT, STAGES
from target_stage_breakdown import export_breakdown, pipe_rows


LABEL = "PARITY_FAIL_DIAG_ONLY"
FIELDS = (
    ("attention_residual", (8, 4, 5120), "<f4"),
    ("attention_norm", (8, 5120), "<u2"),
    ("h0_wire", (8, 5120), "<u2"),
    ("h0_residual", (8, 4, 5120), "<f4"),
    ("ffn_norm", (8, 5120), "<u2"),
    ("h1_wire", (8, 5120), "<u2"),
    ("h1_residual", (8, 4, 5120), "<f4"),
)
SENTINELS = {0, 1, 2, 5, 20, 39}
MATERIAL_REL_L2 = 0.01


def floats(raw, dtype):
    if dtype == "<f4":
        return raw.view("<f4")
    return (raw.view("<u2").astype(np.uint32) << 16).view(np.float32)


def compare_layers(directory, reference, cache, label=LABEL, hc640=False):
    source = directory / "rank0-layer-boundaries.bin"
    if not source.is_file():
        return
    reference_manifest = json.loads((reference / "manifest.json").read_text())
    for key in ("checkpoint_index", "prompt_sha256", "position", "verification_ids"):
        if reference_manifest[key] != cache[key]:
            raise ValueError(f"Unmatched diagnostic reference {key}")
    data = np.memmap(source, dtype=np.uint8, mode="r")
    records, offset = [], 0
    for layer in range(40):
        for name, shape, dtype in FIELDS:
            size = int(np.prod(shape)) * np.dtype(dtype).itemsize
            raw = data[offset:offset + size]
            offset += size
            captured = not hc640 or {
                "attention_residual": layer in (0, 1, 14, 37, 38, 39),
                "h0_residual": False,
                "h1_residual": layer in (0, 13, 36, 37, 38, 39),
            }.get(name, True)
            if not captured:
                records.append({"layer": layer, "field": name, "captured": False,
                                "sentinel": layer in SENTINELS, "reference_available": False})
                continue
            actual = floats(raw, dtype).reshape(shape)
            record = {"layer": layer, "field": name, "sha256": sha256(raw).hexdigest(),
                      "captured": True, "finite": bool(np.isfinite(actual).all()),
                      "nonzero_rows": int(np.count_nonzero(np.any(actual.reshape(shape[0], -1), axis=1))),
                      "sentinel": layer in SENTINELS,
                      "reference_available": False}
            filename = f"{layer:02d}-{name}.bin"
            if filename in reference_manifest["arrays"]:
                expected_raw = np.fromfile(reference / filename, dtype=np.uint8)
                if expected_raw.size != size:
                    raise ValueError(f"Reference extent mismatch for {filename}")
                expected = floats(expected_raw, dtype).reshape(shape)
                delta = actual.astype(np.float64) - expected.astype(np.float64)
                record.update(reference_available=True, exact=bool(np.array_equal(raw, expected_raw)),
                              max_abs=float(np.max(np.abs(delta))),
                              relative_l2=float(np.linalg.norm(delta.ravel()) /
                                                max(1e-30, np.linalg.norm(expected.astype(np.float64).ravel()))),
                              anchor_relative_l2=float(np.linalg.norm(delta[0].ravel()) /
                                                       max(1e-30, np.linalg.norm(expected[0].astype(np.float64).ravel()))))
            records.append(record)
    raw_projection = {}
    if offset + 8 == data.size:
        witness = data[offset:].view("<u4")
        if np.any(witness > 0xffff):
            raise ValueError("Invalid L0 BF16 projection witnesses")
        values = floats(witness.astype("<u2"), "<u2")
        raw_projection = {"q_raw[0,954]": float(values[0]), "kv_raw[0,449]": float(values[1])}
    elif offset != data.size:
        raise ValueError("Rank 0 cold tensor dump has the wrong extent")
    compared = [row for row in records if row["reference_available"]]
    exact = next((row for row in compared if not row["exact"]), None)
    material = next((row for row in compared if row["anchor_relative_l2"] > MATERIAL_REL_L2), None)
    report = {"label": label, "reference": reference_manifest, "rank": 0,
              "first_bit_difference": exact, "first_material_anchor_difference": material,
              "material_anchor_relative_l2_threshold": MATERIAL_REL_L2, "comparisons": records}
    if raw_projection:
        report["layer0_projection_witness"] = raw_projection
        for name, value in raw_projection.items():
            print(f"{label} L0 {name} = {value:.8g}")
    (directory / "first-layer-difference.json").write_text(json.dumps(report, indent=2) + "\n")
    with (directory / "layer-sentinels.csv").open("w", newline="") as file:
        cols = ("layer", "field", "captured", "sha256", "finite", "nonzero_rows", "reference_available",
                "exact", "max_abs", "relative_l2", "anchor_relative_l2")
        writer = csv.DictWriter(file, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(row for row in records if row["sentinel"])
    for name, difference in (("first bit difference", exact), ("first material anchor difference", material)):
        if difference is not None:
            print(f"{label} {name}: L{difference['layer']} {difference['field']} "
                  f"anchor relative L2 {difference['anchor_relative_l2']:.6g}")


def combine_pipe(directory):
    paths = sorted((directory / "PipeUtilization").glob("PROF_*/mindstudio_profiler_output/op_summary_*.csv"))
    if not paths:
        raise ValueError("No exported PipeUtilization op summaries")
    combined = directory / "diagnostic-pipe-utilization.csv"
    with combined.open("w", newline="") as output:
        writer = None
        for path in paths:
            with path.open(newline="") as file:
                reader = csv.DictReader(file)
                if writer is None:
                    writer = csv.DictWriter(output, fieldnames=reader.fieldnames)
                    writer.writeheader()
                if writer.fieldnames != reader.fieldnames:
                    raise ValueError("Different PipeUtilization schemas")
                writer.writerows(reader)
    if len({row["Device_id"] for row in pipe_rows(combined)}) != 8:
        raise ValueError("PipeUtilization did not contain the persistent task on all eight devices")
    return combined


def export_timing(directory, diag, trace_only=False, skip_perfetto=False, reports=None):
    if not diag.get("mode_b_steps"):
        return
    lease_lanes = diag.get("onehop_lease_lanes", 0)
    if lease_lanes and (lease_lanes != 8 or diag.get("onehop_stage_ids") != [67, 68]):
        raise ValueError("Unexpected Target 1-hop Mode B trace schema")
    ring = diag.get("target_hc_ring_slots") == 80
    if ring and (lease_lanes or diag.get("onehop_stage_ids") != [67, 28, 60]):
        raise ValueError("Unexpected Target HC80 trace schema")
    if reports is None:
        reports = decode_ranks(directory / "mode-b", 8, diag["trace_cap_per_core"],
                           onehop_lease_lanes=lease_lanes, target_hc_ring=ring)
    label = diag["label"]
    with (directory / "per-rank-layer-u.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("label", "rank", "step", "position_after_commit", "layer", "active_u"))
        for rank in reports:
            for step, (receipt, counts) in enumerate(zip(rank["steps"], rank["active_u"], strict=True)):
                for layer, count in enumerate(counts):
                    writer.writerow((label, rank["rank"], step, receipt["position"], layer, count))
    if not skip_perfetto:
        events = []
        for rank in reports:
            pid = rank["rank"]
            events.append({"ph": "M", "name": "process_name", "pid": pid, "tid": 0,
                           "args": {"name": f"{label} Rank {pid}"}})
            for lane, spans in enumerate(rank["lanes"]):
                events.append({"ph": "M", "name": "thread_name", "pid": pid, "tid": lane,
                               "args": {"name": f"AIC {lane}" if lane < 32 else f"AIV {lane - 32}"}})
                for tick, duration, stage, detail in spans:
                    events.append({"ph": "X", "cat": label, "name": STAGES[stage], "pid": pid, "tid": lane,
                                   "ts": (tick - rank["begin"]) * 1e6 / FREQUENCY_HZ,
                                   "dur": duration * 1e6 / FREQUENCY_HZ,
                                   "args": {"layer": detail & 255, "aux": detail >> 8}})
        (directory / "diagnostic-perfetto.json").write_text(json.dumps({"traceEvents": events}))
    if lease_lanes or ring:
        from collections import defaultdict
        from statistics import median

        with (directory / "onehop-stage-breakdown.csv").open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(("rank", "stage", "layer", "aux", "lanes", "span_us", "median_lane_us"))
            for rank in reports:
                spans = defaultdict(list)
                for lane in rank["lanes"]:
                    for tick, duration, stage, detail in lane:
                        if stage in (2, 3, 5, 6, 7, 8, 11, 20, 23, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38,
                                     39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 50, 53, 54, 55, 56, 58, 60, 64, 65, 66,
                                     67, 68, 69, 78, 92, 93, 94, 95, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 130, 131, 132, 133, 134, 135):
                            spans[stage, detail & 255, detail >> 8].append((tick, duration))
                for (stage, layer, aux), values in sorted(spans.items()):
                    span = max(tick + duration for tick, duration in values) - min(tick for tick, _ in values)
                    writer.writerow((rank["rank"], STAGES[stage], layer, aux, len(values),
                                     span * 1e6 / FREQUENCY_HZ,
                                     median(duration for _, duration in values) * 1e6 / FREQUENCY_HZ))
    if trace_only:
        return
    pipe = combine_pipe(directory)
    top = export_breakdown(directory, reports, pipe, diagnostic_label=label)
    print(f"{label} mode A={diag.get('mode_a_ms_per_step')} ms/step "
          f"mode B={diag['mode_b_ms_per_step']} ms/step, probe delta={diag.get('probe_overhead_ms')}")
    for stage in top:
        print(f"{label} Mode B {stage['stage']}: {stage['p50_ms']:.4f} ms exclusive")


def export_first_step(directory, cache, reference):
    golden = json.loads(reference.read_text())
    for key in ("checkpoint_index", "prompt_sha256", "position"):
        if cache[key] != golden[key]:
            raise ValueError(f"AgentX first-step reference disagrees on {key}")
    seed = cache["verification_ids"]
    if seed != golden["seed_verification_ids"]:
        raise ValueError("AgentX first-step verification IDs disagree")
    expected = golden["ids"][:4]
    report = {"initial_position": cache["position"], "expected_prefix": expected, "modes": {}}
    for mode in ("a", "b"):
        phase = directory / f"warmup-{mode}"
        if not phase.is_dir():
            continue
        ranks = []
        for rank in range(8):
            receipt = RECEIPT.unpack_from((phase / f"rank{rank}" / "steps.bin").read_bytes())
            live, position, accepted, _ = receipt[2:6]
            proposals = list(receipt[6:14])
            active_u, fault, rows = receipt[-3:]
            valid = (rows == 8 and fault == 0 and active_u > 0 and 1 <= accepted <= 8
                     and position == cache["position"] + accepted
                     and all(0 <= token < 129280 for token in proposals))
            accepted_ids = seed[:accepted]
            prefix = accepted_ids + (proposals[:1] if live else [])
            ranks.append({"rank": rank, "valid": valid, "accepted_ids": accepted_ids,
                          "next_anchor": proposals[0] if live else None,
                          "first_305_match": valid and prefix[:2] == expected[:2],
                          "accepted_prefix_match": valid and accepted_ids[:4] == expected,
                          "position": position, "active_u_sum": active_u, "comm_fault_mask": fault})
        report["modes"][mode.upper()] = ranks
    report["first_305_match"] = len(report["modes"]) == 2 and all(
        rank["first_305_match"] for ranks in report["modes"].values() for rank in ranks)
    report["accepted_prefix_match"] = len(report["modes"]) == 2 and all(
        rank["accepted_prefix_match"] for ranks in report["modes"].values() for rank in ranks)
    (directory / "first-step-parity.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"AgentX eight-rank first-305 gate {report['first_305_match']}, "
          f"first four accepted gate {report['accepted_prefix_match']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("cache_manifest", type=Path)
    parser.add_argument("--layers-only", action="store_true")
    parser.add_argument("--hc640-shards", action="store_true")
    parser.add_argument("--trace-only", action="store_true")
    parser.add_argument("--skip-perfetto", action="store_true")
    parser.add_argument("--first-step-reference", type=Path)
    args = parser.parse_args()
    cache = json.loads(args.cache_manifest.read_text())
    if args.layers_only:
        if not (args.directory / "rank0-layer-boundaries.bin").is_file():
            raise ValueError("Missing rank 0 first-step tensors")
        compare_layers(args.directory, args.reference, cache, "AGENTX_FIRST_STEP_CAPTURE", args.hc640_shards)
        return
    diag = json.loads((args.directory / "diagnostic-result.json").read_text())
    legacy = diag["label"] == LABEL and diag["numeric_parity"] is False
    async_hc = diag["label"] == "HC_ASYNC_AGENTX" and diag.get("target_hc_async") is True
    if diag["ranks"] != 8 or not (legacy or async_hc):
        raise ValueError("Expected an eight-rank diagnostic or async HC AgentX capture")
    if args.first_step_reference:
        export_first_step(args.directory, cache, args.first_step_reference)
    compare_layers(args.directory, args.reference, cache, hc640=args.hc640_shards)
    export_timing(args.directory, diag, args.trace_only, args.skip_perfetto)


if __name__ == "__main__":
    main()
