"""Attribute verified native Mode B step spans and tabulate launch PMU."""

import csv
import json
from collections import defaultdict
from statistics import median
from xml.sax.saxutils import escape


FAMILIES = {
    2: ("Attention HC", "#258072"),
    6: ("H0 collective", "#ac4b34"),
    7: ("FFN HC", "#4b8664"),
    11: ("H1 collective", "#bb7528"),
    12: ("Source / Indexer", "#ad627c"),
    13: ("Device Engram", "#7c6c54"),
    17: ("Target MLA", "#366ba2"),
    18: ("Target MoE", "#7358a7"),
    19: ("Prepare", "#657e8e"),
    20: ("Draft / LM / Accept", "#2a8d98"),
    "overlap": ("Cross-lane overlap", "#8591a3"),
    "gap": ("Uncovered", "#dfe6ed"),
}
NS_PER_MS = 1_000_000


def envelopes(report):
    count = len(report["steps"])
    windows = [{} for _ in range(count)]
    for lane in report["lanes"]:
        step = 0
        for begin, duration, stage, detail in lane:
            if stage not in FAMILIES and stage != 1:
                continue
            if step >= count or (stage == 1 and detail >> 8 != step):
                raise ValueError("Mode B stage timeline has an out-of-order step marker")
            layer = detail & 255 if stage != 1 else 255
            key = (stage, layer)
            end = begin + duration
            window = windows[step]
            if key in window:
                old_begin, old_end = window[key]
                window[key] = min(begin, old_begin), max(end, old_end)
            else:
                window[key] = begin, end
            if stage == 1:
                step += 1
    return windows


def exclusive_intervals(window):
    start, stop = window[(1, 255)]
    changes = defaultdict(lambda: defaultdict(int))
    changes[start]
    changes[stop]
    for key, (begin, end) in window.items():
        stage, _ = key
        if stage == 1:
            continue
        begin, end = max(start, begin), min(stop, end)
        if begin < end:
            changes[begin][key] += 1
            changes[end][key] -= 1
    segments = []
    active = defaultdict(int)
    last = start
    for at, delta in sorted(changes.items()):
        if at > last:
            occurrences = {key for key, count in active.items() if count}
            # A Source window only masks its own layer's outer MLA envelope.
            names = {stage for stage, layer in occurrences if stage != 17 or (12, layer) not in occurrences}
            stage = next(iter(names)) if len(names) == 1 else "overlap" if names else "gap"
            if segments and segments[-1][2] == stage:
                segments[-1] = segments[-1][0], at, stage
            else:
                segments.append((last, at, stage))
        for stage, count in delta.items():
            active[stage] += count
        last = at
    return segments


def pipe_rows(path):
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        return [row for row in reader if row["Op Name"].startswith(("DsparkResidentDispatch", "DsparkK7Persistent"))]


def write_svg(path, step_index, rank, selected, top, pmu, label_suffix=""):
    start, end = selected[0][0], selected[-1][1]
    width = 1120
    def label(x, y, content, size=12):
        return f'<text x="{x}" y="{y}" font-size="{size}">{escape(str(content))}</text>'
    body = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 572">',
        '<rect width="1200" height="572" fill="#fff"/>',
        '<g font-family="sans-serif" fill="#162634">',
        label(38, 36, "16K AgentX · TP8 K7 Mode B" + label_suffix, 23),
        label(38, 64, f"Step {step_index + 1}, slowest local rank {rank}, {(end - start) / NS_PER_MS:.3f} ms"),
    ]
    for begin, stop, stage in selected:
        x = 38 + width * (begin - start) / (end - start)
        span = width * (stop - begin) / (end - start)
        stage_name, color = FAMILIES[stage]
        tip = escape(f"{stage_name}, {(stop - begin) / NS_PER_MS:.4f} ms")
        body.append(f'<rect x="{x:.3f}" y="88" width="{span:.3f}" height="37" fill="{color}"><title>{tip}</title></rect>')
    for index, (name, color) in enumerate(FAMILIES.values()):
        x, y = 38 + index % 4 * 278, 144 + index // 4 * 21
        body.extend((f'<rect x="{x}" y="{y}" width="10" height="10" fill="{color}"/>', label(x + 16, y + 10, name)))
    for index, stage in enumerate(top):
        body.append(label(38, 223 + index * 20, f'{index + 1}. {stage["stage"]}  ·  {stage["p50_ms"]:.4f} ms P50'))
    body.append(label(38, 300, "PipeUtilization · whole persistent dispatch per device", 16))
    columns = [
        ("Device_id", "Device"), ("Task Duration(us)", "Task duration (µs)"),
        ("aic_mac_ratio", "AIC MAC"), ("aiv_vec_ratio", "AIV vector"),
        ("aiv_scalar_ratio", "AIV scalar"), ("aiv_mte2_ratio", "AIV MTE2"),
        ("aiv_mte3_ratio", "AIV MTE3"), ("aiv_icache_miss_rate", "AIV I-cache miss"),
    ]
    for col, (_, title) in enumerate(columns):
        body.append(label(38 + 140 * col, 328, title))
    for row, values in enumerate(pmu[:8]):
        for col, (key, _) in enumerate(columns):
            data = values.get(key, "")
            try:
                data = f"{float(data):.6g}"
            except ValueError:
                pass
            body.append(label(38 + 140 * col, 351 + row * 20, data))
    body.append(label(38, 544, "Stage spans use rank-local clocks. PMU counters cover the whole dispatch.", 11))
    body.append("</g></svg>")
    path.write_text("\n".join(body) + "\n")


def export_breakdown(directory, reports, pipe_csv, diagnostic_label=None):
    windows = [envelopes(rank) for rank in reports]
    steps = []
    clips = []
    for index in range(len(reports[0]["steps"])):
        def span(rank):
            begin, end = windows[rank][index][(1, 255)]
            return end - begin
        rank = max(range(len(reports)), key=span)
        selected = exclusive_intervals(windows[rank][index])
        duration = {key: 0.0 for key in FAMILIES}
        for begin, end, stage in selected:
            duration[stage] += (end - begin) / NS_PER_MS
        steps.append({"step": index, "slowest_rank": rank, "span_ms": span(rank) / NS_PER_MS,
                      "exclusive_ms": {FAMILIES[key][0]: value for key, value in duration.items()}})
        clips.append(selected)
    top = [
        {"stage": name, "p50_ms": median(step["exclusive_ms"][name] for step in steps)}
        for key, (name, _) in FAMILIES.items() if key not in ("gap", "overlap")
    ]
    top.sort(key=lambda row: -row["p50_ms"])
    top = top[:3]
    midpoint = median(step["span_ms"] for step in steps)
    example = min(range(len(steps)), key=lambda i: abs(steps[i]["span_ms"] - midpoint))
    pmu = pipe_rows(pipe_csv)
    write_svg(directory / "waterfall-mode-b.svg", example, steps[example]["slowest_rank"], clips[example], top, pmu,
              " · " + diagnostic_label if diagnostic_label else "")
    with (directory / "per-layer-u.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("step", "position_after_commit", "layer", "active_u"))
        for step, values in enumerate(reports[0]["active_u"]):
            for layer, value in enumerate(values):
                writer.writerow((step, reports[0]["steps"][step]["position"], layer, value))
    (directory / "top-stages.json").write_text(json.dumps({
        "scope": "Mode B stage-exclusive time on the slowest local rank per measured step",
        **({"label": diagnostic_label} if diagnostic_label else {}),
        "nested_source_excluded_from_mla": True,
        "top_stages": top, "per_step": steps, "pmu_scope": "whole persistent dispatch",
    }, indent=2) + "\n")
    return top
