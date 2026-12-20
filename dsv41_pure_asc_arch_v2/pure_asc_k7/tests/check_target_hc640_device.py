#!/usr/bin/env python3
"""Audit AIV leaves in the two linked Target HC640 persistent images."""

import argparse
import json
import re
import subprocess
from collections import defaultdict, deque
from pathlib import Path


def edges(objdump, elf):
    symbols = subprocess.check_output([objdump, "-t", elf], text=True)
    table = {int(a, 16): (int(size, 16), name) for a, size, name in re.findall(
        r"^([0-9a-f]+)\s+\w+\s+F \.text\s+([0-9a-f]+) (\S+)", symbols, re.M)}
    calls = defaultdict(set)
    recent = deque(maxlen=16)
    current = None
    with elf.with_suffix(".sass").open() as disassembly:
        for line in disassembly:
            if label := re.match(r"^([0-9a-f]+) <([^>]+)>:", line):
                current = int(label[1], 16)
                recent.clear()
            if not (insn := re.match(r"^\s*([0-9a-f]+):\s+[0-9a-f]+\s+(.*)$", line)):
                continue
            pc, asm = int(insn[1], 16), insn[2]
            if call := re.match(r"(CALL|VF)\s+(X\d+)\b", asm):
                kind, reg = call.groups()
                # CCE lowers local CALLs to signed 46-bit word offsets. VF
                # materializes a word offset relative to a saved PC.
                history = "\n".join(op for _, op in recent)
                immediate = list(re.finditer(rf"MOVI\s+{reg}, #(-?\d+)", history))
                destination = None
                if immediate:
                    off = int(immediate[-1][1])
                    tail = history[immediate[-1].end():]
                    for value, half in re.findall(rf"MOVK\s+{reg}, #(-?\d+), #(\d+)", tail):
                        shift = int(half) * 16
                        off = (off & ~(0xffff << shift)) | ((int(value) & 0xffff) << shift)
                    if kind == "CALL":
                        off = ((off + (1 << 45)) % (1 << 46)) - (1 << 45)
                        destination = pc + 4 * off
                    elif add := re.search(rf"ADD\.s64\s+{reg}, {reg}, (X\d+)", tail):
                        bases = [addr for addr, op in recent if re.match(rf"MOV\s+{add[1]}, PC\b", op)]
                        if bases:
                            destination = bases[-1] + 4 * off
                calls[current].add((pc, destination))
            recent.append((pc, asm))
    return table, calls


def audit(objdump, elf):
    table, calls = edges(objdump, elf)

    def roots(*parts):
        return {addr for addr, (_, name) in table.items()
                if name.endswith(".vector") and any(part in name for part in parts)}

    def walk(start):
        reached = set()
        pending = list(start)
        while pending:
            addr = pending.pop()
            if addr in reached:
                continue
            reached.add(addr)
            for pc, target in calls[addr]:
                if target not in table:
                    raise ValueError(f"{elf.name}: unresolved call in {table[addr][1]} at {pc:#x}: {target}")
                pending.append(target)
        return reached

    caller = roots("16target_hc_directEmibii")
    wire = roots("run_fused_hc640", "run_hc640_producer_lanes", "retire_fused_hc640")
    if len(caller) != 1 or len(wire) != 2:
        raise ValueError(f"{elf.name}: missing Target HC640 AIV entry points")
    if any("wire_notify" in name or "post_notify" in name or "notify_wait" in name
           for _, name in table.values()):
        raise ValueError(f"{elf.name}: linked a SoC SRAM HC640 worker into the GM candidate")
    deferred = roots("target_hc_next_coeff")
    sidecar = roots("run_hc640_sidecar_lanes")
    if len(deferred) != 1 or len(sidecar) != 1:
        raise ValueError(f"{elf.name}: missing deferred HC640 AIV entry points")
    groups = {
        "fused_transport_with_caller_text": walk(wire) | caller,
        "consumer_stage_text": walk(roots("consume_target_hc")),
        "deferred_coeff_and_sidecar_text": walk(deferred | sidecar),
        "adapter_all_reachable_text": walk(caller),
    }
    onehop = roots("13target_onehopEmibii")
    if onehop:
        if len(onehop) != 1:
            raise ValueError(f"{elf.name}: missing unique one-hop AIV dispatcher")
        lane = roots("pull_and_postERU3AS1KNS0_12TargetOneHopE")
        if len(lane) != 1:
            raise ValueError(f"{elf.name}: missing one-hop 320-column row-pair worker")
        groups["onehop_320_column_text"] = walk(lane) | onehop
    report = {}
    for label, symbols in groups.items():
        size = sum(table[addr][0] for addr in symbols)
        report[label] = {"bytes": size, "symbols": sorted(table[addr][1] for addr in symbols)}
        if not size or (label != "adapter_all_reachable_text" and size > 12288):
            raise ValueError(f"{elf.name}: {label} has {size} AIV text bytes")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("objdump")
    cli.add_argument("build", type=Path)
    args = cli.parse_args()
    proof = {mode: audit(args.objdump, args.build / f"mode{mode}-image0.elf") for mode in "AB"}
    (args.build / "target-hc640-device-audit.json").write_text(json.dumps(proof, indent=2) + "\n")
    for mode, report in proof.items():
        print(f"Mode {mode} linked Target HC640 AIV: " + ", ".join(f"{key}={value['bytes']} B" for key, value in report.items()))
