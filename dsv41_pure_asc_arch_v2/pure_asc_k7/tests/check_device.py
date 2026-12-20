#!/usr/bin/env python3
"""Audit the linked A5 device images and the standalone AIV hot leaves."""
import argparse
import json
from pathlib import Path
import re
import struct
import subprocess

ELF_HEADER = struct.Struct("<16sHHIQQQIHHHHHH")
SECTION = struct.Struct("<IIQQQQIIQQ")
HIIPU = 4137
SYS_CNT = re.compile(r"\bSYS_CNT\b", re.IGNORECASE)

WATCHDOGS = {
    "_ZN8resident13mesh_residentILi8ELi8EEEmmmmiimjmmNS_11MeshPublishEm.vector": (2, "mesh UB peer readiness"),
    "_ZNK8resident12AcquireShardclEv.vector": (2, "mesh UB shard acquisition"),
    "_ZN8resident4meshEmmiimjmm.vector": (5, "legacy peer readiness and tap-related wire completion"),
    "_ZN5dsv413aux13wait_aux_peerERU3AS1KNS0_4MeshEiii.vector": (2, "rank auxiliary handoff"),
    "_ZN8dsv41_k77runtime16target_attentionEmRU3AS1KNS0_12TargetInputsEiiiRNS0_11TargetTraceEm.vector": (2, "legacy attention HC publish epoch"),
    "_ZN8dsv41_k77runtime16target_attentionEmRU3AS1KNS0_12TargetInputsEiiiRNS0_11TargetTraceEmb.vector": (2, "legacy attention HC publish epoch"),
    "_ZN8dsv41_k77runtime16target_attentionEmRU3AS1KNS0_12TargetInputsEiiiRNS0_11TargetTraceEmbm.vector": (2, "legacy attention HC publish epoch"),
    "_ZN8dsv41_k77runtime16target_attentionEmRU3AS1KNS0_12TargetInputsEiiiRNS0_11TargetTraceEmbmmb.vector": (2, "legacy attention HC publish epoch"),
    "_ZN8dsv41_k77runtime13target_hc_ffnEmiii.vector": (2, "FFN HC publish epoch"),
    "_ZN8dsv41_k76engram12finish_layerERU3AS1KNS0_11LayerPacketE.vector": (6, "Engram value readiness and retirement"),
    "_ZNK8dsv41_k75draft12EngineStages13target_selectEmmii.vector": (2, "TP8 vocabulary winner readiness"),
    "_ZNK8dsv41_k75draft12EngineStages9attentionEmiii.vector": (2, "legacy Draft attention HC publish epoch"),
    "_ZN8dsv41_k75draft12_GLOBAL__N_112draft_mla_v9ERU3AS1KNS0_21DraftAttentionBindingEiRKN8resident11HcMergeHookEPU3AS1u6__bf16b.vector": (2, "packed Draft attention HC publish epoch"),
    "_ZN8dsv41_k75draft12_GLOBAL__N_112draft_mla_v9ERU3AS1KNS0_21DraftAttentionBindingEiiRKN8resident11HcMergeHookEPU3AS1u6__bf16b.vector": (2, "packed Draft attention HC publish epoch (layer-aware)"),
    "_ZNK8dsv41_k75draft12EngineStages3moeEmiii.vector": (4, "Draft MoE HC publish epoch (async + fallback)"),
    "_ZN5dsv413aux21available_vocab_peersERU3AS1KNS0_4MeshEii.vector": (2, "shared Target and Markov TP8 winner watchdog"),
    "_ZN5dsv413aux17wait_markov_readyEPU3AS1mjPU3AS1j.cube": (2, "bounded local Markov predecessor publication"),
    "_ZN5dsv413aux19receive_markov_wordERU3AS1KNS0_4MeshENS0_11VocabWinnerEi.vector": (2, "bounded packed Markov peer reduction"),
    "_ZNK8dsv41_k75draft12EngineStages10collectiveEmiiiPNS_7runtime11TargetTraceE.vector": (2, "Draft HC640 coefficient readiness"),
    "_ZN8dsv41_k75draft5hc64012wait_one_tagEPU3AS1NS0_13DraftHc640TagEPU3AS1jj.vector": (2, "Draft HC640 parallel peer gate watchdog"),
    "_ZN8dsv41_k75draft5hc64017wait_coeff_noticeEmPU3AS1jj.vector": (2, "Draft HC640 coefficient observer watchdog"),
    "_ZN8dsv41_k75draft12markov_table18wait_markov_winnerEPU3AS1mPU3AS1jj.vector": (2, "Draft Markov overlapped confidence winner watchdog"),
    "_ZN8dsv41_k75draft5hc6409wait_tagsEPU3AS1NS0_13DraftHc640TagEjj.vector": (2, "Draft HC640 producer and shard watchdog"),
    "_ZN8dsv41_k75draft5hc64015sample_arrivalsEPU3AS1NS0_13DraftHc640TagEjjm.vector": (1, "Draft HC peer epoch watchdog"),
    "_ZN8dsv41_k75draft5hc64012pull_arrivedERKN5dsv417mesh_ub14FusedPanelWorkILi320ELi2ELb1ELb1ELi0ELi0ELb1EEEPU3AS1u6__bf16RKNS1_10PeerMemoryEPU3AS1NS0_13DraftHc640TagEPU3AS1jjimNS1_5TraceERb.vector": (2, "Draft observer deadline and coefficient watchdog"),
}


def sections(image):
    ident, kind, machine, _, _, _, shoff, _, _, phentsize, phnum, shentsize, shnum, shstr = ELF_HEADER.unpack_from(image)
    if ident[:6] != b"\x7fELF\x02\x01" or shentsize != SECTION.size or not 0 < shstr < shnum:
        raise ValueError("Invalid A5 ELF header or section table")
    table = [SECTION.unpack_from(image, shoff + index * shentsize) for index in range(shnum)]
    strings_at, string_bytes = table[shstr][4:6]
    strings = image[strings_at:strings_at + string_bytes]
    named = {}
    file_end = shoff + shentsize * shnum
    for index, section in enumerate(table):
        name, section_type, _, _, start, size = section[:6]
        if index and section_type != 8:
            file_end = max(file_end, start + size)
        stop = strings.index(b"\0", name)
        named[strings[name:stop].decode("ascii")] = (start, size)
    if file_end > len(image):
        raise ValueError("Truncated ELF")
    return kind, machine, named, file_end


def audit(objdump, path):
    result = subprocess.check_output([objdump, "-d", str(path)], text=True)
    if "elf64-hiipu" not in result or "Disassembly of section" not in result:
        raise ValueError(f"{path}: missing A5 instructions")
    path.with_suffix(".sass").write_text(result)
    counts = {}
    symbol = "(no symbol)"
    for line in result.splitlines():
        if match := re.match(r"[0-9a-f]+ <([^>]+)>:", line):
            symbol = match.group(1)
        if SYS_CNT.search(line):
            counts[symbol] = counts.get(symbol, 0) + 1
    return counts


def device_images(library):
    data = library.read_bytes()
    _, _, named, _ = sections(data)
    start, size = named[".aicore_binary"]
    fat = data[start:start + size]
    for match in re.finditer(b"\x7fELF\x02\x01", fat):
        offset = match.start()
        kind, machine = struct.unpack_from("<HH", fat, offset + 16)
        if machine != HIIPU or kind != 2:
            continue
        _, _, named, end = sections(fat[offset:])
        if named[".text"][1]:
            yield fat[offset:offset + end]


def main(objdump, build, hc640_phase_profile=False):
    evidence = {}
    failures = []
    for mode in ("A", "B"):
        library = build / f"libdsv41_k7_mode{mode}.so"
        images = list(device_images(library))
        if not images:
            raise ValueError(f"{library}: missing linked dav-c310 images")
        counts = []
        for index, image in enumerate(images):
            elf = build / f"mode{mode}-image{index}.elf"
            elf.write_bytes(image)
            sites = audit(objdump, elf)
            counts.append(sum(sites.values()))
            evidence[f"mode{mode}_image{index}_sites"] = sites
            if mode == "A":
                unknown = {symbol: count for symbol, count in sites.items()
                           if symbol not in WATCHDOGS or count != WATCHDOGS[symbol][0]}
                if unknown:
                    failures.append(f"Unexpected Mode A clock sites in image {index}: {unknown}")
                evidence[f"modeA_image{index}_watchdogs"] = {
                    symbol: WATCHDOGS[symbol][1] for symbol in sites if symbol not in unknown
                }
        if mode == "B" and not any(counts):
            failures.append("Mode B emitted no SYS_CNT instructions")
        evidence[f"mode{mode}"] = {"linked_images": len(images), "sys_cnt": counts}

    leaves = [("moe_vec", False), ("fused_hc_vec", False)]
    if hc640_phase_profile:
        leaves.append(("fused_hc_profile_vec", True))
    for filename, profile in leaves:
        leaf = build / f"{filename}.elf"
        _, machine, named, _ = sections(leaf.read_bytes())
        clocks = sum(audit(objdump, leaf).values())
        size = named[".text"][1]
        if machine != HIIPU or not 0 < size <= 12288 or bool(clocks) != profile:
            failures.append(f"{filename} .text {size} B, SYS_CNT {clocks}")
        evidence[filename] = {"text_bytes": size, "sys_cnt": clocks}
        print(f"{filename} AIV .text {size} B, SYS_CNT {clocks}")
    (build / "device-audit.json").write_text(json.dumps(evidence, indent=2) + "\n")
    for mode in ("A", "B"):
        print(f"Mode {mode} linked SYS_CNT counts {evidence[f'mode{mode}']['sys_cnt']}")
    if failures:
        raise SystemExit("; ".join(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("objdump")
    parser.add_argument("build", type=Path)
    parser.add_argument("--hc640-phase-profile", action="store_true")
    args = parser.parse_args()
    main(args.objdump, args.build, args.hc640_phase_profile)
