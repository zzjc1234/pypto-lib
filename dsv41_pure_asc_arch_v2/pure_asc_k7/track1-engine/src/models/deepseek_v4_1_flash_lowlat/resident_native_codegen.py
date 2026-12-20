# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Select verified stock InCore bodies for inclusion in the hard-MIX build."""

import argparse
from pathlib import Path

PHYSICAL = "get_block_idx()"
VECTOR = "2 * get_block_idx() + get_subblockid()"
GROUPS = {
    "engram": ("dsv41::aux", (
        ("engram_squares", "engram_key_squares", PHYSICAL, 24),
        ("engram_dot", "engram_dot", PHYSICAL, 24),
        ("engram_gate", "engram_gate", PHYSICAL, 24),
        ("engram_apply", "engram_apply", VECTOR, 64),
        ("engram_gate_1", "engram_gate_0", PHYSICAL, 24),
        ("engram_apply_1", "engram_apply_0", VECTOR, 64),
    )),
    "state": ("dsv41::aux", (
        ("cycle_embed", "embed_tokens", PHYSICAL, 6),
        ("cycle_identity", "embed_identity_mix", PHYSICAL, 1),
        ("cycle_tap", "target_hidden_tap", PHYSICAL, 6),
    )),
    "draft": ("resident", (
        ("draft_gather", "draft_main_gather", PHYSICAL, 8),
        ("draft_rms", "draft_main_full_rms", PHYSICAL, 16),
        ("draft_rms_ahead", "draft_main_full_rms", "(get_block_idx() - 16)", 16),
        ("draft_embed", "embed_tokens", PHYSICAL, 5),
        ("draft_identity", "embed_identity_mix_0", PHYSICAL, 1),
    )),
}


def generate_includes(artifact, output):
    """Adapt the exact EP8 1c InCore bodies to physical hard-MIX lanes."""
    source = Path(artifact).resolve() / "next_levels" / "dspark_cycle_rank" / "kernels" / "aiv"
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    hc = (Path(__file__).parent / "kernels" / "hc_sinkhorn.cpp").read_text()
    token = "constexpr int RmsPanels = 20;"
    if hc.count(token) != 1:
        raise ValueError("The HC reducer no longer exposes the expected square-panel count")
    (output / "resident_native_generated_hc_cached.hpp").write_text(
        hc.replace(token, "#ifdef DSPARK_RESIDENT_UB_MESH\nconstexpr int RmsPanels = 64;\n"
                   "#else\nconstexpr int RmsPanels = 32;\n#endif")
    )
    prepare = (Path(__file__).parent / "kernels" / "dspark_prepare.cpp").read_text()
    first = prepare.index("    WindowRow indices, keys;")
    stmt = "    if (block == 0) {\n        WindowGM pos_out(key_positions);"
    last = prepare.index(stmt, first)
    window = prepare[first:last].replace("layer < TargetLayers", "layer < 1")
    prepare = prepare[:first] + "    if (block == 0) {\n" + window + prepare[last + len("    if (block == 0) {\n"):]
    first = prepare.index("    for (int hash_row = block;")
    last = prepare.index("#endif", first)
    original_hash = prepare[first:last]
    split_hash = original_hash.replace(
        "int hash_row = block; hash_row < 2 * rows; hash_row += workers",
        "int job = block; job < 6 * rows; job += workers",
    ).replace("        int layer = hash_row / rows;",
              "        const int hash_row = job / 3;\n        const int group = job % 3 * 8;\n"
              "        int layer = hash_row / rows;").replace("1, HashColumns", "1, 8")
    start = split_hash.index("        int64_t rolling = products[0];")
    stop = split_hash.index("        using HashGM", start)
    split_hash = split_hash[:start] + """        const int64_t pair = products[0] ^ products[1];
        for (int i = 0; i < 8; ++i) {
            const int feature = group + i;
            const int64_t rolling = feature < 12 ? pair : pair ^ products[2];
            const int bucket = (layer * HashColumns + feature) * 2;
            const int prime = buckets[bucket];
            int id = -1;
            if (row < width && prime > 0) {
                const int64_t remainder = rolling % prime;
                id = static_cast<int>(remainder < 0 ? remainder + prime : remainder) + buckets[bucket + 1];
            }
            packed.SetValue(i, id);
        }
""" + split_hash[stop:]
    split_hash = split_hash.replace("engram + hash_row * HashColumns)", "engram + hash_row * HashColumns + group)")
    k7_hash = split_hash.replace("int64_t products[3]", "uint64_t products[4]")
    k7_hash = k7_hash.replace("shift < 3", "shift < 4").replace(
        "token * multiplier[layer * 3 + shift]", "uint64_t{static_cast<uint32_t>(token)} * multiplier[layer * 4 + shift]"
    )
    start = k7_hash.index("        const int64_t pair")
    end = k7_hash.index("            const int bucket", start)
    k7_hash = k7_hash[:start] + """        uint64_t xor_bits = products[0] ^ products[1];
        if (group >= 8) xor_bits ^= products[2];
        if (group >= 16) xor_bits ^= products[3];
        const int64_t rolling = static_cast<int64_t>(xor_bits);
        for (int i = 0; i < 8; ++i) {
            const int feature = group + i;
""" + k7_hash[end:]
    prepare = (prepare[:first] + "#if defined(DSPARK_RESIDENT_K7_CONTROL)\n" + k7_hash +
               "#elif defined(DSPARK_RESIDENT_FAST_PREPARE)\n" + split_hash +
               "#else\n" + original_hash + "#endif\n" + prepare[last:])
    first = prepare.index("    for (int job = block; job < 6 * M;")
    last = prepare.index("#if defined(DSPARK_RESIDENT_K7_CONTROL)", first)
    rope = prepare[first:last]
    live_rope = rope.replace("job < 6 * M", "job < 6 * rows")
    live_rope = live_rope.replace("job % M", "job % rows").replace("job / M", "job / rows")
    live_rope = live_rope.replace("job * Rope", "(pack * M + row) * Rope")
    live_rope = live_rope.replace("(job - 2 * M) * Rope", "((pack - 2) * M + row) * Rope")
    prepare = prepare[:first] + "#ifdef DSPARK_RESIDENT_SHORT_ROPE\n" + live_rope + "#else\n" + rope + "#endif\n" + prepare[last:]
    (output / "resident_native_generated_prepare.hpp").write_text(prepare)
    source_layer = (Path(__file__).parent / "kernels" / "mk_aux_source_layer_resident.hpp").read_text()
    signature = ("__aicore__ inline void run_source_layer(const __gm__ SourceArgs& args, Trace& trace, "
                 "uint64_t pending_score = 0,\n"
                 "                                         const Window& overlap = {}, bool sharded = false)")
    body = source_layer[source_layer.index(signature):source_layer.rindex("}  // namespace dsv41::aux")]
    # The generated non-TP8 bridge has no Target trace and uses its own
    # Window contract. Keep the direct exchange in the resident TP8 bridge.
    direct_start = "// TP8 direct exchange begin"
    direct_end = "// TP8 direct exchange end\n"
    if direct_start in body:
        first = body.index(direct_start)
        last = body.index(direct_end, first) + len(direct_end)
        body = body[:first] + body[last:]
    body = "".join(line for line in body.splitlines(keepends=True) if not line.lstrip().startswith(("trace.", "overlap.", "if (args.reindex) overlap.")))
    body = body.replace(", block, sharded_path, trace);", ", block, sharded_path);")
    exchange = "#if defined(__DAV_VEC__)\n    if (!FixedS8 && args.fine.ranks == 1)"
    if body.count(exchange) != 1:
        raise ValueError("The source bridge no longer exposes the peer-exchange boundary")
    body = body.replace(signature, "template <typename Window, bool PackedNz = false>\n"
                        "__aicore__ inline void run_source_overlapped(const __gm__ SourceArgs& args, const Window& window)")
    slot = "    const int block = get_block_idx();\n"
    if body.count(slot) != 1:
        raise ValueError("The source bridge no longer exposes its entry boundary")
    body = body.replace(slot, slot + "    constexpr uint64_t pending_score = 0;\n"
                         "    constexpr bool sharded = false;\n    constexpr bool FixedS8 = false;\n"
                         "    [[maybe_unused]] const NoSourceWindow overlap{};\n"
                         "    [[maybe_unused]] const NoSourceTrace trace{};\n"
                        "    window.score_index();\n")
    body = body.replace("source_pair::project_latent<true, false, PackedNz>", "source_pair::project_latent<true, true, PackedNz>")
    body = body.replace("source_pair::project_latent<false, false, PackedNz>", "source_pair::project_latent<false, true, PackedNz>")
    publish = "            source_projection::mk_aux_source_projection(index);\n        }\n#endif\n"
    if body.count(publish) != 1:
        raise ValueError("The source bridge no longer exposes the index projection boundary")
    body = body.replace(publish, publish + "        window.before_publish();\n")
    peer_boundary = "    }\n\n" + exchange
    if body.count(peer_boundary) != 1:
        raise ValueError("The source bridge no longer exposes the scan/peer boundary")
    body = body.replace(peer_boundary, "    }\n"
                        "    if (args.reindex != 0) window(false, args.coarse_enabled != 0);\n"
                        "    join();\n    window(true, args.coarse_enabled != 0);\n" + exchange)
    (output / "resident_native_generated_source.hpp").write_text("namespace dsv41::aux {\n" + body + "}\n")
    (output / "resident_native_generated_merge.hpp").write_text(
        "// mk1_stage_merge::run_limited is defined directly in kernels/mk1_stage_merge.hpp.\n"
    )
    for group, (namespace, functions) in GROUPS.items():
        lines = ["#include <cstdint>", "#include <pto/pto-inst.hpp>",
                 '#include "tensor.h"', '#include "intrinsic.h"']
        for symbol, name, block, workers in functions:
            path = source / f"{name}.cpp"
            if "void kernel_entry(__gm__ int64_t* args)" not in path.read_text():
                raise ValueError(f"Unexpected stock InCore entry for {name}")
            lines.extend((f"#define get_block_idx(args) ({block})", f"#define get_block_num(args) {workers}",
                          f"namespace {namespace}::{symbol} {{", f"#define kernel_entry resident_{symbol}",
                          f'#include "{path}"', "#undef kernel_entry", "}",
                          "#undef get_block_idx", "#undef get_block_num"))
        (output / f"resident_native_generated_{group}.hpp").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generate_includes(args.artifact, args.output)
