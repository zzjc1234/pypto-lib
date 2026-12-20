# Track 4 Brief — Real 1017 1c 880 Silicon Parity, PMU/Swimlane & `dav-c310` Assembly Push for `B=1, S=8` FlashMLA (`mk1_mla_s8.hpp`) + Shared-Prefix Indexer (`indexer_s8_b1.hpp`) (`Sol xhigh`, `K7-T4-MLA-Idx`)

## Role & Exclusive Ownership (ZERO Overlap with Track 0/1/2/3!)
You own pushing **`B=1, S=8` Attention + Lightning Indexer** (`csrc/ascend_kernels/mla/` and `csrc/ascend_kernels/select/`) to hardware roofline on **real 880 Ascend 950DT silicon** (target **40-layer FlashMLA+Back ≤ `0.65 ms`** = `≤ 16.2 µs/layer` and **8-layer 16K/128K Indexer ≤ `0.15 ms`**!) to help hit **`≤ 2.4 ms/step` (~2500 tps)** before the Dec 20 08:00 CST reset!
- **Workspace**: `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/track4-mla-idx/` (and production kernels in `csrc/ascend_kernels/mla/` + `csrc/ascend_kernels/select/`).
- **Do NOT touch** `csrc/ascend_kernels/moe/` (Track 3), `csrc/comm/` (Track 2), or `csrc/runtime/` (Track 0/1).

## Mandatory Pre-Reading (DO THIS FIRST!)
1. Read `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/SPRINT_RULES_AND_SKILLS.md` (ALL 11 rules incl. Single-Batch `B=1, S=8` specialization, inline `dav-c310` asm unlocked, 5 anti-blind-run/anti-spin gates, Mode A/B separation, `-j16`, ZERO `/tmp`, ZERO `LD_PRELOAD`) and `ARCHITECTURE.md`.
2. Read the profiling skills:
   - `/data/pyptouser/zhouzhaojiacheng/hw-native/pypto-lib/.claude/skills/incore-profiling/SKILL.md`
   - `/data/pyptouser/zhouzhaojiacheng/hw-native/pypto-lib-ref/.claude/skills/hw-util/SKILL.md`
   - `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/wave6-rebase-prs/repos/simpler/.claude/skills/core-swimlane/SKILL.md`
   - `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/wave6-rebase-prs/repos/simpler/build/pto-isa/agents/skills/pto-costmodel-A5-VF-optimization/SKILL.md`
3. Study the official DeepSeek Ascend 950 kernels ALREADY cloned in `refs/`:
   - **`refs/FlashMLA/csrc/ascend_kernels/prefill/sparse/instantiations/v41_h64_decode_sink*.asc`** & `refs/FlashMLA/docs/20260930-ascend-prefill-deep-dive-zh.md`!
   - **`refs/DeepSelect/csrc/ascend_kernels/{bf16,fp32}`** & `refs/DeepSelect/docs/DeepSelect-deep-dive.zh.md`!
   - **`refs/DeepGEMM/csrc/experimental/v41f_{qkv_lora,wv_o_proj}.hpp`** & `refs/DeepGEMM-Ascend` & `refs/chitu`!
4. Read existing verified code in `csrc/ascend_kernels/mla/` (`mk1_mla_s8.hpp`, `kv_run_plan.hpp`) and `csrc/ascend_kernels/select/` (`indexer_s8_b1.hpp`, `index_score_radix.hpp`).
5. Read real 1017 TP8 weights directly from RAM-pinned **`/mnt/pto-cache/shared/ds41f-q8-u1023-1217b-rest/`** (`wq_a.bin`, `wq_b.bin`, `wo_a.bin`, `wo_b.bin`, `c1a_compressor_*`, `c2a_compressor_*`, zero disk I/O!).

## Concrete Deliverables (Real 1017 1c 880 Silicon Proof + Optimization!)
Write your **4-Line Experiment Ticket** in `track4-mla-idx/STATUS.md` before tuning. Explicitly tag 1c numbers as `1c-real1017-mla-idx` (NEVER claim 40× 1c = 8c end-to-end!). Always separate **Mode A (0 `SYS_CNT`)** vs **Mode B (96-lane Swimlane + `msprof` PMU)** and report **`probe_overhead_us = ModeB - ModeA`**.

1. **Real 1017 1c 880 Silicon Parity & Baseline Profiling (`task-submit --device auto --device-num 1 --max-time 120`)**:
   - Build standalone `-j16` 1c silicon harness `benchmarks/bench_mla_idx_s8_1c` running BOTH:
     * **`mk1_mla_s8.hpp`** on real 1017 `wq_a/wq_b/wo_a/wo_b` + real 16K KV chunks (`S=8`, `top-512` sparse pages per query)
     * **`indexer_s8_b1.hpp`** on real 1017 C2A/C1A Indexer weights at **both 16K (`16,384`) and 128K (`131,072`)** context lengths (`B=1, S=8` shared-prefix)!
   - Verify 100% real-1017 numerical parity (`finite == true, hit_count > 0, fallback == 0`) on 880 A5 silicon + capture Mode A `us/layer`, Mode B 96-lane Swimlane + `msprof` PMU (`PipeUtilization, MemoryUB, MemoryL0, Memory, ResourceConflictRatio`), `probe_overhead_us`, and `hw-util` MBU/MFU!
2. **Physics-Driven Silicon Optimization (Respecting Real A5 Bottlenecks — NO Roofline Mismatch!)**:
   - **`gather + attend` (sparse random-read / AIV scalar latency bound!)**:
     * Exploit **`B=1, S=8` shared KV prefix**: load union sparse KV pages **ONCE** into UB/L1 and score all 8 query rows together (`M=8` reuse!), coalesce contiguous runs from `kv_run_plan.hpp`, strip unnecessary 64-AIV global syncs, borrow `v41_h64_decode_sink*.asc` UB/L1 layout, keep AIV hot loop **`≤ 12 KiB`**!
   - **`O_A + O_B` (`370 MB` weights — MTE2 bandwidth + merge dependency bound!)**:
     * Stream K-slices directly into `O_A → O_B → H0` overlapping merge with `O_A/O_B` weight loads (borrowing `v41f_wv_o_proj.hpp`), pushing effective HBM read MBU `> 75%` of `4 TB/s`!
   - **`indexer_s8_b1` (16K & 128K `8×` shared-prefix co-read + `DeepSelect` BF16 radix Top512)**:
     * Borrow `refs/DeepSelect/csrc/ascend_kernels/bf16/` + inline **`dav-c310` assembly** (Rule #11) where PMU/`llvm-objdump` reveal AIV scalar or MTE2 bubbles!
   - Re-verify 1c real-1017 parity + Mode A/B + PMU + `hw-util` on 880 silicon!

Maintain `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/track4-mla-idx/STATUS.md` and output `TRACK4_MLA_IDX_SILICON_DONE` when verified!
