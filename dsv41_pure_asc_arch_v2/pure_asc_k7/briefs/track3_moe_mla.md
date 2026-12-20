# Track 3 Brief — Pure TP8 `S=8` Adaptive MoE + FlashMLA Kernel Architect (`Sol xhigh`, `w4:p4W`)

## Role & Ownership
You own the **two largest compute/HBM-bandwidth engines** for the **Pure Ascend C / C++ Extreme Performance Sprint** (`DSpark K=7 / S=8`, Pure TP8 + Device Engram, 1017 real weights, 8× Ascend 950DT on 880, Target `≤ 2.4 ms/step` ≈ `2500 tps`):
1. **`mk2_tp8_s8.hpp`**: Pure TP8 `S=8` Adaptive MXFP4 Routed MoE + Shared Expert + W2→H1 Stripe Streaming
2. **`mk1_mla_s8.hpp`**: `S=8` FlashMLA Sparse KV Coalesced Gather + Attend + Fused `O_A→O_B→H0` Streaming

## Mandatory Pre-Reading (DO THIS FIRST!)
1. Read `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/SPRINT_RULES_AND_SKILLS.md` — **strictly obey ALL 10 user rules and ALL `pypto-lib` & `simpler` profiling skills**.
2. Read and FOLLOW the profiling & A5 microarchitecture skills:
   - `/data/pyptouser/zhouzhaojiacheng/hw-native/pypto-lib/.claude/skills/incore-profiling/SKILL.md`
   - `/data/pyptouser/zhouzhaojiacheng/hw-native/pypto-lib-ref/.claude/skills/hw-util/SKILL.md`
   - `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/wave6-rebase-prs/repos/simpler/.claude/skills/core-swimlane/SKILL.md`
   - `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/wave6-rebase-prs/repos/simpler/.claude/skills/insight-trace/SKILL.md`
   - `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/wave6-rebase-prs/repos/simpler/build/pto-isa/agents/skills/pto-costmodel-A5-VF-optimization/SKILL.md`
3. Study all GitHub & local reference kernels (ALREADY ON DISK!):
   - DeepSeek FlashMLA & DeepGEMM & Chitu: `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/refs/{FlashMLA,DeepGEMM,chitu}`
   - Track-B Pure TP8 breakthroughs (`05..10*.patch`): `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/track-b-singlecopy/track-b-full-model/`
   - `v15a-p34` kernels: `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/wave16-sol-cut345/p4v-v15a/src/models/deepseek_v4_1_flash_lowlat/kernels/{routed_mx4_ring.cpp,mk1_fast_sparse_gather.hpp}`
   - `#2027` resident kernels: `/data/pyptouser/zhouzhaojiacheng/hw-native/pypto-lib-ref/models/deepseek_v4_1_flash_lowlat/kernels/{mk1_attn_resident.hpp,mk2_moe_resident.hpp}`
   - Blueprint: `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/wave16-sol-cut345/results/ASTRA_MAX_FULLSTACK_2MS_BLUEPRINT.md`

## Your Workspace & Hard Constraints
- `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/track3-moe-mla/`
- Export `TMPDIR=/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/tmp` (ZERO `/tmp` writes!).
- ALWAYS compile with **16 parallel jobs (`-j16`)** on CPU outside card locks!
- **NEVER alter MXFP4/MXFP8/BF16 quantization math**!
- **NO FAKE FIXTURES**: Verify ONLY against **real 1017 Pure TP8 weights** (`/data/disk2/shared/DeepSeek-V4.1-Flash-1017-lowlat-tp8` in-place!) and **real 16K route distributions** (for `S=8`, sweep realistic active expert union `U = 20, 26, 32, 38` — NEVER tune on low-`U` synthetic inputs!).
- **Strict Gate**: Do NOT merge into Track 1 until Track 1's real 8-card `K=7 (S=8)` Swimlane+PMU trace lands and confirms exact real `U` distribution & bottleneck ms! First prove both kernels cleanly on 1c real 1017 weights + `incore-profiling`/`core-swimlane`/`hw-util` MBU/MFU + dual-mode Mode A/B probe overhead!

## Deliverable 1: `mk2_tp8_s8.hpp` (Pure TP8 `S=8` Adaptive MoE)
- Target: push 40-layer TP8 MoE from `~0.95 ms` toward **`≤ 0.60 ms`** (effective HBM read MBU `> 75%` of `4 TB/s`!).
- Key physics & mechanisms (borrow from `DeepGEMM` / `chitu` / Track-B patches):
  1. **`U`-adaptive tiling (`N288/K192` + `N96` tail)** so low/mid/high `U` (`20..38`) keep all 32 AICs busy with minimal tail wave!
  2. **Eliminate `K288→K320` (`+87 KB/expert`) padding waste** via L1-only 10th neutral group (saves ~10% HBM weight traffic across 40 layers!).
  3. **Minimal `SYNCALL<Mix>` & On-Chip Handoff**: fuse W13 → SwiGLU → MXFP4/MXFP8 quant → W2 → **160-col H1 stripe publish** using cluster-local `set_intra_block` / A5 `TPUSH`/`TPOP` Tile FIFO where supported, avoiding GM writeback + full-96-core `SYNCALL<Mix>`!
  4. **A5 16 KiB AIV L1I Budget**: inspect compiled `.o` with `llvm-objdump`/`readelf` — keep hot AIV loop **`≤ 12 KiB`** (cold error/fallback paths `noinline`!) so `icache_miss < 1%`!
  5. Measure on 1c 880 (`task-submit --device auto --device-num 1 --max-time 120`, Mode A uninstrumented vs Mode B Swimlane+PMU, report `probe_overhead_us` + `hw-util` MBU/MFU across `U=20,26,32,38`!).

## Deliverable 2: `mk1_mla_s8.hpp` (`S=8` FlashMLA Sparse Gather + Attend + Fused `O_A→O_B→H0`)
- Target: push 40-layer FlashMLA+Back from `~1.15 ms` toward **`≤ 0.65 ms`**!
- Respect real A5 physics (NO roofline mismatch!):
  1. **`gather + attend` (`53 MB` KV)**: **sparse random-read / AIV scalar latency bound** (NOT MTE2 bandwidth bound!). Borrow `refs/FlashMLA` sparse KV coalescing / split-KV + `refs/chitu` Ascend MLA tricks: pre-plan contiguous page runs from `decode_indexer`, coalesce loads in UB, eliminate unnecessary 64-AIV global syncs!
  2. **`O_A + O_B` (`370 MB` weights)**: **MTE2 bandwidth + merge dependency bound**! Stream K-slices directly into `O_A → O_B → H0` overlapping merge with `O_A`/`O_B` weight loads!
  3. Verify exact numerical parity on real 1017 weights + 16K real KV pages (`agentx-sample0.pt`), and collect Mode A + Mode B (`incore-profiling` / 1c Swimlane+PMU + `hw-util` MBU/MFU + `probe_overhead_us`)!

## Status & Handoff
Maintain `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/track3-moe-mla/STATUS.md` with per-component parity, L1I code size, Mode A vs Mode B timings, `probe_overhead_us`, and `hw-util` MBU/MFU. Output `TRACK3_M1_READY` in this pane when both kernels are built and 1c-verified.
