# Track 3 Wave 4 — Real 1017 1c 880 Silicon Parity, PMU/Swimlane & `dav-c310` Assembly Push for Pure TP8 `S=8` MoE (`mk2_tp8_s8.hpp`) (`Sol xhigh`, `w4:p4W`)

Dec 20 08:00 CST Codex reset is 9 hours away — time to push **Pure TP8 `S=8` MoE (`csrc/ascend_kernels/moe/mk2_tp8_s8.hpp`)** on **REAL 880 A5 SILICON** with **REAL 1017 `pto-filepin` TP8 weights**!

## Exclusive Ownership (ZERO Overlap with Track 0/1/2/4!)
- You exclusively own **`csrc/ascend_kernels/moe/`** (`mk2_tp8_s8.hpp`, `target_router_s8.hpp`, `kernel_support/*`) + standalone 1c MoE silicon benchmark `benchmarks/bench_moe_tp8_s8_1c`.
- Track 4 (new pane `K7-T4-MLA-Idx`) now owns `csrc/ascend_kernels/mla/` and `csrc/ascend_kernels/select/` — do NOT edit MLA or Indexer files!
- Read weights directly from RAM-pinned **`/mnt/pto-cache/shared/ds41f-q8-u1023-1217b-{up,down,rest}/`** (`routed_w13.bin`, `routed_w2.bin`, `routed_w13_scale.bin`, `routed_w2_scale.bin`, `shared_*`, zero disk I/O!).

## Mandatory Discipline (SPRINT_RULES_AND_SKILLS.md)
- Write a **4-Line Experiment Ticket** in `track3-moe-mla/STATUS.md` BEFORE tuning.
- Obey `pypto-lib/.claude/skills/incore-profiling/SKILL.md`, `pypto-lib-ref/.claude/skills/hw-util/SKILL.md`, and `simpler/.claude/skills/core-swimlane/SKILL.md`.
- Explicitly tag 1c numbers as `1c-real1017-moe-sweep(U=20/26/32/38)` (NEVER claim 40× 1c = 8c end-to-end!).
- Separate **Mode A (0 `SYS_CNT`)** vs **Mode B (96-lane Swimlane + `msprof` PMU)** and report **`probe_overhead_us = ModeB - ModeA`**.
- **Rule #11 (`dav-c310` inline/hot-loop assembly) IS EXPLICITLY UNLOCKED** — keep MoE AIV hot `.text ≤ 12,288 B` (verify with `readelf -s` & `llvm-objdump`) and **NEVER** alter MXFP4/MXFP8/BF16 quantization math!

## Concrete Deliverables (Target 40-Layer Equivalent MoE ≤ 15.0 µs/layer = 0.60 ms @ U=26, HBM Read MBU > 75% of 4 TB/s!)
1. **1c Real-1017 Silicon Baseline + Parity (`task-submit --device auto --device-num 1 --max-time 120`)**:
   - Run `mk2_tp8_s8.hpp` on real 1017 TP8 weights across realistic **`B=1, S=8`** active-expert union counts **`U = 20, 26, 32, 38`** (real 1017 Gate-selected experts with `1 ≤ m ≤ 8` tokens/expert, fixed single M-fractal `M_tile=16`, zero M-loop!).
   - Verify **100% real-1017 numerical parity** (`finite == true, hit_count > 0, fallback == 0`) against CPU FP32/BF16 reference.
   - Capture Mode A `us/layer`, Mode B 96-lane Swimlane + `msprof` PMU (`PipeUtilization, MemoryUB, MemoryL0, Memory, ResourceConflictRatio`), `probe_overhead_us`, and **`hw-util` effective HBM read MBU% & Cube utilization%**.
2. **Profile-Driven Silicon Optimization (Big Rocks Only, ≥ 50 µs across 40L = ≥ 1.25 µs/layer!)**:
   - Inspect PMU + Swimlane + `llvm-objdump` disassembly of `mk2_tp8_s8` and attack the real silicon bottlenecks (borrowing from `refs/DeepGEMM-Ascend`, `refs/DeepGEMM/csrc/jit_kernels/impls/sm100_fp8_fp4_mega_moe_inference.hpp`, `refs/chitu`):
     * Eliminate redundant `SYNCALL<Mix>` joins inside W13 → SwiGLU → Quant → W2 → Shared overlap (use cluster-local `set_intra_block` / A5 Tile FIFO `TPUSH`/`TPOP` where legal!).
     * Overlap Shared Expert + Gate/Router cleanly with Routed W13/W2!
     * Mix `dav-c310` inline assembly in any MTE2/Cube/AIV hot loop showing pipe bubbles or register spills while keeping AIV `.text ≤ 12,288 B`!
   - Re-verify 1c real-1017 parity + Mode A/B + PMU + `hw-util` MBU% on 880!

Update `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/track3-moe-mla/STATUS.md` and output `TRACK3_MOE_SILICON_DONE` when verified on 880 silicon!
