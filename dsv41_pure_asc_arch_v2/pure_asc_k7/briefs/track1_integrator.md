# Track 1 Brief — Full-Graph Integrator (`Sol xhigh`, `w4:p4X`)

## Role & Ownership
You are the **Full-Graph Integrator** for the **Pure Ascend C / C++ Extreme Performance Sprint** on **DeepSeek V4.1 Flash (`1017` real weights, Pure TP8 + Device Engram, DSpark `K=7 / S=8`, 8× Ascend 950DT on 880, Target `≤ 2.4 ms/step` ≈ `2500 tps`)**.

## Mandatory Pre-Reading (DO THIS FIRST!)
1. Read `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/SPRINT_RULES_AND_SKILLS.md` — **strictly obey ALL 10 user rules and ALL `pypto-lib` & `simpler` profiling skills listed in §2.6**.
2. Inspect the `#2027` pure C++ single-launch persistent engine launchpad (DO NOT mutate `pypto-lib-ref`, fork into your own workspace!):
   - `/data/pyptouser/zhouzhaojiacheng/hw-native/pypto-lib-ref/models/deepseek_v4_1_flash_lowlat/resident_native_*`
   - `/data/pyptouser/zhouzhaojiacheng/hw-native/pypto-lib-ref/models/deepseek_v4_1_flash_lowlat/pypto_direct_resident.py`
   - `/data/pyptouser/zhouzhaojiacheng/hw-native/pypto-lib-ref/models/deepseek_v4_1_flash_lowlat/kernels/{mk1_attn_resident.hpp,mk2_moe_resident.hpp,mk_aux_*.hpp}`
3. Inspect Pure TP8 `K=7/S=8` + Device Engram reference patches and cloned GitHub refs:
   - `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/track-b-singlecopy/track-b-full-model/` (`KIT_PURE_TP8_V1.md`, patches `01..11`)
   - `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/wave16-sol-cut345/results/ASTRA_MAX_FULLSTACK_2MS_BLUEPRINT.md`
   - `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/refs/{chitu,FlashMLA,DeepEP,DeepGEMM}`

## Your Workspace
- `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/track1-engine/`
- Export `TMPDIR=/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/tmp` (ZERO `/tmp` writes!).
- NEVER duplicate multi-GB weights — mmap/read in place:
  * 1017 Pure TP8 weights: `/data/disk2/shared/DeepSeek-V4.1-Flash-1017-lowlat-tp8`
  * 1017 Engram packed slabs: `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/wave5-tp8-e2e/packed/engram`
  * Real 16K fixtures: `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/wave3-e3-w13/cache/{agentx-sample0.pt,repo-coding-16k.pt}`

## Milestone 1 (FAST — Target Ready in ~15–20 min for 880 8c Replaceable Slot!)
1. **Build Pure Ascend C / C++ Single-Launch Persistent `K=7 (S=8)` Pure TP8 + Device Engram Engine (`v0`)**:
   - Fork `#2027`'s `DsparkResidentSegment` / `DsparkResidentDispatch` pure C++ single-launch architecture (ZERO Simpler 909-task runtime overhead!).
   - Upgrade `ROWS = 6 (K=5)` → **`ROWS = 8 (K=7, 7 spec + 1 verify)`** cleanly across Target 40 layers + Draft 3 layers + Markov K=7 + Device Engram + LM Head/Accept/Commit.
   - Switch MoE weight binding/execution to **Pure TP8** (using `/data/disk2/shared/DeepSeek-V4.1-Flash-1017-lowlat-tp8` in-place; NEVER change MXFP4/MXFP8/BF16 quantization math!).
   - Compile with **16-process parallelism (`-j16` / `PYPTO_BUILD_JOBS=16`)** on CPU outside card locks!
2. **Dual-Mode Profiling & Swimlane Harness (MANDATORY — obey `pypto-lib` & `simpler` profiling skills!)**:
   - **Mode A (Pure Uninstrumented Production Timing)**: `-DDSPARK_TIMING_OFF=1` — zero per-layer `get_sys_cnt()` inside the hot loop, only outer batch timestamp → true `ms/step` & `tok/s`!
   - **Mode B (Swimlane + Hardware PMU)**:
     * Lightweight per-core/per-stage `get_sys_cnt()` trace ringbuffer → auto-export **Perfetto Swimlane JSON** (all 32 AIC + 64 AIV lanes + exact stage waterfall: `mk1 / mesh0 / mk2 / mesh1 / source / engram / draft / lm_markov_accept / other`, PLUS real K=7/S=8 per-layer active expert union count `U` distribution!).
     * Hardware PMU capture via `msprof --application ... --aic-metrics=PipeUtilization,MemoryUB,MemoryL0,ResourceConflictRatio,Memory` + `hw-util` MFU/MBU calculation!
     * **Explicitly measure and report `probe_overhead_ms = ModeB_ms - ModeA_ms`**!
3. **1-Card Smoke + Parity → 8-Card Replaceable Slot Handoff**:
   - Run a short `< 60s` 1-card smoke & numerical parity check via `task-submit --device auto --device-num 1 --max-time 120` (on real 1017 weights; NO fake zero-weight benchmarks!).
   - Write an atomic 8-card candidate script `< 120s` total runtime (runs Mode A → Mode B cleanly within the 150s slot budget!) and save `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/track1-engine/candidate_v0.env` (same format as `slots/active_candidate.env`).
   - Do NOT submit competing 8-card jobs directly — the coordinator's 5-min staggered slot feeder holds 880 8-card slots and swaps in your `candidate_v0.env` atomically! (Only 1-card `< 60s` smoke tests may be submitted directly by you.)
4. **Anti-Defensive Discipline**:
   - If one sub-stage (e.g., Draft K=7 or Device Engram) hits a bug, isolate and fix that specific component — NEVER regress to EP8, K=5, or Simpler 909-task orchestration.
   - Maintain `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/track1-engine/STATUS.md` with build status, 1c parity/timing, probe overhead, and exact blockers. Output `TRACK1_M1_READY` in this pane once `candidate_v0.env` is built and 1c-verified.
