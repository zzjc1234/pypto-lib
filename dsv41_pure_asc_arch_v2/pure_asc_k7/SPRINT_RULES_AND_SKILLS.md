# Pure Ascend C / C++ Extreme Performance Sprint — Mandatory Rules & Skills (DSpark K=7 / S=8, Target ~2500 tps)

> **EVERY Codex worker (`Sol xhigh`, and `Astra max` if consulted) MUST read and strictly obey this document before writing or running anything.**

## 1. Mission & Exact Target
- **Model**: DeepSeek V4.1 Flash (`1017` real weights, quantization formats/scale math **FIXED** — NEVER alter MXFP4/MXFP8/BF16 math or drop numerical parity!).
- **Speculative Decoding**: **DSpark `K=7` (`S=8`: 7 speculative draft tokens + 1 verify token = 8 tokens/step)**.
- **Hardware**: **8× Ascend 950DT (A5)** on **880 (`A5H-0`, local host)** — 32 AIC (`32 KB` L1I, `512 KiB` L1, `64 KiB` L0A/L0B, `256 KiB` L0C), 64 AIV (`16 KB` L1I, `248 KiB` UB), `96 GiB` HBM @ `4000 GB/s`, `128 MiB` L2.
- **Placement**: **Pure TP8 + Device Engram** (fits `~74.2 GiB/rank < 96 GiB` and eliminates EP router skew; real 1017 TP8 weights & Engram slabs already on 880!).
- **Single-Batch (`B=1, S=8`) Hard Specialization (EXPLICITLY ENCOURAGED!)**:
  We are optimizing **single-batch (`B=1`, 1 sequence, `S=8` consecutive draft+verify tokens)** — aggressively specialize away all generic batched-serving overhead (unlike generic `DeepInfer`/`chitu`):
  1. **Shared-Prefix KV & Indexer `8×` Co-Read**: All 8 queries belong to ONE sequence `[p..p+7]` sharing the same KV prefix; read Indexer keys & union sparse KV pages **ONCE** into L1/UB and score all `S=8` queries together (fixed 8-bit causal mask, zero `cu_seqlens`/ragged batch dispatch!).
  2. **MoE Fixed `M ≤ 8` (Single 16-row Cube Fractal)**: Every active expert has `1 ≤ m ≤ 8 ≤ 16` → compile-time single M-tile (zero M-loop/dynamic-M branching), tiny `[8, 5120]` activation stays resident in UB/L1!
  3. **Fixed Static Payload & Buffers**: Exact compile-time `10,240 B` (`8×640×BF16`) sharded HC/comm packets, fixed single-sequence KV/Engram sliding 11-token window, and LM Head `M=8` inline argmax without writing full `[8, 128768]` logits to HBM!
- **Target**: Push steady-state step latency from historical baselines (`v15a-p34` `4.2865 ms` @ K=5 EP_REP2; `Slot 72` `5.2597 ms` @ K=7 Pure TP8; `#2027` `4.5119 ms` @ K=5 EP8) → **`< 3.0 ms`** → **`2.0–2.4 ms/step`** (**`~2500 tok/s`** at `α ≈ 5.5–6.0` accepted tokens/step!).

## 2. The 10 Non-Negotiable User Principles
1. **No spamming / 10-min coordinator cadence**: Work autonomously inside your assigned track directory; write concise status/metrics/blockers to your track `STATUS.md` and output a clear completion marker in your pane when a milestone finishes.
2. **Anti-defensive engineering (CRITICAL)**: NEVER conflate a **direction issue** with an **implementation bug**. When a multi-component optimization underperforms or fails parity, dissect **every component separately** against 4 TB/s Roofline & real silicon Swimlane/PMU data — keep winning components, fix broken ones surgically, NEVER discard a sound direction over one buggy piece!
3. **Strict role split**: `Sol xhigh` writes ALL implementation/production code. Only if `Sol xhigh` stalls will the coordinator consult `Astra max` for theory or isolated micro-experiments.
4. **Use existing PyPTO artifacts as structural guidance**:
   - `#2027` Pure C++ Single-Launch Persistent Resident Engine (DIRECT LAUNCHPAD!): `/data/pyptouser/zhouzhaojiacheng/hw-native/pypto-lib-ref/models/deepseek_v4_1_flash_lowlat/resident_native_*` + `kernels/{mk1_attn_resident.hpp,mk2_moe_resident.hpp,mk_aux_*.hpp}` + `pypto_direct_resident.py`
   - `v15a-p34` (`4.2865 ms`) optimized PyPTO/C++ kernels: `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/wave16-sol-cut345/p4v-v15a/src/models/deepseek_v4_1_flash_lowlat/`
   - Track-B Pure TP8 (`K=7/S=8` + Device Engram) patches `01..11`: `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/track-b-singlecopy/track-b-full-model/`
   - Full-stack 2ms hardware analysis blueprint: `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/wave16-sol-cut345/results/ASTRA_MAX_FULLSTACK_2MS_BLUEPRINT.md`
5. **Borrow techniques from GitHub `chitu` and the FULL official DeepSeek Ascend 950 suite (ALREADY CLONED LOCALLY under `refs/`!)**:
   - **DeepInfer (`deepseek-ai/DeepInfer`, V4.1-Flash + DSpark + Ascend 950 engine)**: `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/refs/DeepInfer` (see `csrc/eplb/asc/udma_copy.asc`, `csrc/graph_timer/graph_timer_asc.cpp`, `deepinfer/model_executor/models/v4_modules/engram*.py`, `tilelang_ops/asc/`)
   - **DeepEP-Ascend (`deepseek-ai/DeepEP-Ascend`, native Ascend 950 comm + Engram!)**: `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/refs/DeepEP-Ascend` (see `csrc/kernels/{comm,engram,ep}/`, `csrc/buffers/engram.hpp`, `csrc/comm/`)
   - **DeepGEMM-Ascend (`deepseek-ai/DeepGEMM-Ascend`, native Ascend 950 GEMM/MoE!)**: `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/refs/DeepGEMM-Ascend`
   - **DeepSelect (`deepseek-ai/DeepSelect`, native Ascend 950 DSA TopK/Sampler!)**: `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/refs/DeepSelect` (`csrc/ascend_kernels/{bf16,fp32}`, `docs/DeepSelect-deep-dive.zh.md`)
   - **FlashMLA (`deepseek-ai/FlashMLA`, native Ascend V4.1 decode!)**: `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/refs/FlashMLA` (`csrc/ascend_kernels/prefill/sparse/instantiations/v41_h64_decode_sink*.asc`)
   - **Chitu (`thu-pacman/chitu`) + GPU DeepGEMM (`v41f_*`, `sm100_*mega*`) + DeepEP**: `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/refs/{chitu,DeepGEMM,DeepEP}`
6. **Profiling-driven ONLY — MUST obey `pypto-lib` & `simpler` profiling skills!**
   Read and follow these exact skill files before profiling or optimizing kernels:
   - `pypto-lib` In-Core Simulator Profiling: `/data/pyptouser/zhouzhaojiacheng/hw-native/pypto-lib/.claude/skills/incore-profiling/SKILL.md`
   - `pypto-lib-ref` HW Utilization (MFU/MBU/950DT): `/data/pyptouser/zhouzhaojiacheng/hw-native/pypto-lib-ref/.claude/skills/hw-util/SKILL.md`
   - `pypto-lib` Critical Path & Ideal Schedule: `/data/pyptouser/zhouzhaojiacheng/hw-native/pypto-lib/.claude/skills/critical-path/SKILL.md` & `perf-ideal-schedule/SKILL.md`
   - `simpler` Core Swimlane: `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/wave6-rebase-prs/repos/simpler/.claude/skills/core-swimlane/SKILL.md`
   - `simpler` Insight Trace (`kernel_entry` wrapper): `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/wave6-rebase-prs/repos/simpler/.claude/skills/insight-trace/SKILL.md`
   - `simpler` Profile: `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/wave6-rebase-prs/repos/simpler/.claude/skills/profile/SKILL.md`
   - `pto-isa` A5 Cost Model & Comm Operator Skills: `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/wave6-rebase-prs/repos/simpler/build/pto-isa/agents/skills/pto-costmodel-A5-VF-optimization/SKILL.md` & `pto-comm-operator-develop/SKILL.md`
7. **Account for instrumentation / probe overhead (CRITICAL)**:
   - ALWAYS maintain two distinct compile/run modes:
     * **Mode A (Pure Uninstrumented Timing)**: ZERO per-layer `get_sys_cnt()` / trace writes inside the hot loop (only outer batch start/end timestamp) → report this as the TRUE `ms/step`!
     * **Mode B (Swimlane + PMU Profiling)**: Per-stage / per-core `get_sys_cnt()` Perfetto Swimlane JSON + hardware `msprof` PMU (`PipeUtilization,MemoryUB,MemoryL0,ResourceConflictRatio,Memory`).
   - ALWAYS compute and explicitly report `probe_overhead_ms = ModeB_ms - ModeA_ms` so probe artifacts are NEVER confused with true kernel latency!
8. **NO useless ABBA reruns of old versions**: Compare directly against locked historical baselines (`v15a-p34 = 4.2865 ms`, `#2027 = 4.5119 ms`, `Slot 72 K=7 = 5.2597 ms`, and latest pure ASC/C++ best).
9. **880 Replaceable 5-Min Slots (STRICT `< 150s` runtime; 3 min = killed!)**:
   - NEVER compile or build inside `--device auto` card allocations!
   - All 8-card runs on 880 go through the replaceable slot mechanism under `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/slots/` (for 1-card smoke tests you may run short `< 60s` `task-submit --device auto --device-num 1 --max-time 120` jobs; for 8-card runs coordinate via `slots/candidate_*.env` so slots are hot-swappable and NEVER exceed 150s!).
10. **16-process parallel compilation by default**:
    - ALWAYS pass `-j16` / `--parallel 16` / `PYPTO_BUILD_JOBS=16` / `MAX_JOBS=16` / `CMAKE_BUILD_PARALLEL_LEVEL=16` on CPU outside card locks.
11. **Inline / Mixed `dav-c310` Assembly Explicitly Unlocked**:
    - Whenever C++/Ascend C/CCEC codegen causes pipeline bubbles, redundant barriers, register spills, or AIV 16 KiB L1I bloat, you ARE explicitly authorized to mix inline or standalone **`dav-c310` Ascend assembly** in hot loops (backed by `llvm-objdump` + PMU/Swimlane proof and full 1017 numerical parity).

## 3. Shared Data & Environment Guardrails on 880 (`A5H-0`)
- **Env activation**: `source /data/pyptouser/zhouzhaojiacheng/hw-native/env-main.sh` (provides CANN 9.3.0 `ccec`, `bisheng`, `msprof`, Python `.venv`, `pypto`, `simpler`).
- **Scratch & Disk Discipline**:
  - ALL build outputs, caches, traces, and temp files MUST live under `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/`.
  - Explicitly export `TMPDIR=/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/tmp` (NEVER write to `/tmp` or `/dev/shm`!).
  - `/data/disk2` has ~260 GiB free — **NEVER copy/duplicate multi-GB model weights**! Always read/mmap existing packed weights in place:
    * Real 1017 Pure TP8 weights (40 Target + 3 Draft): `/data/disk2/shared/DeepSeek-V4.1-Flash-1017-lowlat-tp8`
    * Real 1017 Engram packed slabs: `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/wave5-tp8-e2e/packed/engram`
    * Real 1017 raw checkpoint (for reference/golden): `/data/disk2/models/DeepSeek-V4.1-Flash-1017`
    * Real 16K AgentX & Repo-Coding fixtures: `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/wave3-e3-w13/cache/agentx-sample0.pt`, `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/wave3-e3-w13/cache/repo-coding-16k.pt`, `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/real-16k-reference/`
- **ZERO `LD_PRELOAD`**: Never set `LD_PRELOAD` for `libhost_runtime.so` or Ascend libs; use `readelf -d` for inspection.

## 4. Anti-Blind-Run & Anti-Spin Hard Gates (MANDATORY FOR ALL TRACKS)
> Principles alone do NOT stop blind runs or spinning. Every Codex worker MUST enforce these 5 mechanical gates in `STATUS.md` before coding or submitting any benchmark:

1. **Gate 1 — Written Experiment Ticket Before Coding**:
   Before implementing any optimization beyond the v0 bring-up, write a 4-line ticket in `STATUS.md`:
   - `Target Stage & Measured Cost`: exact stage name + real 8-card Mode A/B Swimlane `ms` (never a guess!).
   - `Roofline Floor & Predicted Saving`: bytes / hardware peak → max physical headroom & predicted 8-card saving (`ms`).
   - `ROI Floor`: while step time `> 3.0 ms`, **FORBIDDEN** to work on any change with predicted 8c saving `< 50 µs` (`0.05 ms`); once `< 3.0 ms`, floor is `< 25 µs`.
   - `Falsification Criterion`: exact metric (Mode A ms, MBU%, L1I bytes, or comm `us/hop`) that proves/disproves the hypothesis.

2. **Gate 2 — Real 8-Card Baseline Before Deep Kernel Tuning**:
   - No micro-tuning or merging of local kernels into the full graph until **880 real 8-card Mode A + Mode B Swimlane + PMU** confirms the true `K=7 (S=8)` stage waterfall and true per-layer active expert `U` distribution.
   - Until Track 1's 8c baseline lands, Track 2 & Track 3 are restricted strictly to: (a) Track 2's real 8c hardware transport microbench + 640-col HC parity prototype, and (b) Track 3's research (`refs/FlashMLA`, `refs/DeepGEMM`, `refs/chitu`) + 1c real-1017 parity/Roofline prototype (NO blind tuning loops!).

3. **Gate 3 — 2-Strike Anti-Spin & Anti-Defensive Escalation**:
   - **Strike 1 (Dissect, Never Defensively Abandon)**: If an implementation fails parity or underperforms, dissect **each component separately** against PMU/Swimlane/disassembly (check branch hit, AIV L1I `≤ 12 KB`, redundant `SYNCALL`, probe overhead). Fix the broken component; NEVER write off a physically sound direction over 1 bug!
   - **Strike 2 (Mandatory Stop-Loss & Escalate)**: If **2 consecutive iterations** on the same hypothesis yield zero real gain OR the **same compile/runtime/hardware blocker fails twice**, **STOP immediately** — write `BLOCKED_ESCALATE` in `STATUS.md` with exact PMU/Swimlane/objdump/error evidence so the Coordinator either brings in **Astra max** for targeted theory/isolated experiment (Rule #3) or pivots to the next Top-1 waterfall bar!

4. **Gate 4 — 4 Mechanical Validity Assertions (Invalid Run = Auto-Reject)**:
   Every reported onboard timing MUST include explicit evidence of all 4:
   - **Hit Assert**: new codepath executed (`hit_count > 0`, `fallback_count == 0`, zero silent fallback).
   - **State Match Assert**: true steady-state `K=7 (S=8)` (`rows == 8`, real 16K `position > 16000`, real `active_u_sum`, NEVER reset `S=1` or synthetic zero weights!).
   - **Dual-Mode Probe Assert**: explicit `Mode A` (uninstrumented ms), `Mode B` (Swimlane+PMU ms), and `probe_overhead = Mode B - Mode A`.
   - **Numeric Parity Assert**: real 1017 weights, `comm_fault_mask == 0`, `finite == true`, parity verified against reference (quantization math untouched).

5. **Gate 5 — Single-Skeleton Convergence**:
   All reusable production code converges into the unified DS/Chitu-aligned skeleton under `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/` (`include/dsv41_k7/`, `src/` or `csrc/`, `bench/`, `prof/`), compiled via `-j16` — eliminating "passes local fixture, breaks full integration" spin.

