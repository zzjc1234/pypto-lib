# Track 2 Brief — 8-Card Hardware Comm Microbench + 640-Col Sharded HC (`Sol xhigh`, `w4:p4V`)

## Role & Ownership
You own the **Collective Communication & Hyper-Connection (HC) Breakthrough** for the **Pure Ascend C / C++ Extreme Performance Sprint** (`DSpark K=7 / S=8`, Pure TP8, 8× Ascend 950DT on 880, Target `≤ 2.4 ms/step` ≈ `2500 tps`).
With 86 collective hops (40×H0 + 40×H1 + 6×Draft) + 80× HC projections per step, cutting comm+HC from `~1.4 ms` down to `< 0.45 ms` is mandatory to reach `2500 tps`.

## Mandatory Pre-Reading (DO THIS FIRST!)
1. Read `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/SPRINT_RULES_AND_SKILLS.md` — **strictly obey ALL 10 user rules and ALL profiling skills**.
2. Read the comm & profiling skills:
   - `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/wave6-rebase-prs/repos/simpler/build/pto-isa/agents/skills/pto-comm-operator-develop/SKILL.md`
   - `/data/pyptouser/zhouzhaojiacheng/hw-native/pypto-lib-ref/.claude/skills/hw-util/SKILL.md`
3. Study the reference codebases (ALREADY CLONED LOCALLY!):
   - DeepEP low-latency barrier-free kernels: `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/refs/DeepEP`
   - Chitu Ascend/TP8 low-latency AllReduce/ReduceScatter: `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/refs/chitu`
   - `#2027` resident Mesh & HC: `/data/pyptouser/zhouzhaojiacheng/hw-native/pypto-lib-ref/models/deepseek_v4_1_flash_lowlat/resident_native_{mesh_send,mesh_post,mesh_ub,hc}.hpp`
   - Blueprint §640-Col Sharded HC & HW Comm: `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/wave16-sol-cut345/results/ASTRA_MAX_FULLSTACK_2MS_BLUEPRINT.md`

## Your Workspace
- `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/track2-comm-hc/`
- Export `TMPDIR=/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/tmp` (ZERO `/tmp` writes!).
- ALWAYS compile with **16 parallel jobs (`-j16`)** on CPU outside card locks!

## Milestone 1 (FASTEST — Target Ready in ~10–15 min for the FIRST 880 8c Replaceable Slot!)
Build a standalone pure Ascend C / C++ 8-card microbenchmark **`comm_microbench_a5`** (runs in `< 25s` total on 880 8 cards, zero fake shortcuts, real 8-rank symmetric HCCS IPC windows!) that benchmarks ALL real A5 950DT transports on exact **`S=8`** payloads (`10 KB = 8×640×BF16` sharded HC, `20 KB`, `80 KB = 8×5120×BF16` full hidden, `160 KB`), measuring BOTH **Mode A (uninstrumented steady-state `us/hop`, 200+ iterations)** AND **Mode B (per-core `get_sys_cnt()` Perfetto Swimlane JSON + `msprof` PMU, explicitly reporting `probe_overhead_us = ModeB - ModeA`)**:
1. **Direct HCCS `TSTORE` Push**: 14 AIVs (`#2027` baseline) vs 28/56 AIVs striped, with/without L2 bypass (`WT_SHARE` / `dcci` vs `__builtin_cce_st_dev`) and DeepEP-style tag-only signaling!
2. **Direct HCCS Pull**: Ring-ordered peer pull (`#2027` `d8c08077`) vs all-64-AIV striped pull (0 AIC occupancy!).
3. **True Hardware SDMA Async**: Check actual A5 950DT `pto-isa` / CANN 9.3.0 SDMA intrinsics/API (verify via disassembly/objdump that it issues REAL SDMA descriptors, NOT the synchronous MTE fallback in `TPutAsync.hpp`!).
4. **Hardware CCU (pre-armed) & URMA**: Probe real CANN 9.3.0 / `simpler` A5 CCU & URMA symbols/capabilities on 880; benchmark real pre-armed steady-state latency if supported, or report exact hardware/SDK symbol evidence if blocked.
5. **Concurrent AIC Cube Overlap Interference Test**: Run an AIC Cube GEMM concurrently with the top 2 comm transports and report **both** comm latency AND AIC Cube slowdown (`%`)!
- Package a `< 30s` 8-card runner and write `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/track2-comm-hc/candidate_comm_bench.env` (same format as `slots/active_candidate.env`), update `STATUS.md`, and print `TRACK2_COMM_READY`! (Coordinator will hot-swap it into the next 5-min 880 slot immediately; do NOT submit 8-card jobs yourself — only `< 30s` 1-card smoke if needed.)

## Milestone 2 (Immediately After `comm_microbench_a5` Compiles)
Implement clean, drop-in pure Ascend C / C++ **640-Col Sharded HC Ownership** (`hc_sharded_640.hpp`, `8 × 640` cols of 5120: ReduceScatter/AllGather `8×640` instead of `8×5120`, cutting S=8 per-rank TX `>3.2×`, cutting 8× duplicate HC compute to 1×, preserving `C0–27` `prime_qakv` L1 residency!):
- Verify exact numerical parity against replicated 5120-col HC on real 1017 HC weights (`hc_attn_*`, `hc_ffn_*`) on CPU + 1c 880 smoke!
- Update `STATUS.md` and print `TRACK2_HC640_READY` once verified and ready to integrate into Track 1's `track1-engine/`.
