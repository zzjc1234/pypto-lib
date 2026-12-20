# DeepSeek V4.1 Flash (K=7, S=8, Pure TP8) on 8× Ascend 950DT — `arch_v2` Review Bundle

## Current Real 8-Card Silicon Baseline (2026-12-20, real 1017 MXFP4/MXFP8/BF16 weights, AgentX 16K)
- **Target**: `< 2.40 ms/step` (~2,500 tps), joint closed budget `2,387 µs` (`M≤710, H≤552, E≤795, D≤280, G≤50`).
- **Current `main v18` (`37be767`, `Slot 530`)**: **`4.2913 ms`** (40/40 byte-exact receipts, 8-rank 6-step `ΣU delta = 0`, `AIC MAC=12.35%, MTE2=38.76%, Imiss=8.22%`, `AIV Vec=8.24%, Scalar=27.12%, Imiss=10.48%`).
- **Latest `Slot 531` (`V1 Gather` cross-layer MLA, not yet merged)**: **`4.2738 ms`** (`-72.6 µs` vs `v17`, `plain 38L MLA Core 837 → 620 µs = -217 µs`; held on deterministic 8-surface merge `ΣU` trajectory pending attribution).
- **Hardware (Ascend 950DT 9582, 1 chip = 1 rank)**: 32 AIC / 64 AIV (1:2 per cluster), 4.0 TB/s HBM, L1 512 KiB/cluster, L0A/B 64 KiB, L0C 256 KiB, UB 248 KiB/AIV, 6 concurrent OOO queues (`MTE2 || MTE1 || M || FIX || V || MTE3`).

## What to Read First
1. `arch_v2/PIPELINE_ABSTRACTION_RFC.md` — Unified full-graph zero-overhead C++20 pipeline contract by Astra max.
2. `arch_v2/include/flow.hpp`, `arch_v2/include/decode.hpp`, `arch_v2/include/wire.hpp`, `arch_v2/check_proto.cpp` — Compilable C++20 prototype (verified `g++ -std=c++20 -O2`: `PASS Source 54/74, Plain 51/69, Tail 19/19`, zero dispatch calls/jumps in `-O2` asm).
3. `docs/FORMAL_ARCH_ROOFLINE_COMPARISON.md` — Closed 8-rank Roofline & non-overlapping 4,534.7 µs breakdown.
4. `docs/ASTRA_H1_MLA_2STRIKE.md`, `docs/T8_V16_MOE_DIAG.md` — Latest 8-card MLA & MoE U=954 silicon diagnostics.
5. `pure_asc_k7/` — Complete clean source tree of `main v18` (`37be767`).
6. `patches/` — Bleeding-edge `agy_hc_comm_v1.diff` (+ `target_router_fast.hpp`) and `slot531_astra_v1_gather.patch`.

## Key Red-Team & Acceleration Questions for Review
1. **Hidden Serialization & Structural Ceilings**: In `flow.hpp` + `decode.hpp`, what real hardware walls (`AIV Imiss 10.5%`, `AIC/AIV Scalar 27%`, dynamic `U=954` MoE expert variance, 80-hop HCCS skew, `Source 478 µs`) could still stall real 8-card execution above `3.0 ms` even after migrating to `arch_v2`?
2. **More Aggressive Hardware-Legal Overlap (`2.0–2.2 ms` headroom)**: `arch_v2` currently leaves only `13 µs` margin (`2,387` vs `2,400 µs`). What bolder cross-layer / cross-stage / persistent role-specialization or MILP/RCPSP schedule improvements (we have `SciPy 1.17.1 HiGHS milp` locally!) can push theoretical & achievable makespan toward `2.0–2.2 ms` without violating 950DT constraints or adding GM bounce?
3. **API Ergonomics & 3-Track Migration**: Is `flow.hpp` / `decode.hpp` practical for 3 parallel engineers (`MLA/Source`, `MoE`, `HC/Route`) to rewrite real CCEC kernels rapidly, or are there over-engineered parts to simplify / missing real-kernel constructs (dynamic loops, conditional empty experts, multi-slot rings)?

## Round-2 Update (2026-12-20 23:03 CST — Full Silicon Evidence + Astra Cross-Examination Added!)
- **READ FIRST FOR ROUND 2**: `arch_v2/ASTRA_VS_CARBON_VERDICT.md` (item-by-item `[CONFIRMED / PARTIAL / FALSE]` cross-examination with exact 768-lane timestamps, CCEC tests, `HiGHS` MILP results, and next-step priority list).
- **Added missing real-silicon evidence**: `silicon_data/SILICON_EVIDENCE_SUMMARY.md` (Slots 520–535 full Mode A/B/PMU & 8-rank breakdowns), `carbon531_evidence/` (`rcpsp.py`, `raw.py`, `compile.py`, `static.cpp`, `times.log`, `pair.log`, `NotAllocKeep.asm`), and real non-empty `patches/agy_hc_comm_v1r2_vs_v18.diff` + `patches/agy_hc_comm_v1_frozen.patch`.
