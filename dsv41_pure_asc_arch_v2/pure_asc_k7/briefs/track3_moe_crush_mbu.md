# Track 3 Wave 5 — Crush Real-Silicon MoE MBU (`37.56% -> >70%`, `60.56 µs -> ≤ 32 µs` @ U=38!) (`Sol xhigh`, `w4:p4W`)

OUTSTANDING real-silicon profiling in Wave 4! You just uncovered a **`> 1.0 ms` (40-layer) monster bottleneck** on real 880 A5 silicon with real 1017 `pto-filepin` weights:
- **Verified**: `40,960` outputs parity PASS (`max_abs=0.00189`), Mode A `SYS_CNT=0`, AIV `.text = 10,308 B ≤ 12 KiB`, **`AIV I-cache miss = 0%`**, MIX sync waits only **`0.52 µs`** total!
- **THE SMOKING GUN (`60.565 µs`, MBU = ONLY `37.56%` = `1.502 TB/s` vs `4 TB/s` peak!)**:
  - `Front`: `4.94 µs`
  - **`W13 / SwiGLU`**: **`26.20 µs`** (`59.0 MB` → only `2.25 TB/s`, 56% MBU!)
  - `Compact / Shared`: `2.79 µs`
  - **`W2 / Restore`**: **`25.77 µs`** (`30.3 MB` — HALF the bytes of W13, YET SAME TIME → ONLY **`1.18 TB/s` = 29.5% MBU!!** `3.4×` slower than 4 TB/s Roofline!)
  - `msprof PipeUtilization`: `AIC MTE2 = 68.4%`, `MAC = 18.4%`, per-AIC `main_mem_read_bw = 47.6 GB/s` (`32 × 47.6 = 1.52 TB/s`).

## Your Mission NOW (4-Line Experiment Ticket Mandatory in `STATUS.md`!)
**Attack the two real silicon bottlenecks in `csrc/ascend_kernels/moe/mk2_tp8_s8.hpp` (using `U=38` same real 1017 `pto-filepin` fixture for exact apples-to-apples comparison, AND add `U=26` real 1017 Gate slice for comparison!)**:

1. **First Dissect `moe-swimlane.json` + `Memory` / `MemoryL0` / `ResourceConflictRatio` PMU (5 min max)**:
   - Measure **per-cluster (C0..C31) duration distribution** in `W13` and `W2`!
   - Confirm exact breakdown of the `37.56%` MBU loss between:
     * **(a) 32-AIC Wave Tail Imbalance**: e.g. `U=38` mapped 1-expert-per-cluster → `32 + 6` = **2 full waves** where 26/32 AICs sit idle for half the time! (Same happens at `U=20` where 12/32 AICs sit idle!)
     * **(b) `W2` `1.18 TB/s` Intra-Core MTE2 Bubble / Burst Size / Sync Drain**: Why is `W2` (`30.3 MB`) taking `25.77 µs` (`1.18 TB/s`), 2× worse BW than `W13` (`2.25 TB/s`)?! Check `llvm-objdump` of `W2` AIC & AIV loops — is MTE2 blocked waiting on `L0C→Fixpipe→UB→GM` or `MTE1` or small non-contiguous `TLOAD` stride, or only a subset of clusters working on W2?
2. **Implement the High-ROI Fixes in `csrc/ascend_kernels/moe/mk2_tp8_s8.hpp`** (borrowing `refs/DeepGEMM/csrc/jit_kernels/impls/sm100_fp8_fp4_mega_moe_inference.hpp` + `refs/DeepGEMM-Ascend` + **Rule #11 `dav-c310` inline assembly** where CCEC inserts MTE2/FIXP/MTE1 serialization bubbles!):
   - **Flat Work-Balanced 32-AIC Tile Scheduling** (split W13 & W2 across N/K tiles across all 32 AICs so `U=20..38` NEVER pay a 2-wave tail where 26 AICs sit idle!).
   - **True MTE2 Double-Buffering + Continuous Burst Loads in W2 & W13** (overlap next tile's `TLOAD` into L1 ping-pong buffer with current tile's `MTE1 → Cube → Fixpipe` so `AIC MTE2` climbs from `68% → >88%` and `W2` climbs from `1.18 TB/s → >2.8 TB/s`!).
   - **Overlap `Front` (`4.94 µs`) / `Compact+Shared` (`2.79 µs`)** with Routed W13/W2 where legal!
   - **Hard Invariants**: Keep 100% real-1017 parity (`abs_err` within frozen tolerance, `fallback=0, fault=0`), Mode A `SYS_CNT=0`, and AIV hot `.text ≤ 12,288 B` (`0%` I-cache miss!).
3. **Target on 880 Card 0 (`U=38` same real 1017 fixture)**:
   - Crush Mode A from **`60.56 µs` → `≤ 34 µs`** (`W2`: `25.77 → ≤ 11 µs`, `W13`: `26.20 → ≤ 17 µs`, effective HBM read MBU **`37.56% → ≥ 67%`** — saving **`> 1.0 ms` across 40 layers**!)
   - Report Mode A, Mode B, `probe_overhead_us`, 96-lane Swimlane stage spans, `msprof` PMU, `hw-util` MBU%, and `llvm-objdump` evidence in `track3-moe-mla/STATUS.md`!

Output `TRACK3_MOE_MBU_CRUSHED` once 880 silicon verifies the gain!
