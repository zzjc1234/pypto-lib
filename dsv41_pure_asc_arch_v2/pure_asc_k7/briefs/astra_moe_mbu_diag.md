# 1-Shot Hardware-Anchored Diagnosis Brief — Why Pure TP8 `S=8` MoE (`mk2_tp8_s8`) Is Stuck at `37.6–39.5%` MBU (`60.56 / 57.64 µs`, `W2 = 1.18–1.48 TB/s`) on Real 880 A5 Silicon (`Astra max`, `w4:p4R`)

## Strict Constraints (AGENTS.md Rule #3 — OBEY OR OUTPUT WILL BE REJECTED!)
- **DO NOT edit production/business code** (read-only inspection of source/PMU/Swimlane/`.sass` only; you may run read-only python analysis scripts on existing evidence files).
- **NO pure-formula essays!** Every single claim MUST cite exact file:line, exact PMU counter, exact Swimlane timestamp, or exact `dav-c310` instruction from the real 880 silicon artifacts below.
- Write a **concise, falsifiable 1-page diagnosis & prescription** (`≤ 110` lines) to `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/track3-moe-mla/ASTRA_MOE_MBU_DIAG.md` for `Sol xhigh` (`w4:p4W`).

## Real 880 Silicon Evidence Already On Disk
- Wave 5 ROI & per-cluster dissection:
  * `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/track3-moe-mla/moe_silicon_1c/evidence/wave5-roi-decision.json`
  * `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/track3-moe-mla/moe_silicon_1c/evidence/wave5-baseline-dissection.json`
  * `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/track3-moe-mla/moe_silicon_1c/evidence/board-wave5-w2/summary.json`
  * `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/track3-moe-mla/moe_silicon_1c/evidence/wave5-w2-a.sass`
  * `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/track3-moe-mla/moe_silicon_1c/evidence/wave5-w13-a.sass`
- Production kernel source:
  * `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/csrc/ascend_kernels/moe/mk2_tp8_s8.hpp`
  * `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/csrc/ascend_kernels/moe/kernel_support/grouped_w13_adaptive.hpp`
- Official Ascend 950 / DeepGEMM refs:
  * `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/refs/DeepGEMM-Ascend/`
  * `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/refs/DeepGEMM/csrc/jit_kernels/impls/sm100_fp8_fp4_mega_moe_inference.hpp`

## Exact Code-Level & PMU Contradictions to Falsify
Measured on real 880 A5 950DT silicon (`U=38`, real 1017 weights, `90.99–94.30 MB` active bytes, `4 TB/s` peak):
- Baseline Mode A = **`60.565 µs`** (`Front 4.94 + W13 26.20 + Compact/Shared 2.79 + W2 25.77 µs`), `W2 burst` Mode A = **`57.641 µs`** (`W2 22.37 µs`, `Compact/Shared` grew `+1.67 µs` to `4.46 µs`), `W13 flat` regressed to **`80.549 µs`** (`W13 46.12 µs` from 114 AIC jobs + all 114 epilogues piled on AIV0 + 3 KiB strided reads).
- `board-wave5-w2/summary.json` whole-op PMU: **`aic_mte2_ratio = 71.5%`, `aic_scalar_ratio = 30.3%`, `aic_mac_ratio = 9.7%`, `aic_fixpipe_ratio = 3.6%`, `aiv_vec_ratio = 2.9%`, `aiv_scalar_ratio = 13.5%`, `icache_miss = 0.0%`**.

Falsify each of these specific hypotheses from the code + `.sass` + PMU, and rank the true bottlenecks by `µs/layer` recoverable:
1. **`W2` (`22.37 µs` for `33.07 MB` = `1.48 TB/s`, vs `8.27 µs` 4 TB/s floor; `mk2_tp8_s8.hpp:203-350`)**:
   - **(H1a) 76 tiny activation `TLOAD`s + 76 uncached GM scalar reads in hot loop**: `down::run` / `fetch_weight` / `issue_activation` read `ExpertIndex[slot]` and `CubeRows[slot*16]` from GM and issue 2 separate activation `TLOAD`s (`a`, `sa`) per expert (`76` TLOADs × 32 AICs) when all 48 active rows (`S=8 × top6`) total only `~8.1 KiB` (could load ONCE into L1 like `W13::load_x4` + cache expert/row metadata in registers/L1!).
   - **(H1b) 64B misalignment of `PanelBytes = 27,200 B`**: `27200 % 512 = 64`, `27200 % 128 = 64` → every odd panel starts at a 64B-misaligned GM offset! Check `.sass` + HBM burst impact of `27,200 B` + `TLoadL2Hint::NotAllocDrop` vs `27,648 B` (512B aligned) or larger multi-expert coalesced bursts.
   - **(H1c) `PIPE_FIX` / `AIV` backpressure starving `MTE2`**: `down::project` (lines 319–326) executes `wait_intra_block(PIPE_FIX, Free)` BEFORE returning to `down::run` (lines 344–348) to issue `fetch_weight`/`issue_activation` for `slot+6`! Check `.sass` & PMU: is `MTE2` starved by `wait_intra_block` / `aic_scalar = 30.3%`, OR is `MTE2` physically capped at `~1.5–2.2 TB/s` for `27 KiB` single-expert random-expert bursts?
2. **`W13` (`26.20 µs` for `59.54 MB` = `2.27 TB/s`, vs `14.88 µs` 4 TB/s floor; `grouped_w13_adaptive.hpp:110-250`)**:
   - **(H2a) `4.63–14.99 µs` AIC `join_wait` + `AIV0` `25.9 µs` tail**: `wave5-baseline-dissection.json` shows all 32 W13 AICs finish by `26.46 µs` (`C18–C31` by `16.1–18.0 µs`, `join_wait = 13.1–14.99 µs`), yet W13 doesn't close until `31.09 µs` (`+4.63 µs` after the slowest AIC) while `aiv0_work = 25.9 µs` vs `aiv1_work = 15.2–17.8 µs`. Why is AIV0 lagging 4.63 µs behind AIC (and why is `C18–C31` sitting idle for 13–15 µs)?
   - **(H2b) `W13` AIC MTE2 = `2.27 TB/s` (`57%` of 4 TB/s)**: Quantify impact of `K=192` (`27 KiB`) `TLOAD` size, single-buffered `WeightScaleL1` forcing `EVENT_ID7` full `MTE1→MTE2` drain between jobs (lines 239–240), and `Width=96` strided 3 KiB loads on the 6 tail experts.
3. **Deliverable (`ASTRA_MOE_MBU_DIAG.md`, `≤ 110` lines)**:
   - Exact quantified breakdown of where the `~35 µs` gap above `22.75 µs` HBM floor actually lives (separating: HBM/L2 burst efficiency vs MTE2 starvation/scalar stalls vs AIV0 tail/imbalance vs stage barriers).
   - **Top-2 Big-Rock Architectural / `dav-c310` Assembly Fixes** ranked by realistic `µs/layer` gain (target `57.64 → ≤ 32–36 µs`, `≥ 15–25 µs/layer` = `≥ 0.6–1.0 ms / 40L`) + exact falsifiable PMU/Swimlane predictions for `Sol xhigh` (`w4:p4W`).

Output `ASTRA_MOE_DIAG_DONE` when written.
