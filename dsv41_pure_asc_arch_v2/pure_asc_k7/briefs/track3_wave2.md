# Track 3 Wave 2 — Architecture-Invariant Fixes & K=7 Draft/LM-Head (`Sol xhigh`, `w4:p4W`)

Great discipline obeying Gate 2 (zero fake-fixture NPU runs!), wiring MoE/MLA v0 into the unified skeleton (`make -j16` PASS, Mode A zero `SYS_CNT`, 38 real 1017 experts & 144 KV chunks bit-exact), and catching the **`MoE AIV .text = 18,720 B > 16 KiB` L1I overflow**.

While Track 1 completes the full 40-layer K=7 8-card bring-up & real `S=8` Swimlane/U capture, execute these **two 100% architecture-invariant, high-ROI deliverables** (keep obeying Gate 2 — zero blind tuning on fake inputs!):

1. **Shrink `mk2_tp8_s8` AIV Hot Loop `.text` from `18,720 B` → `≤ 12,288 B` (`≤ 12 KiB`)**:
   - Split cold/error/init paths `noinline`, factor invariant loops, and use Rule #11 inline `dav-c310` assembly where helpful.
   - Prove hot-loop `.text ≤ 12 KiB` via `readelf -s` / `llvm-objdump`, keep Mode A zero `SYS_CNT`, and preserve bit-exact 38-expert real-1017 parity.
2. **Accelerate Full-Graph K=7 Bring-Up — Pure TP8 `K=7 (S=8)` 3L Draft + 4-Slot LM Head + K=7 Verify/Accept/Commit**:
   - Build cleanly in `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/track3-moe-mla/draft_lm_k7/` (aligned to `include/dsv41_k7/` and Track 1's verified 536-byte `check_markov_k7` ABI in `track1-engine/`).
   - Verify bit-exact parity against real 1017 Pure TP8 Draft + LM Head weights (`/data/disk2/shared/DeepSeek-V4.1-Flash-1017-lowlat-tp8`, mmap read-only, ZERO weight copies!) on CPU + short `<60s` 1c real-1017 smoke (`Mode A/B` + `probe_overhead`), ready for Track 1 to drop straight into the 40L persistent engine!

Update `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/track3-moe-mla/STATUS.md` and output `TRACK3_M2_READY` when complete.
