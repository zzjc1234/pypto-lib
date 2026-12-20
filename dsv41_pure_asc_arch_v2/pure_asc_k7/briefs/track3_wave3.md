# Track 3 Wave 3 — Unblock Full-Graph Draft Link + Single-Batch (`B=1, S=8`) Shared-Prefix Indexer/TopK (`Sol xhigh`, `w4:p4W`)

Awesome results in Wave 2:
- MoE AIV reachable `.text` shrunk `18,720 B -> 10,312 B` (Mode A `10,120 B`, zero `SYS_CNT`, 38 real 1017 experts bit-exact!).
- 4-Slot LM Head linked (Mode A/B), 536B Markov ABI matched, 3L Draft 125.3 MB weights & 80,800 CPU logits bit-exact!

While Track 0 (`w4:p4Z`) assembles the unified `csrc/` skeleton and Track 1 (`w4:p4X`) finishes the 40L Target 8-card bring-up, execute these **two high-ROI, zero-fake-fixture deliverables** (exploiting **Single-Batch `B=1, S=8`** specialization in `SPRINT_RULES_AND_SKILLS.md`):

1. **Unblock Clean Full-Graph Link for Track 0 & Track 1**:
   - Complete the native Pure TP8 3-layer Draft stage binding in `csrc/ascend_kernels/draft/` (`draft_lm_k7.hpp` / `lm_head_k7.hpp`) and eliminate the duplicate symbol in the standalone control link so Track 0 (`K7-T0-Skeleton`) and Track 1 (`track1-engine`) link Target + Draft + LM Head + Accept with **zero** symbol collisions (`make -j16`).
2. **Single-Batch (`B=1, S=8`) Shared-Prefix Lightning Indexer & DSA TopK (`csrc/ascend_kernels/select/indexer_s8_b1.hpp`)**:
   - Borrow directly from **`refs/DeepSelect/csrc/ascend_kernels/{bf16,fp32}`** (`docs/DeepSelect-deep-dive.zh.md`), **`refs/FlashMLA/csrc/ascend_kernels/prefill/sparse/instantiations/v41_h64_decode_sink*.asc`**, and **`refs/DeepGEMM/csrc/jit_kernels/impls/sm100_sparse_mqa_logits.hpp`**.
   - Aggressively specialize for **`B=1, S=8`** (1 sequence sharing ONE 16K/128K KV prefix `[p..p+7]`): read compressed index keys **ONCE** into L1/UB and score all 8 query rows together (**`8×` HBM read reuse!**), fixed compile-time 8-bit causal mask, zero `cu_seqlens`/ragged batch indirection, and emit pre-sorted contiguous KV page runs directly matching `kv_run_plan.hpp`!
   - Verify bit-exact / reference parity against real 1017 Indexer weights (`/data/disk2/shared/DeepSeek-V4.1-Flash-1017-lowlat-tp8`, read-only mmap) on CPU (and `<60s` 1c smoke if real 16K index keys are available; keep obeying Gate 2 — no fake-fixture perf tuning!).

Update `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/track3-moe-mla/STATUS.md` and output `TRACK3_M3_READY` when complete.
