# Track 4 Next Milestone — Reuse Track 1's Verified 16K `pos=16384` KV (`34.95 MB`) + Real 1017 `pto-filepin` Weights for 880 1c Silicon Parity, PMU & `dav-c310` Asm on FlashMLA + Indexer! (`Sol xhigh`, `w4:p51`)

Good discipline rejecting the old 6-row `0xa5a5` snapshot! Now you HAVE a **100% real 16K `S=8` committed KV + real 1017 weight input** right next door:
- **Track 1 (`track1-engine/`) JUST PASSED 880 1c restoring real 16K `position = 16384` committed KV (`34,954,016 bytes` BIT-EXACT!) + real `S=8` Prepare/Engram inputs!**
- **ALL real 1017 TP8 Attention & Indexer weights (`wq_a.bin`, `wq_b.bin`, `wo_a.bin`, `wo_b.bin`, `c1a_compressor_*`, `c2a_compressor_*`, norms) are RAM-pinned in `/mnt/pto-cache/shared/ds41f-q8-u1023-1217b-rest/`!**

## Your Mission NOW (Real 1017 1c 880 Silicon Proof & Optimization — ZERO Fake Inputs!)
1. **Reuse Track 1's verified 16K `pos=16384` KV restore** (read-only from `track1-engine/`) and project the real `S=8` hidden states through real 1017 `wq_a / wq_b / c2a / c1a` weights to produce **100% genuine `B=1, S=8` packed Q + provisional keys** matching real 16K committed KV (`position = 16384`)!
2. **Run Real 880 1c Silicon Parity + Mode A/B + 5-Group `msprof` PMU + `hw-util` MBU/MFU (`task-submit --device auto --device-num 1 --max-time 120`)** on:
   - **`csrc/ascend_kernels/mla/mk1_mla_s8.hpp`** (measure `gather+attend` vs `O_A + O_B` separately in Mode B Swimlane + `msprof` PMU + `probe_overhead_us`!)
   - **`csrc/ascend_kernels/select/indexer_s8_b1.hpp`** (16K `pos=16384` `B=1, S=8` 8× shared-prefix co-read + BF16 radix Top512!)
3. **Profile-Driven Optimization (Write 4-Line Experiment Ticket in `track4-mla-idx/STATUS.md` First!)**:
   - Attack the exact real silicon bottleneck shown by PMU/Swimlane (`gather+attend` AIV scalar/random-read stall using `refs/FlashMLA/csrc/ascend_kernels/prefill/sparse/instantiations/v41_h64_decode_sink*.asc` + `M=8` shared-KV reuse; `O_A→O_B` MTE2 BW using `refs/DeepGEMM/csrc/experimental/v41f_wv_o_proj.hpp`; `indexer_s8_b1` using `refs/DeepSelect/csrc/ascend_kernels/bf16/` + **Rule #11 `dav-c310` inline asm**!).
   - Keep AIV hot `.text ≤ 12,288 B` and re-verify 100% real-1017 parity + Mode A/B speedup on 880 1c!

Update `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/track4-mla-idx/STATUS.md` and output `TRACK4_MLA_IDX_SILICON_DONE` when verified!
