# Track 2 Next Milestone — Real 8-Card 880 Verification of Fused `ReduceScatter -> HC640 -> AllGather` (`Sol xhigh`, `w4:p4V`)

Awesome work on `TRACK2_CSRC_READY`: `csrc/comm/` fused `ReduceScatter -> HC640 -> AllGather` passed Mode A/B 1c 96-role bit-exact parity, 80/80 real 1017 CPU bit-exact parity, and fused AIV `.text = 11,628 B <= 12 KiB`!

Before Track 1 switches all 80 Target HC+Comm layers onto your fused path, let's get **real 8-card 880 silicon proof** of the **complete fused `ReduceScatter(8x640) -> hc_sharded_640 -> AllGather(8x640)`** operator (runs in `<45s` on our waiting 5-min 880 slot!):

1. Build a standalone `<45s` 8-card benchmark (`benchmarks/bench_fused_hc640_8c` via `make -j16`) exercising `csrc/comm/`'s production fused path across **real 1017 HC weights (`attn` + `ffn`, multi-layer & double-generation bank-credit reuse)** on **all 8× A5 ranks (`S=8, 10,240 B/rank`)**:
   - **Parity Assert**: All 8 ranks bit-exact vs 1017 CPU reference (`comm_fault_mask == 0, finite == true, hit_count > 0, fallback == 0`).
   - **Dual-Mode Timing**: Mode A (uninstrumented steady-state `us/layer`, 256 iterations, BOTH standalone AND with concurrent AIC Cube GEMM overlap measuring Cube slowdown `%`!) + Mode B (96-lane Perfetto Swimlane + `msprof` PMU + `probe_overhead_us = ModeB - ModeA`).
   - **4-Line Experiment Ticket** in `STATUS.md`: compare measured `80 × fused_hc640_us` directly against old 80-layer replicated HC + H0/H1 baseline (`~1.2–1.4 ms`)!
2. Once 1c smoke passes, atomically drop `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/slots/auto_queue/03_track2_hc640_8c.env` (`MAX_RUN_SEC="90"`) so our 5-min 880 slot feeder runs it immediately on 8 cards!

Update `track2-comm-hc/STATUS.md` and output `TRACK2_HC640_8C_DONE` after inspecting the 8-card slot results.
