# Track 1 FINAL LAUNCH MILESTONE — Wire W13 + Complete 8-Rank `e2e_k7_tp8_8c` & Launch `02_track1_v0.env` on 880! (`Sol xhigh`, `w4:p4X`)

Huge milestone passed: 16K `position = 16384` restored **34,954,016 bytes BIT-EXACT** on 880 1c, Prepare/Engram matched all 384 IDs + 202,752 B, and `w2_compact_loader` loaded all 40L = 15,360 real 1017 experts from `pto-filepin` RAM with 0 fallback!

Now clear the **FINAL blocker (`return 3` gate)** and get our **FIRST REAL 8-CARD `K=7 (S=8)` PURE TP8 + DEVICE ENGRAM END-TO-END RESULT ON 880**:
1. **Replace the `dsv41_k7_missing_bindings()` `return 3` stub** in `csrc/runtime/engine_host.cpp` and `benchmarks/e2e_k7_tp8_8c.cpp` with the real 8-rank multi-process / multi-device host launcher:
   - Load all 40L Target weights (`routed_w13` via Track 0's `csrc/runtime/w13_loader.hpp` — Track 0 is writing it right now! — plus `w2_compact_loader`, `wq_a/b`, `wo_a/b`, norms, HC, shared experts) + 2L sharded Device Engram + 3L Draft + LM Head (`csrc/runtime/draft_binder.hpp`) across all 8 ranks in parallel from RAM-pinned `/mnt/pto-cache/shared/` (`pto-filepin`, ZERO disk cold reads!).
   - Restore real 16K `position = 16384` committed KV (`34.95 MB`) + real `S=8` proposals across all 8 ranks, initialize symmetric 8-card HCCS IPC windows (`csrc/runtime/ipc_mesh.hpp`), and launch `DsparkK7Persistent<<<32>>>`!
   - **Important**: For `v0`, wire whichever HC/comm path passes 1c parity cleanly first (Track 2's `v3` fused HC640 is already down to `20.31 µs` 1c and `10,672 B` AIV, or `pull_striped_64` `3.28 µs` — zero stalling!).
2. **Strict `< 145s` 8-Card Slot Execution (`02_track1_v0.env`)**:
   - Inside ONE 8-card slot: Parallel RAM-pinned H2D upload → Warmup + Parity assert (`comm_fault_mask == 0, finite == true, hit_count > 0, fallback == 0`) → **Mode A pure uninstrumented steady-state (`≥ 10–20` steps, `ms/step` & `tok/s`)** → **Mode B 96-lane Perfetto Swimlane + `PipeUtilization` PMU + per-layer active expert `U` + `probe_overhead_ms = ModeB - ModeA`** (put any extra 4 PMU groups into `02b_track1_v0_pmu.env` so `02_track1_v0.env` finishes cleanly in `< 110s` with `exit=0`!).
3. Pass 1c full-graph smoke → atomically drop `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/slots/auto_queue/02_track1_v0.env`!

Update `track1-engine/STATUS.md` and output `TRACK1_8C_V0_QUEUED` immediately once live!
