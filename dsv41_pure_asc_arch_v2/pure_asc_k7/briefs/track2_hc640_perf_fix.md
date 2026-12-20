# Track 2 Next Milestone — Dissect & Crush Fused HC640 Latency (`40.96 µs/layer` -> `< 8–10 µs/layer`!) (`Sol xhigh`, `w4:p4V`)

HUGE correctness milestone in Slot 018 (`results/slot_018_track2_hc640_8c_v2_20261219_230212/`):
- **ALL 8 RANKS 100% BIT-EXACT ON REAL 1017 HC WEIGHTS** (`cpu_exact=true, native_sidecar_exact=true, comm_fault_mask=0, fallback_count=0, hit_count=32768`)!
- Concurrent AIC Cube slowdown is ONLY **`0.47%`** and Mode B `probe_overhead` is only **`0.05–0.14 µs`**!

## CRITICAL ANTI-DEFENSIVE PROFILING DIAGNOSIS (Rule #2 — Direction is GOLD, Implementation has a ~34 µs Bug!)
Look at the exact physics gap in `slot_018/metrics.csv`:
- Measured `hc_us_per_layer = 40.96 µs/layer` → `80 layers × 40.96 µs = 3.28 ms` (unusable until fixed!).
- Yet YOUR OWN **Slot 007** measured `10 KB` wire transfer (`push_wt_st_dev_tag_14`) at ONLY **`1.739 µs/hop`**!
- Therefore: `ReduceScatter (1.74 µs) + HC640 compute (~2–3 µs) + AllGather (1.74 µs)` has a **physical floor of `~5–7 µs/layer`** (`80 × 6 µs = 0.48 ms`)!
- Somewhere inside `csrc/comm/` fused HC640, **`~34 µs/layer` (`6×`!) is being burned by an implementation bottleneck**!

## Your Mission (4-Line Experiment Ticket Mandatory in `STATUS.md`!)
1. **Profile First (NO Guessing!)**: Inspect `results/slot_018_track2_hc640_8c_v2_20261219_230212/{core_trace.csv,pmu/}` using `pypto-lib` & `simpler` profiling skills (`hw-util`, `incore-profiling`, `llvm-objdump`) to pinpoint the exact cycle breakdown of those `40.96 µs` (e.g., redundant `SYNCALL<Mix>` joins? serialized rank polling? slow scalar BF16/Sinkhorn/RMS loop? single-cluster C28–31 bottleneck? cacheline ping-pong / `dcci`?).
2. **Crush `hc_us_per_layer` from `40.96 µs` → `< 8–10 µs/layer` (`≥ 2.4 ms` saved across 80 layers!!)**:
   - Keep **100% 8-rank bit-exactness** against 1017 CPU reference (`cpu_exact=true, native_sidecar_exact=true`) and AIV hot `.text ≤ 12,288 B`!
   - **Rule #11 (`dav-c310` inline assembly) IS EXPLICITLY UNLOCKED** if CCEC codegen has vector/sync/scalar bubbles (record `llvm-objdump` + PMU/Swimlane + parity!).
   - Also keep the 8-card PMU tail lean so the whole 8-card slot exits `rc=0` cleanly well under `60s` (Slot 018 hit `rc=124` at 44s inside the inner timeout!).
3. Once 1c parity + speedup passes, atomically drop `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/slots/auto_queue/03_track2_hc640_8c_v3.env` (`MAX_RUN_SEC="80"`).

Update `track2-comm-hc/STATUS.md` with your 4-line Experiment Ticket + exact breakdown of the 40.96 µs -> target `<10 µs` win, and output `TRACK2_HC640_FAST_DONE` after inspecting the v3 8-card result!
