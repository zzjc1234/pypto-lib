# Track 1 Next Milestone — Full 40L K=7 (S=8) Pure TP8 Host Packet Binder & First 8-Card Run (`Sol xhigh`, `w4:p4X`)

Outstanding progress! Sharded Device Engram 1c (8 owners, >4 GiB, 202,752B bit-exact), K7 Prepare 1c (pos 16385, 384 4-gram IDs bit-exact), and duplicate-free 40L Mode A (2 outer `SYS_CNT`) are all GREEN.

Now all building blocks are ready in the unified skeleton (`/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/csrc/`):
- **Track 0 (`w4:p4Z`)** built `./build.sh all test-cpu` (90 real 1017 tensors + 8 Engram slabs verified) and is NOW building `csrc/runtime/draft_binder.{hpp,cpp}` (3L Draft + LM Head + K=7 tail buffers) + cleaning up Mode A `SYS_CNT`.
- **Track 2 (`w4:p4V`)** froze `csrc/comm/` (`10 KB push_wt_st_dev_tag_14` = `1.739 µs/hop`, `80 KB pull_striped_64` = `3.282 µs/hop`, fused `ReduceScatter -> HC640 -> AllGather`, Mode A/B 1c 96-role bit-exact, `11,628 B` AIV).
- **Track 3 (`w4:p4W`)** delivered `csrc/ascend_kernels/{moe,mla,draft,select}/` (`mk2_tp8_s8` AIV `10,104 B`, `mk1_mla_s8`, `draft_lm_k7`, `indexer_s8_b1`).

## Your Exclusive Ownership Now (ZERO Overlap with Track 0/2/3)
Work directly inside the unified skeleton (`csrc/runtime/` + `benchmarks/e2e_k7_tp8_8c.cpp`):
1. **Implement the Real 1017 Steady-State Pure TP8 Target 40L Host Packet Binder**:
   - Bind all 40 Target layers (`mk1_mla_s8`, `mk2_tp8_s8`, `csrc/comm/` transport & HC, 2L sharded Device Engram, 8 Source/Indexer layers) directly from read-only mmap'd `/data/disk2/shared/DeepSeek-V4.1-Flash-1017-lowlat-tp8` + `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/wave5-tp8-e2e/packed/engram` (ZERO weight copies!).
   - Load real 16K state (`position = 16385`, `S = 8` rows, real 1017 embeddings/KV/norms — NEVER fake zero weights or reset `S=1`!).
   - Plug in Track 0's `draft_binder` once it lands (or gate Draft cleanly on a single call hook so Target 40L can pass 1c smoke immediately and attach Draft in 3 lines!).
2. **1-Card Smoke → First Real 8-Card `K=7 (S=8)` Pure ASC/C++ Run on 880**:
   - Pass `<60s` 1c smoke on 880 (`hit_count > 0, fallback == 0, finite == true, comm_fault_mask == 0`).
   - Package `<140s` 8-card runner (Mode A pure uninstrumented steady-state `ms/step` → Mode B 96-lane Perfetto Swimlane + 5-group `msprof` PMU + real per-layer active expert `U` distribution + `probe_overhead_ms = ModeB - ModeA`), and atomically drop `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/slots/auto_queue/02_track1_v0.env` so our 5-min 880 slot feeder runs it immediately!

Update `track1-engine/STATUS.md` and output `TRACK1_8C_V0_QUEUED` once `02_track1_v0.env` is live.
