# Track 0 Next Milestone — Fast `pto-filepin` 16-Thread Target `W13` Loader + Full 8-Rank Draft Wiring (`Sol xhigh`, `w4:p4Z`)

Awesome job on `w2_compact_loader` (Track 1 already loaded all 40 layers = 15,360 real 1017 experts from `pto-filepin` RAM with 0 fallback on 880 1c!) and pinning Engram!
Note: Track 2 (`w4:p4V`) just shrank fused HC AIV `.text` from `12,328 B` down to **`10,672 B ≤ 12,288 B`**, so `check-device` is unblocked!

Track 1 (`w4:p4X`) just reported the **LAST remaining missing piece** before launching our first 8-card `K=7 (S=8)` Pure TP8 run (`02_track1_v0.env`):
> *"整图入口还缺 8 个 rank 的完整 Target/Draft 绑定，其中包括 Target W13 紧凑权重的加载路径。"*

## Your Exclusive Deliverables (ZERO File Overlap with Track 1's `e2e_k7_tp8_8c.cpp`!)
1. **Implement `csrc/runtime/w13_loader.{hpp,cpp}`**:
   - Mirror `w2_compact_loader.{hpp,cpp}`: read rank-local `routed_w13.bin` (`/mnt/pto-cache/shared/ds41f-q8-u1023-1217b-up/routed_w13.bin`) and `routed_w13_scale.bin` (`/mnt/pto-cache/shared/ds41f-q8-u1023-1217b-rest/routed_w13_scale.bin`) via **16-thread parallel CPU streaming + pinned H2D (`aclrtMallocHost` / `aclrtMemcpyAsync`)** into the exact compact layout expected by `csrc/ascend_kernels/moe/mk2_tp8_s8.hpp`!
   - Verify **bit-exact** parity against Track 3's reference W13 carrier on real 1017 boundary experts across all 8 ranks (CPU + 1c smoke `<30s`), and verify per-rank load+H2D time (`< 6s`!).
2. **Ensure `csrc/runtime/draft_binder.{hpp,cpp}` supports all 8 ranks cleanly (`rank ∈ [0..7]`)** and re-run `./build.sh all test-cpu check-device` (`-j16`) until ALL THREE are 100% GREEN!

Update `SKELETON_STATUS.md` and output `TRACK0_W13_READY` immediately so Track 1 links it into `02_track1_v0.env`.
