# Track 0 Next Milestone — `pto-filepin` RAM-Backed Weights + Fast 16-Thread `K320/N256 -> K288/N160` W2 Compact Loader (`Sol xhigh`, `w4:p4Z`)

Fantastic work on `draft_binder` and `check-device` (`./build.sh all test-cpu check-device` 100% GREEN, Mode A 0 profiling `SYS_CNT`, MoE `10,104 B`, HC `11,768 B`, 880 1c Draft K=7 PASS in 40s)!

We just unlocked **`/usr/local/bin/pto-filepin`** on 880! Look at `pto-filepin list`:
- ALL `324 GiB` of `DeepSeek-V4.1-Flash-1017-lowlat-tp8` are ALREADY pinned in RAM on 880 under:
  * `/mnt/pto-cache/shared/ds41f-q8-u1023-1217b-up/routed_w13.bin` (`188G`)
  * `/mnt/pto-cache/shared/ds41f-q8-u1023-1217b-down/routed_w2.bin` (`94G`)
  * `/mnt/pto-cache/shared/ds41f-q8-u1023-1217b-rest/*.bin` (`42G`, all other 88 files!)
- Plus `287.75 GiB` is still available in `pto-filepin` (enough to also pin our `189 GiB` Engram slabs `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/wave5-tp8-e2e/packed/engram/rank-*.slab`!).

And Track 1 (`w4:p4X`) just reported the exact remaining preflight blocker for our **first 8-card `K=7 (S=8)` run**:
> *"原始 TP8 W2 的物理布局是 K320/N256，当前 MoE 叶子要求紧凑 K288/N160。"*

## Your Exclusive High-Leverage Deliverables (Unblocks 8-Card 3-Min Launch!)
1. **Verify & Wire `pto-filepin` RAM-Backed Weight Resolution in `csrc/runtime/weights_mmap.{hpp,cpp}`**:
   - First verify byte-exact match (head/mid/tail + size + SHA check on sample tensors including `routed_w13.bin`, `routed_w2.bin`, `wq_a.bin`) between `/mnt/pto-cache/shared/ds41f-q8-u1023-1217b-{up,down,rest}/` and `/data/disk2/shared/DeepSeek-V4.1-Flash-1017-lowlat-tp8/`.
   - If byte-exact, default `Weights` in `weights_mmap.cpp` to resolve files from `/mnt/pto-cache/shared/ds41f-q8-u1023-1217b-{up,down,rest}` automatically (with fallback to `/data/disk2/shared/DeepSeek-V4.1-Flash-1017-lowlat-tp8`).
   - Also pin the 8 Engram slabs (`189 GiB < 287.75 GiB`) with `pto-filepin pin dsv41-engram-slabs /data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/wave5-tp8-e2e/packed/engram/rank-*.slab /data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/wave5-tp8-e2e/packed/engram/manifest.json` (if space fits cleanly) and wire `weights_mmap` to read Engram slabs from `/mnt/pto-cache/shared/dsv41-engram-slabs/`!
2. **Implement 16-Thread Parallel Streaming `K320/N256 -> K288/N160` W2 Compact Loader + Pinned H2D Staging (`csrc/runtime/w2_compact_loader.{hpp,cpp}`)**:
   - Convert rank-local `routed_w2.bin` (`K320/N256`) on the fly in parallel (`16` CPU threads, zero extra disk files!) directly into pinned host staging (`aclrtMallocHost`) and stream async H2D (`aclrtMemcpyAsync`) into the exact compact `K288/N160` carrier layout required by `mk2_tp8_s8.hpp`!
   - Verify **bit-exact** match against Track 3's reference W2 compact carrier on real 1017 experts, AND measure real 1-rank load+convert+H2D wall time (`< 12s` target so all 8 ranks fit comfortably inside a `<145s` 880 slot!).
   - Keep `./build.sh all test-cpu check-device` (`-j16`) 100% GREEN!

Update `SKELETON_STATUS.md` and output `TRACK0_FILEPIN_W2_READY` when complete.
