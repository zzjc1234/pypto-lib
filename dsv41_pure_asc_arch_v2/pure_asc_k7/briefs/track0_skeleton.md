# Track 0 Brief — Unified Single-Batch (`B=1, S=8`) Pure Ascend C / C++ Project Skeleton Architect (`Sol xhigh`, `K7-T0-Skeleton`)

## Role & Ownership
You own creating and compiling the **REAL, UNIFIED, PRODUCTION-GRADE C++/Ascend C PROJECT SKELETON** for **DeepSeek V4.1 Flash (`1017` real weights, Pure TP8 + Device Engram, Single-Batch `B=1, DSpark K=7 / S=8`, 8× Ascend 950DT, Target `≤ 2.4 ms / ~2500 tps`)** directly under:
- `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/`

Until now, Track 1 (`track1-engine/`), Track 2 (`track2-comm-hc/`), and Track 3 (`track3-moe-mla/`) built working components in 3 separate track folders. Your job is to **establish the single canonical DS/Chitu-grade codebase skeleton (`csrc/`, `include/dsv41_k7/`, `benchmarks/`, `tests/`, `prof/`, `build.sh`, `Makefile`)** that compiles end-to-end with **`-j16`**, enforces **Single-Batch (`B=1, S=8`) specializations**, and cleanly integrates all verified Track 1/2/3 deliverables WITHOUT disrupting their active scratch directories!

## Mandatory Pre-Reading (DO THIS FIRST!)
1. Read `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/SPRINT_RULES_AND_SKILLS.md` (ALL 11 rules incl. Single-Batch `B=1, S=8` specialization, inline `dav-c310` asm unlocked, 5 anti-blind-run/anti-spin gates, Mode A/B separation, `-j16` build, ZERO `/tmp`, ZERO `LD_PRELOAD`) and `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/ARCHITECTURE.md`.
2. Inspect the official DeepSeek Ascend 950 & Chitu repo layouts already cloned in `refs/`:
   - `refs/DeepInfer/{build.sh,csrc/graph_timer/graph_timer_asc.cpp,csrc/asc_utils.cpp,csrc/eplb/asc/udma_copy.asc}`
   - `refs/DeepEP-Ascend/{CMakeLists.txt,build.sh,csrc/{buffers,comm,kernels}}`
   - `refs/DeepGEMM-Ascend/{build.sh,csrc/}`
   - `refs/DeepSelect/csrc/ascend_kernels/` & `refs/FlashMLA/csrc/ascend_kernels/` & `refs/chitu/`
3. Inspect what Track 1/2/3 have ALREADY verified (READ-ONLY — do NOT break or mutate `track1-engine/`, `track2-comm-hc/`, `track3-moe-mla/` while those panes run!):
   - Track 1 (`track1-engine/`): verified 1c 1017 Device Engram (`14.5 µs` bit-exact), `tp8_weights.py` (83.5MB TP8 audit), `check_markov_k7` (536B ABI), `#2027` `libresident_{host,device}.so` link flags.
   - Track 2 (`track2-comm-hc/`): 8-card verified winners (`push_wt_st_dev_tag_14` = `1.739 µs/hop` @ 10KB with `0.64%` Cube slowdown; `pull_striped_64` = `3.282 µs/hop` @ 80KB) + 80-layer bit-exact `hc_sharded_640.hpp`.
   - Track 3 (`track3-moe-mla/`): verified `mk2_tp8_s8.hpp` (AIV `.text = 10,120 B ≤ 12 KiB`!), `mk1_mla_s8.hpp` (144 real KV chunks verified), `kv_run_plan.hpp`, `csrc/ascend_kernels/draft/draft_lm_k7.hpp`, `include/dsv41_k7/draft_if.hpp`.

## Concrete Deliverables (Target Compiling Cleanly via `make -j16` in ~10–15 min!)
1. **Finalize Clean Cross-Module Contracts (`include/dsv41_k7/*.hpp`)**:
   - Fix `config.hpp` (`kTargetTopK = 6`, `kDraftTopK = 3`, `kRouterPadWidth = 8`, `kBatchSize = 1`, `kStepRows = 8`, `kShardedHcBytes = 10240`, `kAivHotTextLimit = 12288`).
   - Finalize `abi.hpp`, `prof_trace.hpp` (Mode A compiles to ZERO `SYS_CNT` instructions; Mode B 96-lane ringbuffer + `graph_timer_a5` host wrapper), `comm_if.hpp`, `moe_if.hpp`, `attn_if.hpp`, `engram_if.hpp`, `draft_if.hpp`, `select_if.hpp` — explicitly encoding **Single-Batch (`B=1, S=8`)** compile-time invariants (shared KV prefix, single M-fractal MoE `1≤m≤8≤16`, static 10,240B comm/HC packets, 11-token sliding 4-gram Engram, zero ragged batch overhead).
2. **Real, Buildable Unified C++/Ascend C Skeleton (`csrc/`, `benchmarks/`, `tests/`, `prof/`, `build.sh`, `Makefile`)**:
   - `csrc/runtime/`:
     * `weights_mmap.hpp` / `.cpp`: read-only zero-copy mmap loader for `/data/disk2/shared/DeepSeek-V4.1-Flash-1017-lowlat-tp8` + `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/wave5-tp8-e2e/packed/engram` (verifies manifest shapes/bytes, NEVER copies multi-GB weights!).
     * `ipc_mesh.hpp` / `.cpp`: 8-card symmetric HCCS IPC window setup & rank barrier.
     * `engine_device.cpp` & `engine_host.cpp`: clean **single-launch persistent `B=1, S=8` 40L Target + 2L Device Engram + 3L Draft + K=7 Markov + LM Head** skeleton driver (`DsparkK7Persistent<<<32>>>`) calling the modular headers (`csrc/comm/`, `csrc/ascend_kernels/{mla,moe,engram,draft,select}/`) with **dual build targets**: `libdsv41_k7_modeA.so` (verified zero `SYS_CNT` via `llvm-objdump`) and `libdsv41_k7_modeB.so` (96-lane Swimlane + `msprof` PMU)!
   - `csrc/comm/`: wire Track 2's verified `push_wt_st_dev_tag_14` + `pull_striped_64` + `hc_sharded_640` behind `comm_if.hpp`.
   - `csrc/ascend_kernels/{mla,moe,engram,draft,select}/`: cleanly house/wire Track 3's `mk2_tp8_s8.hpp`, `mk1_mla_s8.hpp`, `draft_lm_k7.hpp` and Track 1's `engram_device_s8.hpp` + single-batch `B=1, S=8` shared-prefix Indexer/TopK (`select/`).
   - `prof/`: unified `export_swimlane.py` (96-lane Perfetto JSON + ms waterfall + `probe_overhead = ModeB - ModeA` + `hw-util` MFU/MBU summary) + `run_dual_mode.sh` (strict `<145s` Mode A → Mode B → PMU harness).
   - `tests/` & `benchmarks/`: unified CPU ABI/parity check (`make -j16 test-cpu`) and single `<145s` 8c benchmark entrypoint (`benchmarks/e2e_k7_tp8_8c`).
   - Top-level `Makefile` + `build.sh`: **`-j16` default**, `TMPDIR=/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/tmp`, verifies:
     * `make -j16 all` builds host + Mode A device + Mode B device cleanly with 0 errors!
     * `llvm-objdump` check confirms Mode A hot device text has **0 `SYS_CNT`** and MoE AIV hot `.text ≤ 12,288 B`!
     * `make -j16 test-cpu` passes all ABI + 1017 weight-binding sanity checks!
3. **Status & Handoff**:
   - Write concise status & exact tree/build/verification evidence in `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/SKELETON_STATUS.md`.
   - Do NOT submit 8-card jobs directly (8-card slots belong to coordinator's `slots/auto_queue/`).
   - Output `TRACK0_SKELETON_READY` in this pane once `make -j16 all` and `make -j16 test-cpu` are GREEN!
