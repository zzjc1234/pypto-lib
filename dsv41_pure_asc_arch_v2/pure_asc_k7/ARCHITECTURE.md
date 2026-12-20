# Pure Ascend C / C++ `DSpark K=7 (S=8)` Project Architecture & Skeleton (Aligned to `DeepInfer` / `DeepEP-Ascend` / `DeepGEMM-Ascend`)

## 1. Design Philosophy
- **One Unified C++/Ascend C Project** under `/data/disk2/shared/zhouzhaojiacheng/dsv41-scratch/pure-asc-k7/`, directly mirroring **`DeepInfer` + `DeepEP-Ascend` + `DeepGEMM-Ascend` + `FlashMLA`** `csrc/` layout (`csrc/{apis,runtime,comm,ascend_kernels,utils}` + `benchmarks/` + `tests/` + `prof/`).
- **Single-Launch Persistent Device Engine** (leveraging `#2027` `DsparkResidentDispatch<<<32>>>` + official Ascend 950 hardware idioms from `refs/DeepInfer`, `refs/DeepEP-Ascend`, `refs/DeepGEMM-Ascend`, `refs/DeepSelect`, `refs/FlashMLA`, `refs/chitu`).
- **Clean Cross-Track Contracts (`include/dsv41_k7/*.hpp` ↔ `csrc/apis/`)** so Track 1 (40L Runtime/Engine), Track 2 (8c HW Comm + 640-col Sharded HC), and Track 3 (Pure TP8 `S=8` MoE + FlashMLA + K=7 Draft/LM-Head) compile together via `make -j16` AND remain independently testable.

## 2. Final Directory Tree
```text
pure-asc-k7/
├── ARCHITECTURE.md            # Frozen layout, ABI contract, dual-mode profiling contract
├── SPRINT_RULES_AND_SKILLS.md # 11 rules (incl. dav-c310 asm) + 5 anti-blind-run/anti-spin gates + skills
├── PROGRESS.md                # Live 1-line-per-track progress & 880 silicon evidence board
├── Makefile                   # Unified 16-way (-j16) CPU build
├── include/dsv41_k7/          # Frozen cross-track ABI headers (config/abi/prof_trace/comm_if/moe_if/attn_if)
├── csrc/
│   ├── runtime/               # Track 1: 1017 read-only mmap, 8c HCCS IPC, DsparkResidentDispatch<<<32>>> 40L loop
│   ├── comm/                  # Track 2: 8c comm winner (HCCS/SDMA/UDMA from DeepEP-Ascend) + hc_sharded_640.hpp
│   └── ascend_kernels/
│       ├── mla/               # Track 3: mk1_mla_s8.hpp (refs/FlashMLA v41_h64_decode_sink*.asc + DeepGEMM v41f)
│       ├── moe/               # Track 3: mk2_tp8_s8.hpp (refs/DeepGEMM-Ascend + DeepGEMM mega_moe, L1I <= 12 KiB)
│       ├── engram/            # Track 1: engram_device_s8.hpp (refs/DeepEP-Ascend csrc/kernels/engram + DeepInfer)
│       ├── draft/             # Track 3: draft_lm_k7.hpp (3L Draft + 7-proposal Markov + 4-Slot LM Head + Accept)
│       └── select/            # DSA Indexer TopK / Sampler (refs/DeepSelect csrc/ascend_kernels)
├── benchmarks/                # Standalone <150s 880 onboard benchmarks (comm_microbench_a5 / e2e_k7_tp8_8c)
├── tests/                     # CPU + 1c real-1017 bit-exact parity tests
├── prof/                      # Perfetto Swimlane exporter, msprof PMU, hw-util MFU/MBU, probe_overhead
├── slots/                     # 880 5-min staggered replaceable 4-slot harness (run_slot.sh + auto_queue/)
├── refs/                      # Cloned GitHub refs: DeepInfer / DeepEP-Ascend / DeepGEMM-Ascend / DeepSelect / FlashMLA / DeepGEMM / DeepEP / chitu
├── briefs/                    # Per-track briefs for Sol xhigh
└── results/                   # Per-slot Mode A/B logs, Perfetto JSONs, PMU waterfalls
```

## 3. Dual-Mode Profiling Contract (`include/dsv41_k7/prof_trace.hpp`)
- **Mode A (`-DDSV41_PROFILE_MODE=0`)**: Zero per-layer `get_sys_cnt()` inside the hot loop (verified via `llvm-objdump`); outer batch wall/device span = true `ms/step` & `tok/s`.
- **Mode B (`-DDSV41_PROFILE_MODE=1`)**: Lightweight 96-lane (`32 AIC + 64 AIV`) `ProfEvent` ringbuffer → Perfetto Swimlane JSON + `msprof --aic-metrics=...` (cf. `refs/DeepInfer/csrc/graph_timer/graph_timer_asc.cpp`).
- Every 880 onboard report MUST record **`probe_overhead_ms = ModeB_ms - ModeA_ms`**.
