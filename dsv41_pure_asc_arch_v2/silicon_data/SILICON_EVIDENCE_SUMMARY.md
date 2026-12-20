# Real 8-Card & 1-Card Silicon Evidence Summary (Slots 520–535, 2026-12-20)

All numbers below come directly from real 8× Ascend 950DT (880 / A5H-0) runs with real 1017 MXFP4/MXFP8/BF16 weights on AgentX 16K steady-state decode (DSpark K=7, S=8, Pure TP8).

## 1. Real 8-Card Full-Graph Progression & Recent Slots
| Slot | Candidate | Base | Mode A (ms) | Delta vs Base | Mode B (ms) | Probe (µs) | AIC MAC / MTE2 / Imiss | AIV Vec / Scalar / Imiss | ΣU 6-step delta | Verdict |
|---|---|---|---:|---:|---:|---:|---|---|---:|---|
| 520 | `agy_draft3l_v1r2` (`main v16`, `4885d12`) | v15 | 4.3620 | -46.7 µs | 4.6111 | 195.3 | 12.04% / 37.16% / - | - | `[0,0,0,0,0,0]` | MERGED v16 (40/40 byte-exact) |
| 527 | `agy_draft3l_v2` (`main v17`, `2f5ec34`) | v16 | 4.3465 | -15.5 µs | 4.5323 | 111.9 | 12.18% / 37.39% / 8.30% | 7.90% / 27.23% / 9.88% | `[0,0,0,0,0,0]` | MERGED v17 (40/40 byte-exact) |
| 528 | `astra_mla_c_oa4_8c` | v16 | 4.3706 | +8.5 µs | 4.5869 | 157.4 | 11.96% / 37.27% / 8.41% | 8.75% / 26.91% / 8.67% | `[16,-1,-117,183,-2,-66]` | HOLD (`Gather +85.6 µs` on `240/240` inverse lanes) |
| 529 | `t8_v6_moe_overlap` | v16 | 4.2996 | -62.4 µs | 4.4993 | 139.3 | 12.27% / 38.50% / 7.83% | 8.01% / 27.09% / 10.54% | `[0,0,0,0,0,0]` | 18,432/18,432 B exact; merged into v18 |
| **530** | **`track7_mega_v18_moe_v6` (`main v18`, `37be767`)** | v17 | **4.2913** | **-55.2 µs** | **4.4679** | **115.4** | **12.35% / 38.76% / 8.22%** | **8.24% / 27.12% / 10.48%** | **`[0,0,0,0,0,0]`** | **CURRENT `main` HEAD (40/40 byte-exact)** |
| 531 | `astra_mla_v1_gather_flow_8c` | v17 | **4.2738** | **-72.6 µs** | 4.4863 | 136.1 | 12.29% / 38.25% / 8.18% | 8.99% / 26.82% / 9.12% | `[16,-1,-117,183,-2,-66]` | HOLD pending L3–L8 offline 21-vs-8 attribution |
| 532 | `t8_v7_moe_head14` | v18 | 4.2968 | +5.6 µs | 4.4587 | 77.7 | 12.33% / 39.73% / 8.04% | 8.09% / 27.86% / 10.21% | `[0,0,0,0,0,0]` | REJECTED (`Scalar +0.41%/+0.74%` ate MTE2 gain) |
| 533 | `agy_hc_comm_v1` | v16 | 4.8472 | +485.2 µs | 5.0674 | 152.9 | 10.84% / 33.62% / 7.20% | 8.78% / 24.17% / 8.42% | `[1,0,0,0,0,0]` | REJECTED (3 bugs fixed in v1r1/v1r2) |
| 534 | `agy_hc_comm_v1r1` | v18 | 4.2900 | -1.3 µs | 4.4857 | 129.6 | 12.25% / 38.93% / 7.26% | 8.46% / 26.11% / 9.30% | `[0,0,0,0,0,0]` | REJECTED (flat) |
| 535 | `agy_hc_comm_v1r2` | v18 | 4.2893 | -2.0 µs | 4.5526 | 203.7 | 12.18% / 38.64% / 7.49% | 8.25% / 26.88% / 9.15% | `[0,0,0,0,0,0]` | REJECTED (2-Strike flat on old skeleton) |

## 2. Exact 8-Rank Mode B Stage Breakdown: `Slot 530 (v18)` vs `Slot 534 (v1r1)` vs `Slot 535 (v1r2)` (µs)
| Metric (8-rank mean µs) | `530 (v18)` | `534 (v1r1)` | `535 (v1r2)` | `535 − 530` |
|---|---:|---:|---:|---:|
| `H0 + Route (OB → Plan)` | 822.3 | 927.7 | 864.3 | +42.0 |
| `  H0_only (OB → st6)` | 618.3 | 686.8 | 686.9 | +68.6 |
| `  Gate → Plan (st74 → 75)` | 385.4 | 522.2 | 370.1 | -15.3 |
| `MoE (Plan → W2)` | 1020.0 | 930.4 | 1012.6 | -7.4 |
| `H1 (W2 → st11)` | 510.5 | 511.2 | 510.0 | -0.5 |
| `MLA + Src (L1..39 H1 → OB)` | 1432.5 | 1439.3 | 1454.5 | +22.1 |
| `st18_MoE envelope` | 1414.6 | 1426.0 | 1370.0 | -44.6 |
| `st75_Plan envelope` | 303.3 | 412.3 | 278.9 | -24.4 |

## 3. Exact `Slot 531` Closed H1 → OB Boundary Breakdown (30 plain layers, 8-rank mean µs vs `Slot 527`)
| Boundary | `527 (v17)` | `531 (V1 Gather)` | Delta |
|---|---:|---:|---:|
| `E86 last Restore → next E2` | 388.291 | 515.457 | +127.165 (boundary shifted +120.608 because V0 inverse moved into mesh1!) |
| `next E2 → last OB (#5.100)` | 836.953 | 619.798 | -217.154 |
| `E86 → next last QA (#91.145)` | 468.998 | 475.555 | +6.557 |
| **`E86 → next last OB` (true closed span)** | **1,225.244** | **1,135.255** | **-89.989** |
- `Hc80Publisher` (`lane 39`) reached wait `#28` BEFORE slowest W2 lane reached `#94.2` in **236/240** handoffs (`max S28.1 - max S94.2` positive sum = `0.105 µs/rank`).
- `E117` `V1 - V0` median = `5.5 ns`, max = `86 ns` (`0.398 µs/rank` positive sum).

## 4. Real 1-Card `U=954` MoE Cold-Read & Stage Breakdown (`Slots 515_1c, 525_1c, 527_1c`)
- `Slot 515_1c` pure cold HBM read ceiling (real 1017 weights): `W13` (`1.495 GB`) = `433.68 µs` (`3.45 TB/s, MTE2 82.29%`); `W2` (`0.830 GB`) = `290.59 µs` (`2.86 TB/s, MTE2 79.0%`); sum = **`724.3 µs`**.
- `Slot 525_1c` (`v16` 40L `U=954`, `exact_A_SA_wire=1`): `full Mode A = 1,448.07 µs`, `prefix = 963.02 µs`, `AIC MAC=18.48% / Scalar=26.42% / MTE2=71.15%`. Chain: `issue_first=104.2`, `shared_issue=256.1`, `cube_rest=537.0`, `to_nd=95.7`, `to_ready=10.0`, `ready_to_wire=481.8` (`w2_cube p50=326.0 max=335.9`).
- `Slot 527_1c` 4-arm factorial (`8/8` pairs): `flat` pre-bound addr = **`-32.16 µs`** (`AIC Scalar 27.11% → 25.45%`); `order` (`Shared` first) = `-10.88 µs` (shifted `shared_down -178 µs` into `jobs +179 µs`).

## 5. Key Hardware Facts Verified Locally (See `arch_v2/ASTRA_VS_CARBON_VERDICT.md` & `carbon531_evidence/`)
- **Dual LM Vocab BF16 per rank**: `5120 × 16160 × 2 = 165,478,400 B` (`165.48 MB`) > `128 MiB L2` (`134,217,728 B`); `draft/lm_head_k7.hpp:53` already uses `NotAllocKeep` (disassembly `0x4000` in `NotAllocKeep.asm`).
- **Source OA/OB prefetch**: `67.043 MB / 77.857 MB` (`86%`) is ALREADY prefetched before `#12` end across `64/64` rank-layers.
- **Shared W13/Act**: ALREADY completes before last `Plan` in `320/320` rank-layer samples; `v18` already prefetches `Shared Down` weights (only `Shared Down` compute + per-cluster 3rd-slot release remain).
- **CCEC C++20**: `ccec 9.3.0` supports `consteval / NTTP / <bit>`, but hits GCC 12 `bits/stl_pair.h:326,330` clash with PTO headers → **Host C++20 codegen emitting pure C++17 integer/table headers for CCEC** is verified clean!
- **SciPy 1.17.1 / HiGHS 1.12.0**: Solved 2-layer cyclic RCPSP (`20` nodes, `62` binaries, `106` constraints) in `0.046 s` (`status=0, gap=0`) AND improved peak cluster column width on `18/40` MoE layers (`9760 → 9184`).
