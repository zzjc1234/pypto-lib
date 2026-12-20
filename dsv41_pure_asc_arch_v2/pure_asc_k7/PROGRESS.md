# Pure Ascend C / C++ (`K=7, S=8`, Pure TP8 + Device Engram) Live Progress Board

- **Last Updated**: `2026-12-20 00:30 CST` (Audit #15)
- **Target**: Real 16K AgentX (`1017` real weights, `pto-filepin` RAM cache) on 8× A5 950DT (880): smash `< 3.0 ms/step` → **`2.0–2.4 ms/step` (`~2500 tok/s`)**
- **Locked Baselines**: `v15a-p34 = 4.2865 ms` (K5 EP_REP2), `#2027 = 4.5119 ms` (K5 EP8), `Slot 72 = 5.2597 ms` (K7 Pure TP8)
- **Codex Weekly Quota**: **`55% left`** (resets `2026-12-20 08:00 CST`)
- **880 Hardware Queue**: `zhangxingxing` holding 8/8 cards (`44m` elapsed); our 8-card `Slot 027` (`task_20261219_234722_17838627442`) is **`[优先 #1]`** (`41m` queued), `Slot 028` is **`[优先 #3]`** (`36m` queued).
- **Slot Packing Architecture (`slots/run_slot.sh`)**:
  - Phase 1 (`slots/auto_queue/`): **`02_track1_v0.env`** (Real 8-card 16K AgentX `K=7` Pure TP8 E2E).
  - Phase 2 (`slots/auto_queue_1c/`, ALL 3 parallel 1c tracks armed on Cards 0/1/2!): **`03_track2_hc640_v4_1c.env`** (auto-publishes 8c v4 for Phase 3!), **`04_track4_mla_idx_16k.env`**, **`05_track3_moe_w2iso_w13.env`**.
  - Post-`v0` Transition (approved): Immediately after `02_track1_v0.env` lands real 8-card baseline, lock `v0` git baseline + create per-track `git worktree`s so T1/T2/T3/T4 all compile & drop full 8-card AgentX `.env` candidates directly into `slots/auto_queue/`.

## Live Component Table (Mandatory 7-Column Schema)

| 组件 | 负责人 | 阶段与时间 | 证据 | 防御性判定 | 方向 vs 实现定性 | 已执行纠偏动作 |
|---|---|---|---|---|---|---|
| **真实 8 卡 16K AgentX 整图** | T1 `w4:p4X` | 等队首 `[优先 #1]` 释卡 `00:18` | `02_track1_v0.env` 在队首；离线查清 `17,304 B` 根因（旧审计把 Direct+Notify 混编），加 `-DDSV41_HC_COUNTER_ONLY=1` 压到 **`8,320 B`**（0 `SYS_CNT`），`make -j16 all test-cpu check-device` 全绿；落盘 `HC640_V1_WIRING.md` | 已破除（清除 `00:00` 自毁撤队列后无新防御） | 方向对；首版等上卡，v1 已做好 HC640 v4 接线与 AIV `.text` 瘦身 | 零打扰；首跑一过即切多轨 `git worktree` 并行投 8 卡整图 |
| **HC640 v4 (`22.39→<10 µs`)** | T2 `w4:p4V` (ctx 94%) | 1c 排队 + Phase 2 镜像 `00:18` | SoC SRAM 硬件计数 + 双路 sidecar 编译完（AIV `.text=8,492 B`）；已原子发布 `auto_queue_1c/03_track2_hc640_v4_1c.env`，过即同槽 Phase 3 跑 8c v4 | 无防御 | 方向对（槽 023 已真 8 卡省 `-45.35% / -1.49 ms`）；定点修两级 GM 轮询实现问题 | 已接入 Phase 2→3 同槽连跑；v4 8c 验收后立刻 `/new` 切 worktree |
| **MoE MBU (`57.64→≤34 µs`)** | T3 `w4:p4W` | W13 重构过 CPU 校验 + 接 W2 Fix #1 `00:18` | 已按 `ASTRA_MOE_MBU_DIAG.md` 编通 W13 结构候选（N96 尾预取 + 仅量化命中行 `175,104→23,808`，AIV `9,664 B`，0 `SYS_CNT`，1017 CPU 逐字节过）；W2 隔离单卡因等 600s 被调度器取消 | 纠回后主动推进，无新防御 | 方向对；明确按实现根因推进（W13 量化 `7.3×` 冗余 + W2 76 次小激活/晚补发） | 已指导合并进 `auto_queue_1c/05_track3_moe_w2iso_w13.env` 并行上卡，同时 CPU 侧先编 Astra Fix #1（W2 批量常驻激活） |
| **MoE 硬件诊断** | `Astra max` `w4:p4R` | 已完成待机 `00:06` | `track3-moe-mla/ASTRA_MOE_MBU_DIAG.md`（48 行，`.sass`+PMU 实证，Top-2 预计 `-15.0~18.7 µs/层`） | 无防御 | 只读诊断已交付 T3 落地 | 待机等 AgentX 首份真 8 卡瀑布图 |
| **16K MLA / Indexer** | T4 `w4:p51` (ctx 64%) | 1c 排队 + Phase 2 镜像 `00:18` | 8,192 Top512 CPU 校验全过；AIV `.text` 实测 MLA `8,248 B` / Indexer `8,672 B`（均 `<12 KiB`）；已发布 `auto_queue_1c/04_track4_mla_idx_16k.env` + 备用单卡 `task_20261220_001432` | 已破除缺归档防御 | 方向待首份 16K 1c PMU 摸底 | 零打扰，等 Slot 028 Phase 2 出首份 16K 硅测数据 |
| **T0 Skeleton** | `w4:p4Z` (ctx 89%) | 里程碑收尾待机 `00:00` | 已交出离线 preflight 通过的 `frozen-launch/` | 此前自毁锁已清除 | 骨架阶段完成 | 待 `v0` 首跑后 `/new` 承担新独立优化轨（Draft K=7 / 跨层重叠） |

## Real Silicon Scoreboard So Far (880)
- **Slot 007 (8c Comm)**: `10 KB` `push_wt_st_dev_tag_14` = **`1.739 µs/hop`** (`+0.64%` Cube); `80 KB` `pull_striped_64` = **`3.282 µs/hop`** (`8.7×` faster than `#2027`).
- **Slot 023 (8c HC640 v3)**: **`22.390 µs/layer`** Mode A (`-45.35%` vs v2 `40.97 µs`, `-1.49 ms / 80L`, `probe=+0.035 µs`, Cube slowdown `0.15%`, 8-rank 1017 bit-exact).
- **Track 3 (1c MoE U=38)**: Baseline `60.565 µs` → W2 Burst `57.641 µs` (`probe=+0.921 µs`, 0% I-cache miss); W13 Fix #2 + W2 Fix #1 ready for silicon verification.
