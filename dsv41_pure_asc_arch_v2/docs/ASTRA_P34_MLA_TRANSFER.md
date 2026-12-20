# 从 p34 取舍到 TP8 S8 的 PV 累加器实验

**决定**　用 Slot 524 四槽版继续单卡实验。523 的异址 ACL 读数最低，保留为对照。逆范数优先没有进入 524。暂不发布 8 卡候选。

## 1　三槽真实 1017 单卡，单位 µs

|Slot|L02 / L20 热斜率|descriptor / all PMU|distinct_16 ACL 均值|最后输入→OB，L02 / L20|
|---|---|---|---|---|
|519，双槽 QK|27.123 / 26.945|32.471 / 38.967|46.244|21.262 / 21.219|
|523，逆范数优先|26.664 / 27.378|32.383 / 38.882|44.674|按同槽四臂验收|
|524，OA 四激活槽|25.816 / 25.785|31.689 / 38.289|45.088|20.923 / 19.882|

- 三槽均有 22/22 流量臂通过，逐层五前缀及最终 22 张量数值通过。524 最终张量最大 rel_l2 为 3.705e−8 以内，最低 cos 大于 0.99999999999998。两层热斜率仍超过 15 µs。all 是特定地址轮换组的 PMU 时长，distinct_16 是另一组端到端 ACL 计时。两个指标要分别保留。
- 523 [四臂原始检查](../../pure-asc-k7/results/slot_523_1c_astra_mla_writer_1c_v1_20261220_210555/route-f-1c/writer-comparison.json)显示原时序先发逆范数的斜率分别增加 0.952/0.854，预备条件下仅减少 0.362/0.238。对照组最晚 writer 的 Gather 在 Raw 之后的暴露均为 0，未复现 515 八卡慢写者。不能用跨槽的 −1.57 µs 异址差确认单独的优先级策略。
- 524 [同层末戳差](../../pure-asc-k7/results/slot_524_1c_astra_mla_oa4_1c_v1_20261220_210701/route-f-1c/oa4-review.json)相对 519，Merge→OA 末发布缩短 0.988/1.200，Merge→OB 末写缩短 0.558/1.462，热斜率缩短 1.307/1.160。L02 有 0.430 被 OA 发布后的阶段吃回。两层局部改善，整图收益未测。目录含完整指标与日志，未见 slot_meta.json，不推定调度退出码。

## 2　p34 的可迁移边界

- 881，K5、S6、EP8_REP2，[complete.json](../../wave16-sol-cut345/feedback-pack-a5-4ms-to-3ms-v4-final/raw/v15a-p34/complete.json) 的 native_frozen P50 为 4286.5455。rank4 的 Perfetto 窗口 5027.348，含采集成本。不能与 880 TP8 S8 六步均时做速度排名。
- 复核 [224 个内核的 .text](build/astra-p34-contract/manifest-check.json)。完整二进制哈希对应 serial 清单，resident 与 serial 的 224 段指令均相同。两份 Perfetto 按 physical core、task_id、开始和时长对齐后 30,439 条逐一匹配。原始 909 任务 30,772 条，导出从 embedding_pack_hc 起算，少 333 条。所选 Prime、H1、QA/KV、QNorm、KV 发布、QB 和 Packed Back 均通过逐任务核数检查。
- **保留独立 Prime 租约。** p34 的 37/37 个预取及 H1 都直接从同一 W2 分叉，Prime 和 QA 在同一组 28 簇。37 个预取总跨度 133.782 全部落入 H1，总 H1 为 449.015。H1 末→QA 开始中位仍有 6.250。静态实现保留 37 次 W2 末读→MTE2 与固定簇身份，不增加动态调度。见 [层级时戳和任务 ID](build/astra-p34-contract/leases.json)。
- **保留 KV 与 QNorm 并发。** [qkv_proj_rope.py 233–246](../../wave16-sol-cut345/p4v-v15a/src/models/deepseek_v4_1_flash_lowlat/qkv_proj_rope.py#L233) 的 KV 与 QNorm 同接 QA/KV，QB 只依赖 QNorm，Back 需要 QB 和 KV。38/38 层重叠，中位 1.808。L1 任务结束均早于 QB 启动，中位提前 1.623。这是任务跨度，未测得逐条指令的独占耗时。
- **不采用 28 簇硬切。** [同文件 734–802](../../wave16-sol-cut345/p4v-v15a/src/models/deepseek_v4_1_flash_lowlat/qkv_proj_rope.py#L734) 将 32 个 N128 面分给 28 簇，前四簇复用同一激活写两个 L0C。38 层里前四 AIC 的最晚结束均落后于其余 AIC，中位差 2.406。TP8 当前没有要让出的四个固定 QB 簇。保留独立结果槽，不引入 4 个双工作量尾簇。
- **迁移四槽与 M/FIX 所有权。** p34 [Packed Back](../../wave16-sol-cut345/p4v-v15a/src/models/deepseek_v4_1_flash_lowlat/kernels/mk1_attend_back_wire_rhs_packed.cpp#L280) 的 OA 激活在 440–506 KiB。S8 的 8×5 份任务放不进同一波 32 簇，另有 QB0/OB 权重占用高段，因此沿用 524 的末读后双区复用。p34 [PV 锁](../../wave16-sol-cut345/p4v-v15a/src/models/deepseek_v4_1_flash_lowlat/kernels/mk1_fast_sparse_gather.hpp#L825) 在 kernel_56.bin 的 0x1c58–0x1c90 可见 GET_BUF.M→MMAD→RLS_BUF.M→GET_BUF.F→FIX→RLS_BUF.F。跨核通知仍独立。

## 3　下一轮最小证伪

524 的 QB 末→PV 末仍需 3.771/3.749。两侧复用同一对结果槽，二、三轮必须等 FIX 还槽。新 [50 行静态声明](build/astra-c-pvlease/src/track1-engine/src/models/deepseek_v4_1_flash_lowlat/kernels/mla_pipeline_contract.hpp) 将 6 个结果分放到 [0,192) KiB，QK 用 [192,200)，不新增 GM。每层 168 份中有 104 次非首次写入可移除跨代覆盖依赖。MTE1 最后读者、向量接收和最终排空均保留。
同槽控制为六槽加原 M→FIX 事件，对照处理为六槽加手动 Buffer-ID 14–19。两个分支独立编译，令牌分支采用 p34 的非 unit-flag 配对。两层分别验 1/16 斜率、16 异址逐 wire、最后 PV、Merge、OA、末 OB 和全部数值。若只提前发令，或慢层末写未动，则不晋升。[候选入口](ready-astra-mla-pvlease_1c-v1.env) · [离线验收](build/astra-c-pvlease/frozen/check.json)
