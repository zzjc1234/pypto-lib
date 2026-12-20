# Track 3 · MoE / FlashMLA

**阶段**　880 单卡 U38 的 W2 连续载体通过 1017 parity，Mode A 从 60.565 降到 57.641 µs。W13 平铺实测回退，已冻结该对照。34 µs 目标、真实单请求 S8 U26 和八卡收益尚未验证。

| 组件 | 已完成 | 验收状态 |
|---|---|---|
| [MoE S8](../src/kernels/moe/mk2_tp8_s8.hpp) | 沿用 Track B 的 N288/K192 与 N96 尾块。W2 读取 K288 九组，L1 形成最后一个 +0/E8M0 127 组。Shared Down 在核内，Shared Up 和 Gate 输入由调用者提供。保留跨簇 compact 的 GM 依赖与原有 MIX fence。N160 输出退休后发布 H1 epoch。 | 38 个真实专家、92,610,560 B 权重和 scale 与归档逐字节一致。CPU 重建每专家 87,040 B 的 neutral padding 完全一致。设备 parity 待测。 |
| [MLA S8](../src/kernels/mla/mk1_mla_s8.hpp) | 4×160 Attend、有序 run 合批、O-A FIX→AIV0、按 K256 前缀推进 O-B、FIX 退休后发布 N160 H0 epoch。保留 AIV partial 和 merge 的全组依赖。 | 真实归档六行 KV 的 144 个 chunk 保持索引次序和 payload，包括 96 个压缩跨步 run。只有 KV 地址层通过 CPU 校验。设备 parity 待测。 |
| 双模和 ABI | `make -j16 check-headers track3-v0` 生成两条叶子的 AIC/AIV Mode A、Mode B、对照，以及共编原生对象与 `libtrack3_replay_{a,b}.so`。接入公共 `attn_if.hpp`、`moe_if.hpp` 和 `ProfEvent`。修复公共 Target Top-K 为 6 个有效专家，Gate 存储仍为 8 槽。 | `readelf` 核对叶子入口和重定位，`llvm-objdump` 核对全部 Mode A 叶子无 `SYS_CNT`、Mode B 有时钟指令。MoE AIV Mode A 全 `.text` 18,720 B、入口 5,092 B。MLA AIV Mode A 全 `.text` 8,120 B。MoE 热区 ≤12 KiB 和 I-cache miss <1% 仍待硬件证据。 |

[最终构建日志](evidence/build-final.log) · [卡外审计](evidence/preflight.json) · [板测 plan](evidence/plan.log)

## 板测与回放约束

- 当前 Sprint 的共享结果只有 8 卡初始化探测。Slot 72 的 `submission` 尾采实际恢复到了 S=1，无法核对自然 S8 的逐层 U。可用 U38 是两个请求的真实激活组合经过 1017 Gate 得出，独立用于权重布置审计。原来的 U20/U26/U32 压力夹具不能充当真实路由分布。
- 用户指定的 `agentx-sample0.pt` 是 MoE 快照，缺 KV。另有真实 AgentX KV 的旧快照，只有 6 行，query 全为 BF16 位值 `0xa5a5`。因此当前没有符合门槛的真实 S8 Q/KV 和 U20/26/32/38 回放。未提交 NPU 任务。Mode A/B 时延、probe_overhead、CANN PMU、芯内/芯片泳道、MFU/MBU 和设备 parity 均待补。
- 原生叶子共用 32 个 MIX 簇，role 0/1/2 对应 AIC/AIV0/AIV1。MLA 使用 Track B 的参数 0–24，25 为 run 计划，26/27 为 O-A 就绪缓冲和 epoch。MoE 使用 Track B 参数 0–26，W2 权重载体切换至每 owner 23,040 B payload 和 1,440 B scale。统一后缀 43–47 分别为条带 epoch、就绪缓冲、trace 层号、trace 地址与 fault 地址。所有 ready word 分占 64 B cacheline，复用时使用新代次。单进程在同一设备上保持两个模式的权重、输入和状态一致。
- Track 1 给出真实 S8/position>16000 的逐层快照后，先对齐叶子 8 行及真实 U。板测验收同时核对 hit>0、fallback=0、双模及 probe delta、1017 逐位/finite/comm_fault_mask=0。随后用独立 Mode B 获取 L1 Swimlane 与 PMU，并按实测 span 报 MBU/MFU。真实 8 卡验收之前，保持两个叶子独立构建。

## 四行实验单与止损

1. **Target Stage & Measured Cost**　MoE W2/H1、MLA Gather/Back/H0。当前缺真实 8 卡 S8 双模 stage ms 和逐层 U，深调票据尚不能冻结。
2. **Roofline Floor & Predicted Saving**　W2 每专家省 87,040 B，按 4 TB/s 与 40 层，U20/26/32/38 的理想节省分别为 17.41/22.63/27.85/33.08 µs，实际节省待测。U26 时，如果所有有效 routed 权重每层均由 HBM 供给，MoE 仅权重即至少 0.611 ms。MLA 的 O-A/O-B 与 8 行 KV 逻辑请求量合计 440.8 MB/38 层，对应 0.1102 ms 理想读取时间。run 计划优化 DMA 下发，真实 HBM 命中及尾部留待 PMU 与泳道归因。
3. **ROI Floor**　>3.0 ms 用 50 µs，<3.0 ms 用 25 µs。当前只保留 v0 接口、构建和实物输入审计。W2 padding 单项尚无达到 50 µs 的真实 8 卡证据。
4. **Falsification Criterion**　沿用冻结的 [MoE](question-moe.json) 和 [MLA](question-mla.json) 判据。发现首个结果差异先留存。连续两次同一假设无实测收益或同一阻塞失败即进入 `BLOCKED_ESCALATE`。两次不同的卡外适配错误已分别修复，尚无板测 strike。Rule 11 准许对实测热点用 dav-c310 汇编，须同时保留 objdump、PMU/Swimlane 和 1017 parity。本轮没有混入汇编。

## 对照来源

- Track B 0001–0005 的 4×160 FlashMLA 发布系列及 N288/N96 的 U32 突破系列。W2 L1 neutral 机制取自 `k384x-phase-audit/03-l1-only-w2.patch`，本轮扩到 S8 的 48 行上限并单独核对字节。
- FlashMLA `98cea92` 的 Ascend V4.1 H64 sink decode 实例化和 `kernel_body.h` 的 valid-len 索引描述符。Chitu `91bf48b` 的 `npu_attn_backend.py` 按 query 保留有效 causal 长度和物理地址。候选的 KV 描述符保留逻辑顺序。
- DeepGEMM `09e7d8e` 的 `sm100_fp8_fp4_mega_moe_inference.hpp` 按 expert 组织 fused 后的激活，`v41f_wv_o_proj.hpp` 区分投影的 K 范围与 scale 布局。运行时同步沿用 A5 原语。

## Wave 2 实验单

1. **Target Stage & Measured Cost**　MoE AIV Mode A 叶子 `.text` 为 18,720 B。Draft 三层、双 LM Head、Verify/Accept/Commit 的真实 8 卡 S8 分段时延待 Track 1 基线。两项按明确授权做架构修复和模块 bring-up。
2. **Roofline Floor & Predicted Saving**　MoE 热路径静态目标 ≤12,288 B。真实 1017 每秩 BF16 LM 权重 165,478,400 B，每次完整读取的理想下限 41.37 µs。代码体积收益不折算步时，Draft 的端到端节省待实测。
3. **ROI Floor**　50/25 µs 门槛仍约束实测优化。两项仅做静态体积验收、正确性和原生 ABI 构建；不以归档或单卡结果替代 Gate 2。
4. **Falsification Criterion**　llvm-objdump/readelf 的 AIV 热代码超过 12,288 B、Mode A 含 SYS_CNT、真实 1017 bank 字节变化、536 B Markov offset 不符，或 Draft/LM/控制的真实独立参考出现差异即失败。缺真实快照或跨 rank 证据时保留具体未覆盖项。

**Wave 2 编译进展**　MoE AIV 新布局已卡外链接，全 Mode A `.text` 为 10,120 B，Mode B 为 10,536 B。两次通过直接重包含 Track 1 私有设备头编译控制模块都遇到 Tensor/生成头依赖，原始报错保留，`BLOCKED_ESCALATE` 适用于该接入方式。改用 Track 1 已通过的 536 B Markov 与 K7 控制对象接口，避免重新编译私有头。4-Slot LM Head 单独编译已通过。

### Wave 2 验收

| 交付 | 结果 |
|---|---|
| MoE AIV L1I | Mode A 完整 standalone `.text` 18,720 → **10,120 B**，Mode B **10,536 B**。从原生发布入口裁剪全部可达 section 后，Mode A **10,312 B**，Mode B **10,696 B**。两份 Mode A 反汇编均为 0 条 `SYS_CNT`。共享 W13 归约和量化代码，保留每 32 元素的组界与六分量加法次序。38 个 1017 专家载体 CPU 逐字节一致，92,610,560 B。设备计算 parity、实际 I-cache miss 与性能留待真实 S8 采集。 |
| Draft/LM K7 | 四槽 K128 头直接读取原位 1017 NZ 权重，Mode A/B 两个共享库完成链接。三层编排和 Accept/Commit/Markov 适配器已编译，536 B ABI 的五个 offset 与 Track 1 一致，两种设备架构的三条引用符号均与 Track 1 名称逐字节核对。三层各 41,779,200 B、合计 125,337,600 B 的 Draft 边界专家载体通过原始 1017 权重逐字节核对。LM rank 0 的 165,478,400 B 权重和五行真实归档的 80,800 个 CPU FP32 logits 逐位一致。Slot 72 的 40 份 S8 记录完成 35 次接受前缀与位置跃迁检查。 |
| 当前阻塞 | `EngineStages` 中的 TP8 Draft context、Attention、MoE、collective、归一化和全局选择仍待引擎绑定。两个 Track 1 fat control 对象独立直链重复定义原生公共核，保留定位日志，统一控制入口须在引擎侧每个定义只链接一次。现存真实 LM 激活仅五行，缺同 placement 的 S8 hidden 和三层 Draft KV。新的 Track 2 泳道是通信微基准。未启动单卡任务。整段 Draft 设备 parity、Mode A/B + PMU 和 probe overhead 待门槛满足。 |

[MoE readelf 与 objdump 审计](evidence/moe-l1i.json) · [统一构建](evidence/wave2-unified-build.log) · [Draft 接入说明](draft_lm_k7/README.md) · [1017 CPU 审计](draft_lm_k7/evidence/cpu-audit.json) · [Draft 板测 plan](draft_lm_k7/evidence/plan.json) · [控制独立链接诊断](draft_lm_k7/evidence/control-fatlink-blocked.log)

统一源码迁到 `csrc/ascend_kernels/{moe,mla,draft}`，Track 3 实验目录保留入口。核对 DeepGEMM-Ascend `fd5d22d` 的 `ascend/copy.hpp`，LM 的四槽采用同类按实际 K/N extent 的直接 NZ 搬运与独立 MTE 级握手。DeepInfer `cdd32f0` 的 Ascend graph timer 当前是空实现。DeepEP-Ascend `f5ea304` 与 DeepSelect `e90f113` 的缓冲区和选择核用于核对边界，当前控制选择沿用 1017 K7 对照。

## Wave 3 实验单

1. **Target Stage & Measured Cost**　Draft 三层/Tail 构建及真实状态绑定，B1/S8 Lightning Indexer score、Top512、物理 KV run。当前 880 真 8 卡稳态段耗时待 Track 1。历史 Track B Page8 128K 单 Source 的两次需求读减至一次，单 Source 对照有 3.8 µs 配对改善；16K 对照反慢 2.2 µs。
2. **Roofline Floor & Predicted Saving**　按模型实际压缩键数和 68 B/行计算。一次扫描相对八行独立扫描为 8× 请求复用上界，历史两个 key group 的对照只有 2× 请求上界。HBM 实际字节和整图收益等真稳态。
3. **ROI Floor**　先实现 B1/S8 的结构性原型和绑定；保留 50/25 µs 门槛及 Gate 2，缺实机波形时没有性能承诺。
4. **Falsification Criterion**　原生链接缺符号或重复符号，128K/16K causal mask、Top512 tie order、物理 remap/run、真实 1017 权重或数值参考不一致即失败。真 16K/S8 keys、Q/scale 或 Draft 状态缺失时停在卡外验收。

### Wave 3 验收

| 组件 | 卡外结果 |
|---|---|
| Draft 3L Pure TP8 | `native_draft_bindings.hpp` 绑定真实 Target taps 的 context 投影与 TP8 gather、三层 window attention、每请求 Top3 路由和 TP8 MoE、H0/H1、双 LM Head、K7 Verify/Accept/Commit。Target 用八行，Draft 查询用七行、物理八行。三层各审核 41,779,200 B 发布权重和 37,601,280 B 自适应载体，逐字节一致。原权重只读 mmap，转换按 expert 流式处理，供设备上传。 [CPU 审计](draft_lm_k7/evidence/cpu-audit.json) |
| 控制与整图链接 | 536 B Markov 和 Accept/Commit 只有一个 Track 1 原生 TU 提供定义，standalone control fat link 通过。Track 0 和 Track 3 的整图双模共享库已卡外链接，CPU ABI gate 通过。独立控制不再链接两份包含相同公共核的 ABI 诊断对象。 [构建日志](evidence/wave3-final-build.log) |
| B1/S8 Indexer / TopK | C2A/C1A 用固定一组八行评分。每个合法逻辑 key page 从 GM 加载一次，供两组四行共享。BF16 radix Top512 保留 tie 顺序，按因果映射直接发布与 MLA 一致的 run。真实 16K 两份 C2A/C1A 快照累计 11,731,456 B Indexer 权重、147,456 个历史 BF16 score、6,144 个 TopK ID、288 个 KV chunk 通过 CPU 对照。两份实际 Query 都为六行。 [CPU 审计](indexer_s8_b1/evidence/cpu-index-audit.json) |

`make check-device` 确认 MoE AIV 在 Track 0 中为 10,104 B 且无 `SYS_CNT`。该检查仍拒绝将整图产物作为 Mode A 验收，检查输出记录整图 A/B 为 71/173 条 `SYS_CNT`。整图的超时/测量读取及真实 probe_overhead 待 Track 1 合规采集。 [设备镜像检查](evidence/wave3-device-audit.log)

本轮未排卡。Indexer 的历史 16K key 已取得，真实的八行 packed Q 和当步 provisional key 仍缺失。完整 Draft 状态还需与本轮 Pure TP8 placement 一致的 hidden/KV。硬件端逐位 parity、Mode A/B 和真实 HBM 读取未验收。 [Indexer 输入和 ABI](indexer_s8_b1/README.md)

## Wave 4：880 MoE 真权重单卡

1. **阶段与实证**　先测 Pure TP8 S8 MoE W13/SwiGLU/Compact/W2/Shared。880 真 S8 八卡段耗时未归档，Slot 72 的 S1 尾采不用作基线。单卡要求真实 1017 Gate 与 `pto-filepin`，目标 U20/26/32/38。
2. **Roofline 与节省**　Routed W13/W2 有效 2,350,080 B/活跃专家，加 Shared Down 1,689,600 B。U26 若均从 HBM 读取，4 TB/s 理想读时为 15.70 µs。须以 PMU 区分逻辑权重速率与真实 HBM 流量。
3. **ROI**　当前优先 baseline、逐位/数值和采集闭环；汇编或流水变更先取得真负载证据，再依 ≥1.25 µs/层的局部门槛审查。
4. **证伪**　校验 Gate 原生 Top6、U 和命中直方图。任一异常、静默回退、非有限值、CPU 参考差异、Mode A 时钟插桩或 hot AIV 超过 12,288 B，都进入首处分叉取证。历史 quota 派生路由与跨请求组合单列。

### Wave 4 880 板测结果

| 验收项 | 结果 |
|---|---|
| 1017 `pto-filepin` 与路由 | Rank 0 从只读 RAM pin 载体取 Routed 和 Shared 权重，按当前 W2 ABI 紧凑布置。38 个活跃专家的发布载体及 scale 共 **92,610,560 B**，和归档原始 1017 权重逐字节一致。层 0 的输入来自 position 16385 的真实 AgentX 6 行和 Repo Coding 2 行。1017 Gate 原式重算全部 Top6 和 gain，U38，实测每专家命中 `m=1…5`。两请求组合只用于组件诊断。 |
| 设备数值与命中 | 两次 880 device 0 任务均退出 0。`wire-a.bf16` 与 `wire-b.bf16` 的 81,920 B 完全一致。CPU FP32 参考的 40,960 个输出全有限且满足 `abs_err ≤ 0.0003 + 0.012 × abs(ref)`，最大绝对误差 0.0018864274。舍入到 CPU BF16 有 40,938 个逐位一致，其余 22 个各差 1 ULP。32/32 条带发布，96 个设备 fault 记录为 0，fallback=0。 |
| 双模与体积 | 首轮 `task_20261219_231822_374657421203` 的 A/B 为 61.1385/61.7822 µs。带四组额外边界的 `task_20261219_232142_379375232482` 的 A/B 为 **60.5649/61.1769 µs**，`probe_overhead_us=0.6120`，各 48 次。原生板测镜像中 `readelf -sW` 汇总 AIV 函数为 A **10,308 B**、B **10,964 B**。`llvm-objdump` 核对两个 MIX 角色的 Mode A `SYS_CNT=0` 且 Mode B 有 34 处读取。 |
| Mode B 泳道 | 暖态 96 lanes × 8 事件，span 59.691 µs，首发 116.183 µs。按最晚推进边界，Front 含 join 4.936 µs，W13/SwiGLU 含 join 26.196 µs，Compact/Shared 含 join 2.790 µs，W2/Restore 含 join 25.769 µs。W13、Compact/Shared、W2 的最晚生产者到全组完成分别为 **0.147/0.219/0.154 µs**。较早 lane 的等待包含分工不均和前序工作。 |
| `msprof` PMU | 五组均已独立采集并导出。首轮 `PipeUtilization` 63.989 µs，AIC MTE2 68.4%、MAC 18.4%、AIV vector 5.6%，AIV I-cache miss 0%。第二轮该组和 `MemoryUB` 对应首发区间，持续 119.205/119.070 µs。第二轮 `MemoryL0`、`Memory`、`ResourceConflictRatio` 对应随后的 57.677/62.289/63.380 µs 区间。每组原始 PMU、CSV 与同次发射的 96-lane span 分开留存。 |
| `hw-util` | 暖态 Mode A 按 90,992,640 B 有效权重和 4 TB/s 峰值计算，逻辑有效读带宽 **1.502 TB/s，MBU 37.56%**。按有效模型 FLOPs 和 FP4/FP8 峰值归一的 Cube 占比为 0.450%。CANN `Memory` 独立报告 AIC/AIV `main_mem_read_bw` 为 47.609/0.207 GB/s。物理 HBM 汇总字节和整图 MBU 仍待核实。 |

**放行状态**　`1c-real1017-moe-diagnostic(U=38)` 为组件证据。`1c-real1017-moe-sweep(U=20/26/32/38)` 仍缺单请求真实 S8 激活及逐层未强制的 Top6/U。Track 1 的真实八秩 rank-session 尚未通过 admission。Gate 2 继续约束汇编与流水优化。现有 PMU 把优先取证点定位在 W13/W2 的搬运与生产者分布，三个后置 MIX 等待合计 0.520 µs，低于 1.25 µs/层门槛。本轮只在独立基准的 Mode B 启用四个边界 stamp，汇编优化与提速均待真实稳态取证。

[1017 夹具来源](moe_silicon_1c/fixture_u38/fixture.json) · [首轮任务](moe_silicon_1c/evidence/submit-u38-pinned.log) · [边界任务](moe_silicon_1c/evidence/frontiers-submit-2.log) · [CPU BF16 比较](moe_silicon_1c/evidence/board-u38-frontiers/cpu-bf16-parity.json) · [PMU 与边界汇总](moe_silicon_1c/evidence/board-u38-frontiers/summary.json) · [96-lane 泳道](moe_silicon_1c/evidence/board-u38-frontiers/moe-swimlane.json) · [镜像与反汇编](moe_silicon_1c/evidence/frontiers-native-audit.json)

## Wave 5 实验单

1. **阶段实测**　沿用 U38 同一组真实 1017 激活和权重。锁定单卡 Mode A/B 60.565/61.177 µs，暖态 W13 26.196 µs、W2 25.769 µs。真八卡 Mode A/B、逐层 U 和端到端收益待验收。W13 AIC 每簇有效段 11.195–21.563 µs，W2 为 22.276–24.299 µs。[逐簇时间与带宽口径](moe_silicon_1c/evidence/wave5-baseline-dissection.json)
2. **Roofline**　W13 Routed 59,535,360 B，W2 Routed 29,767,680 B，加 Shared Down 1,689,600 B。4 TB/s 理想读时合计 22.75 µs。独立比较 W13 平铺 N96 分工与 W2 连续权重/scale 搬运，阶段目标分别 17/11 µs。基于单卡的阶段差额仅用于判定候选头部空间。
3. **ROI**　两项独立原型各须 ≥1.25 µs 的同夹具单卡改善才考虑组合。组合验收 Mode A ≤34 µs，逻辑权重读 MBU ≥67%，八卡实测门槛沿用 sprint 规则。按新简报只在单卡基准启用候选开关。
4. **证伪**　须通过无回退、无设备 fault、32/32 发布、CPU 冻结容差、A/B 和锁定 U38 wire 逐位比较、Mode A 0 `SYS_CNT`、AIV ≤12,288 B。任何单项两次同根因失败或零收益按 Gate 3 停止。U26 只接受同一真实激活源上未强制的 1017 Gate，缺输入即记录。

首轮单卡 `task_20261219_234231_887672686` 的 W2 连续载体与 W13 平铺各自通过 1017 CPU 容差及锁定 wire 全字节比较。W2 候选 Mode A/B 57.641/58.562 µs，W2 阶段 22.374 µs。单改 W13 平铺的 Mode A/B 为 80.549/81.369 µs，W13 阶段 46.122 µs。W13 平铺仍以原 N288 载体跨步读取 3 KiB 的 N96 行，各 AIC 还重复启动 3–4 个 epilogue。

### Wave 5 归因与方案选择

- W13 的 `32+6` 解释与代码不符。旧路径把 6 个尾部专家拆成 18 个 N96 作业。旧版和平铺版均为 C0–17 各 384 列、C18–31 各 288 列。平铺把 AIC 投影作业从 50 增到 114，AIV0 的归约/量化次数也从 50 增到 114，同时 AIV1 的 32 次原 epilogue 消失。K 流水迭代从 1,044 增到 1,140。Mode B 暖态 W13 从 26.196 增到 46.122 µs，`Memory` 算子行的 AIC 读字段从 47.609 降到 36.566 GB/s。单凭算子级 PMU 无法分摊跨步搬运与重复 epilogue 的代价。即使将最重簇理想地从 384 降到 352 列，假设全部阶段时间与列数成正比，估计也只省约 2.18 µs。取消此前考虑的 N96 重排对照。
- W2 全部 32 个 AIC 各负责相同的 38 个专家列块，基线没有空载尾波。新载体按 panel 连续存放 25,600 B NZ 权重和 1,600 B E8M0。反汇编保留 `MOV_OUT_TO_L1_ALIGN_V2` 和原有双 L0 bank，W2 权重路径移除了尾块格式转换和 AIV scale credit。W2 阶段省 3.395 µs，前置 Compact/Shared 阶段增加 1.667 µs，整核 Mode A 实测省 2.924 µs。W2 候选 AIV A/B 为 9,348/10,000 B，A `SYS_CNT=0`，有效读 MBU 为 39.47%。保留作单卡候选。
- 达到 34 µs 仍需省 **23.641 µs**。按 W2 候选实际载体和所有权重均由 HBM 供给的条件，94,300,160 B 的理想读取需 23.575 µs，留给未重叠工作的预算为 10.425 µs。W13 17 µs 和 W2 11 µs 分别要求阶段平均 3.50 和 3.01 TB/s 的权重供给。按简报将 CANN 的 `main_mem` 字段视为每 AIC 并乘同次 AIC 时间与 32，基线、W13 平铺和 W2 连续的算子级折算字节为 94.40、94.18、97.50 MB。这个交叉检查与 W13 流量持平、W2 补齐流量增加约 3.3 MB 同向。当前 PMU 作用域覆盖整算子，W2 的 L1 就绪和 FIX/AIV 回收尚无独立阶段证据，无法将剩余时间归因到搬运饥饿或结果消费反压。正式后续候选需对齐真实八卡稳态下的两个边界和实际逐层 U。U26 仍缺未强制的真实单请求切片。

[两个候选的实机日志](moe_silicon_1c/evidence/wave5-isolated-task.log) · [W2 PMU 与泳道](moe_silicon_1c/evidence/board-wave5-w2/summary.json) · [W13 PMU 与泳道](moe_silicon_1c/evidence/board-wave5-w13/summary.json) · [调度与物理预算](moe_silicon_1c/evidence/wave5-roi-decision.json) · [W2 AIV 与指令审计](moe_silicon_1c/evidence/wave5-w2-device-audit.json)

## W2 隔离证伪实验单

1. **阶段实测**　基准为同一 U38 的 W2 Burst 57.641 µs Mode A、22.374 µs W2 暖态段。一次单卡分配先用整核真实 1017 Gate 产生并留住原生 compact 激活，再独立发射 W2 完整消费与无回收探针。W13/Compact 排除在两组 PMU 之外。
2. **Roofline**　两组读取相同的 33,075,200 B W2 权重、相同激活/scale 和标量元数据，执行相同 Cube 和 FIX 到 UB 的搬运。空接收探针用同一 UB 双槽丢弃结果并保留 FIX 完成边界。该差值测量回收链的贡献范围，不作为优化后时延。
3. **ROI**　同一次发射的暖态数据用于归因。去回收若缩短至少 5 µs，且末次 MTE2 补发提前，优先解耦 refill/FIX 消费。缩短不超过 2 µs 则回收不是主要来源，优先验证成组激活 DMA 与 W13 跨任务预取。结构候选目标至少 20 µs，正式目标为 34 µs。
4. **证伪**　完整 W2 独立输出需匹配锁定 BF16，探针输出缓冲保持原样，双方 32 簇退休且 fault=0。对齐 Mode A/B、末次 refill 与五组 PMU。首发和暖态分开报告。变更不删除正式输出的 ready/free 与数值保护。

**独立 W13 结构实验单**

1. **阶段**　同 U38 Burst 暖态从 W13 开始到最晚 AIC 戳 19.989 µs，此后至最晚 AIV0 还有 4.401 µs。保留实测 N288/N96 分工。[Astra 实证分解](ASTRA_MOE_MBU_DIAG.md)
2. **Roofline**　W13 权重 59.535 MB。末四个 N288 L1 槽在各自最后一次 MTE1 读取后就能预填 N96，尾部 scale 另有 30,720 B L1 空间。按原真实掩码只对命中行归约和量化，仍用 32 元素 scale 组与六分量原累加顺序。
3. **ROI**　以 Tail pipeline 和有效行 epilogue 的组合争取至少 5 µs。可各自编译证伪，保持 W2 实验的两臂镜像与输入一致。组合整核目标仍为 ≤34 µs。
4. **证伪**　同 U38 锁定 wire 逐位相同，32/32，零 fault/回退，A 0 条 `SYS_CNT`，AIV ≤12 KiB。若工作提前提交而 AIC 末戳不提前，或实际量化行显著下降而 AIV0 拖尾未缩，则分别拒绝对应归因。

- **W2 隔离已提交**　`task_20261220_000340_93475921611`。`plan` 和页驻留通过。完整 epilogue 和 sink 复用整核生成的原生 GM compact scratch。两臂读取相同字节、相同 M、相同权重地址，保留相同的 Cube、FIX 和 MTE1→MTE2 环回。Sink 写原 UB 双槽并在没有读者的情况下退休 FIX，另验证 BF16 输出哨兵未被改写。AIV A/B 10,508/11,500 B，Mode A 无 `SYS_CNT`。 [隔离任务日志](moe_silicon_1c/evidence/w2-isolated-task.log) · [静态审计](moe_silicon_1c/evidence/w2-isolated-device-audit.json)
- **W13 结构候选已卡外验收**　保留 N288/N96 路由，从各 L1 槽最后一次 MTE1 读后向 N96 回填，独立 scale 区结束于 520,192 B。按 RouteMask 压紧有效行后，U38 的量化工作量 175,104→23,808 元素。使用原始 1017 权重和激活，CPU 上有效的 13,824 B FP8 payload 与 432 B E8M0 逐字节相同。AIV A/B 为 9,664/10,316 B，Mode A 无 `SYS_CNT`。默认构建的两个设备 ELF 与原版板测 ELF 字节一致。等待单卡隔离证据再验结构组合。 [CPU 实物校验](moe_silicon_1c/evidence/w13-structure-cpu-parity.json) · [L1 与量化工作量](moe_silicon_1c/evidence/w13-structure-plan.json) · [静态审计](moe_silicon_1c/evidence/w13-structure-device-audit.json)

**Phase 2 发布**　首个独立 `task-submit` 等卡 600 s 后取消，重试受全局队列上限拦截。已停止 Track 3 的独立候补。`track3_moe_w2iso_w13_v1` 原子入队，两组使用冻结镜像与预锁页夹具，内部顺序预算 32 s + 19 s，Slot 预算 55 s。 [Phase 2 候选](../slots/auto_queue_1c/05_track3_moe_w2iso_w13.env)

**Fix #1 卡外实验单**

1. **阶段**　以 U38 Burst 暖态 W2 22.374 µs 为基线。保留同一 W2 权重载体、Cube/Restore 顺序和已发布 Phase 2 对照。批量激活按同一 Gate 的物理 M16 前缀编址，L1 常驻。
2. **Roofline**　U38 仍读同样的 108,800 B 本地激活/scale，MTE2 激活指令由 76 条降到 2 条。最坏 768 行的常驻区结束于 417,280 B。在最后一次 MTE1 读后发 j+6，保留各消费者的独立事件和双 L0 bank。Astra 的 8.5–10.8 µs 是待验收预算。
3. **ROI**　两项合并构成 W2 结构原型。本次完成 CCE 构建、1017 字节审计及 AIV 上限审计。Phase 2 实测仍使用已冻结的两个镜像。
4. **证伪**　同专家的 FP4 payload、E8M0、M16 行界和 Restore 次序必须保持逐字节一致。反汇编校验批量 A/SA 各一条转换 DMA、refill 在 MMAD 前、Mode A 0 `SYS_CNT`、AIV ≤12 KiB。卡外证据不折算实测加速。

**Fix #1 卡外验收完成**　`build-w2-batch-fix1` 的 Mode A/B 原生镜像已用 `-j16` 构建。真实 U38 的 48 路由对应 640 个补齐行，旧逐专家和新常驻批量布局的 102,400 B FP4、6,400 B E8M0，以及 CPU BF16 wire 81,920 B 逐字节相同。W2 载体另与真实 1017 对照 33,075,200 B。反汇编确认批量前导只有一条 `MOV_OUT_TO_L1_MULTI_ND2NZ.b8` 和一条 `MOV_OUT_TO_L1_MULTI_DN2NZ.b16`。M16/M32/M48 三条续填路径的 `MOV_OUT_TO_L1_ALIGN_V2` 都在当前 MMAD 前。AIV A/B **9,708/10,352 B**，Mode A `SYS_CNT=0`。Fix #1 只完成卡外验收，Phase 2 沿用冻结的 W2 隔离和 W13 结构候选。 [CPU 字节对照](moe_silicon_1c/evidence/w2-batch-fix1-cpu-parity.json) · [AIV 与发令次序](moe_silicon_1c/evidence/w2-batch-fix1-device-audit.json)

### Phase 2 扩展候选与整图接入

| Phase 2 候选 | CPU 实物检查 | AIV A/B | 队列 |
|---|---|---|---|
| `track3_moe_w2fix1_v1` | 真实 U38 的 W2 激活、E8M0 和 BF16 wire 逐字节一致 | 9,708 / 10,352 B | [06](../slots/auto_queue_1c/06_track3_moe_w2fix1.env) |
| `track3_moe_combined_v1` | 额外验证 W13 有效行的 13,824 B FP8 和 432 B E8M0，尾部四槽交接及 81,920 B CPU BF16 wire | 10,032 / 10,676 B | [07](../slots/auto_queue_1c/07_track3_moe_combined_v1.env) |

06/07 各自独立冻结 Mode A/B、可执行文件及 SHA256，分别预锁页并通过 `plan`，两个 Mode A 都有 0 条 `SYS_CNT`。两条队列配置均为 `RUN_ONCE=1`、`MAX_RUN_SEC=55`、`MIN_REMAIN_SEC=30`。输出按分配的 `$TASK_DEVICE` 和 `$OUT_DIR/capture` 独立归档。05 仍保留 W2 隔离和 W13 结构候选。 [组合 CPU 对照](moe_silicon_1c/evidence/moe-combined-v1-cpu-parity.json) · [组合设备审计](moe_silicon_1c/evidence/moe-combined-v1-device-audit.json)

主仓 `e2e_k7_tp8_8c` 已卡外新编译并通过 `--plan`、`--w2-plan`、`--agentx-plan`。组合宏下实际的 `engine_leaves.cpp` 也已编译并核查 Mode A/B 两个设备角色的符号。384 B MoE 包、稠密激活 scratch 和 wire/epoch 契约可沿用。CPU 以主仓 loader 验证 W13 及交织 W2 的真实 1017 字节。当前 rank binder 只接收分离的 compact W2，独立 worktree 仍需加入 27,200 B/panel 的 burst 载体绑定与装载，每秩增加约 1.245 GiB。 [整图接入记录](moe_silicon_1c/E2E_MOE_HANDOFF.md)
