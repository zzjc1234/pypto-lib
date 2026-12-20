# Track 2 status

Milestone 1 in progress. Comparing standalone eight-rank transfer variants with isolated timing and capture. Eight-card slot ownership remains with the coordinator. Local checkout is the designated Sol execution pane.

Milestone 2 in progress. The reference splits HC projection into 32 original 640-K partials. Rank ownership must preserve the stream-major partial order through coefficient reduction to retain bitwise parity. See `question.json` for frozen coverage and stop conditions.

## 巡检更新

- v0 bring-up 实验单已冻结在 `question.json`。真实整图阶段耗时和 active U 等 Track 1 的 880 TP8 结果。当前仅执行通信夹具与 HC 逐位原型，后续调优先补齐 4 行实验单及 50/25 µs ROI 判据。
- Mode A/B 已独立编译出核入口并通过卡外依赖检查。单卡通信尾采冒烟 `task_20261219_214630_201385017095` 排队中。SDMA GET 已编译，待反汇编和硬件完成事件核验。URMA 的当前 dav-c310 PTO 路径受 3101/3510 编译门控，CCU 有独立实例探针。
- 纳入四项机械断言与 2-Strike 停损。8 卡通信夹具仅提供 transport 数据，16K 位置、active U、真实整图数值和收益仍由 Track 1 的整图收据核验。
- HC 接入 `comm_if.hpp` 并复用统一模型常量。规则 #11 已读，当前 v0 仍使用 CCE/PTO 指令接口。后续汇编改动需同时保存 objdump、真实 PMU/Swimlane 和 1017 parity。
- 已补读 Chitu `npu_utils.py` 的 TP all-gather 以及 DeepGEMM `sm100_mega_mhc_inference.hpp` 的 K 分块和后处理边界。FlashMLA 的 640 参数属于注意力配置，HC 布局继续以 1017 resident 代码为准。

## 交付状态

- **TRACK2_COMM_READY** — 已构建 comm_microbench_a5，卡外 run_comm.sh --plan 通过，候选配置 candidate_comm_bench.env 可供协调者热切换。未提交 8 卡作业。单卡尾采 task_20261219_215515_219138122071 exit=0，命中 14/28/56 AIV push、2/64 AIV pull、真实 SDMA GET 与并发 AIC。仅证明本卡功能与采集链路。
- **通信证据** — smoke-comm-02/ 有 Mode A/B、差值、Perfetto、ms 瀑布与 msprof PipeUtilization。ACL 原始 PMU 通过卡外 msprof.py 导出，原生 CLI 卡外调用因驱动初始化被拒。8 卡按 4 种指定负载和 256 次稳态循环运行，尾采还覆盖 MemoryUB、MemoryL0、ResourceConflictRatio、Memory。25 秒执行超时，29 秒候选上限。8 卡墙钟和时延留待该槽验证。
- **后端证据** — dav-c310 的原生 SDMA GET 在 evidence/objdump/libtrack2_comm.sass 可见 SIMT SQE 写入、DCCI 与 doorbell 更新，执行时要求非零 event handle 并等待退休。SDMA PUT 仍是 PTO A5 MTE 回退。URMA 的 PTO API 在实际 3101 构建不启用。880 CCU HcommCcuInsCreateDefault 返回 11，驱动日志指向 RaTlv 初始化 rc=528002，预装阶段被阻塞。
- **HC 证据** — hc-cpu-parity.log 共 80 组目标 attention/FFN、8 个 owner、真实 1017 量产权重。单卡 task_20261219_215547_219606523797 exit=0，层 0/39 的 attention/FFN 共四组。逐位覆盖 FP32 残差、BF16 collapse、原始 160 列 RMS 面板、HF32 Split-K 及后续 Sinkhorn。输入激活为确定性 S8 夹具。整图 16K 状态、远端通信和 L1 prime 重叠需集成验证。

- 已按 22:00 巡检授权原子发布 slots/auto_queue/01_track2_comm.env。保持既有 5 分钟 feeder 排程，跟踪 8 卡结果和卡外导出。

### 22:02 槽 006 与恢复

- task_20261219_220159_225056115327 分配 8 张 Ascend950DT_9582，56 个远端映射。48 个普通 Mode A、4 种负载的并发 Mode A 和部分 PipeUtilization Mode B 已落盘。exit=124，26 秒触及初版 25 秒超时。证据在 results/slot_006_track2_comm_a5_s8_v1_20261219_220159/。
- Strike 1 定点修复。初版 ST_DEV 将数据逐字远端写入，额外远端标量指令不属于所需的 TSTORE 对照。第二版保持 TSTORE 类数据搬运，比较普通缓存、WT_SHARE，以及 WT_SHARE + ST_DEV 完成标签。保持相同四种负载和 256 次 Mode A/B 主对照。
- 新版单卡 task_20261219_220353_22914502725 已跑通 5 组 PMU 与逐位校验。22:00 更新授权 <145 秒，v2 内层上限 110 秒、外层 115 秒，已原子替换 01_track2_comm.env 等既有下一槽。实际用时以 slot_meta.json 为准。

## 22:07 槽 007 验收

**TRACK2_COMM_READY**。task_20261219_220700_232884025646，880 八卡，exit=0，槽内 86 s，56 个远端 IPC 映射。Mode A/B 各 48 个运输用例和 8 个 Cube 并发用例，每例 256 个计时迭代，24 次预热。每卡全部活跃 AIV 都完成，两个 bank 逐位核对通过，无静默回退。释放卡后已输出每卡泳道、ms 瀑布以及 5 组 × 8 卡的 PMU CSV，每份 64 条核任务记录。

| S8 BF16 包长 | Mode A 最快路径 | Mode A µs/hop | Mode B µs/hop | B−A µs/hop | 与 Cube 并发 µs/hop | Cube 变慢 |
|---|---|---:|---:|---:|---:|---:|---:|
| 10 KiB | WT_SHARE + ST_DEV tag，14 AIV | 1.739 | 2.021 | +0.282 | 1.842 | +0.64% |
| 20 KiB | WT_SHARE + ST_DEV tag，28 AIV | 1.921 | 2.128 | +0.207 | 1.936 | +2.05% |
| 80 KiB | striped pull，64 AIV | 3.282 | 3.468 | +0.185 | 3.320 | +2.11% |
| 160 KiB | WT_SHARE + ST_DEV tag，56 AIV | 5.118 | 5.107 | −0.011 | 5.175 | +4.86% |

计时取每卡最早活跃 AIV 开始至最后 AIV 结束的批次跨度，再取最慢卡并除以批次迭代数。8 个并发用例的 Cube 时间窗都完全落在通信时间窗内。PMU CSV 的粒度为设备上的核任务汇总，逐 AIV 的搬运、等标签区间来自 get_sys_cnt 泳道。Mode A 的 native SDMA GET 为 58.763–78.118 µs/hop，Mode B 为 5.178–9.688 µs/hop。二者实际执行同一 SQE 提交和完成路径，差值 −53.585 至 −70.564 µs/hop 的成因未隔离。慢秩启动偏斜和 SDMA 设备队列状态仍待区分，不能用 Mode B 替代 Mode A 排名。

8 卡原件在 ../results/slot_007_track2_comm_a5_s8_v2_20261219_220703/。已对齐 8 行、实际拓扑、全部 256 次完成、两个 bank 逐位和 A/B 差值。该夹具没有模型 position 或 active_u_sum，整图四项机械断言仍等待 Track 1。

**TRACK2_HC640_READY**。hc_sharded_640.hpp 和 hc_exchange_640.hpp 对齐 comm_if.hpp。后者实现 ReduceScatter 到 640 列 inbox、collapse AllGather、sidecar AllGather，按 source rank 和阶段 bank 分离 ready 与 credit。task_20261219_220451_23056722479 单卡 exit=0，3 个交换 × 2 个代次 × 8 个逻辑秩全部逐字节一致，comm_fault_mask=0。真实 1017 目标 attention/FFN 共 80 组 CPU PASS，设备层 0/39 共 4 组 PASS。C28–31 负责相同 640-K 次序的局部 HF32 投影，32 个部分和按 stream-major 顺序还原再进原 Sinkhorn。该原型保留 C0–27 的职责，L1 实际重叠待整图捕获。

每 Target hop 的单秩逻辑 TX 从 573,440 B 降至 166,656 B，约 3.44×。新量含 2 × 71,680 B 的 RS/AG 与 23,296 B 的 7 份紧凑 sidecar。保留 4 × 24 个原始投影部分和以避免 FP32 重结合。上述是布局计数，未计 ready/credit、边界桥接、Draft 或实际 HCCS/HBM 流量。

### 官方 950 参考与后端边界

- DeepInfer cdd32f0 的 csrc/eplb/asc/udma_copy.asc 按已注册的对端地址和每 peer/QP 切分执行 GET，最后 qp_quiet。其 csrc/graph_timer/graph_timer_asc.cpp 的 graph timer NPU 原语仍有未实现的入口，本轮沿用已经核对频率的 AICore 计数器。
- DeepEP-Ascend f5ea304 的 csrc/kernels/comm/hcomm.hpp 中 enumerate_local_endpoints 与 init_scaleup_endpoints 的 API 调用顺序用于 Track 2 的 HCOMM 探针。task_20261219_220946_241561917169 在 880 枚举 21 个 UB_CTP，UB_CTP、UB_MEM 的端点创建与本地显存注册均返回 0。真实 URMA 还需配对远端 jetty、注册对端窗口并验证 CQ 退休。PTO 3101 门控只限制当前 PTO API 路径。
- DeepGEMM-Ascend fd5d22d 的 csrc/backends/urma.hpp 也使用已注册窗口和 HCOMM channel，DeepSelect e90f113 的 fp32 TopK 核属于 DSA 后续消费阶段。HCCS/SDMA 已有本槽实测，HCOMM URMA/UDMA 还没有八卡时延。
- **BLOCKED_ESCALATE（CCU）**。单卡与两个真实槽均重现 HcommCcuInsCreateDefault 返回 11，plog 的 RaTlv 初始化返回 528002。停止在该节点重复探测 CCU 预装。CCU 与 libhcomm 的符号存在，尚无可用的预装实例。

## Audit #3 集成实验单

- 阶段与实测：Slot 007 真八卡，10 KiB WT_SHARE + ST_DEV tag 14 AIV A/B 为 1.73914/2.02147 µs，80 KiB 64 AIV striped pull A/B 为 3.28234/3.46750 µs。同包 ring A 为 28.55550 µs，快 8.70×。并发 Cube 变慢各 0.644946% / 2.11054%。本轮冻结搬运机制，融合阶段真八卡时序待 Track 1。
- Roofline 与预期：每 rank 每 Target hop 逻辑 TX 573,440 → 166,656 B。在 4 TB/s HBM 假设下，按一次物理读计新路径仅 0.0417 µs，该值不含 HCCS、就绪和 credit。融合入口交付不预报整图节省。
- ROI：本轮是按授权收敛和逐位集成验证，后续真稳态优化遵循整图 >3 ms 时 50 µs、<3 ms 时 25 µs 门槛。保持 Track 1 排卡责任，Hcomm/CCU/SDMA 无追加尝试。
- 证伪：任意 peer/source/gen 错位、未退还复用、投影重结合、逐位偏差、C0–27 L1 污染或明示故障漏传均拒收。要求 Mode A/B 卡外构建通过、融合单卡实际命中、credit 拒绝测试通过；结果不替代真解码步的四项机械断言。

10 KiB 异常按原始记录保留。SDMA GET A/B 为 58.7632/5.17829 µs（−53.5850 µs），cached push 14 AIV A/B 为 19.1167/2.55572 µs（−16.5609 µs）。冷启/同步口径是待证假设。选路用稳态优胜直接 HCCS 测值，禁止用插桩 SDMA 时长充当无采集基线。

## Audit #3 冻结与交付

**TRACK2_CSRC_READY**。csrc/comm/comm_950.cpp、hccs_950.hpp、hc_sharded_640.hpp 已按 include/dsv41_k7/comm_if.hpp 冻结。run_fused_hc640 接收选择好的 bank 与代次，完成 RS→按源秩 BF16 归约和本地 HC→collapse AG，同步收齐原顺序的投影和平方 sidecar。退还 collapse/sidecar credit 在最后一个下游读者退出后调用。80 KiB standalone 入口保留 Slot 007 的 64 AIV XOR 分片。csrc/comm/README.md 有 Track 1 绑定、内存尺寸、布局和生命周期。

- 构建：make -j16 track2-csrc 与现有统一工程 comm_A.o/comm_B.o 均通过，设备测试通过 RDC 跨编译单元链接。Track 1 使用的两个 HC 数学头与已验证参考头 SHA256 一致。
- CPU：真实 1017 的 80 组 attention/FFN、640 次 owner 命中，逐位 PASS。
- 880 单卡：task_20261219_223501_28962156848 exit=0。Mode A/B 各验证层 0/39 的 attention/FFN，4 组 × 2 个 owner × 2 个 bank 代次，96 个角色完成，fallback_count=0。逐位覆盖残差、BF16 collapse、投影部分和、RMS 面板与跨窗口 payload。80 KiB pull 验证 7 个逻辑 peer、64 lane credits，并拒绝未来代次 credit。Mode A trace 保持零写入，Mode B 96 lane 事件齐全。其余逻辑秩使用单卡预发布窗口。
- 指令：融合 AIV 入口与可达叶子静态文本 11,628 B。将重复的 epoch wait 归并为一个共享设备函数，保留等待和 DDR 栅栏。objdump 中 Mode A 无 SYS_CNT，Mode B 的 SYS_CNT 位于采集包装。静态范围不含引擎调用方和下游 retire，整图 ICache/PMU 需实际采集。
- 实测边界：沿用 Slot 007 的运输时延；本轮单卡只验生产代码和 ABI，未宣称融合真 8 卡或整图收益。Track 1 按 S8 和真实稳态门禁接入并绑定下游 Sinkhorn。Hcomm、CCU 和 SDMA 无新增尝试。

## HC640 真八卡独立基准实验单

- 阶段与实测基线：Slot 007 真八卡的 10 KiB 独立推送 Mode A/B 为 1.739/2.021 µs。新样本覆盖生产 RS→HC640→AG 全路径，对照简报指定旧 80 层 HC+H0/H1 约 1.2–1.4 ms。
- Roofline：每 rank 每层 166,656 B 逻辑 TX，在 4 TB/s 下的单次 HBM 读取物理下界 0.0417 µs，不含 HCCS、credit、局部 HC 或副作用。实测后直接列 80 × Mode A us/layer，标为夹具外推。
- ROI：本轮为真八卡资格测量，无额外内核微调。单卡过同入口后使用 03 队列位，既有 5 分钟槽，外层 90 秒，基准目标 <45 秒。Cube 使用独立 C0–27，C28–31 保留 HC 投影。
- 证伪：S8 BF16 降精与四流 FP32 输出须与独立 CPU 公式逐位一致，按首处差异保存证据。8 rank 每个 bank 都要完成最后代次、64/32 角色齐备、故障与回退为零。HF32 和平方部分的归约顺序使用原原生整宽参照审计。缺失 Mode B 96 lane 或 PMU 即无性能结论。

- No-device make -j16 bench-fused-hc640-8c、四组 1017 CPU 夹具预备、卡外 plan 均通过。1c task_20261219_224917_31727345117 exit=0；同进程执行无采集计时、96 路 Mode B 和 PipeUtilization。单卡使用 2 组真实权重，每场景 8 个稳态迭代，7 个逻辑 peer 由本卡预发布。逐位对比 CPU 的 FP32 残差/BF16 collapse 以及原生复制版 HF32/RMS sidecar；释卡后泳道和 PMU 已解码。
- 已原子发布 03_track2_hc640_8c.env，候选 track2_hc640_8c_v1，外层 90 s，bench 进程 43 s 超时。等待 feeder 的真实 8 卡分配。

### 槽 016 首轮隔离与恢复

- 槽 016 在 8 张真实 950DT 上建立 56 个远端窗口。四组权重、独立/并发各 256 个 Mode A/B 均成功写出并通过该阶段逐位断言，原始数据在 results/slot_016_track2_hc640_8c_v1_20261219_225705/。
- 五组采集初始化按时间戳约间隔 4.6–4.9 s。Memory 已建原始目录，最后阶段缺完成收据，内层超时与当次共享槽脚本的 cap/out_dir 局部作用域错误一并保留。真八卡完整计时暂用作诊断，尾采未齐。
- Strike 1 只调整采集预算和 Cube 对照预热。PipeUtilization 保持八秩、四组权重、两种模式和全量 96-lane。四个辅助 PMU 组各采两个明确的设备，仍在真实八秩运行期间采集。生产融合对象和 256 迭代主口径不变。

- v2 单卡 task_20261219_225933_341353129799 exit=0，全链路泳道和 PMU 已释卡解码。新增逐来源 RS payload 比对与独立候选耗时收据，并在 Cube 独立计时前执行同负载预热。03 槽位已原子指向 v2。

## 槽 018 真八卡结果

**TRACK2_HC640_8C_DONE（数值与性能证据已完成）**。task_20261219_230212_343596823066，56 个远端 IPC 映射，真实 1017 attention/FFN 的 0/39 层，2 个变参 bank。8 秩 CPU 逐位校验的有 FP32 残差、全宽 BF16 collapse 和按 source 的 RS payload。原生整宽逐位校验的有 32 路 HF32 部分和、FP32 残差与 BF16 collapse 平方 sidecar。主路径 32,768 次 rank/layer 命中，comm_fault_mask=0、fallback=0、finite=true。卡外完成 96 路 Perfetto、ms 瀑布和 5 组 PMU 解码，PipeUtilization 全 8 卡，四个辅助组各 2 卡。

| 场景 | Mode A 均值 µs/layer | Mode B 均值 µs/layer | B−A µs/layer | 80 层等权外推 |
|---|---:|---:|---:|---:|
| 独立 | 40.9669 | 41.0363 | +0.0694 | 3.27735 ms |
| 并发 Cube | 40.6826 | 40.7662 | +0.0835 | 3.25461 ms |

Cube 变慢 0.466–0.499%，覆盖 HC 计时窗至少 99.967%。独立外推 3.277 ms 高于简报旧 80 层 1.2–1.4 ms，按子图算术外推约 2.34–2.73×，未代替整图真测。真实业务数据位置和 U 未进入该夹具。

**运行收尾异常**。bench 43.151 s 返回 124，槽 44 s 释卡，9.716 s 测量阶段和 5 组 PMU 全量落盘后发生。首次 016 的原始记录和第二次 018 的时限收据均保留。释卡脚本有正常退出记录，bench 清理阶段具体阻塞调用尚未钉住。后续新方案须单独冻结实验、发布新候选并验证退出。

证据目录 ../results/slot_018_track2_hc640_8c_v2_20261219_230212/。

## HC640 v3 实验单

- 阶段与实测：槽 018 四组独立 40.9669 µs/layer。core_trace 的中位数在 C28–31、post AIV、wire AIV 和闲置 AIV 分别为 41.011/41.066/41.049/41.034 µs，其作用域是入口到 credit 退休。PipeUtilization 八卡中位 AIV scalar=96.91%，vector=0.79%，MTE2=1.26%，MTE3=0.90%，I-cache miss=0.0155%。这些计数含忙等。融合调用不经过 comm_device.cpp 的 SYNCALL<Mix>。Cube 覆盖 >99.96%，结果排除 Cube 争用为主因。
- Roofline：两次 1.739 µs 的 10 KiB wire 加约 2–3 µs HC 的估算为 5–7 µs，另计真实 metadata 搬运、依赖与 credit。目标 <10 µs 即相对 018 降低 >30.96 µs/layer，80 层算术外推 >2.47 ms。
- ROI：先分别缩短 post 每 AIV 串行 8 行和 cacheline DCCI 链、旗标逐条 fence，并把 sidecar 标量重排改成批量 MTE。只读严格 bank 生命周期不变。按阶段另存 Mode B 证据并保持 Mode A 计时编译出，仅用单卡验收相同夹具和实现趋势。
- 证伪：任何 peak 迟到、代次/回退、1017 parity 差异、融合 AIV .text >12,288 B 或 8 卡 Mode A ≥10 µs 直接否决相应声明。1c 同夹具比 v2 加速才上 8c。全槽须 rc=0 且 <60s，设备解绑阶段记录独立时间点。

- v3 首版单卡（真实 1017、7 个预发布逻辑 peer）Mode A 独立 20.029–20.429 µs，对照 v2 同夹具 36.817–36.943 µs。phase_trace 显示 attention 层 0 中位 RS acquire 0.657 µs、HC post 3.077 µs、HF32 投影 1.999 µs、sidecar acquire 0.848 µs + unpack 1.316 µs、transport 角色至秩内完成 4.904 µs、下游 credit 1.107 µs。本卡模拟 peer 先发条件贡献于 RS readiness，不能按真传输测值解释。
- v3 下一臂针对上述侧带重排和完成阶段。冻结按 source/stream 顺序直接写最终 metadata 地址，以 5 个局部分组聚合 15 路状态，在有前置完成凭据时合并下游 credit 的 release fence，保留上一代证明和 BF16/FP32 数学。

- Direct metadata 单卡 task 执行记录见 hc640-v3-smoke-direct-02.log。最初失败的首个差异在伪 peer 元数据投影 split 1，原因是宿主预发布使用了 stream 下标覆盖其他 source。改为 stream×TP+source 和 rank-panel 偏移后，CPU/原生 sidecar 逐位及两个模式全链路 PASS。统一对照的单卡独立 Mode A 36.8801→20.3137 µs，v3 本卡计算和传输命中；不能把预发布 peer 结果充当真实 8c。
- Mode A 直接路径含 retire 的 AIV 静态可达文本为 10,672 B（旧 compact ABI 的另一分支未计入）。单卡探针显示 direct sidecar publish p50 1.811 µs、acquire 0.481 µs、无 unpack；rank completion p50 3.772 µs、downstream credit 0.672 µs。对照上一实现的小片 sidecar publish 0.846 + acquire 0.848 + unpack 1.316 µs。直接放置局部有收益，单卡完整时延几乎持平，须和网络放大效应分开评估。
- 03_track2_hc640_8c_v3.env 已原子发布，MAX_RUN_SEC=80。真实计时和阶段采集后用独立收据判断是否 <60 秒且 rc=0。基于已安装 Simpler scheduler_done_notifications.cpp 确认了 aclrtCntNotifyCreate/GetId、rtGetDevResAddress 和受租用的 SoC SRAM ADD/OR 路径，仅列为 v3 真机若仍由本地约同步支配时的独立验证点。

## 槽 023 真八卡 v3 与转整图

**TRACK2_HOLD_FOR_E2E**。task_20261219_232718_388104019739，880 8×Ascend950DT_9582，56 个真实远端 IPC 映射。槽内 32 s，bench 31.945 s，exit=0。测量与采集阶段 10.283 s，IPC 解映射 0.023 s，streams/free/reset 7.411 s，ACL finalize 0.0002 s，已完成释卡。

四个真实 1017 HC 样本（attention/FFN × 0/39 层）每场景 256 次稳态迭代，8 秩两代 bank 均逐位通过。CPU 对账包括按 source 的 RS payload、FP32 残差和 BF16 collapse，原生整宽对账包括有序 HF32 及 RMS sidecar。hit_count=32768、comm_fault_mask=0、fallback_count=0、finite=true。

| 场景 | Mode A 均值 µs/layer | Mode B 均值 µs/layer | B−A 均值 µs/layer | 80 层等权外推 |
|---|---:|---:|---:|---:|
| 独立 | 22.390 | 22.425 | +0.035 | 1.791 ms |
| 并发 Cube | 21.952 | 21.955 | +0.003 | 1.756 ms |

独立 Mode A 四样本为 22.357–22.423 µs/layer，比槽 018 的 40.967 µs 降低 45.35%。并发 Cube 变慢 0.150–0.174%，覆盖 HC 区间至少 99.936%。目标 <10 µs 未达到。按 80 层等权算术外推为 1.791 ms，仍高于原 1.2–1.4 ms 参照。整图收益需要真实 16K AgentX 测量。

Mode B 独立样本的阶段 P50 中位数为 RS publish 1.130 µs、post 角色 RS readiness 4.919 µs、RS acquire 0.146 µs、HC post+collapse 2.895 µs、HF32 projection 1.621 µs、sidecar publish 2.215 µs、sidecar acquire 0.634 µs、transport 角色 rank completion 3.465 µs、下游 credit 0.940 µs。各角色阶段有重叠。96 路泳道与子阶段泳道已生成，PipeUtilization 覆盖全八卡，MemoryUB、MemoryL0、ResourceConflictRatio 与 Memory 分别覆盖两卡。

原始与导出证据：../results/slot_023_track2_hc640_8c_v3_20261219_234147/。独立 HC640 夹具轮次在槽 023 收尾。后续依据 Track 1 真八卡 16K AgentX 整图 Swimlane + PMU 决定关键路径方向。

## 槽 023 归因与整图分派纠偏

- 阶段实测：独立 Mode A 22.390 µs/层。同变化的 32 组（4 样本 × 8 秩）Mode B 原始 tick 配准：入口→末次 RS 发出 3.276 µs，末次 RS 发出→末次 RS ready 3.255 µs，末次 RS ready→末次 post 完成 4.397 µs，末次 post 完成→末次 HF32 完成 3.829 µs，末次 HF32 完成→末次 sidecar ready 5.680 µs，末次 sidecar ready→秩内 done 2.047 µs，秩内 done→末次 credit 2.001 µs。每段先在同秩同迭代内相减再取 P50；阶段窗口中的其他路径可以并发，P50 之间不加和。首个带子阶段探针的样本全窗 P50 24.602 µs。
- 下限与方向：独立 10 KiB push 的 1.739 µs 没有覆盖 sidecar 及 bank 依赖；投影 lane 本身 P50 约 1.621 µs，Cube 变慢 0.150–0.174%。Slot 023 点出 post 后全投影等待再传 sidecar 的串行窗口，以及 RS/秩内收敛与 credit 等待。sidecar 的单 lane 配对 publish/acquire P50 为 2.193/0.639 µs。候选解释是跨秩到达长尾与多段本秩通知串在一起，待真整图区分其暴露比例和真实吞吐。
- 本轮纠偏范围：整图入口已经接受 Ring Pull 包，现有原生 Ring Pull HC/mesh provider 可单独按既定包类型调用。更正真实入口的传输分派，保留既有 Push/Striped 的调用行为。整图 Mode A/B 尚未落盘，本次是确定的正确性修复，不预报 ROI。
- 证伪：原生 Ring Pull 路径必须在实际 persistent 入口调用其对应 HC prep/FFN 与 H0/H1 provider。卡外确认双模式调用与链接，后续真实 16K AgentX 整图核验实际 S8、active U、轨迹、collective fault 与泳道/PMU。只用槽 023 结果解释该夹具，不另启独立夹具。

## v4 实验单（恢复真八卡专项验证）

- **阶段与证据**。槽 023 真实 8 卡独立 Mode A 22.390 µs/layer。同 rank 同轮 tick 对齐的 P50，末次 RS send→RS ready 3.255 µs，末次 HF32→sidecar ready 5.680 µs，末次 sidecar ready→rank done→最后 credit 合计的阶段 P50 约 4.05 µs。原路径每半包被 16 个 post lane 重读八个 peer tag，投影完成后才发完整 sidecar，两级 GM 轮询收敛。
- **物理下限与预期**。Slot 007 两次 10 KiB 单跳约 3.48 µs，槽 023 post 角色计算 2.895 µs、HF32 1.621 µs 可与 collapse AG 部分并行。保留 sidecar/credit 的目标 <10 µs，目标等权 80 步节省 >0.99 ms。采用 SDK 租用 SoC SRAM 精确计数归并 readiness；sidecar 两个 sender 分别发送两条 projection stream 及一种平方，独立依赖其投影完成计数。
- **ROI 与范围**。v4 优化只接显式计数器的生产融合入口，保留 Track1 当前包兼容与固定代次。优先拆分 RS 到达、post 完成、projection 两组、rank done 五个同步点。可达 AIV .text ≤12,288 B，60 s 内 clean exit。
- **证伪与覆盖**。真 8 卡四组 1017、两 bank、256 次/场景，所有 rank 的 RS/BF16/FP32 与原生 HF32/RMS 逐位通过。任何计数器超代、ACL 分配失败、错代或缺 credit 立即显式报错。保持 Mode A 内循环无探针，Mode B 用同签名分段采集。只有 1c parity 后发布 v4，真 8 卡独立 Mode A ≥10 µs 记为目标未达。

- v4 生产代码已完成第一版。16 个 SDK 租用 CntNotify 字按双 bank 持有。每个 RS sender 代实际源/half 做一次 epoch 检查再累计 SoC SRAM，到 8 后唤醒 post；每 half 的 16 个 post 任务与每组 2 个 HF32 stream 各有精确计数。16 个 wire 角色（14 remote + 两个本地 half）直接累计 rank 完成。元数据按两流投影及对应平方组发布。单调门槛接受原 bank 的完整前序代次，epoch 读回和 DDR 栅栏均保留；故障只在显式 SoC fault 字传播。
- Mode A 实际可达 AIV text 8,492 B（含 retire）。通过 make -j16 与卡外 plan，1c task_20261219_235241_49595930577 已排队。v4 活跃测试目标编译为必选 SoC SRAM，未配置资源或收到错误计数会报错。

- 静态兑现检查：槽 023 每层 32 个 post lane 各读取 8 个 RS epoch，至少 256 条分散的 GM tag 读（含重复观察，不含忙等）。v4 由 16 个实际 peer/half 角色各检查同一代一次，完成后用片上计数唤醒 post。metadata 每 half 从 4 投影流 + 2 平方组改为 2 流 + 1 平方组，实际 wire 字节数不变。AIV Sidecar 依赖两个对应 stream ready，rank done 用正确 bank 的严格 16×ordinal 条件。CPU 边界检查遍历 8 rank、272 代数与各源 stream/row 索引均通过。设备值与节约的时间仍待分配。

- 00:09 已原子发布 slots/auto_queue_1c/03_track2_hc640_v4_1c.env，CAND_ID=track2_hc640_v4_1c、RUN_ONCE=1、MAX_RUN_SEC=45、MIN_REMAIN_SEC=30。原单卡 task_20261219_235241_49595930577 保留。两路通过同一指纹与单卡数值、96 路 Mode B、PMU tail 校验后原子发布 03_track2_hc640_8c_v4.env，Phase 3 可当槽接续；另一条已获授权的任务发现同指纹凭据可复用，不调用设备核。
- 单卡交接检查收紧为真实 1017 两组、每场景 8 次、恰好 64 次命中。独立八卡候选须有至少 60 秒剩余预算才开始，覆盖 Slot 023 的 32 秒实耗及完整采集和清理。卡外检查通过，涵盖指纹、旧证据拒绝、命中缺失拒绝和隔离目录内原子发布。00:26 原 1c 和 Slot 027 均 pending，八卡仍由 256K 任务占用。
- 释卡后的阶段分析现直接从同秩同迭代的原始 tick 输出逐秩端点间隔，供 v4 对同口径的 Slot 023。卡外用原始 Slot 023 重算独立场景的 32 个秩/样本组合，复现上文七段 P50。投影端点只取 C28–31，credit 端点只取实际 wire lane。
- 当前共享槽先扫八卡队列。Track 1 的 02 候选已在队列且上限 145 秒。如先开跑且余量不足，v4 由下一合格槽接续。保留 Slot 027 与 028 已排任务，保持 Track 1 的现有顺序。
- 真八卡入口启动前重新检验单卡批准的四件构建指纹与证据，避免排队期间被覆盖的二进制进入正式测量。卡外已测试同指纹通过和变更指纹拒绝。00:50 原 1c 和 Slot 027 仍 pending，v4 尚无设备结果。
- 00:54 的 880 队列快照显示 8 张已分配、0 张空闲。运行中的 256K 任务仍占整机，原 1c 与 Slot 027/028 仍 pending。Phase 2 单卡候选持续可见，等待单卡成功凭据后发布真八卡 v4。卡外观察器已接续，会在相应槽释卡后导出落盘的泳道和 PMU。
