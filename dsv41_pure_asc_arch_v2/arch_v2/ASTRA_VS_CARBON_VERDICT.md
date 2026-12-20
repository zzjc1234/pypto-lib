# Carbon 红队复核 · 950DT / Slot 531

**裁决**　保留端口与末读契约，阻止单窗原型直接接设备。**不执行“先发 Ready、再把全部 Gather 后移”**。531 的 H1 表观增量主要随 inverse 迁入而移动。普通层按同一末点净缩短 89.989 µs，仍因轨迹未解释而 HOLD。本轮只做离线复核，未改业务核、未排卡。

[原审计](CARBON_AUDIT_20261220.md)｜[F = flow.hpp](include/flow.hpp)｜[D = decode.hpp](include/decode.hpp)｜[531 冻结源码](../../pure-asc-k7-wt/astra-max-hc-barrier/build/astra-flow/src/)｜[原始回执](../results/slot_531_astra_mla_v1_gather_flow_8c_2f5ec34_20261220_214421/agentx/)｜[离线复核件](../../pure-asc-k7-wt/astra-max-hc-barrier/build/carbon531/)
下文 H 为 `csrc/runtime/target_onehop_device.hpp`，K 为 `track1-engine/src/models/deepseek_v4_1_flash_lowlat/kernels`。531 的 sources.sha256 与 artifacts.sha256 均校验通过，PC 引自同构建 `graph/modeB-image0.sass`。531 未编入 arch_v2。

## 1　图编译器七项

|Carbon 项|实证裁决|采纳的接口约束|
|---|---|---|
|1　跨层拼接 **[PARTIAL]**|F:9,58–68,154–205 的 64 位窗无导入导出。g++ 实例化 105 节点在 F:60 拒绝。D:35–44,47–59,101–107 实例化后 Source 为 54 点/74 边，L1/UB 148/106 KiB 正确，bound **30/54**。X4 与 EarlyKey 在 80 KiB，SparseKey 在 112 KiB，两者各有输入。展开物理队列，W13Read→FirstW13→Activation→V1 同队列末写保护了该例。真正缺的是 **NextW2 末读 MTE1→下窗 W2Bank 覆写 MTE2**，同占 [0,64) KiB。两端从零编号本身不能证明已撞票。|禁止裸拼。跨窗传递未退读者、寄存票、代次和物理 owner。531 另有 K/mla_stripe.hpp:365–369、mla_carry_flow.hpp:134–147 的 Open 15/31 门控。|
|2　空路径 **[PARTIAL]**|F:101–103,169–171,195,205,245–253 信任复合体自身桥接。离线构造 UB 读 V→空体 V/MTE3→覆写 MTE2，编译仍返回 ok、WAR 为 covered。Source 12 条 WAR 消掉 9 条。**具体必炸反例不成立**，单删 WindowPV 内桥，MTE1 仍经 SparsePV→Fold 接到 X4，空 Window 本身也无对应读。531 的 #116.162 只有 24 簇，另 8 簇仍跑 Sparse，K/mla_stripe.hpp:392–423 明确保留末读。|对所有合法 mask 的必经边取交集后再消边和复用票。空体发显式 first→publish 桥，或独立编译空图。|
|3a　多输入 RAW **[CONFIRMED]**|D:74–79、F:13–17,169。转储得到 Head→Score 为 FIX→MTE1，EarlyKey→Score 也落 MTE1。GM 的 Q 必须先在 MTE2 取，531 K/mla_stripe.hpp:374–381 在 TLOAD 前收两票。|改为每输入 `read(view, first_use, last_use, writers)`。拆出 QLoad→QExtract，禁止按节点共用 first。|
|3b　WAR **[CONFIRMED]**|F:143–147,169 返还端是最终发布队列，收端是首读。D:76,79,101 的两条边记录 FIX→V，实际要 MTE1→MTE3。两条均已 covered，本例没有发出两次实体等待。|输出另记 first_write 和 visible。归还按 last_use→first_write，UB 的量化可先发。|
|3c　跨簇 **[PARTIAL]**|IndexQ→Offers 只有本簇 pair，Head 也缺 PlainQ 与 RotatedQ 的发布者集合。见 D:74–87、K/mla_stripe_front.hpp:155–160,223–227。H1K 已经经 D:66–75 的 KReady→X→RawReady→Inverse 到达 IndexQ，不缺第二次全体等待。实际索引还读权重因子和当代索引，见 target_model_packets.cpp:134,152–154。|显式声明每个 GM 切片的写簇及可见性。补 IndexQ 与旋转尾的真实汇合，只在最后一个必需输入上等待。|
|4　工具链 **[PARTIAL]**|Makefile:107 与 frozen/build.log:1 确用 C++17。CCEC 9.3.0、clang 15.0.5、dav-c310 原参数 `-dc` 下，17 编 F:78,145 失败。**[FALSE] 只支持 17**。20 单独编 consteval、using enum、结构体 NTTP、模板 lambda 和 bit 均成功，目标 ELF 写出 202002。20 编 decode.hpp、单独 array、含 pto-inst.hpp 的核均在 GCC 12 `bits/stl_pair.h:326,330` 报 operator= 重声明。17 的 PTO 核成功。|主机 C++20 生成只含整数常量和定长表的 C++17 头。设备侧不带 STL 图。|
|5　物理空间 **[CONFIRMED]**|F:23–31,77–90,128–141,179–181。两个不同侧各 129 KiB 复现 capacity，32 KiB 改 16 KiB 报 alias，V→V1 报 endpoint。真实 K/mla_pipeline_contract.hpp:35–40 有 424–440→424–506.5 和 42–74→42–75 的异尺寸复用。|按物理 V0/V1 分池，V 表示两份实例。按区间交集生成 WAR。V→V1 要投影到同侧，不能给 V1 读 V0 的 UB。|
|6　标量 **[PARTIAL]**|D:60,66,71,83,92,94,95,102 的 Source 有 8 条 S 输入，普通层 7 条，D:53 的 Ids 无等待。即使按 8+30 层简单套用也只得 274 个声明点，fresh 与多组另计。531 有 MTE2 收票，也有 H:215,222,254 真正的 S 等待。**[FALSE] 恒为 320 次断流**。|纯数据依赖移到消费队列。DDR 发布、错误分支和地址计算需保留真实标量因果。|
|7　冗余发票 **[CONFIRMED]**|F:144–147 正序遍历，构造 A→B 且二者读同槽时，A/B 都获实体返还票。F:193 仅按有向 pipe 对筛 event，会把独立核的票池合并计数。|先求不可互相支配的末读者集。event 按物理核及管线对着色，簇内双侧和 FFTS 分别验全员退票。|

复核入口为 [编译矩阵](../../pure-asc-k7-wt/astra-max-hc-barrier/build/carbon531/compile.py)、[负例](../../pure-asc-k7-wt/astra-max-hc-barrier/build/carbon531/static.cpp)、[双窗可达性](../../pure-asc-k7-wt/astra-max-hc-barrier/build/carbon531/pair.log)。原 RFC:43,49,97 写了使用前提，原型没有强制执行全部前提。

## 2　531 的 H1 账单

**[FALSE] 用 217 减 17.5 推出 H1 吞掉约 200 µs。** 531 六步 A 4,273.847，较 527 少 72.642，较已换 V6 的 530 少 17.434。配对 A/B 为 4,350.201/4,486.311，探针 136.110。531 用 2f5ec34，B 的 ΣU=952，527 为 954。**−217.154 是 B 对 527 的局部切分**，不能和六步 A 对 530 相减。531 引擎 rc=0，审计 rc=1。

[重解码](../../pure-asc-k7-wt/astra-max-hc-barrier/build/carbon531/raw.py)按 lanes.bin 有效计数读取 8×96 道 QIHH，共 1,956,496 戳。每秩同钟先做差，再对 30 个前驱 H1→普通层边界求和、八秩平均。E 为末结束，S 为开始。下表单位 µs，基线取冻结的 [527 逐秩端点](../../pure-asc-k7-wt/astra-max-hc-barrier/build/astra-flow/replay527/astra-frontiers.json)。

|同一批交接|527|531|变化|
|---|---:|---:|---:|
|E86 末 Restore → 下层 E2|388.291|515.457|+127.165|
|下层 E2 → 末 OB #5.100|836.953|619.798|−217.154|
|E86 → 下层末 QA #91.145|468.998|475.555|+6.557|
|**E86 → 下层末 OB**|**1,225.244**|**1,135.255**|**−89.989**|

- **[CONFIRMED] 切点移动 120.608。** target_dispatch.hpp:180–183,220–226、engine_device.cpp:131–137,264–272 和 H:1082–1094 把下一层 8 个 V0 inverse 包在 mesh1 内，carry 的 attention_hc 直接返回。239/240 次 E2 在这 8 道，240/240 已晚于 QA。E2−QA 从 −80.707 变 +39.901。30 层到发布、放行、平方和、输入释放、QA 各段增量依次 +0.967、+1.183、+3.381、−3.789、+4.816。全 40 层 H1 +152.815 不能全归给 Gather。
- **原始戳例**　r0 L2→3，E86=2065136799859553 ns。相对它，lane39 的 #118.0 为 [−1301,+601]，#28.1 为 [+609,+2188]。本秩最晚 E45.1 +5207、E117.1 +9058、E109 +13012、QA +16311、inverse +17643、E11 +17675、E2 +17927、OB +41114。QA 已在 H1 包络内完成。
- **[PARTIAL] 发布顺序属实，“卡死 Ready”不成立。** H:89,234–261 的发布者为 AIV7，即 lane39。B 镜像 0xdc934 先发本地 FFTS #10，0xdc98c 调 Gather，0xdc9f0 才等 #10，0xdca74/80 写本秩 ready 并 DSB。对端自行观察。K/mla_carry_flow.hpp:44–99 有两侧各两片，每片 32 键。每 V1 是 **512 B ID、最多 128×320 B**，负 ID 跳读。0x16c3c/40、0x16d28/2c 等索引与掩码，0x16ec4 只发数据票，未等全部 payload。
- **[FALSE] 修法一可回收整段 Gather。** 发布核发令累计 58.267，但 218/240 次发完早于末 Restore，236/240 次进入 #28 等待早于最后一核进入 #94.2。固定其他到达，逐层累加正部 `S28.1−max S94.2` 仅 **0.105 µs/秩**，逐层取最坏秩再加也仅 0.840。#94.2 起点早于 #10 到达，这已宽估直接排队项。把整笔工作放到发布后还会推迟发布核自己的 #14。
- **[PARTIAL] V1 先排 K，未证实远拉被它拖住。** H:189–225,655–695 先投 #14、排解码、发首条 #103，再发七条 #104，#67 只记发令。#117 经 0xddd80、0xddde0 的 MTE2→V→S 收齐，含 V 排队。7,680 次 K 发完到首条发令中位 966 ns，最小 592 ns。末 E117 的 V1−V0 中位 **5.5 ns**，最大 86 ns。只消 V1 尾差、冻结 V0 时正部共 **0.398 µs/秩**。七个无 Gather 的 Source 前驱每跳 E45→E117 均值 4.038，普通为 3.945。
- **[FALSE] 修法二已能兑现大额收益。** 30 层 E45→E46.2 比 527 多 2.675，含 post。连同上游 E86→E46.2 总共只多 4.825。无 K 完成独立戳，无法识别两侧共同承受的 MTE2 争用。把 K 搬到第八笔之后若仍在 event0 前发，post 反会等 K。若在其后发，须另排 data-ready、decode 和故障排空。上述直接差额不可相加，**两步对 Mode A 的净收益均不可识别，预算计 0 µs**。[逐项统计](../../pure-asc-k7-wt/astra-max-hc-barrier/build/carbon531/times.log)

## 3　漂移与另外两份补丁

- **[PARTIAL] 21 面与 8 面值得对拍，1 ULP 翻转未证实。** 五阶段×八秩 steps.bin 与冻结 528 全同。531 首四 [284,305,5117,277]、305、finite、fault=0、A/B 同轨通过。八秩六步 ΣU 均为 [922,979,897,1018,807,770]，相对 527 为 [+16,−1,−117,+183,−2,−66]。warmup 0 的 U 在 L0–7 相等，L8 首异 26→25，warmup 1 的候选下标 2 从 492→521。U 相等不保证专家 ID 相等，L8 还是 Source。外参下标 4 的 264/566 差异另列。
- **[FALSE] 能直接从本槽 Diagnostic 离线证毕。** K/mk1_merge_tiles_bulk.hpp:20、mk1_stage_merge.hpp:395–402 是 5+16，mla_stripe.hpp:15,145,533–552 做局部折叠。531 的 mla_stripe_resident.hpp:65–67 实例化 `vector<false>(…,true,…)`。第 502 行只是 V→MTE3。dump 要求 Diagnostic 且 !output，随后 return。本槽只有状态、回执和事件环。缺同一输入的原始 (m,l,n)、mask/物理键、sink、量化码以及 Gate 分数。先锁 L3 起首个异值，再以同一组 21 片重放两种归并，逐层传到 L8 查第 6/7 名、tie-break、专家集合与 U。逐张量 finite、rel_l2≤1e−4、cos≥0.99999，不能按推测放行。
- **[PARTIAL] agy v1 的 count 可早见，但“已发生消费竞态”不成立。** 取独立树 agy-hc-comm-rewrite 的冻结提交 `62b0f6a`。target_router_fast.hpp:335–341 的三写与 ST_DEV 对应其 B 镜像 0x11f284/2a4/2dc→0x11f2fc。engine_leaves.cpp:286–289,321–336 在 Plan 前已等 MTE3→S 并 DSB，target_t8.hpp:50–59 作全员交接，消费者在后读 count。只允许 Plan 作发布点。若 count 要独立发布，把现有屏障前移到 ST_DEV 前。
- **[FALSE] bias 已被踩坏。** 同文件 26–30,201–237,257–277 的 [1536,3072) 确与 Compact 地址相交，engine_leaves.cpp:254–286 已先退休 Top6。**[CONFIRMED]** 305–319 是 8×6 标量循环，slot_map[e] 无保护。120–149 正常候选 0…383，但无效哨兵是 INT32_MAX，169 已先 gather。非法值应在第一次索引前置故障、同退，禁止钳到合法专家。**[PARTIAL]** 未找到外发同名 .diff，不能确认其空文件说法。本机 [v1 冻结补丁](../../pure-asc-k7-wt/agy-hc-comm-rewrite/build/hc-comm-v1/frozen/source.patch) 实长 69,703 B。

## 4　四刀与排程裁决

1. **[PARTIAL] Shared 仅余 Down 的部分窗口。** H:1298–1310 的 18 簇 #108 共 119.188 µs，320/320 次已完整嵌入首 Gate→Plan 的 380.561。engine_leaves.cpp:250–257 的五道 #76 均早于 Plan，末 Act→Plan 共 100.450。再要求所有 HC 投影 #56.1 退完仅剩 22.453。180 是目标。v18 `37be767` 的 engine_leaves.cpp:135–150 已前移 Down 权重，hybrid_scatter.hpp:393–414 的 compute 仍在首包区。按簇末读分批接管第三槽，不能再记 110–150。
2. **[PARTIAL] 可改最重簇分配，已有 LPT。** include/dsv41_k7/moe_scatter.hpp:13–21,51–53,72–121 已按 128/96/64 降序、列宽与包数择轻。531 实际 U=19…31，三片共 57…93 个 job，40/40 层 32 簇都有工，262/320 个末 #80 在最大列宽簇。固定分片做整数装箱，约束 ≤6 job、≤56 包，U=22/23/24 的 17 层峰值 256→224，U=27 一层 288→256。峰宽和 9760→9184。即便假设 #80 整窗按峰宽同比缩短，情景值仅 33.948 µs，非上界。32–48 包必须另改数据布局与 K 分包。
   - **[FALSE] 22.5 KiB X4 可直接替换。** hybrid_front.hpp:43–49,57–72 按 token×6 选择不同 LUT 并调整 scale。grouped_w13_adaptive.hpp:58–72 是 48×(2560+160)=130,560 B。原 FP8 字节已占 40 KiB，不能删掉五个分量。v18 engine_leaves.cpp:164–169,253–260 已提前发读。需证明等价编码、解码和规模收益才重开，120–170 无依据。
3. **[PARTIAL] 双侧分摊可行，Source 预取已大部兑现。** 531 的 #118.2 仅 lane32,34,…,46。其余 24 簇 V0 仍做 W2 Restore，进入 #94.2 相对末 Restore 仅早中位 168 ns。改分工须换 K 的 +16 归属、Open/Free、UB 末读。resident_native_unified.hpp:221–236 和 K/mk1_back_syncall.hpp:22–27,205–215,326 已预装全部 OA 与 3/4 OB，#4.125 命中 2,048 次，64/64 个秩层的预取末点早于 #12 末，中位 5.450 µs。77.857 MB 中已前移 **67.043 MB**，余 10.813 MB 受末读约束。60–90 未证。
4. **[FALSE] 128 MiB 锁住双 LM 词表。** draft_binder.cpp:66,185–193,318–325 两头同一地址，每秩 5120×16160×2=165,478,400 B，超过 Ascend950DT_9582.ini:28 的 134,217,728 B。103.72 MB 取错项。draft/lm_head_k7.hpp:53 权重本来就用 NotAllocKeep。**[CONFIRMED]** CANN include/pto/common/type.hpp:332–338 定义值 4，npu/a5/TLoad.hpp:19–34 传给 DMA。PTO-AS 0.80 实编 transfer_l2_hints.pto:31 生成 TLOAD 同枚举。CCEC 17 实编 16×16 GM→UB，[反汇编](../../pure-asc-k7-wt/astra-max-hc-barrier/build/carbon531/NotAllocKeep.asm) 0xb8 置 X3 高半字 0x4000，0xc0 发搬运。按 [A5 策略定义](file:///data/pyptouser/zhouzhaojiacheng/hw-native/pypto/docs/zh/dev/language/05-cache-policy.md#L36)，Keep 不分配且保持已有行，Persistent 也可被替换。531 仅有 PipeUtilization，未量驻留或 25–40 µs 收益。

**[CONFIRMED] 两层契约可落地。[PARTIAL] 自动最优仅限给定模型。** 上层 C++20 管跨组端口、分支证明和滚动租约，下层 C++17 原生核导入统一发票表，内核也须申报私有票、热体和区间。20 端口只作起点，两个相邻窗要加循环回边，长寿命 Source 索引、三份 tap、跨步 Done 不能随窗清零。noinline 不能保证 12 KiB。
本机 `~/hw-native/.venv/bin/python3` 的 SciPy 1.17.1 / HiGHS 1.12.0 已解 [531 r0 两层周期子图](../../pure-asc-k7-wt/astra-max-hc-barrier/build/carbon531/rcpsp.py)。20 点、62 个互斥二元选择、106 条约束，固定外部延迟，首轮 0.046 s，status=0、gap=0，整数回代通过。这里只验证可求解性。全图必须另计队头阻塞、跨秩慢尾、L1/UB 活跃区间、读带宽共享及发令与完成的区别。

## 下一步立即执行清单（收益与风险顺序）

1. **合入阻断**　先闭合 L3–8 同输入数值链。保留 531 末 Restore→wire 的改善，禁止用漂移轨迹晋升。
2. **全图高杠杆**　先做双窗接口和 C++17 生成物，强制检查 NextW2 跨代归还、空体桥、逐输入 RAW、逐槽 WAR、跨簇写者覆盖，反汇编核对两镜像。
3. **可量化、低改动**　将四个 U 的装箱表与按簇释放 Shared Down 联合排程。先验权重包、结果区、最慢簇和末 Restore，单项不单独排卡。
4. **降级或否决**　双侧 Gather 仅保留离线排程选项。停做发布核硬后移、重复 Source 预取、删 X4 分量和全词表锁 L2。
