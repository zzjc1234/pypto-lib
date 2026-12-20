# DeepSeek V4.1 Flash (K=7, S=8, Pure TP8) on 8× Ascend 950DT — Round-2 Single-File Context for Carbon

> **Use Instructions**: This single markdown file is 100% self-contained (zero `.zip` needed). It contains:
> 1. Astra max's full empirical cross-examination (`ASTRA_VS_CARBON_VERDICT.md`) of your Round-1 audit;
> 2. Exact real 8-card & 1-card silicon numbers for Slots 520–535 (`SILICON_EVIDENCE_SUMMARY.md`);
> 3. Full hardware axioms & closed `2,387 µs` Roofline (`FORMAL_ARCH_ROOFLINE_COMPARISON.md`);
> 4. `arch_v2` RFC + `flow.hpp` + `decode.hpp` + `wire.hpp`;
> 5. Local `SciPy 1.17.1 HiGHS` cyclic RCPSP script (`rcpsp.py`), Slot 531 raw timing dump (`times.log`), and `NotAllocKeep.asm`.

## Round-2 Questions to Answer (Anchored Strictly to Verified Real-Silicon Data Below!)
1. **Agree / Refine Astra's Two-Tier Host-C++20 → Device-C++17 Table Generator Spec**: Given Astra's exact verdict on your 7 `arch_v2` critiques (especially `NextW2 MTE1 → W2Bank MTE2` cross-layer missing edge, mask-intersection empty-branch rule, per-input `read(view, first_use, last_use, writers)`, `last_use → first_write` WAR, `UB_V0/UB_V1` + heterogeneous interval reuse, and emitting pure C++17 constant tables for CCEC to avoid GCC 12 `stl_pair.h` clash), what exact minimal spec should we lock TODAY so all 3 tracks can code immediately?
2. **Where Does the REAL `-1.90 ms` (`4.29 ms → < 2.40 ms`) Come From Now That Already-Done Ideas Are Ruled Out?**
   - Current `main v18` = **`4.2913 ms`**; `Slot 531` (`V1 Gather`, pending L3–L8 offline 21-vs-8 attribution) = **`4.2738 ms`** (`-72.6 µs` vs `v17`, `-89.989 µs` closed `E86→OB`); combined projected `~4.22 ms`.
   - `commHC` on the old `target_onehop_device.hpp` skeleton just hit 2-Strike zero-gain (`Slot 534 = 4.2900 ms`, `Slot 535 = 4.2893 ms`, where `H0_only` regressed `+68.6 µs`, `Gate→Plan` only `-15.3 µs`, `H1 -0.5 µs`).
   - Already-done / falsified ideas (DO NOT re-propose): `Shared W13` during Route (already 320/320 done), `Source OA/OB` prefetch (67/77.9 MB = 86% already done), `128 MiB L2` pinning dual LM vocab (`165.48 MB > 128 MiB` and `NotAllocKeep` already used), `22.5 KiB X4` (raw FP8 alone is 40 KiB), `Slot 531` `Hc80Publisher` reordering (`0.105 µs/rank` max).
   - **Real untouched walls left to smash**:
     - **`H0 + Route + H1 = 1,346 µs → ≤ 552 µs` (gap `-794 µs`)**: `H0_only = 618 µs`, `Gate→Plan = 385 µs`, `H1 = 511 µs`!
     - **`MLA + Source = 1,433 µs → ≤ 710 µs` (gap `-723 µs`)**: `Source 8L = 478 µs` (untouched!), `MLA 30 plain` still `~620 µs` (`20.7 µs/L` vs `<13.3 µs/L`)!
     - **`MoE = 1,008 µs → ≤ 795 µs` (gap `-213 µs`, cold read floor `724 µs`)**: `Shared Down` compute + HiGHS 18-layer bin-packing (`~34 µs` scenario) + remaining `to_nd / W2 tail / MTE2 71→90%`!
     - **`Tail = 551 µs → ≤ 280 µs` (gap `-271 µs`)**: `Draft Attn 148 µs (49 µs/L)`, `Draft MoE 110 µs (53% AIC Scalar)`, `Draft HC 104 µs`, `accCtx + mkv 93 µs`!
     - **Global `Imiss` (`AIC 8.2% / AIV 10.5%`) & `Scalar` (`27%`)**!
   - Give concrete, **hardware-legal, non-redundant algorithmic rewrites** (plus exact HiGHS MILP model extensions: FIFO MTE2, shared HBM bandwidth, L1/UB intervals, cross-rank tail) that genuinely move `4.29 ms → < 2.40 ms`!


---

# SECTION 1: ASTRA_VS_CARBON_VERDICT.md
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


---

# SECTION 2: SILICON_EVIDENCE_SUMMARY.md (Slots 520–535)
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


---

# SECTION 3: FORMAL_ARCH_ROOFLINE_COMPARISON.md
# 950DT · Pure TP8 S8 · 架构极限与 2.40 ms 判定
基准为 1017、AgentX 16K、K=7、Device Engram、8×950DT，Git bc59441，Slot 511。时间用 µs/步，容量用 KiB，流量用十进制 MB/秩。A、B、C 表示架构，计时方式写全 Mode A/B。
**裁决**　主攻 C 的可分组流水，底座保留 A 已验证的跨层预取与 Source，由 B 提供局部在线归并。B 继续作为必须对齐的挑战者。撤回以单卡 40.31 对八卡 29.56 判定 B 劣势的推论。可证明 C 放宽了哪些依赖，现有数据不能证明某个具体 C 实现严格快于 A、B。
**整图优先级**　HC 交接与 MLA 输入一起定接口，第一轮先量 H0/H1，再量 C 的后半程。MoE 冷读、Draft 尾部并行推进。按下文其余项恰好用满预算，MLA 只做到 18 µs/层仍差 187 µs。单砍 HC 800 µs 后六步均值仍为 3.609 ms。

## 1　同口径实测与可比边界
- Slot 510 普通 stripe v2，设备 0，同一 1017、同一输入、同卡重放旧 Slot 358 核。L02/L20 的 Mode A 暖启动分别为 43.114/45.046 → 33.406/32.855。两层均值乘 38 为 1675.035 → 1258.955，**同口径节省 416.080**。16 次单 launch 同址除 16 为 40.802/42.758 → 30.596/30.570，外推省 425.475。五前缀和最终数值门禁通过，strict_bitwise_parity=false。
- v2 单独测量。固定包 (T16−T1)/15 为 28.029，包含轮间 Mix。变描述符及输出、同权重的 PMU 窗为 33.870，16 套异址全权重为 40.306，配对增量 **6.436**。只轮换 QA/KV 为 37.021，整个 Front 为 39.057。两者增量不可相加。全轮换 ACL 为 41.285，另一个 distinct_16 试验为 45.803。11 臂×16×2 层×2 模式共 704 个 wire 检查通过。
- 全轮换 PMU 内 MTE2 忙 21.826、非忙 18.480、MAC 忙 3.230，固定权重为 12.815、21.055、3.256。MTE2 多忙 9.011 而墙钟只多 6.436，已发生重叠。0.31% 是常驻增量 AIV I-miss。没有「预取后可直接减去 9.011」的等式。
- Slot 511 Mode A 六步 4408.774，ΣU 依次 906/980/1014/835/809/836。配对单步 Mode A 4481.166、Mode B 4603.077，Δprobe=121.911，均为 ΣU=954，Draft U=11/8/5。8 秩首四 [284,305,5117,277]、305、A/B 同轨、finite、通信零错成立，外参第 5 词为 566、实际 264。PMU AIC MAC/MTE2/Scalar/I-miss=12.01/36.67/26.78/8.04%，AIV V/Scalar/I-miss=8.04/27.14/9.78%。
- 实测 A 普通层以首 AIV 入场到末 wire 为 29.562，首 AIC 入场为 34.667，以下用上一阶段末戳切分为 27.899。B 的 28.029/40.306 含单卡输入回放，缺少 W2 预取、端到端 H1、同代 Source 与多秩竞争。**B 已赢旧 358。B 与 A 的对齐差值未知。未对齐是对比设计缺口，损失多少尚未识别。**

## 2　可证明的界
- 资源取本机 CANN 9.3.0 的 Ascend950DT_9582.ini 第 19–65 行。32 AIC、64 AIV，1650 MHz，L2 128 MiB。每簇 L1 512、L0A/B 各 64、L0C 256。每 AIV 物理 UB 256，按可排 253952 B 即 248 校验。单秩 HBM 规格 4000 GB/s。Slot 428 的 384 MiB 真实 W13 三槽 Drop 109.636 µs，即 3.67264 TB/s，混合三槽 3.6396。实测吞吐是服务率样本，4.0 才是本文假定的规格上界。
- 通信域限定为 880 已验证原语。CCU rc=11、跨卡 Notify 507001/507011、SDMA GET 77.556 µs 不进入候选。64 AIV 直接从 peer 拉到 UB，每个 2×320 owner 每秩 1280 B，8 秩 10240 B。禁本地 GM inbox、7/8 路 TRY_WAIT 及软件 GM 全核轮询。80 个单调槽×双步环，必须保留代次、exact-once、故障同退、最后读者和 Done。FP32 顺序松绑不允许改变最终 BF16、MXFP4/8、RoPE、掩码及 eps=1e−20。
- 定义节点 v 为具体秩/簇/片的搬入、运算、发布或回收，生产者写完、可见性、消费者依赖、末读后复用均为边。对每一合法排程 σ，把同资源独占次序也写入图。下界递推 L(v)=d⁻(v)+maxᵤ[L(u)+ℓ⁻(u,v)]，T_DAG=max_v L(v)。d⁻、ℓ⁻ 仅用已证最短服务时间，未知项取 0。等同一发布的 64 个等待不得串加。
- T_HBM=D_miss,min/B_max，T_MAC=Σ类型 Fᵢ/Pᵢ,max（同一 Cube 管线），T_VEC=maxⱼ Vⱼ/Qⱼ,max，T_sync 为不可重叠控制服务下界。另列 T_link=maxᵣ Dᵣ,remote/Bᵣ,link,max。T_res=max(T_HBM,T_MAC,T_VEC,T_sync,T_link)，**T_limit=max(T_res,T_DAG) ≤ T* = inf_σ makespan(σ) ≤ T_obs**。每一时刻各存储池内活跃区间不得别名且字节和≤本地容量，违反即丢弃排程。对架构族取可行排程下界的下确界，不能把一条排程的串行边强加给其他排程。
- 定义 T_impl=T_obs−T*，故 0≤T_impl≤T_obs−T_limit。下文给出可观测分解与余量上界。把实测忙周期当最少发射周期、把 T_obs−T_HBM 全叫可消除等待，均不满足此定义。单步 PMU 只给整核忙率，不能唯一反演各阶段 MAC、V 或 fence 的独占时长。
- 实测同步尺度。Slot 511 逐秩同钟最后生产者到首消费者，320 组 #107→#74（AIV FFTS 9→local 7）min/p50/max=186/220/241 ns，#8.96→#8.97（AIV FFTS 14）74/78/1689 ns。8 秩 #112 已前置 Target Norm，#38 内含 PIPE_ALL、DSB、SYNCALL〈Mix〉，末入到首出 142/163.5/207 ns，末入到末出 192/212/257 ns。均含指令与戳开销，不能作为全图固定单票下界。v15 普通 HC 并无每跳一次完整 Mix，删去上述两个 FFTS 间隙的算术上限合计仅 12.36 µs。
- 80 跳净远端 80×7×81920=45.8752 MB/秩。旧 Slot 358 #67 归因 226.805 µs 对应约 2.835/跳，Slot 007 独立 striped PULL 为 3.28234。511 的 #67 在 MTE2→V 发射后即打戳，尚未收齐传输，#46 含随后等待。2.83 用作冲刺假设，不能证明 226 是 511 可扣除的纯传输，或物理必需时间。

## 3　A、B、C 的等工作量比较
**共同的数学依赖**　令 r 为行、h 为头、i 为 KV 分片、g 为一对头。输入 RMS 的全行平方和必须先于对应量化，QA 全 K→QNorm 全行平方和→QB 对应列→该头 RoPE。KV 独立投影，新键遵守行因果性。Source 层的实际索引必须先于引用它的 Sparse。历史 Window 可先读。每片 QK→mask/softmax→PV，合并 (m,l,n) 时以 m=max mᵢ 归一，l=Σexp(mᵢ−m)lᵢ，n 同理，保留 sink 和空片规则。分母完整后才可做原后处理、BF16/MXFP8 和 OA，OA 完整输出量化后才喂 OB。
- 五投影每秩每层含 scale 的 QA+KV/QB/OA/OB 为 9.461760/5.406720/4.325376/5.406720 MB，共 24.600576。三者共同的全冷服务界为 **6.150144 µs**（4 TB/s），按 Slot 428 服务率为 6.698，按 3.2 为 7.688。8 行五投影 190.841 MMAC，128+512 有效键全满时 QK+PV 再 41.943 MMAC。填充与折窗可能增加发射。若另给各类型峰值，再把这些工作量代入 T_MAC，不能从 16³ tile 尺寸推定每拍发射率。
- 对齐 W2 后，先装 QA/KV 与 QB 首 K512 共 11.624448 MB，37 层每秩前移 430.105 MB。后窗剩余权重 12.976128 MB，假设前移全藏且余权全冷，后窗带宽项为 **3.244032 µs**。对应 3.67264 TB/s 为 3.533。预取必须在上游支付，不能再从整步扣一次。热同址需另代 L2 带宽，冷权界不适用于热态。
- 容量检验。A 最重 N64 簇三个 QA 槽按实际尾长占至 422.5 KiB，首包 QB 在 [424,490)。W2 末次 MTE1→MTE2 后才写。B 在 Attend 时的 Key0=[42,74)、Key1=[388,420)、Q 起于 424，均会撞前序活区，必须等各自末读。B 的三个 PV 共 48 KiB，起于 UB 96，元数据起于 144，Packed 起于 148，Mask 起于 184。C 不能把整行 640×512 BF16 的 640 KiB K/V 塞进单簇 L1。必须分块、保留末读票。跨簇不共享 UB。
|架构|真实或拟议的额外依赖|T_limit 的可数值部分与实现债|
|---|---|---|
|A，bc59441|W2 末读→#105 预装；H1 #109→local 6/22→AIC #11→QA；QNorm #3–5→QB/RoPE→AICOnly 与 WindowLocal；Window/Sparse→同行票→Merge→四组 OA→OB #4–7。已有按行、按 K 的重叠|每秩 37×32=1184 次 #105。30 个普通层每层末戳推进为 QA 2.760、至 QB 退休 5.549、至 Attend 末 10.845、至 Merge 末 2.977、到 OB 5.767。合 27.899。若余权限定在后窗，距 3.244 的余量≤24.655，含有用服务|
|B，stripe v2 对齐预取|保留首包前移，H1 仅一套生产票。K0/1/2 分组→QA，Raw 与 KV 分组，PlainQ/RotatedQ 仍都在 Q 搬入前收齐。S0 可早发，第二片在 KV 票后，局部 fold 后等同行 8 份，再经 OA、OB 分组|相同冷权项。**对齐后的 T_obs、T_impl 均未知**。单卡全轮换相对 6.150 的余量≤34.156。L02 B 最后进度为输入 4.591、QA 8.172、QNorm 10.789、QB 13.564、PV 18.628、fold 19.279、Merge 21.317、OA 25.954、wire 28.162|
|C，按头组贯通|K 输入分组，按实际头等旋转和历史/新键，行头分片在线合并，头对完整后启动对应 OA 的 K1024 累加，四段齐后原量化，OB 依 K256 票推进。保留 Source 和 Engram 的真依赖|同样的 6.150/3.244 权重项。若头组复制解码或新增 FP32 跨簇归并，T_VEC、T_HBM 和局部峰值随之增加。无整图实测，13 µs/层是联立预算|
- 结构差额可数。按 8×8×512 FP32 分子，每层 A 的 21 个逻辑面为 2,752,512 B，B 的 8 面为 1,048,576 B。每面一次写读时，38 层少 129.499 MB 的 GM 请求，按 4 TB/s 全穿透折 32.375 µs。不能用此量单独解释 416 µs。B 多了本地 fold 的 V 工作，A 也有窗口端点折叠。片上驻留和重复读要另计。
- **可证明的排序。** 设第 g 组规范输入完整时刻 r_g=max_{r,h∈g} finish(r,h)，OA 每组服务 a_g。固定次序的单流水满足 F_g=max(F_{g−1},r_g)+a_g。相对把 r_g 全替换为 max r，放松依赖只会令末点不增，严格改善需要提前的组在关键路径且存在资源空隙。A、B 早已部分使用该递推。C 真正新增的机会在 r_g 之前，尤其是解除所有头等最晚 Q、所有分片等新键和同行整批发布。
- 把 C 定义成能退化到 A/B 分组粒度、没有额外固定成本的**排程集合**，由集合包含得 T*₍C族₎≤min(T*₍A₎,T*₍B₎)。限定为某一具体头组实现时此证明不成立。若所有组同到或受同一带宽饱和约束，三者可同速。若 C 重解 KV，亦可更慢。**现有公理支持优先验证 C，无法证明严格唯一赢家，24 µs 硬下限没有成立。**
- 接入约束。旧 B 直接覆盖 v15 会留下 #11 或重复消费 #6/22。H1 的 320 列条带要对 2048、4096 分界两侧都贡献，AIC 只在所需 K 搬入前收票。L0/1/14 走 fresh，前驱 L0/13/39 没有普通 carry，36–38 保留 Draft tap，W2 与 QA 交接保留 MTE1/M/FIX 全部末读。C 需证明头组不复读键、不绕量化、不越 UB，且按 8 秩相同轨迹验收。

## 4　Slot 511 完整非重叠账单
8 秩 768 lane，共 1,857,292 条有效 QIHH。按 lanes.bin 的有效长度解码，不读环尾旧代。各秩独立计算，先层内相减后累加，最后做算术平均。记 E 为同层同事件最晚结束，S 为最早开始。事件以十进制 stage.aux 表示。
- M = 首 #1 至 L0 E2 + Σ(E5.100−E2) + L0/13 的 E11 至下层 E2。H0 = Σ(E75−E5.100)，E = Σ(E86.U−E75)。H1 普通层从 E86.U 到下层 E2，L0/13/39 截在 E11。D 从 L39 E11 至末 #1。逐秩相加恒等于 #1 首入至末出，**只分配已暴露时间**。提前预取、HC 投影、Source 与 Tail 前置工作按实际占窗归属。
|秩|M 含 Source、入口、Engram|H0+Route+H1|E MoE|D Tail|#1|
|---|---:|---:|---:|---:|---:|
|0|1470.491|1355.829|1075.069|621.382|4522.771|
|1|1486.016|1324.605|1094.478|622.240|4527.339|
|2|1471.202|1344.716|1091.022|620.726|4527.666|
|3|1482.962|1325.046|1092.660|622.489|4523.157|
|4|1492.999|1336.149|1094.006|621.359|4544.513|
|5|1479.967|1348.772|1099.244|621.994|4549.977|
|6|1478.005|1342.812|1084.716|621.889|4527.422|
|7|1468.121|1393.020|1072.709|620.901|4554.751|
|均值|1478.720|1346.369|1087.988|621.623|4534.700|
- M = 35.199 入口 + 66.742 Engram 边界 + 58.647 前两层 + 836.966 普通 30 层 + 481.167 八个 Source 层。#12 包络 295.132 已在其中。H0 = 33.955 发布 + 83.960 放行 + 194.675 至 post + 128.803 至首 Gate + 387.537 至末计划 = 828.930。H1 = 48.597 发布 + 100.366 放行 + 185.923 至 post + 182.553 至出口 = 517.439。取 E28、E45、E46.0/2、S74、E75 依次切。37 次 #95.2→#109 为 80.055，#109→下层 QA 末 130.959 跨 H、M，不可再加。
- MoE 以 E83.U 切为 799.661 + 288.327。Tail 依次按 #29–33 末切为 71.123 + 59.446 + 395.333 + 54.090 + 40.296，退出 1.334。八卡最长 #1 与 Mode B ACL 仍差 48.326。六步 A 没有阶段戳，不能按 B 占比伪造六步实测。
- #6 首入到 OB 末、#11 首入到 Restore 末分别已有 274.773、283.403 重叠。Gate/Shared 移入 #6、QA 放行前移入 #11。按同一设备事件边界取八秩中位，508→511 的 OB→Plan 为 845.899→824.534，37 跳 Restore→下层 QA 为 625.218→572.389。**不能把两个 mesh 包络增加约 208 当作新损失。**

## 5　严格资源下界与工程门槛分账
固定当前 TP8 分片、数据格式、活跃专家与算子，假设下列大矩阵冷启动完整读一遍，优待填充消除和一切共享。表中界针对该模块的**全服务需求**，覆盖从预取开始到末消费者，不能拿来逐项减第 4 节跨模块暴露窗。若能跨步保留 C₀ MB 不同有效字节，整步界改为 (D−C₀)₊/4。分片、稀疏集合或压缩变更必须重算。
|工作集合|冷有效量 MB|严格带宽项 @4.0|按实测纯读 3.67264 的服务预算|按 3.2 的服务预算|建议净暴露目标|
|---|---:|---:|---:|---:|---:|
|M 五投影、8 Index Q/权重投影、两 Engram|1070.449|267.612|291.466|334.515|710|
|H 两套 HC、Gate、Shared W13|436.224|109.056|118.777|136.320|552|
|E 954 专家、Shared Down|2302.802|575.700|627.015|719.626|795|
|D 双头共用一份词表、3 层、主投影、24 专家|406.197|101.549|110.601|126.937|280|
|合计|4215.672|1053.918|1147.859|1317.397|2337|
- 分子可复算。M=40×24.600576+8×(5.406720+0.327680)+40.550400，略去压缩器、KV 和索引扫描。H=80×1.966080+40×(3.932160+3.041280)，另受 T_link、跨秩发布和 RMS 依赖限制。E=954×2.350080+40×1.520640。D=103.723008−3×0.168960+81.100800+165.478400+24×2.350080，略去 Markov 表及单独 context。若只允许 L2 跨步复用，C₀≤134.218 时保守整步界为 1020.364。真实请求另有重读、GM 写、填充及未计权重。
- 每块还要取相应 T_MAC、T_VEC、T_link、T_DAG 的最大值。例 H 至少 80×8×5120×7 次 FP32 加法，8 路均衡树也有 3 层加法深度。每步同层有 Gate→Top6→选中专家→W2→H1→下层输入的真依赖。无投机、选中后全冷时 954 个专家自身至少占 560.494 µs。LM 主、草头共用物理权重但各算一次，至少 1.241088 GMAC。未校准单指令峰值时只报可证数字和其余符号界。
- 若以上冷启动成立，整步 Mode B #1 均值相对弱界的余量为 3480.782。跨界有前移，故每块可回收的 T_impl 不能唯一分解。用相同切点减少到目标需 M/H/E/D 分别少 **768.720/794.369/292.988/341.623**，这是工程缺口。单纯计算 H0 和 H1 两次发布加放行即使清零也只有 266.878，要砍 500 还需至少 233.122 来自 post、归一化和 Route 的相邻末点提前。

## 6　小于 2400 的必要条件与方案选择
1. 硬必要条件是同轨六步 Mode A 减量 **>2008.774**，且 maxᵣ(Mᵣ+Hᵣ+Eᵣ+Dᵣ+Gᵣ)<2400，G 为未归属启动、收尾与偏斜，使用同次同秩同口径。全冷时上述子集净服务率须 >1.75652992 TB/s。若保持选定专家后才加载的 routed 布局，E 的实际权重预算为 954×(1.566720+0.870400)+67.584=2392.596 MB，795 内需 3.010 TB/s，六步峰 U1014 需 3.193。W2 的 27648 是片上 pitch，GM 每 owner 为 27200 B。
2. **可证伪的联合预算**。每秩 M≤710、H≤552、E≤795、D≤280、G≤50 则整步≤2387。相对边界仅余 13。若其余四项恰好用完预算，单项硬门分别为 M<723、H<565、E<808、D<293。任一超支都须等量换取别处提前。若 M 内入口与 Engram 用 70、Source 净增量用 120，则 MLA 均层必须 **<13.325**。18 时总和 2587。G=50 为验收预算，不能假定 Mode A 与 Mode B 开销相同。
3. H 目标等价于每跳 2.83 传输 + 1.82 未覆盖发布/post/norm，另每层 4.50 暴露 Route。换用 3.28234 而不增加重叠，整步变 2423.2，需再藏 23.2 以上。保持首 Gate→Plan 当前 387.537 与 80×2.83 完全串行，即使其他成本归零也达 613.937，超过 565。**此预算下须重叠或压缩 Route，单删同步不够。** D 可试双 LM 各 50、3L 共 147、其余 33，逐段验末消费者。
4. **优先顺序**。① H1→QA 与 H0→Gate 共用真实末读协议，先看 OB→Plan、Restore→QA 和下层 OB，禁把等待推入邻段。② C 以 A 为预取对照、B 为归并对照，先证明能降低 30 个普通层的 10.845+2.977+5.767，下一关连八个 Source 和两层 fresh 一起计。③ E 先验证冷读带宽与最慢簇，④ D 先验证 3L 的 395.333。③④可与①②独立并行。顺序按联合预算缺口和接口依赖排序，未获每项成功概率，无法证明人力投入的唯一最优顺序。
5. 严格条件只限定服务时间和依赖，不能唯一指定代码。反例为同一不等式下 (M,H,E,D,G)=(750,500,790,280,50) 也得 2370。它只证明预算非唯一，无排程可行性背书。**锁定跨层预取、头组可流水、HC 直拉并与 Route 重叠、MoE 冷读并行和短 Draft 这组能力，保留 A/B 同口径竞赛。** 任何一个具体实现须过容量、事件、数值与真机时间四关。

## 7　证据与最小证伪
- 主仓 results/slot_511_t8_v3_gate_frontier_32b00f9_20261220_194102/agentx 下 mode-b/rank*/{lanes,trace,steps}.bin、diagnostic-result.json、PipeUtilization、pmu_summary.json。复算件在 ../pure-asc-k7-wt/astra-max-hc-barrier/build/astra-hc-v1/{formal.py,formal.json,measure.py,R15-wall.json,R8-wall.json,A.sass}。Mode A PC d2c18 等 #14，d2f80/84 为 MTE2→V，d3ca8 发 #6，8b670/678 收 #6/22，a2e4 等 #11，8b7bc 收 Gate #7。
- bc59441 的 csrc/runtime/target_binder.cpp:19–78、target_model_packets.cpp:125–154,382–425、draft_binder.cpp:28–66,235,324、native_k7_layers.cpp:57–66、target_onehop_device.hpp:189–216,605–672,1168–1225、csrc/ascend_kernels/moe/mk2_tp8_s8.hpp:354–376、draft/draft_lm_k7.hpp:117–126。模型 kernels 下 mk1_front_syncall.hpp:287–337,467–530、mk1_stage_merge.hpp:392–484、mk1_stage_oa.hpp:73–139。平台文件在 /usr/local/Ascend/cann-9.3.0/aarch64-linux/data/platform_config/。
- Slot 510 普通包 route-f-1c/{route-f-1c,traffic,streaming-budget,stripe-verdict}.json 和 layer02.streaming-resident-B.trace.csv。T4 build/mla-stripe-v2/src 下 mla_stripe_front.hpp:30–44,94–144、mla_stripe.hpp:12–36,290–333,368–460、mla_stripe_out.hpp:10–87。Slot 428 mixed-bw/cold-bandwidth.csv，T2 track2-comm-hc/STATUS.md:426–454，ASTRA_DIFF_VS_2027.md:157。
- 先固定同一 1017、U/位置、37 次前移、Source、输入和末 wire 切点对齐 B，仅再改变头组/历史调度测 C。引用已锁定 511，无需再跑旧版。每槽记录 Mode A 六步、配对 A/B、8×96 lane、#105、首 QA、末 PV/归并/OA/OB、每层 U、跨步回收。要求逐张量 finite、rel_l2≤1e−4 且 cos≥0.99999，八秩首四/305、同轨、六步 ΣU 对照、零错零回退。门禁失败不报速度，连续两次同假设无收益即停。本文未改内核，未排卡。


---

# SECTION 4: arch_v2/PIPELINE_ABSTRACTION_RFC.md
# 一份跨层流水契约，三路独立实现

**提请审阅**　统一编译每个有限工作窗的依赖、槽位与通知。开发者交付命名端口上的算术或搬运，集成端只在数据第一次被用到、旧槽即将被覆盖时插入等待。目标是普通层内部零 `SYNCALL<Mix>`、零 `PIPE_ALL`、零新增 GM 中转。保留跨簇必要汇合、跨卡可见性和退出排空。本文交付 C++20 主机原型，无新设备计时。

## 1　接口与否决条件

|开工约束|据以做决定的量|
|---|---|
|实测|Slot 530 v18 六步 Mode A 为 **4,291.3 µs**（调度台回执）。[528 归因](../../pure-asc-k7-wt/astra-max-hc-barrier/ASTRA_H1_MLA_2STRIKE.md) 中 240/240 个最晚 inverse 被 Gather 挡住，暴露 85.602 µs。V1 比末 Restore 早 6.229 µs，V0 仅早 0.543 µs。H1 分段增加 108.066，末 Restore 到下一 wire 只增加 0.890。|
|物理边界|沿用[既有判定 §2、5、6](../FORMAL_ARCH_ROOFLINE_COMPARISON.md)。每秩 32 C、64 V，L1 512 KiB/簇，L0A/B 各 64、L0C 256，UB 可排 248 KiB/V。冷矩阵子集 4,215.672 MB，规格界 1,053.918 µs。3.673 TB/s 是连续纯读样本。|
|目标|全步 **2,387 µs**，相对 v18 需净省 1,904.3 µs。窗内已重叠部分只记一次。|
|否决|最慢秩末消费者不提前、发生新增 GM 暂存、资源分配失败、异常轨迹或任何门禁失败即否决相应实现。提前发令和单条泳道缩短不能验收。|

### 1.1　编译期只有三件事

1. **声明生产与使用。** `publish` 为一个具体 tile 指定唯一写者、完成管线和输出槽。`defer_wait` 只登记读者。编译器把 `finalize` 放在首次真读的队列前。发布点是写队列完成，跨 GM 观察还须做对应的可见性操作。依赖图用发射先后作拓扑见证，无依赖的不同队列可同时在飞。常驻核不会自动挂起或换出。
2. **分开数据与空间。** 对每个物理槽，写完→各读者是 RAW，各末读→下一次覆盖是 WAR。下一次覆盖无需等老读者后续的算术或下游发布。环按 `i % depth` 寻址，`i / depth` 验代。跨步、层、行、片由调用方绑定到单调逻辑代。地址由编译器按池对齐分配，别名必须显式复用同一槽。两读者分叉就有两条末读边，不能凭代码顺序取最后一行。
3. **统一发票。** 区分观测、管线、簇内、同类核汇合、跨卡五个域。[ProfStageId](../include/dsv41_k7/prof_trace.hpp) 中 2/6/10/22/77/80/83/109 是时间戳标签。簇内 6 与 22 则可能是同一基号及其对侧。任何模块都不能把观测号转成事件号，也不能私自复用另一模块的票。

### 1.2　四个资源检查

- **流量**　HC 每 owner 8×1,280 B = 10 KiB，直接进 UB。80 跳每步净远端 45.8752 MB/秩。Source 沿用已分配的候选、页表和索引，MLA 保留 8 面局部 fold，拒绝新增本地 inbox 或跨簇 FP32 分子副本。
- **带宽**　37 次预装 430.105 MB，前移也计入整步 MTE2 服务。按既有 U=954 布局 2,392.596 MB/795 µs 要求 3.01 TB/s，U=1014 要求 3.19。Prime 以各簇真实末读发起，不能抢走最晚 W2 的读窗。
- **指令与配对**　各角色仅实例化自己的发令序列，热循环设备目标 ≤12 KiB。每笔通知恰有一发一收，空片照退，正常与故障路径同一控制序列。后端必须核对指令和 32/64 参与数。
- **尾部**　只看同秩最晚写→可见发布→首个合法消费者→末 wire，并比较最慢秩。额外要求 Restore→下一 wire、OB→末计划、末计划→下个 Restore 三段闭合。

## 2　同一份头文件怎样放开六条队列

[flow.hpp](include/flow.hpp) 负责编译，[decode.hpp](include/decode.hpp) 是三方共用的端口清单。截取一个真实分叉，`bank` 为深度 1 的 L1 环，`b` 和 `acc` 分属 L0B、L0C。

```cpp
g.publish(moe,  W2Bank, load, {},       bank[0]);
g.publish(moe,  W2Read, read, {W2Bank}, b[0]);
g.publish(moe,  W2Acc,  mma,  {W2Read}, acc[0]);
g.publish(attn, Prime,  load, {},       bank[1]);  // 自动得到 W2Read → Prime
g.publish(moe,  W2Fix,  fix,  {W2Acc},  partial[0]);
```

`MTE1` 取完旧权重，一侧放行 `M`，另一侧放行 `MTE2`。此时 `FIX` 仍持有上代结果的读权，向量侧可同时搬历史、处理贡献、发 `MTE3`。若某块 L1 还有第二个读者，编译器会补齐另一条返还边。含别名的 M、FIX、MTE3 必须逐池归还。禁止把这一处 L1 释放解释成整个 W2 已退休。

|声明或推导|产生的最小局部动作|不可省的约束|
|---|---|---|
|同队列、已证明的 WAR|同队列由适配器按指令需要做队内顺序保护。已有传递路径的 WAR 不发指令|FIFO 证明只覆盖同一角色同一队列。复合体用 `At{角色,末写,首读}`，内部须保证首读先于末写。例 `EarlyKey→Score` 在 MTE1 等，FIX 发。|
|同核异队列|定向 set/wait，每个管线对使用 0…6，7 留给退出|同一物理票只有旧 wait 在新 set 前可达才允许复用。独立分支即使源码不相邻也不得撞号。|
|同簇 C↔V|按实际侧生成 intra-block。V0/V1 在 C 侧分别用基号、基号+16，双侧拆成两次|只在同簇做 FIX→UB、UB→L1。禁止把 V0 的 UB 当作 V1 可读。|
|跨簇 `all(p)`|同类核 FFTS，32 C 或 64 V 各发收一次。异类经本簇端口转交|簇内和 FFTS 保守共管 0…10，保留 11…15。涉及全秩同类核汇合的复用须有中间独立汇合证明已全收。未参与算术者仍履约。|
|跨卡 `peer(p)`|现有 wire 的可见性发布和直拉协议，见下节|端口按类型选协议，不分配本地 flag 冒充跨卡信号。|

**去掉粗屏障的方法。** 用最小真实数据组替换整层齐步。K 段、同一行的面、同一 OA 列组、同一专家各自只等必要写者。整秩分布式写入仍要同类核汇合，不能假设 FFTS 支持任意子集。拓扑序中每次等待都指向已发令的直接生产者，跨秩先发后等。预热只用空槽，稳态按槽收信用，退出排空各自 FIX/MTE3→S 和外部读者。窗口拼接须携带未退槽与票，或由同一次编译展开相邻窗，禁止把两份局部分配表直接首尾相接。

**工具取舍。** 吸收 PyPTO 的 [copy count](file:///data/pyptouser/zhouzhaojiacheng/hw-native/pypto/runtime/src/common/worker/pipeline_contract.h)、[分域回收](file:///data/pyptouser/zhouzhaojiacheng/hw-native/pypto/runtime/src/common/hierarchical/ring.h) 和[出口排空](file:///data/pyptouser/zhouzhaojiacheng/hw-native/pypto/runtime/simpler_setup/incore/pipe_sync.h)。沿用 [p34 已复核的分叉](../../pure-asc-k7-wt/astra-max-hc-barrier/ASTRA_P34_MLA_TRANSFER.md)，保留 37 次 Prime 与 KV/QNorm 并行，舍弃 28 簇硬切。按[本机 PTO-AS 0.80 结论](../../pure-asc-k7-wt/astra-max-hc-barrier/MLA_C_PIPELINE_CONTRACT.md)，对称定长可用 [TPUSH/TPOP](file:///data/pyptouser/zhouzhaojiacheng/hw-native/pto-as/test/samples/TPushTPop/test3/kernel.pto) 并整组预留内部票。无切分只投 V0。非对称用 TMOV/TINSERT 与显式归还。原生 CCEC 无自动 bufid pass，同一条边只能选一种后端。

## 3　三路接口与闭环

调用 `run<layer,Core::V1>(hw,attn,moe,hc)`。各方只实现 `issue<侧,端口,输出槽>(inputs)`，例如 QaLoad 用 `inputs.template get<Port::Prime>()` 取输入。X4 可在末读后覆盖 EarlyKey，但不能读其数据，尝试取该视图会编译失败。只有硬件适配器接触 `publish`、`finalize` 的物理编号。新增资源连同使用者提交给同一编译器，端口缺失或重名、未来依赖、跨侧非法边、越容、未声明读取、代次错误、票耗尽均拒绝构建。

|责任方|必须接收 → 必须发布|安全释放与可重叠工作|
|---|---|---|
|Astra #1 · MLA / Source|W2Read 末读、H1K 的完整 K 组 → Raw、Inverse、NewKV、Ids、OA 组、OB|H1 独占 K 发票权。320 列跨 2048/4096 的条带两侧都计，三组覆盖 14/14/8。V1 只提前取已提交历史，跳过 8 个可能写槽。V0 专注 inverse。新键按行因果补齐。|
|Astra #2 · MoE|H0Rms、完整行计划 → X4、FirstWeight、Activation、W2Read、FfnWire|行内 Top6、权重和 mask 确定才发专家。X4 与计划并行，Shared 最后 MTE1 才归还第三槽。W13→激活→W2 按专家推进，Restore 对每行每个贡献恰收一次。权重槽释放与结果 wire 发布分离。|
|agy-pi · HC / Route|FfnWire→H1Ready→H1K，OB→H0Ready→H0Rms→Plan，LastH1 与三份 tap→Tail|拥有 peer、残差与 Gate。按真实行完成推进计划，保证去重、成员和路由权重完整。尾部由同一接口调用 #1 Attention、#2 Experts，串接 3 次 Draft H0/H1 共 6 跳。|

**Source 的两条链。** [层表](../include/dsv41_k7/config.hpp) 中 2/8/14/20/24/28/32/36 为 Source。输入归一后准备因子、压缩键，QNorm 后独立投 IndexQ。按页扫历史并处理因果新键，local offers→peer 精确归并→物理 Top512 和重映射同代发布。L20 的粗池留给后四次重选，索引保留到最后引用层末读。Window 先做 QK→P→PV，只让 Sparse 等当代 Ids。发往 S 的 SourceReady 等待必须排在 Window 的 Probability 发令之后，避免标量发射端先堵住。30 个普通层读已有选择。8 面按最大值重标定分母和分子，保留空片、mask、sink 一次。头对完整才给 OA，量化后逐 K256 喂 OB。

**跨卡协议。** [wire.hpp](include/wire.hpp) 的域、完整 step 和 hop 决定身份。Target 每步 80 个 wire，双步环，H0/H1 分别为 2ℓ 与 2ℓ+1。Source 与 Draft 独立命名。最后写者排空并保证 DDR 可见后发 Ready。每个观察者至多等一个固定 peer，先发可证安全的本地或首包，批量之前补齐剩余 Ready。64 个 owner 直拉，MTE2→V 实收才准入 FP32 累加器，8 位齐后统一 BF16。末 DMA 已退休才计本步 Done，覆盖步 s 前须齐收八秩 s−2 的 Done。错误广播 poison，屏蔽数据、对称退票、排空并拒绝提交。禁 CCU、跨卡 Notify、7/8 路 TRY_WAIT 和全核 GM 自旋。

**边界。** L0/1/14 走 fresh，L1/14 经 Engram，L0/13/39 不发下一层普通 carry。L36–38 保留 tap 到 Draft 输入消费。L39 转目标 LM→接受与上下文→Draft 3L→草稿 LM→Markov 提交，跨步不留旧票。空行与空专家只省算术，不跳参与协议。

## 4　单层与全步的时间线

**下表为验收预算，单位 µs，未测。** 普通稳态切在上层末 Restore，H1 平移一层计一次。L0 冷入口、Engram 和 L39 出口在全步单独闭合。示意排程以每层平均 U 分摊，不能当成某一层的实测。

|同秩时窗|必须推进的末点|可提前工作与禁止越过的边|
|---|---|---|
|前层 W2 尾至 0|FfnWire|MTE1 交还 L1 后 Prime，V1 搬已知历史。不得读取未定索引或覆盖本步新键。|
|0–4.65|H1 直拉、post、分段放行|完成的 K 组先给 QA。残差和 tap 独立退，不能挡下一组输入。|
|4.65–17.65|MLA 13.00 至末 OB|QA 与 KV 分叉，QNorm 后 QB 与 IndexQ 分叉，Window 概率先于 Source 的标量等待，面齐即推进头对 OA→OB。八个 Source 层各另留 15 到末 OB，后续端点同移。|
|17.65–22.30|H0 直拉、post|OB 分片末写可见才拉，系数准备与残差退休独立。|
|22.30–26.80|Route 额外暴露 4.50|Gate 和 X4 共享 H0Rms。已定行发首批，Shared 与后续行并发，不能猜专家。|
|26.80–46.675|MoE 19.875 至末 Restore|W13 的输出与下一权重搬入分槽，W2 有输入即算，首批返还使下一次 Prime 可发。|

|整步按末点互斥计时|已有参照，非同槽项禁止拼总数|目标|
|---|---|---:|
|MLA + Source|旧闭合账 1,478.720。用户给的 **Source 八层约 478** 含这些层自身 MLA，旧账同类窗 481.167。单独 #12 包络 295.132 已包含在内。|32×13 + **8×(13+15)** + 入口与 Engram 70 = **710**|
|H0 + Route + H1|旧账 **1,346.369** = 828.930 + 517.439。首 Gate→末计划 387.537。仅减发布与放行最多触及 266.878。|H0 186 + Route 180 + H1 186 = **552**|
|MoE|[U=954 旧拆账](../../pure-asc-k7-wt/t8-sub3ms-arch/T8_V16_MOE_DIAG.md) 的 38/40 层末簇命中最大字节组，末放行只占 8.714。V6 约 1,008 距给定的冷读参考 724 剩 284。|**795**，须省 213，按该参考只余 71 给未藏工作|
|Tail|旧账 621.623，其中 Draft 3L 395.333|双 LM 100 + Draft 3L 含六跳 147 + 其余 33 = **280**|

**全步闭合**　40×46.675 + 8×15 + 70 = 2,057，接 Tail 至 2,337。每秩把启动、收尾及未分摊差额 G 压在 50 内，要求 `maxᵣ(Mᵣ+Hᵣ+Eᵣ+Dᵣ+Gᵣ) ≤ 2,387 < 2,400`。最终按同轨 Mode A 六步判，Mode B 单独列配对 A 与探针差。旧账是先在每秩同钟相减、再取均值，不能据此推定 v18 的逐秩分布。

**仅余 13 µs。** 80 跳每跳假设直拉 2.83、额外暴露 1.82。按 3.28234 且其余不变则为 2,423.2，需再重叠超过 23.2。其余预算不动时全 40 层 MLA 平均须低于 13.325。Source 八层总窗若仍为 478，即使其他项全达标也要 2,641。首 Gate→Plan 若仍独占 387.537，单加直拉 226.4 已超过 HC 剩余上限 565。故三路必须同时交付末点提前。

## 5　审阅时可直接验证的内容

- 在本目录执行 `TMPDIR="$PWD" g++ -std=c++20 check_proto.cpp -o check_proto && ./check_proto`。[主机检查](check_proto.cpp) 覆盖普通层 51 节点/69 边、Source 54/74、Tail 19/19，分别实例化 C/V0/V1。Source 示例为 12 条归还边，其中 9 条沿已有路径免发。样例 L1/UB 分配 148/106 KiB，仅覆盖声明的 tile。负例覆盖未来读、旧代、重复生产、错区间、孤儿槽、越容、非法跨域、票耗尽和跨步残票。
- `-O2 -DARCH_V2_EMIT -c` 可复验不可消除写入的展开。AArch64 g++ 12.3 实查只留三个入口，零图表数据、零调用、零跳转。零开销指无运行时图解释、动态分配和引用计数。实际 set/wait、可见性与算术仍有成本。
- 原型只证明所声明窗口的拓扑、资源和发收。复合端口内部算术、真实 GM 生命周期、跨窗继承和 CCEC 指令仍须由设备绑定验证。记录末写、可见、首消费、最后归还与慢秩端点。分开打 PULL 发令、MTE2→V 实收与 post 的戳，Mode A 不带戳。不能用主机结果宣称设备提速。
- 数学保留 MXFP4/8、BF16、RoPE、RMS/QNorm ε=1e−20 和完整贡献集合。真权重逐张量 finite、rel_l2≤1e−4、cos≥0.99999。整图八秩首四 [284,305,5117,277]、first_305_match、finite、comm_fault_mask=0、A/B 与各秩同轨、逐步逐秩六步 ΣU 及各层 U 对照，零越界、零竞态、命中全覆盖且无回退。528 漂移未归因，禁止用顺序放宽豁免。


---

# SECTION 5: arch_v2/include/flow.hpp
```cpp
#pragma once
#include <array>
#include <bit>
#include <cstdint>
#include <initializer_list>
#include <type_traits>

namespace flow {
using Mask = std::uint64_t;
constexpr Mask bit(unsigned n) { return Mask{1} << n; }
enum class Core { C, V, V0, V1 };  // V = same contract on both vector sides
enum class Pipe { MTE2, MTE1, M, FIX, V, MTE3, S };
struct At {
    Core core;
    Pipe pipe;          // publishing queue
    Pipe first = pipe;  // first access in a multi-queue body
    constexpr bool operator==(const At&) const = default;
    constexpr bool legal(Pipe p) const {
        return core==Core::C ? p!=Pipe::V && p!=Pipe::MTE3
                             : p!=Pipe::M && p!=Pipe::MTE1 && p!=Pipe::FIX;
    }
};
enum class Pool { L1, L0A, L0B, L0C, UB, bound }; // bound = existing external view
constexpr unsigned KiB = 1024;
constexpr unsigned capacity[] = {512*KiB,64*KiB,64*KiB,256*KiB,248*KiB};
struct Tile {
    Pool pool = Pool::bound;
    unsigned offset = 0, bytes = 0, generation = 0;
};
struct Ring {
    Pool pool;
    unsigned base, stride, depth;
    constexpr Tile operator[](unsigned turn) const {
        return {pool, base + turn % depth * stride, stride, turn / depth};
    }
};

enum class Reach { cluster, rank, peer };
enum class Kind { covered, ordered, event, pair, quorum, peer };
enum class Error { ok, capacity, producer, order, stale, alias, endpoint, ticket, orphan };
template<class P> struct Use {
    P port; Reach reach;
    constexpr Use(P p, Reach r = Reach::cluster) : port(p), reach(r) {}
};
template<class P> constexpr Use<P> defer_wait(P port, Reach r = Reach::cluster) {
    return {port, r}; // metadata only, never stalls an issuer
}
template<class P> struct Signal {
    P src, dst;
    At writer, reader;
    Kind kind;
    unsigned id; // meaningful only for event, pair, quorum
    bool reuse;
};

// A bounded issue window. The sequence of publish() calls witnesses acyclicity.
// Order in the source alone does not imply completion on another hardware queue.
template<class P, class Team, unsigned Limit=unsigned(P::count)> struct Program {
    static constexpr unsigned N = Limit;
    static_assert(N && N <= 64);
    struct Node {
        Team team; P port; At at; Tile out;
        Mask before{}, incoming{}, outgoing{}, readers{};
        bool retired{};
    };
    std::array<Node,N> nodes{};
    std::array<unsigned,N> pos{};
    std::array<Signal<P>,4*N> links{};
    std::array<std::array<unsigned,N>,N> index{};
    std::array<unsigned,5> top{};
    std::array<Ring,N> rings{};
    unsigned ring_count{};
    Mask seen{};
    unsigned size{}, edges{};
    Error error{};

    constexpr Ring ring(Pool pool, unsigned bytes, unsigned depth, unsigned align = 512) {
        if (ring_count < N && unsigned(pool) < top.size() && bytes && depth && std::has_single_bit(align) && align >= 32) {
            auto &head = top[unsigned(pool)];
            auto round = [=](std::uint64_t n) { return (n + align - 1) / align * align; };
            auto start = round(head), pitch = round(bytes);
            auto cap = capacity[unsigned(pool)];
            if (start < cap && pitch <= (cap-start)/depth) {
                head = unsigned(start + depth*pitch);
                return rings[ring_count++] = {pool,unsigned(start),unsigned(pitch),depth};
            }
        }
        error = Error::capacity;
        return {Pool::bound,0,0,1};
    }

    constexpr void publish(Team team, P key, At at, std::initializer_list<Use<P>> inputs, Tile out = {}) {
        if (error != Error::ok) return;
        if (unsigned(key) >= N || (seen & bit(unsigned(key)))) { error = Error::producer; return; }
        if (!at.legal(at.first) || !at.legal(at.pipe)) {
            error = Error::endpoint; return;
        }
        const auto i = size;
        pos[unsigned(key)] = i;
        auto &n = nodes[i] = {team,key,at,out};
        for (unsigned j=0; j<i; ++j)
            if (nodes[j].at.core == at.core && nodes[j].at.pipe == at.first)
                n.before |= nodes[j].before | bit(j);
        for (auto [p, reach] : inputs) {
            if (unsigned(p) >= N || !(seen & bit(unsigned(p)))) { error = Error::order; return; }
            auto j = pos[unsigned(p)];
            if (nodes[j].retired) { error = Error::stale; return; }
            if (n.incoming & bit(j)) { error = Error::alias; return; }
            connect(j, i, reach, false);
            if (error != Error::ok) return;
            nodes[j].readers |= bit(i);
        }
        if (out.pool != Pool::bound) rebind(i);
        seen |= bit(unsigned(key));
        ++size;
    }
    constexpr Error status() const {
        if (error != Error::ok) return error;
        if (size != N) return Error::producer;
        for (auto &n : nodes)
            if (n.out.pool != Pool::bound && !n.readers) return Error::orphan;
        return Error::ok;
    }
    constexpr Tile tile(P p) const { return nodes[pos[unsigned(p)]].out; }
    constexpr auto signal(unsigned i, unsigned j) const { return links[index[i][j]]; }
private:
    constexpr void rebind(unsigned i) {
        auto t = nodes[i].out;
        bool owned = false;
        for (unsigned s=0; s<ring_count; ++s) {
            auto r = rings[s];
            if (r.pool == t.pool && t.bytes == r.stride && t.offset >= r.base &&
                (t.offset-r.base)%r.stride == 0 && (t.offset-r.base)/r.stride < r.depth) owned = true;
        }
        if (!owned) { error = Error::alias; return; }
        for (unsigned j=0; j<i; ++j) {
            auto &old = nodes[j];
            auto a = old.out;
            if (old.retired || a.pool != t.pool || a.offset+a.bytes <= t.offset || t.offset+t.bytes <= a.offset) continue;
            if (a.offset != t.offset || a.bytes != t.bytes || (old.readers & bit(i))) { error = Error::alias; return; }
            if (t.generation != a.generation+1) { error = Error::stale; return; }
            if (!old.readers) { error = Error::orphan; return; }
            // One return per independent last reader. An existing direct RAW also orders reuse.
            for (Mask m=old.readers & ~nodes[i].incoming; m; m &= m-1) {
                connect(std::countr_zero(m), i, Reach::cluster, true);
                if (error != Error::ok) return;
            }
            old.retired = true;
            return;
        }
        if (t.generation) error = Error::stale;
    }

    constexpr bool precedes(unsigned a, unsigned b) const {
        return a == b || (nodes[b].before & bit(a));
    }
    // Crossing the rank boundary needs a second, independently numbered
    // rendezvous that has observed ALL previous returns before this producer.
    constexpr bool drained(unsigned r, unsigned i) const {
        for (unsigned e=0; e<edges; ++e) {
            auto &q = links[e];
            if (q.kind == Kind::quorum && precedes(r,pos[unsigned(q.src)]) &&
                precedes(pos[unsigned(q.dst)],i)) return true;
        }
        return false;
    }
    constexpr void connect(unsigned i, unsigned j, Reach reach, bool reuse) {
        auto &a=nodes[i], &b=nodes[j];
        At x{a.at.core,a.at.pipe}, y{b.at.core,b.at.first};
        Kind k;
        if (reuse && precedes(i,j) && x != y) k = Kind::covered; // existing path proves WAR
        else if (reach != Reach::cluster) {
            if (a.out.pool != Pool::bound || x.core != y.core ||
                (x.core != Core::V && x.core != Core::C) ||
                (reach == Reach::peer && (x.core != Core::V || x.pipe != Pipe::S))) {
                error = Error::endpoint; return;
            }
            k = reach == Reach::rank ? Kind::quorum : Kind::peer;
        } else if (x.core == y.core) k = x == y ? Kind::ordered : Kind::event;
        else if (x.core == Core::C || y.core == Core::C) k = Kind::pair;
        else { error = Error::endpoint; return; } // no V0 -> V1 mailbox

        // Conservative shared 0..10 for intra-block bases and rank tickets.
        // A base also owns its +16 side. Reserve 11..15 and pipe EVENT_ID7.
        unsigned id = 0;
        if (k != Kind::covered && k != Kind::ordered && k != Kind::peer) {
            unsigned limit = k == Kind::event ? 7 : 11;
            unsigned free = (1u<<limit)-1;
            for (unsigned l=0; l<edges; ++l) {
                auto &p=links[l];
                if (p.kind == Kind::covered || p.kind == Kind::ordered || p.kind == Kind::peer) continue;
                if ((k == Kind::event) != (p.kind == Kind::event)) continue;
                if (k == Kind::event && (p.writer.pipe != x.pipe || p.reader.pipe != y.pipe)) continue;
                auto r = pos[unsigned(p.dst)];
                if (precedes(r,i) && ((p.kind != Kind::quorum && k != Kind::quorum)
                                       || drained(r,i))) continue;
                free &= ~(1u<<p.id);
            }
            if (!free) { error = Error::ticket; return; }
            id = std::countr_zero(free);
        }
        if (edges == links.size()) { error = Error::capacity; return; }
        index[i][j] = edges;
        links[edges++] = {a.port,b.port,x,y,k,id,reuse};
        b.before |= bit(i) | a.before;
        b.incoming |= bit(i);
        a.outgoing |= bit(j);
    }
};

// Grant only declared data reads. A return credit alone never grants access.
template<const auto &G, auto Dst> struct Inputs {
    template<auto Src> static consteval Tile get() {
        static_assert(std::is_same_v<decltype(Src),decltype(Dst)>);
        static_assert(unsigned(Src) < G.N && unsigned(Dst) < G.N);
        static_assert(G.nodes[G.pos[unsigned(Src)]].readers & bit(G.pos[unsigned(Dst)]),
                      "undeclared input");
        return G.tile(Src);
    }
};

// For set/wait_intra_block the +16 is applied on the Cube side only.
// A symmetric pair expands to two commands on Cube and one on each Vector.
template<Core L, auto S, class Emit> constexpr void intra_ids(Emit emit) {
    static_assert(S.kind == Kind::pair && L != Core::V);
    constexpr Core side = S.writer.core == Core::C ? S.reader.core : S.writer.core;
    if constexpr (L != Core::C || side != Core::V1) emit.template operator()<S.id>();
    if constexpr (L == Core::C && side != Core::V0) emit.template operator()<S.id+16>();
}

// Only referenced instructions survive instantiation. No device graph walk.
template<Mask M, class F> [[gnu::always_inline]] constexpr void each(F f) {
    if constexpr (M) {
        f.template operator()<std::countr_zero(M)>();
        each<M & (M-1)>(f);
    }
}
template<const auto &G, Core Lane, class Driver, class Body>
[[gnu::always_inline]] constexpr void lower(Driver &io, Body body) {
    static_assert(G.status() == Error::ok, "invalid pipeline contract");
    static_assert(Lane != Core::V);
    each<(~Mask{} >> (64-G.N))>([&]<unsigned i>() {
        constexpr auto n = G.nodes[i];
        if constexpr (Lane == n.at.core || (n.at.core == Core::V && Lane != Core::C)) {
            each<n.incoming>([&]<unsigned j>() {
                constexpr auto s = G.signal(j,i);
                if constexpr (s.kind != Kind::covered) io.template finalize<Lane,s>();
            });
            body.template operator()<Lane,n.team,n.port,n.out>();
            each<n.outgoing>([&]<unsigned j>() {
                constexpr auto s = G.signal(i,j);
                if constexpr (s.kind != Kind::covered && s.kind != Kind::ordered) io.template publish<Lane,s>();
            });
        }
    });
}
} // namespace flow

```


---

# SECTION 6: arch_v2/include/decode.hpp
```cpp
#pragma once
#include "flow.hpp"

namespace decode {
using namespace flow;
enum class Team { attn, moe, hc };
enum class Port {
    W2Bank, W2Read, W2Acc, Prime, W2Fix, Restore, FfnWire, History, H1Ready, H1Pull,
    Post, Squares, Rms, H1K, KReady, X, QaLoad, QaAcc, Raw, RawReady, Inverse, NewKV,
    EarlyKey, Head, Score, Probability, WindowPV, NewPV,
    Ids, SparseKey, SparsePV, Fold, Faces, Merged, OA, OAPanel, OB, ObReady,
    H0Ready, H0Pull, H0Post, H0Stats, H0Rms, Gate, X4, Plan, FirstWeight, W13Read, FirstW13, Activation, NextW2,
    IndexQ, Offers, SourceReady, count
};
enum class End {
    LastH1, Tap, LM, Accept, DraftIn, Att0, H00, M0, H10, Att1, H01, M1, H11,
    Att2, H02, M2, H12, DraftLM, Commit, count
};

constexpr At read{Core::C,Pipe::MTE1}, load{Core::C,Pipe::MTE2}, mma{Core::C,Pipe::M};
constexpr At fix{Core::C,Pipe::FIX}, cube{Core::C,Pipe::S}, vec{Core::V,Pipe::V};
constexpr At pull{Core::V,Pipe::MTE2}, store{Core::V,Pipe::MTE3}, control{Core::V,Pipe::S};
constexpr At from_l1{Core::C,Pipe::FIX,Pipe::MTE1}, from_gm{Core::C,Pipe::FIX,Pipe::MTE2};
constexpr At from_ub{Core::V,Pipe::MTE3,Pipe::V}, gather{Core::V,Pipe::MTE3,Pipe::MTE2};
constexpr auto all(auto p) { return defer_wait(p, Reach::rank); }
constexpr auto peer(auto p) { return defer_wait(p, Reach::peer); }

// Interior window, either new Source IDs or a retained selection. Each name denotes ONE tile or a completed group.
// A composite declares its first true reader and the pipe retiring the whole group.
template<bool Source> consteval auto layer_window() {
    using enum Port;
    using enum Team;
    Program<Port,Team,unsigned(Source ? count : IndexQ)> g;
    auto bank = g.ring(Pool::L1,64*KiB,1);
    auto q = g.ring(Pool::L1,16*KiB,1);
    auto key = g.ring(Pool::L1,32*KiB,2);
    auto prob = g.ring(Pool::L1,4*KiB,1);
    auto a = g.ring(Pool::L0A,32*KiB,1);
    auto b = g.ring(Pool::L0B,32*KiB,1);
    auto acc = g.ring(Pool::L0C,32*KiB,1);
    auto stripes = g.ring(Pool::UB,10*KiB,1);
    auto state = g.ring(Pool::UB,16*KiB,1);
    auto history = g.ring(Pool::UB,32*KiB,1);
    auto partial = g.ring(Pool::UB,16*KiB,3);

    // W2(i-1) forks into the old accumulator, Prime(i), and independent history.
    g.publish(moe, W2Bank, load, {}, bank[0]);
    g.publish(moe, W2Read, read, {W2Bank}, b[0]);
    g.publish(moe, W2Acc, mma, {W2Read}, acc[0]);
    g.publish(attn, Prime, load, {}, bank[1]);  // generated WAR from W2Read
    g.publish(attn, History, {Core::V1,Pipe::MTE2}, {}, history[0]);
    if constexpr (!Source) {
        g.publish(attn, Ids, {Core::V1,Pipe::S}, {}); // already committed and retained
        g.publish(attn, SparseKey, {Core::V1,Pipe::MTE3,Pipe::MTE2}, {Ids}, key[1]);
    }
    g.publish(moe, W2Fix, fix, {W2Acc}, partial[0]);
    g.publish(moe, Restore, vec, {W2Fix});
    g.publish(moe, FfnWire, store, {Restore});
    g.publish(attn, EarlyKey, {Core::V1,Pipe::MTE3,Pipe::V}, {History}, key[0]);
    g.publish(hc, H1Ready, control, {all(FfnWire)});
    g.publish(hc, H1Pull, pull, {peer(H1Ready)}, stripes[0]);
    g.publish(hc, Post, vec, {H1Pull}, state[0]);
    g.publish(hc, Squares, store, {Post});
    g.publish(hc, Rms, {Core::V,Pipe::V,Pipe::MTE2}, {Post,all(Squares)});
    g.publish(hc, H1K, store, {Rms});
    g.publish(hc, KReady, control, {all(H1K)});
    g.publish(attn, X, load, {KReady}, q[0]);
    g.publish(attn, QaLoad, read, {Prime,X}, a[0]);
    g.publish(attn, QaAcc, mma, {QaLoad}, acc[1]);
    g.publish(attn, Raw, fix, {QaAcc});
    g.publish(attn, RawReady, cube, {all(Raw)});
    g.publish(attn, Inverse, {Core::V0,Pipe::MTE3,Pipe::MTE2}, {RawReady});
    g.publish(attn, NewKV, gather, {RawReady});
    if constexpr (Source) g.publish(attn, IndexQ, from_gm, {Inverse});
    g.publish(attn, Head, from_gm, {Inverse});
    g.publish(attn, Score, from_l1, {Head,EarlyKey}, partial[1]);
    g.publish(attn, Probability, from_ub, {Score}, prob[0]);
    if constexpr (Source) g.publish(attn, Offers, gather, {IndexQ,H1K});
    g.publish(attn, WindowPV, from_l1, {Probability,EarlyKey}, partial[2]);
    g.publish(attn, NewPV, from_gm, {Head,NewKV}, partial[3]);
    if constexpr (Source) {
        // The first blocking S rendezvous must follow the independent Window issues.
        g.publish(attn, SourceReady, control, {all(Offers)});
        g.publish(attn, Ids, gather, {peer(SourceReady)});
        g.publish(attn, SparseKey, gather, {all(Ids)}, key[1]);
    }
    g.publish(attn, SparsePV, from_l1, {Head,SparseKey}, partial[4]);
    g.publish(attn, Fold, vec, {WindowPV,NewPV,SparsePV});
    g.publish(attn, Faces, store, {Fold});
    g.publish(attn, Merged, gather, {all(Faces)});
    g.publish(attn, OA, from_gm, {Merged});
    g.publish(attn, OAPanel, cube, {all(OA)});
    g.publish(attn, OB, from_gm, {OAPanel});
    g.publish(attn, ObReady, cube, {all(OB)});
    g.publish(hc, H0Ready, control, {ObReady});
    g.publish(hc, H0Pull, pull, {peer(H0Ready)}, stripes[1]);
    g.publish(hc, H0Post, vec, {H0Pull}, state[1]);
    g.publish(hc, H0Stats, store, {H0Post});
    g.publish(hc, H0Rms, {Core::V,Pipe::V,Pipe::MTE2}, {H0Post,all(H0Stats)});
    g.publish(hc, Gate, from_ub, {H0Rms});
    g.publish(moe, X4, from_ub, {H0Rms}, key[2]);  // requires BOTH uses of EarlyKey to retire
    g.publish(hc, Plan, control, {all(Gate)});
    g.publish(moe, FirstWeight, load, {Plan}, bank[2]);
    g.publish(moe, W13Read, read, {FirstWeight,X4}, b[1]);
    g.publish(moe, FirstW13, {Core::C,Pipe::FIX,Pipe::M}, {W13Read});
    g.publish(moe, Activation, from_ub, {FirstW13}, bank[3]);
    g.publish(moe, NextW2, read, {Activation});
    return g;
}

// Each H0/H1 adapter here owns a complete Draft hop (including visibility).
consteval auto tail_window() {
    using enum End;
    using enum Team;
    Program<End,Team> g;
    g.publish(hc, LastH1, store, {});
    g.publish(hc, Tap, store, {});  // retained views from L36..38
    g.publish(hc, LM, from_gm, {LastH1});
    g.publish(hc, Accept, control, {LM});
    g.publish(hc, DraftIn, gather, {Accept,Tap});
    auto draft = [&](End input, End attention, End h0, End experts, End h1) {
        g.publish(attn, attention, from_gm, {input});
        g.publish(hc, h0, gather, {attention});
        g.publish(moe, experts, gather, {h0});
        g.publish(hc, h1, gather, {experts});
    };
    draft(DraftIn, Att0, H00, M0, H10);
    draft(H10, Att1, H01, M1, H11);
    draft(H11, Att2, H02, M2, H12);
    g.publish(hc, DraftLM, from_gm, {H12});
    g.publish(hc, Commit, control, {DraftLM,Accept});
    return g;
}
inline constexpr auto layer = layer_window<true>();
inline constexpr auto plain = layer_window<false>();
inline constexpr auto tail = tail_window();

// Module bodies receive named ports and a compile-time view, no flag argument.
template<const auto &G, Core Side, class Backend, class A, class B, class C>
[[gnu::always_inline]] constexpr void run(Backend &hw, A &attn, B &moe, C &hc) {
    lower<G,Side>(hw,[&]<Core L, Team team, auto key, Tile dst>() {
        if constexpr (team == Team::attn) attn.template issue<L,key,dst>(Inputs<G,key>{});
        if constexpr (team == Team::moe)  moe.template issue<L,key,dst>(Inputs<G,key>{});
        if constexpr (team == Team::hc)   hc.template issue<L,key,dst>(Inputs<G,key>{});
    });
}
} // namespace decode

```


---

# SECTION 7: arch_v2/include/wire.hpp
```cpp
#pragma once
#include <cstdint>

namespace decode::wire {
// Separate rings and tag words for Target, Source offers and Draft.
// The backend supplies monotone step IDs, never the 1-bit bank as a tag.
enum class Domain { target, source, draft };
struct Key {
    Domain domain;
    std::uint64_t step;
    unsigned hop;
    constexpr unsigned hops() const {
        return domain == Domain::target ? 80 : domain == Domain::draft ? 6 : 8;
    }
    constexpr bool valid() const { return hop < hops(); }
    constexpr unsigned slot() const { return unsigned(step & 1)*hops() + hop; }
    constexpr bool operator==(const Key &) const = default;
};

// Host specification of completion, NOT a device-side scan or a new inbox.
// Feed arrivals only after MTE2 -> V. Poison still drains the control path.
struct Arrivals {
    Key wanted;
    unsigned mask{};
    bool fault{};
    constexpr void consume(Key observed, unsigned rank, bool failed=false) {
        if (failed || !wanted.valid() || observed != wanted || rank >= 8 || (mask & (1u<<rank)))
            fault = true;
        else mask |= 1u<<rank;
    }
    constexpr bool complete() const { return !fault && mask == 0xff; }
};

// Each peer publishes Done only after its last read of the entire step.
// Reuse is checked once per bank, never on every hop.
struct Retire {
    Domain domain;
    std::uint64_t step;
    unsigned done{};
    bool fault{};
    constexpr void observe(Domain d, std::uint64_t epoch, unsigned rank) {
        if (d != domain || epoch != step || rank >= 8 || (done & (1u<<rank))) fault = true;
        else done |= 1u<<rank;
    }
    constexpr bool permits(Key next) const {
        return next.valid() && !fault && done == 0xff && next.domain == domain &&
               next.step >= 2 && next.step-2 == step;
    }
};
} // namespace decode::wire

```


---

# SECTION 8: carbon531_evidence/rcpsp.py (Working SciPy HiGHS MILP)
```python
from core import *
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.optimize._highspy import _core as hh
from itertools import combinations,product
from time import perf_counter
import scipy
print(scipy.__version__,hh.HIGHS_VERSION_MAJOR,hh.HIGHS_VERSION_MINOR,hh.HIGHS_VERSION_PATCH)
# Two adjacent L2,L3 transitions on rank0; periodic modulo lag from L3->L4.
# S7 = issue, not retirement. One aggregate phase W per layer, residual lag Q.
jobs=[]; arcs=[]
r=0;i=39
def sp(l,s,a,ns=1):return ev(s,a,ns)[r,l,i]
for k,l in enumerate([2,3]):
 dur=lambda s,a:sp(l,s,a)-sp(l,s,a,0)
 g=lambda s:sp(l+1,118,s)-sp(l+1,118,s,0)
 W=w[r,l]
 jobs.extend([('V0s',W-S(86,-1)[r,l]), ('S7',g(0)), ('S7',sp(l,28,1)-max(W,sp(l,28,1,0))),('S7',g(1)),('S7',dur(103,-1)),('S7',dur(104,1)),('pull',sp(l,117,1)-sp(l,67,1)),('V7',dur(95,0)),('V7',dur(95,1)),('V7',dur(109,0))])
 for a,b in [(0,2),(2,3),(1,3),(2,4),(4,5),(5,6),(3,7),(6,7),(7,8),(8,9)]:
  arcs.append((a+10*k,b+10*k,0,0))
 # External fixed lags: unscheduled stage chain. Do not infer savings for the omitted work.
 for j,start in [(0,S(86,-1)[r,l+1]),(1,sp(l+2,118,0,0))]:
  arcs.append((10*k+9,j+10*(1-k),start-sp(l,109,0),k))
pairs=[(i,j)for i,j in combinations(range(20),2) if jobs[i][0]==jobs[j][0]]
d=np.array([a for _,a in jobs])
assert d.min()>0 and min(x[2]for x in arcs)>=0
h=int(d.sum()+sum(x[2]for x in arcs))
n=21+len(pairs);mat=[];low=[];hi=[]
def row(coeff,lb,ub):
 a=np.zeros(n)
 for j,v in coeff:a[j]+=v
 mat.append(a);low.append(lb);hi.append(ub)
for i,j,gap,dist in arcs:row([(i,-1),(j,1),(20,dist)],d[i]+gap,np.inf)
for i in range(20):row([(20,1),(i,-1)],d[i],np.inf)
for k,(i,j) in enumerate(pairs):row([(i,-1),(j,1),(k+21,h)],d[i],h-d[j])
t0=perf_counter()
sol=milp(np.eye(n)[20],integrality=np.ones(n),bounds=Bounds(0,[h]*21+[1]*len(pairs)),constraints=LinearConstraint(mat,low,hi),options=dict(time_limit=5,mip_rel_gap=0))
t1=perf_counter()
print('20-node RCPSP',n,len(pairs),len(mat),sol.status,sol.mip_gap,sol.fun,round(t1-t0,4),'s')
x=np.rint(sol.x).astype(int)
print('verified',np.all(np.array(mat)@x>=low) and np.all(np.array(mat)@x<=hi),x[:21],d)
# tight minimax volume for fixed 128/96/64, ignoring capacity constraints to favor the challenger
sched=np.loadtxt('jobs.txt',dtype=int).reshape(48,32,5)
zz=z[(z[:,0]==0)&(z[:,1]==32)&(z[:,4]==86)]
us=zz[:,6]
patterns=np.array([p for p in product(range(7),repeat=3) if sum(p)<=6])
vol=patterns@np.array([128,96,64])
for u in np.unique(us):
 cur=sched[u-1,:,3].max()
 for b in range(int(np.ceil(u*9/32))*32,cur+1,32):
  ps=patterns[vol<=b];K=len(ps);A=np.vstack((np.ones(K),ps.T));bnd=[32,u,u,u]
  r=milp(np.zeros(K),integrality=np.ones(K),constraints=LinearConstraint(A,bnd,bnd))
  if r.success:
   print('U,count,cur,best',u,np.sum(us==u),cur,b);break
  assert r.status==2

```


---

# SECTION 9: carbon531_evidence/times.log (Slot 531 Raw 768-Lane Timing Evidence)
```text
RAWWIRE [32 34 36 38 40 42 44 46 48 50 52 54 56 58 60 62 64 66 68 70 72 74 76 78
 80 82 84 86 88 90 92 94] activeU [31 23 23 24 22 24 25 26 30 23 20 24 23 24 21 23 20 20 20 31 22 24 24 30
 25 19 19 27 21 20 26 23 23 25 21 21 22 22 31 30]
pub gather                      240 pos  240 min/p50/p95/max  1862.0  1917.0  2053.3  2327.0 mean 1942.2 sum/8 58.267
pub g.end-restore               240 pos   22 min/p50/p95/max -7058.0 -1869.5   276.2  1189.0 mean -1991.0 sum/8 -59.730
pub s28-restore                 240 pos   22 min/p50/p95/max -7050.0 -1861.5   284.2  1197.0 mean -1983.1 sum/8 -59.494
pub s28-max s94.2               240 pos    4 min/p50/p95/max -7477.0 -2868.5  -458.1   444.0 mean -2944.8 sum/8 -88.344
pub own wait                    240 pos  240 min/p50/p95/max   208.0  3193.5  5978.2  7730.0 mean 3271.3 sum/8 98.140
e28-restore                     240 pos  240 min/p50/p95/max   680.0   982.0  2723.3  3354.0 mean 1288.2 sum/8 38.645
s94.2-restore                   240 pos  240 min/p50/p95/max   419.0   645.0  2423.0  3030.0 mean 961.6 sum/8 28.849
pos pub over s94.2              240 pos    4 min/p50/p95/max     0.0     0.0     0.0   444.0 mean 3.5 sum/8 0.105
pos pub over W                  240 pos   22 min/p50/p95/max     0.0     0.0   284.2  1197.0 mean 34.5 sum/8 1.034
max s28 cap                     240 pos  240 min/p50/p95/max   680.0   982.0  2723.3  3354.0 mean 1288.2 sum/8 38.645
max V1 gs                       240 pos    0 min/p50/p95/max -7813.0 -2307.0 -1175.6   -90.0 mean -2655.2 sum/8 -79.657
all g.end-W                    7680 pos  146 min/p50/p95/max -7347.0 -3886.0  -709.9  1781.0 mean -3690.3 sum/8 -3542.721
max g.end-W                     240 pos   79 min/p50/p95/max -5907.0  -388.0   718.6  1781.0 mean -743.5 sum/8 -22.306
g.end vs #103                  7680 pos 7680 min/p50/p95/max   592.0   966.0  4738.4 11236.0 mean 1394.3 sum/8 1338.505
decode durations               7680 pos 7680 min/p50/p95/max   236.0   293.0   380.0   769.0 mean 303.1 sum/8 291.019
plain/reftosource [ 2  3  4  5  6  8  9 10 11 12 14 15 16 17 18 20 21 22 24 25 26 28 29 30
 32 33 34 36 37 38]
restore_publish vs527           240 pos  116 min/p50/p95/max -2142.0   -18.5  1705.4  2525.0 mean 32.2 sum/8 0.967
publish_admit vs527             240 pos  123 min/p50/p95/max -4208.0    57.5  2450.7  3726.0 mean 39.4 sum/8 1.183
H1_admit_post vs527             240 pos  144 min/p50/p95/max  -925.0    86.5   629.0  1419.0 mean 89.2 sum/8 2.675
admit_squares vs527             240 pos  160 min/p50/p95/max  -925.0   109.5   674.4   879.0 mean 112.7 sum/8 3.381
squares_qa_release vs527        240 pos  112 min/p50/p95/max -1844.0   -51.5   481.2   924.0 mean -126.3 sum/8 -3.789
release_qa vs527                240 pos  146 min/p50/p95/max  -695.0   111.0   921.3  1427.0 mean 160.5 sum/8 4.816
restore_qa vs527                240 pos  135 min/p50/p95/max -4699.0   161.0  2822.1  4640.0 mean 218.6 sum/8 6.557
H1 vs527                        240 pos  238 min/p50/p95/max  -819.0  4251.0  6530.7  9128.0 mean 4238.8 sum/8 127.165
plain_restore_wire vs527        240 pos   10 min/p50/p95/max -8329.0 -2931.5  -223.5  1892.0 mean -2999.6 sum/8 -89.989
plain vs527                     240 pos    0 min/p50/p95/max -9280.0 -7286.0 -5915.3 -4941.0 mean -7238.5 sum/8 -217.154
H0Route vs527                   320 pos  228 min/p50/p95/max -24277.0   688.5  2286.6 38528.0 mean 678.0 sum/8 27.121
MoE vs527                       320 pos  168 min/p50/p95/max -6540.0    29.5  2448.7  6059.0 mean -169.3 sum/8 -6.771
vs527 Restore→46.2              240 pos  137 min/p50/p95/max -4097.0   207.0  2510.1  4509.0 mean 160.8 sum/8 4.825
tail 103 V1later/equal 114 0 positive /8 us 11.0555
tail 45 V1later/equal 216 0 positive /8 us 3.969125
tail 67 V1later/equal 137 0 positive /8 us 3.120875
tail 117 V1later/equal 141 3 positive /8 us 0.398
117 gapV1-V0                    240 pos  141 min/p50/p95/max   -48.0     5.5    53.0    86.0 mean 5.6 sum/8 0.169
tail 46 V1later/equal 133 1 positive /8 us 2.181625
46 gapV1-V0                     240 pos  133 min/p50/p95/max  -783.0    29.5   270.3   542.0 mean 3.9 sum/8 0.116
tail 95 V1later/equal 137 2 positive /8 us 2.20475
tail 109 V1later/equal 141 0 positive /8 us 3.695875
109 gapV1-V0                    240 pos  141 min/p50/p95/max  -733.0    76.0   457.5   717.0 mean 59.2 sum/8 1.777
0 issued→complete              7680 pos 7680 min/p50/p95/max   521.0  2688.0  3230.0  3620.0 mean 2402.9 sum/8 2306.746
1 issued→complete              7680 pos 7680 min/p50/p95/max   556.0  2739.0  3221.0  3683.0 mean 2531.8 sum/8 2430.495
8 issued→complete              6720 pos 6720 min/p50/p95/max   521.0  2682.0  3239.0  3620.0 mean 2385.6 sum/8 2003.918
9 issued→complete              6720 pos 6720 min/p50/p95/max   556.0  2739.0  3228.0  3683.0 mean 2526.4 sum/8 2122.206
gap matched nonobserver        6720 pos 3708 min/p50/p95/max -2502.0    63.0  1834.1  2723.0 mean 140.8 sum/8 118.288
v1 paid x over v0 max           240 pos  125 min/p50/p95/max     0.0     5.5   209.1   364.0 mean 51.0 sum/8 1.529
v1 last rows [38 49 34 53 62 61 45 63 62 39 38 57 44 56 49 40 53 57 61 54 32 38 33 33
 59 57 44 36 33 33]
bulk→complete last difference   240 pos  240 min/p50/p95/max  1994.0  2656.0  2890.2  3027.0 mean 2626.8 sum/8 78.803
D#45→E#117                      240 pos  240 min/p50/p95/max  3258.0  3951.0  4212.1  4410.0 mean 3945.3 sum/8 118.359
plain/reftosource [ 1  7 19 23 27 31 35]
restore_publish vs527            56 pos   26 min/p50/p95/max -2207.0    -5.0  1741.8  2197.0 mean 64.1 sum/8 0.449
publish_admit vs527              56 pos   30 min/p50/p95/max -2907.0   324.5  2943.5  4074.0 mean 295.1 sum/8 2.066
H1_admit_post vs527              56 pos   46 min/p50/p95/max  -345.0   199.5   652.2   849.0 mean 212.7 sum/8 1.489
admit_squares vs527              56 pos   46 min/p50/p95/max  -342.0   215.5   656.5   854.0 mean 204.9 sum/8 1.434
squares_qa_release vs527         56 pos   26 min/p50/p95/max -1085.0   -44.0   559.8   864.0 mean -49.7 sum/8 -0.348
release_qa vs527                 56 pos   38 min/p50/p95/max  -430.0   193.5  1211.8  2036.0 mean 313.1 sum/8 2.192
restore_qa vs527                 56 pos   37 min/p50/p95/max -2153.0   476.5  4063.0  5563.0 mean 827.5 sum/8 5.793
H1 vs527                         56 pos   56 min/p50/p95/max  1101.0  3358.0  6584.0  7621.0 mean 3576.1 sum/8 25.033
tail 103 V1later/equal 17 0 positive /8 us 1.974625
tail 45 V1later/equal 49 1 positive /8 us 0.169875
tail 67 V1later/equal 38 0 positive /8 us 0.762375
tail 117 V1later/equal 18 1 positive /8 us 0.04775
117 gapV1-V0                     56 pos   18 min/p50/p95/max   -59.0    -7.0    36.0    60.0 mean -5.5 sum/8 -0.039
tail 46 V1later/equal 30 0 positive /8 us 0.3405
46 gapV1-V0                      56 pos   30 min/p50/p95/max  -714.0    24.0   187.0   246.0 mean -38.4 sum/8 -0.269
tail 95 V1later/equal 28 0 positive /8 us 0.274125
tail 109 V1later/equal 23 0 positive /8 us 0.364875
109 gapV1-V0                     56 pos   23 min/p50/p95/max  -510.0   -76.5   232.0   351.0 mean -51.1 sum/8 -0.358
0 issued→complete              1792 pos 1792 min/p50/p95/max   506.0  2679.5  3200.0  3559.0 mean 2388.5 sum/8 535.014
1 issued→complete              1792 pos 1792 min/p50/p95/max   598.0  2703.0  3186.4  3625.0 mean 2472.5 sum/8 553.845
8 issued→complete              1568 pos 1568 min/p50/p95/max   506.0  2661.0  3201.9  3559.0 mean 2366.2 sum/8 463.777
9 issued→complete              1568 pos 1568 min/p50/p95/max   598.0  2711.5  3189.6  3625.0 mean 2479.3 sum/8 485.944
gap matched nonobserver        1568 pos  839 min/p50/p95/max -2439.0    46.5  1814.6  2596.0 mean 113.1 sum/8 22.167
v1 paid x over v0 max            56 pos   20 min/p50/p95/max     0.0     0.0   226.0   296.0 mean 45.2 sum/8 0.316
v1 last rows [48 57 34 48 48 48 40]
bulk→complete last difference    56 pos   56 min/p50/p95/max  2094.0  2623.5  2801.2  2943.0 mean 2574.9 sum/8 18.024
D#45→E#117                       56 pos   56 min/p50/p95/max  3405.0  4118.0  4206.5  4309.0 mean 4037.8 sum/8 28.264
86 -1 last lane 48 2065136799859553 vs last restore 0
94 2 last lane 39 2065136799861756 vs last restore 2203
28 1 last lane 39 2065136799861741 vs last restore 2188
103 -1 last lane 35 2065136799864639 vs last restore 5086
45 1 last lane 35 2065136799864760 vs last restore 5207
67 1 last lane 62 2065136799865809 vs last restore 6256
117 1 last lane 70 2065136799868611 vs last restore 9058
95 0 last lane 70 2065136799869843 vs last restore 10290
109 0 last lane 78 2065136799872565 vs last restore 13012
118 0 last lane 39 2065136799860154 vs last restore 601
91 145 last lane 17 2065136799875864 vs last restore 16311
5 100 last lane 17 2065136799900667 vs last restore 41114
H1#2 effect 30L 515.456625 388.291375
Gate→Plan                       320 pos  320 min/p50/p95/max  7936.0  8693.0 10764.1 25245.0 mean 9514.0 sum/8 380.561
shared108 span                  320 pos  320 min/p50/p95/max  2696.0  2946.5  3240.2  4356.0 mean 2979.7 sum/8 119.188
shared108end-Plan               320 pos    0 min/p50/p95/max -20381.0 -4359.0 -3880.6 -3578.0 mean -5155.4 sum/8 -206.218
plan→108 upper                  320 pos    0 min/p50/p95/max     0.0     0.0     0.0     0.0 mean 0.0 sum/8 0.000
shared overlap                  320 pos  320 min/p50/p95/max  2696.0  2946.5  3240.2  4356.0 mean 2979.7 sum/8 119.188
SharedDone81-80                 320 pos  320 min/p50/p95/max   554.0   909.5  1151.1  1686.0 mean 913.4 sum/8 36.536
83-82                           320 pos  320 min/p50/p95/max   156.0   249.5   427.8   969.0 mean 254.7 sum/8 10.187
src prefetch dur                 64 pos   64 min/p50/p95/max  6642.0  7611.5  8151.6  8262.0 mean 7563.2 sum/8 60.506
src prefetch end-12end           64 pos    0 min/p50/p95/max -8315.0 -5449.5 -3908.0 -3147.0 mean -5546.2 sum/8 -44.370

```


---

# SECTION 10: carbon531_evidence/NotAllocKeep.asm
```asm

NotAllocKeep.dev:	file format elf64-hiipu

Disassembly of section .text:

0000000000000000 <readback_mix_aic>:
       0:				02004880	MOV		X0, PARA_BASE
       4:				07c10000	MOVK 		X0, #0, #3
       8:				08c00000	DC_PRELOADI	[X0], #0
       c:				073afea0	MOVI 		X29, #65184
      10:				077b000f	MOVK 		X29, #15, #1
      14:				029e3880	MOV		X15, SYS_VA_BASE
      18:				02224880	MOV		X17, PARA_BASE
      1c:				003bd781	ADD.s64 	X29, X29, X15
      20:				021f0880	MOV		X15, COREID
      24:				07207fff	MOVI 		X16, #32767
      28:				026202b4	SHRI.u64 	X17, #52
      2c:				00def80a	AND.b64  	X15, X15, X16
      30:				08231002	ADDI 	X17, X17, #2
      34:				02e2020e	SHLI.b64 	X17, #14
      38:				081ef001	ADDI 	X15, X15, #1
      3c:				003af884	MADD.s64 	X29, X15, X17
      40:				083dd788	ADDI 	X30, X29, #1928
      44:				071e0000	MOVI 		X15, #0
      48:				402ef000	DCCI 		X15, #1
      4c:				41600000	END
      50:				41400000	NOP
      54:				41400000	NOP

0000000000000058 <readback_mix_aiv>:
      58:				02004880	MOV		X0, PARA_BASE
      5c:				07c10000	MOVK 		X0, #0, #3
      60:				08c00000	DC_PRELOADI	[X0], #0
      64:				073afea0	MOVI 		X29, #65184
      68:				077b000f	MOVK 		X29, #15, #1
      6c:				029e3880	MOV		X15, SYS_VA_BASE
      70:				02224880	MOV		X17, PARA_BASE
      74:				003bd781	ADD.s64 	X29, X29, X15
      78:				021f0880	MOV		X15, COREID
      7c:				07207fff	MOVI 		X16, #32767
      80:				026202b4	SHRI.u64 	X17, #52
      84:				00def80a	AND.b64  	X15, X15, X16
      88:				08231002	ADDI 	X17, X17, #2
      8c:				02e2020e	SHLI.b64 	X17, #14
      90:				081ef001	ADDI 	X15, X15, #1
      94:				003af884	MADD.s64 	X29, X15, X17
      98:				083dd788	ADDI 	X30, X29, #1928
      9c:				02004880	MOV		X0, PARA_BASE
      a0:				07c10000	MOVK 		X0, #0, #3
      a4:				0cc20000	LDP.b64 	X1, X0, [X0], #0
      a8:				07060100	MOVI 		X3, #256
      ac:				07040040	MOVI 		X2, #64
      b0:				07478000	MOVK 		X3, #32768, #1
      b4:				07854000	MOVK 		X2, #16384, #2
      b8:				07c74000	MOVK 		X3, #16384, #3
      bc:				07080000	MOVI 		X4, #0
      c0:				7488118a	MOV_OUT_TO_UB_ALIGN_V2.b32	[X4], [X1], X3, X2
      c4:				40a01280	SET_FLAGI.MTE2.MTE3  	#0 <readback_mix_aic+0x4>
      c8:				40c01280	WAIT_FLAGI.MTE2.MTE3  	#0 <readback_mix_aic+0x4>
      cc:				07020001	MOVI 		X1, #1
      d0:				07430020	MOVK 		X1, #32, #1
      d4:				07060400	MOVI 		X3, #1024
      d8:				02e01900	MOV		LOOP_SIZE_UBTOOUT, X1
      dc:				07c70004	MOVK 		X3, #4, #3
      e0:				02e23900	MOV		LOOP1_STRIDE_UBTOOUT, X3
      e4:				02e43900	MOV		LOOP2_STRIDE_UBTOOUT, X3
      e8:				07060100	MOVI 		X3, #256
      ec:				07478000	MOVK 		X3, #32768, #1
      f0:				74c04188	MOV_UB_TO_OUT_ALIGN_V2	[X0], [X4], X3, X2
      f4:				02e01900	MOV		LOOP_SIZE_UBTOOUT, X1
      f8:				071e0000	MOVI 		X15, #0
      fc:				402ef000	DCCI 		X15, #1
     100:				41600000	END
     104:				41400000	NOP

```
