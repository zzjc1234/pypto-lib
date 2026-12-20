# Round-3 Anti-Defensive Audit for Web Carbon (Single-File Context, Zero `.zip`)

> **Core Purpose**: Astra max just produced `ARCH_V2_ITER2_SPEC.md` (13 KB) and `GO_LAUNCH_PLAN.md` (9.5 KB) reviewing your Round-2 Blueprint against `main v18 (37be767, 4.2913 ms)`.
> The user specifically asks you to **red-team Astra's `GO_LAUNCH_PLAN.md` for DEFENSIVE BEHAVIOR (防御性保守/过度拆碎/只拒不攻)** using the exact `v18` source snippets attached below!

## Round-3 Questions for Carbon
1. **Verify Astra's 6 `NO_GO` / Rejection Claims Directly Against the Attached Source Snippets**:
   - `H3 Gate` (`target_route_c.hpp:8–43`): Astra says Gate is ALREADY preloaded on `C18..29` (320 KiB/cluster). True, or is there still a real bottleneck in `H0_only (618 µs)` & `Gate→Plan (385 µs)` that Astra ignored?
   - `H1 7-peer FFTS` (`target_t8.hpp:38–50`, `target_onehop_device.hpp:170–206`): Astra says AIV FFTS `0..3, 5/6` are already occupied and Mode-0 single-issue hangs. True? And is Astra's counter-proposal (`H1` 2-wave column striping without ring) enough to cut `H0+Route+H1` by `-600+ µs`, OR is there a stronger hardware-legal arrival-order mechanism?
   - `M3 N=32 OA` (`mk1_stage_oa.hpp:149–202, 254–286`): Astra says existing 32B pair-write of 2 E8M0 scales breaks if you naively change `block<16` to 32 clusters. True — AND how cleanly can we fix the scale writeback so `M3` becomes an immediate `GO` instead of stalled?
   - `E2 8704` (`32 * sum(ceil(9U/32)) = 9184`): Check Astra's exact math! Is `9,184` truly a hard floor at 32-col granularity, or can splitting along K / combining with `E3` break past it?
   - `D1 Draft W13` (`draft_direct.hpp:15–35, 203–243`): Astra says Draft W13 is ALREADY N-split across `32/32/30` clusters! **IF SO, read the attached `draft_direct.hpp` and tell us WHY `Draft MoE (U=11/8/5)` still burns `110 µs` with `53.2% AIC Scalar`!!**
   - `H2` (`kernel_operator_sync_impl.h` / `target_onehop_device.hpp:683–731`): Is Astra right that only intra-chip pure DMA (`squares→statistics`) can drop `DSB_DDR` safely, or is it being overly defensive on L2 coherency?
2. **Audit for Defensive Slowdown & Missing `-1.90 ms` Gap**:
   - In `GO_LAUNCH_PLAN.md`, Astra put almost EVERY big-rock change (`M1/M2`, `M3`, `E1`, `E3`, `H2`, `H3`, `D2`, `D3/4`) into slow `TEST_FIRST_1C`, leaving mostly bookkeeping/tables/protocol docs in `GO`, AND explicitly noted the remaining items don't even sum to `-1,904 µs` (`4.2913 → < 2.40 ms`).
   - **Call out plainly**: Which items in Astra's `GO_LAUNCH_PLAN.md` are **genuine hardware-safety catches** vs **defensive over-caution / scope shrinkage**?
   - **Close the `< 2.40 ms` gap concretely**: Given the verified source below, where do the **REAL `-1,904 µs`** come from, and what **exact concrete 3-track Day-1 launch orders** (zero fluff, minimal safe bundling, maximum real 8-card drop per slot) should we give `Astra #1`, `Astra #2`, and `agy-pi` RIGHT NOW?


---

# SECTION 1: GO_LAUNCH_PLAN.md (Astra max #1)
# arch_v2 iter2 三路开工裁决 · 950DT / TP8 / S8

**三路并行 GO，整包直合 NO_GO。** 锁 v18 37be767，531 的 2f5ec34 仅作移植对照。GO 可开工，TEST_FIRST_1C 须先过单卡再接图，NO_GO 拦截所述做法。本轮仅静态核验，未跑卡或重算历史。
531 对 527 的普通层末 Restore→下一末 OB 为 −89.989 µs，六步 A 为 −72.642 µs，对 530 仅 −17.434 µs。不得叠加。蓝图四块目标加 50 余量为 2387 µs，须从 4291.3 实减 1904.3 µs。四块宣称降幅上端合计 1750，连 G1 的 110 全算也只到 2431.3 µs。
下文 H=target_onehop_device.hpp，L=engine_leaves.cpp，S=hybrid_scatter.hpp，W=mk2_tp8_s8.hpp，D=native_draft_bindings.hpp。stripe 引 531 冻结源码。O=../../pure-asc-k7-wt/astra-max-hc-barrier/build/carbon531。

## 第一拍与责任边界

|轨道|立即执行 GO|独立验证 TEST_FIRST_1C|禁止带入首包 NO_GO|
|---|---|---|---|
|#1 Astra#1，生成器和整图集成|L3–8 同输入采集与回放、双窗负例、统一票表，保留 37 Prime 和 V1 Gather|M4a/b 及 M1/2，M3、D2 分开归因|531 直接晋升、跨核型直发、直接合 PV 六槽|
|#2 Astra#2，MoE|接 Plan→末 Restore，四张 U 表、E4 flat 适配、D1 现状覆盖断言|E1+四表联测，E3 独立验证，E4 单片 DMA|E2 直接劈旧包、跨专家大 burst、重复做 D1|
|#3 agy-pi，HC/Route/Tail|接 OB→H0→Plan 与 FfnWire→H1K，保留现有 Gate 预装，先交 H1 双波协议、故障图与 G1 角色表|H2 本地可见性、H3 解耦和 Compact、D3/4|裸占 0…6、单行多写、删跨卡栅栏、直接换 Gate 核|

## Tier-1 兼容性和求解器

- **GO 有条件兼容**　spec20→generated_schedule_c17.hpp 作为唯一生成头，原 generated/flow_c17.hpp 仅转引。另出 manifest 与 RCPSP JSON，共用 ABI/布局哈希。CCEC17 仅 POD/常量表。三方交 KernelSpec、私票和区间，#1 唯一着色，禁止各轨选号。
- **NO_GO 固定 128 点或只验九对。** Mask128 只作小图优化，溢出扩展或拒绝。展开实际 40 层、L14 三态、Draft/跨步，逐窗传活槽、代次、读者、票、信用。强制 NextW2.MTE1→下窗 W2Bank.MTE2，长租约含 L20 粗池、tap、s−2 Done。
- **GO**　逐输入写者集、首末读、首写/可见点，UB 分侧，GM 按实际 backing 切片，WAR 取极大末读集。每个合法 mask 删边后重证可达，空体补桥。InnerReserve 逐物理核/方向/生存期含 +16、观测和私票，scratch 不限四段。核内 event 0…6 与 FFTS 分域，FFTS 与簇内票保守共管。
- **NO_GO 用 status=0 放行。** rcpsp_full.py:165–187 仅九任务、单 PeerSkew、无回边。83–86 只限单任务跨度，101–141 只比不同任务 ±1 周期。例，任务相隔 2P 同相位可漏冲突，租约长于 P 可撞自身。65–69 固定地址还漏末界。
- **GO 修模**　加相位与迭代号、按寿命展开自冲突和跨周期别名，核实距边、物理池、对齐、末读、FIFO 等待占头/深度、S 停发、每秩带宽与链路、八秩 Ready→实收→Done。120–129 四条带为近似，不能代替实测。回代逐命令验票后才导出。

## HC 与 Route

|项|裁决与最小动作|
|---|---|
|H1 七票|**NO_GO 原案。** H:170–206,325–355,1115 已由 lane0…6 各盯一 peer，7 是发布者，首 DMA 已越过 #14 等待。H0 提前占 AIV FFTS 0…3，target_t8.hpp:38–50 的 5/6 另有 Plan/Activation 代次。模式 0 每票须 64 方各到、收一次，单发会挂。全员按固定顺序等七票仍会堵队首。|
|H1 双波|**GO 协议。** 不同字独写不等于同址 WAW，但同一行缓存写回可丢更新，禁止共享尾指针抢槽。优先去 ring，按独立完成列分两波，每波单写者、独立序号与已消费集，无写者预到，空/错同退。沿 target_stage_bindings.hpp:98–121 隔离 128 B 标签，保留发布者、故障与 Done。每秩只加一次，MTE2→V 实收，八秩齐再舍入。单卡只验票，远端慢尾须八卡。|
|H2|**TEST_FIRST_1C 仅同芯片纯 DMA。** CANN 9.3 asc/impl/basic_api/dav_3510/kernel_operator_sync_impl.h:138–157 支持生产 PipeBarrier<MTE3>→同型 FFTS→MTE2 wait，无显式 DSB。可验证 H:683–700,725–731 的 squares→statistics。无证据保证裸 FFTS 覆盖任意 GM_L2、标量缓存或跨卡。|
|H2 边界|**NO_GO 全删。** 保留 H:112–120,200–217 的 LD/ST_DEV、DDR 获取/发布及故障分支。跨簇交错写代号和校验值，冷/热、延迟写者、槽回绕、空路逐次读验，陈旧一次即拒。既有 3.945 µs 是 E45→E117 拉取，不能记作三次 post 栅栏（首轮裁决:41）。|
|H3 Gate|**NO_GO 重做。** target_route_c.hpp:8–43、H:1057–1058、native_k7_layers.cpp:97–130 已在 H0 预装 C18…29，每簇 327680 B=320 KiB，L1 [108,172)∪[236,492)。只改 20…31 会漏列 0…63、后两簇越过 384。|
|H3 解耦|**TEST_FIRST_1C**　#56.1 为 trace。L:135–169,282–319 已独立发 CoeffLocal，仍有同核发令次序。允许 Plan 先行，保留 HC 末读→X4 覆写、投影→Coeff→H1、五路 Act→Down。Compact 首次 gather 前验 unsigned(e)<384，非法全员同退。384×4=1536 B 栈不保证驻 D-cache，反汇编查溢出与访存，对照私有 UB（首轮裁决:48–49）。|

## MLA 与 Source

- **GO 数值闭环，NO_GO 单卡直接解锁。** 531 无逐层输入。固定八秩 L3 缓存与入口，逐张量对齐 Q/K、索引、mask、sink，同一 5+16 片双向只换 fold，保留跨秩 HC、L8 Source，追量化码和 Gate 6/7、tie、ID 至 U 26→25 及下一步 492→521。
- **M1/2 TEST_FIRST_1C**　resident_16k_indexer.hpp:19–25、resident_source_limit_scan.hpp:416–444 的长扫已有 8×4 Cube。先折独立 Window，New 等 KV，Sparse 等真实 remap。双侧 Gather 不抢 V0 Restore，验 K/Open/Free、+16 与 Score UB 224 KiB 起。VMS4 只并有序段，验消耗数、并列 ID、4096 项及 L20 复选，保留已预取 67.043 MB。
- **M3 TEST_FIRST_1C**　A5 TMatmul.hpp:52–75 约束 K%64，target_route_c_projection.hpp:136–149 已有 N32/K512 MX。OA 132 + OB 165 + 激活 66 KiB 容量可排，仍须重排 N64 packed NZ 与 L1 末读，激活读取簇翻倍。
- **M3 NO_GO 只改 block<16。** mk1_stage_oa.hpp:149–202,254–286 每行两个 E8M0 合写。N32 仅一个，旧 32 B 写会踩邻片，按行交织匹配 OB 的 MX_A_ZZ，成对独写或另证分散写。mk1_back_syncall.hpp:28–45 每组改八写者，重建预到与退休。
- **M4a GO 重排**　mla_stripe_front.hpp:69–78,134–148 的 OA3/OB1 共 2,433,024 B，先排 QB 输入再发独立 O，在对应 MTE1 前收，守 QA 末读、Query→OB2 和 PV→OB0/3。检查队首与末 OB，不能把搬量算成阻塞。
- **M4b GO 延收**　mla_stripe.hpp:78–96,473–501 依实际写槽交集判 pending，不能硬编码 4/5。纯历史跳过前置 S 等待，仍须退休 #10。有 pending 在首条相关 MTE2 前收，保留算址 V→S 和解码 MTE2→V，空窗同退。
- **M4c NO_GO**　527_1c PV run.log:249–251 为 HOLD。RotatedQ 属 AIC 票，V1 不能直接用 AIV FFTS 放行。保留 front:149–160,223–227 的 MTE3→本簇 AIC→同型汇合，可试移到消费队列。

## MoE、Tail 与公共热段

- **E1 TEST_FIRST_1C**　L:135–140 已预装权重。O/metrics.log:1–4 末 Act→Plan 中位 2.372 µs，计全体投影后 0.457，非固定 5.15。按簇等输入齐和 HC 退租，S:404–414 第三槽 MTE1 末读即返，W:404–416 的 FIX 写双侧 TotalUb 另验末读。验首 job、末 ND 与末 Restore 同退。
- **E2 GO 四表，NO_GO 8704。** O/times.log:2–3 的 531 U 分桶 19–21/22–24/25–27/30–31 各 11/17/6/6 层。32 列粒度下峰宽和 ≥32Σceil(9U/32)=9184，原三片四表已达。128 拆半不破界，旧 K64 Gate/Up 和 scale 也不能直接切址。保留 22/23/24/27 表，逐 U 验 6 job、56 包、12 片、176128 B 和 M48。
- **E3 TEST_FIRST_1C**　#83 为时间戳。S:438–476,524–583 已分首六/余量 DMA。两波须按 slot 覆盖所有列、A/SA、补零、行前缀及 V1 插入。U≤6 退空票，避免尾波还等 W13 时提前复用 L1/L0。91 µs 未证可藏。
- **E4 GO flat，TEST_FIRST_1C 单片直搬。** T8_V16_STAGE_FACTOR.md:34–43 单卡配对 −32.160 µs，保留非零偏移与原首包顺序。W:355–399 每片 27200 B，L1 pitch 27648，GM 同 owner 跨连续专家步长 870400。禁跨 ID 拼连续流，核对实际 LOAD_GM_TO_L1 和 V1 插入 2…7。
- **D1 NO_GO 重写同表。** draft_direct.hpp:15–35,203–243 已按 N 切，U=11/8/5 用 32/32/30 簇。U5 有 45 个 N32 单元，至少一簇 N64，补两簇不降峰宽。W2 本就按 owner。保留变 U、多波和尾部 neutral。
- **D2 TEST_FIRST_1C**　Draft 独立绑定，验三层实际行数、零折窗、KV 代次和 Prime 末读。**D3/4 TEST_FIRST_1C**　D:446–466 已并行 gather，八路不得多次 Accept/Promote。六跳沿 H1/H2 门禁。D:259–305 表路径首轮 Markov 已融合，prime 为空，后轮等前一 token 与 logits。
- **G1 GO**　按 subblock 静态分流，共享冷体，Top6/OB 控展开。两侧同代到退，检查双 ELF、A 零 SYS_CNT、每角色热段 ≤12 KiB。32 KiB 和收益均不作保证。

**合图门禁**　1017 冷热分离，逐张量 finite、rel_l2≤1e−4、cos≥0.99999。八秩首四 [284,305,5117,277]、first_305_match、A/B 同轨、fault=0、零竞态越界回退、逐层 U 与逐秩六步 ΣU 对账。按最慢秩同端点及六步 A 验收益，B 单列探针差。


---

# SECTION 2: ARCH_V2_ITER2_SPEC.md (Astra max #1)
# arch_v2 iter2 实施规格 · Pure TP8 / S8 / K7 / 1017 / 16K

**决策**　采用主机静态图编译、设备原生循环。冻结旧核和 v1 原型作对照。唯一入口为本目录，先闭合数值链，再生成双窗，最后三路合图。
沿用 [RFC](PIPELINE_ABSTRACTION_RFC.md) 的端点预算和 [Carbon 裁决](ASTRA_VS_CARBON_VERDICT.md) 的修订。离线复核件在 ../../pure-asc-k7-wt/astra-max-hc-barrier/build/carbon531/。
531 冻结源码在同一工作树 build/astra-flow/src，基于 2f5ec34。V6 对照为 530 的 37be767。接入前锁定集成提交、形状、权重和设备 ABI，禁止混用两套布局。

## 1　执行边界

- **Host** 在 host/ 用 g++ C++20 实现图构建、校验、区间分配、事件着色、排程输入输出和头文件生成。现有 include/flow.hpp、decode.hpp、wire.hpp、check_proto.cpp 仅作语义与负例来源。
- **Device** 只含生成的 generated/flow_c17.hpp 与各角色的原生 CCEC 适配器。沿用 dav-c310、-xcce -O3 -std=c++17。CCEC 能编部分 C++20，本机 array 与 PTO 入口在 GCC 12 bits/stl_pair.h:326,330 冲突。
- 生成物含固定宽度整数、普通枚举、POD、constexpr 常量和原生定长数组。导出版本、配置摘要、端口签名、槽偏移、参与集、票号、发令顺序、进入与退出状态。另出 manifest.json 供主机审计。
- 按角色及有限变体特化，热点用常量索引展开。禁止设备遍历图、堆分配、动态引用计数、每层复制整段代码。业务循环可 noinline，按链接后每角色热路径去重统计 ≤12 KiB，目标 AIV I-miss <2%。
- 每个原生体提交 KernelSpec{owner,role,variant,reads,writes,private_events,regions,queue_order,empty_path,hot_symbols}。私有票含方向、双方、基号、对侧、初始信用和生存期。未申报资源拒绝合图。
- 统一后端负责通知。手工事件、TPUSH/TPOP 内部信用、自动 bufid 三选一管理同一条边。无切分 C2V 只投 V0。原生 CCEC 无自动 bufid pass，禁止重复发收。
- 每秩 32 C、64 V。每簇 L1 512 KiB，L0A/B 各 64、L0C 256，每个 V 独立可排 UB 248。禁新增 GM inbox、跨簇 FP32 副本、CCU、跨卡 Notify、7/8 路 TRY_WAIT、全核 GM 自旋。

## 2　Host 数据模型与七项强制修订

主机用连续 NodeId 与可增长位集，阶段名仅用于端口寻址。泳道 stage/aux、物理事件、跨卡序列三域独立。时间点细到队列命令。

~~~cpp
struct Point { NodeId node; PhysicalLane lane; Pipe pipe; uint16_t ordinal; };
struct Key { uint64_t step; Domain domain; int layer, row, group, tile, generation; };
struct View { Key key; Pool pool; Owner owner; uint32_t begin, end, align; };
struct Read { View view; Point first_use, last_use; WriterSet writers; Guard guard; };
struct Write { View view; Point first_write, visible; Guard guard; };
struct Edge { Point src, dst; Kind kind; Scope scope; int distance; Guard guard; };
struct Boundary { LiveViews views; ReaderSets pending; Tickets issued; Credits balance; Epochs epochs; };
~~~

### 2.1　双窗与回边
- 编译相邻层 ℓ、ℓ+1，导入 in，导出 out。每个出口映射到下一窗同名实体，仅发一次重叠层。禁止将两个 schedule 独立从空票池启动。Plain+Source 已有 105 节点。
- Edge.distance 是消费者相对生产者跨越的调度周期数。零距离子图必须无环。回边按代次平移，稳态要求 out 与下一 in 在槽轮转后同构。枚举所有相邻变体及末层→下一步。
- 强制生成 NextW2(ℓ).last_use[MTE1] → W2Bank(ℓ+1).first_write[MTE2]，原型别名 L1 [0,64) KiB。保留 W2Read→Prime 分叉，M/FIX 仍各持 L0 租约。跨窗每笔未消费票必须随槽导出。
- slot=i%D，generation=i/D。初始仅有空槽，首轮不等虚构返还，尾轮不再发无人消费的信用。Source 索引、L20 粗池、tap、HC Done 可跨多窗，持有到真实末读。

### 2.2　空路径与传递消边
- 枚举 fresh、Source、Plain、空 Window、空专家、单尾、故障及合法角色掩码。每条路径展开 first_use→内部命令→visible，分别生成 happens-before 闭包。不可枚举的动态条件须给保守摘要。
- 仅当边的全部合法激活路径在删去该边后仍可达，才标 covered。按相同条件判旧 wait→新 set。禁止相互借证消边，消边后逐路径重验。
- 空体若省算术会断开入口与出口队列，显式补最小 set/wait 桥或编译独立空图。空数据不得发越界 DMA。已发票仍须对称收退，故障 poison 禁止提交。531 有 8 个无 Window 簇，仍有 Sparse 工作。

### 2.3　逐输入 RAW 与精确 WAR
- API 为 read(view,first_use,last_use,writers) 与 write(view,first_write,visible)。每个有效字节必须有唯一可见定义或显式归约贡献集，检查物理写者全覆盖且恰好一次。
- RAW 从每个必要 visible 到对应 first_use。Head 在 GM，先收 PlainQ 与 RotatedQ 再 MTE2 搬 Q，之后 MTE1 提取。EarlyKey 在 L1，直接在 MTE1 收。IndexQ→Offers 补真正写簇汇合，H1K 已经 KReady 保护。
- WAR 从旧读者 last_use 到新 first_write。Score/WindowPV 末读 MTE1→X4 写 L1 的 MTE3，允许 V 先量化。WAW 对无读覆盖也需证明先后。禁止用最终 FIX 替代所有末读。

### 2.4　编译器与设备 ABI
- Host 验证所有输入后原子生成 C++17 头及清单。设备编译期核对版本、角色、布局和变体。两镜像必须同一资源摘要，观测票另行预留。禁止把主机结构体 NTTP、consteval、STL 容器带入设备。

### 2.5　物理池与异尺寸别名
- Pool 按 rank/cluster/L1,L0A,L0B,L0C 和 rank/cluster/UB_V0,UB_V1 分开，GM 按实际 backing 与切片登记。V 展开为两份，V→V1 只投影同侧。V0→V1 禁止直读对方 UB。
- 区间统一字节半开，按所有端点切片。相交切片分别验代、末读和覆盖，未覆盖余段维持原租约。允许 Query [424,440)→OB [424,506.5)、K0 [42,74)→OA [42,75) KiB，新增覆盖部分也必须空闲。

### 2.6　等待位置
- publish 在真实生产管线完成后发，defer_wait 只登记，finalize 在首消费队列前收。独立命令先入队。S 只为真实标量地址、控制、可见性和错误判定等待。普通热路径禁 PIPE_ALL 和全芯 Mix 补漏。
- Source 有 8 个 S 输入、Plain 7 个，逐个迁移。Probability 发令早于 SourceReady 标量汇合。跨簇仅用真实支持的同类核 FFTS，空参与者补到达。跨 GM 发布须写退、DDR 可见、获准后读。

### 2.7　末读去支配与票着色
- 对每个重叠切片先求必达关系下极大末读者反链，再建 WAR。只有所有覆盖路径均被另一读者支配才删早读者。先收集完整读集，禁止按遍历顺序边看边发。
- event 按物理核、srcPipe、dstPipe 着色，默认 0…6，7 保留出口。簇内基号连同 C 侧 +16 成对申领。簇内与同类 FFTS 保守共管 0…10，11…15 留给已声明协议。先扣私有票和观测票。
- 复用必须证明所有旧收者已消费再允许新 set。跨簇另需全参与者退休证明。票池耗尽时调整排程或深度，禁止取模撞号。逐角色验证等待无环、发收匹配和出口信用守恒。

## 3　周期 RCPSP 与选型

- 工具为 ~/hw-native/.venv/bin/python3 的 SciPy 1.17.1 / HiGHS 1.12.0。carbon531/rcpsp.py 的两层 20 点、62 个二元选择、106 条约束已整数回代，gap=0 只说明该子模型可解。
- 变量分开发令、队首、执行、完成、可见、归还。周期 P，边约束 start(v)+distance×P ≥ finish(u)+lag。先求跨秩最慢提交最小，再按票数、热体、空闲和内存峰值破同分。记录可行解、下界、gap、超时。
- 每核 MTE2/MTE1/M/FIX/V/MTE3 分队列。MTE2 的首条、余七条、权重及 K 请求共享真实 FIFO，显式约束阻塞 wait、发令顺序、在途槽数与返回。S 阻塞时不得继续发同核后续命令。不同队列仅凭依赖和资源串行。
- HBM 按秩共享服务率及突发分段约束，跨卡链路另计。冷读、热命中、预取各记一次。按同时活跃簇数和包型标定，禁止给每簇独占整卡峰值。L1/UB/L0 活跃期覆盖 first_write 到最后实际读，别名用二择一次序或不相交布局。
- 同秩同钟取差，跨秩由 Ready→观察→拉取→Done 建边，禁止混减未校准时钟。Target 双步 80 跳，2ℓ/2ℓ+1 区分 H0/H1。每个观察者最多等一个 peer。MTE2→V 实收后才计贡献，八秩齐后转 BF16。覆盖 s−2 前齐收其 Done。
- 用真实逐层 U、Source 分布、Engram、Draft 三层六跳、双 LM、Markov 与跨步回收构造场景。校准慢尾和争用，验证原始层序与最坏合法路径。求解按双窗模板分解，整步复核共享资源和周期回边。
- MoE 保留 128/96/64 三片。装箱变量是每簇三种片的个数，32 簇每类合计 U。每簇 ≤6 jobs、≤56 packets、单片 ≤12 fragments、私有结果 ≤176128 B，检验 K 尾、M16/32/48 及 slot 映射。
- carbon531/metrics.log 有可行组合。U=22/23/24 峰宽 256→224，U=27 为 288→256。531 共 18 层，线性情景仅 33.948 µs。按包数、实际行窗和末 Restore 再筛。不能把 48 行多分量 X4 简化为 8 行。
- Shared W13 与 Act 已在 Plan 前。V6 已前移 Down 权重。只排 Down 计算，按簇等实际输入和 HC 末读，归还第三槽后才发对应专家包。与四表联合看末 Restore，不重复申领收益。
- 保留 V1 提早 Gather。531 发布者直露估计 0.105 µs/秩，固定 V0 的 V1 完成尾差 0.398，均非整步收益。拒绝整批后移。Source 已预取 67.043/77.857 MB。双 LM 每秩词表 165.478 MB 超 128 MiB，NotAllocKeep 不锁驻留。
- 目标按同一末点分账。每秩 MLA+Source ≤710，含 40×13、8×15 额外 Source、入口与 Engram 70。H0+Route+H1 ≤552，MoE ≤795，Tail ≤280，未分摊 ≤50，最慢秩 ≤2387 µs。只作联合预算。

## 4　压缩后严格依次执行

1. **L3–L8 同输入数值链。** 先读 ~/hw-native/AGENTS.md 与适用技能。531 原始目录为 ../results/slot_531_astra_mla_v1_gather_flow_8c_2f5ec34_20261220_214421/agentx/。基线 527，531 与冻结 528 五阶段回执相同。warmup 0 首个可见 U 差在 L8 26→25，warmup 1 proposal[2] 492→521。
   固定 1017、16K、八秩 L3 入口和缓存。先验 Q/K、索引、mask、sink 与每片 (m,l,n)，再用同一 5+16 片重放原归并和 8 面 fold。逐层对量化码、OB、HC、Gate 第 6/7 名、tie-break、专家 ID、权重和 U。只替换归并做双向反事实，找首个异值并追至 L8。
   531 未存这些张量，vector<false>(…,true,…) 不导出，原 Diagnostic 会提前返回。先做离线对拍与不截断的采集接口，证据不足保持 HOLD。无新授权不跑卡。逐张量 finite、rel_l2≤1e−4、cos≥0.99999。保持 MXFP4/8、BF16、RoPE、RMS/QNorm ε=1e−20 及完整贡献。
2. **Host 双窗生成器。** 先写七类失败用例，再实现物理展开→分支闭包→区间与末读→排程→着色→回代→生成。覆盖 Plain↔Source、空窗、无 job、故障、代次回绕、双侧票和异尺寸别名。Host C++20 与生成头 CCEC17 分开验证，离线构建 16 路，临时文件仅共享盘。核对 Mode A/B 的 ELF、热体、隐藏同步和发收清单。
3. **三路合拢。** Astra #1 负责 H1K→QA、Source/Idx、Window/Sparse、OA/OB 与 Draft Attention。Astra #2 负责 X4、四表、Shared Down、W13/W2/Restore、Draft Experts。agy-pi 负责 OB→H0→Gate/Plan、FfnWire→H1K、peer/Done、残差和 Tail 接力。三方只交端口契约与原生体，统一编译一份票表。
   L0/1/14 fresh，1/14 Engram，0/13/39 不发普通 carry，保留 37 次 Prime。Source 在 2/8/14/20/24/28/32/36，L20 粗池保留至末次重选。36–38 tap 到 Draft 首读，39 转 LM→Accept→Draft3L→LM→Commit。
   以末 Restore→下一 OB、OB→末 Plan、Plan→末 Restore 闭合。531 对 527 普通层净差 −89.989 µs，E2 相对 QA 移动 120.608，禁止再用局部 −217.154 申领。最终按六步 Mode A、配对 A/B 与探针差分报，八秩首四 [284,305,5117,277]、first_305_match、同轨、finite、fault=0、无越界竞态、零回退和逐秩逐步 ΣU/逐层 U 全过后才可晋升。


---

# SECTION 3: EXACT `main v18` / `Slot 531` SOURCE SNIPPETS CITED BY ASTRA

## target_route_c.hpp (lines 1-65) — H3 Gate Preload
```cpp
   1: // Copyright (c) PyPTO Contributors.
   2: #pragma once
   3: 
   4: #include <dsv41_k7/moe_if.hpp>
   5: 
   6: namespace dsv41_k7::runtime::route_c {
   7: 
   8: inline constexpr int GateColumns = 32;
   9: inline constexpr int WeightK = 1024;
  10: inline constexpr int WeightPanels = kHiddenSize / WeightK;
  11: inline constexpr int GateWeightStep = GateColumns * WeightK * sizeof(uint16_t);
  12: inline constexpr int SharedWeightBytes = GateColumns * WeightK;
  13: inline constexpr int SharedScaleBytes = SharedWeightBytes / 32;
  14: inline constexpr int SharedPanelBytes = SharedWeightBytes + SharedScaleBytes;
  15: inline constexpr int SharedL1 = 240 * 1024;
  16: inline constexpr int Top6Rows = kStepRows;
  17: 
  18: static_assert(WeightPanels == 5);
  19: static_assert(GateWeightStep * WeightPanels == 327680);
  20: static_assert(SharedPanelBytes * WeightPanels == 168960);
  21: static_assert(SharedL1 + SharedPanelBytes * WeightPanels <= 512 * 1024);
  22: static_assert(moe::kSharedProjectionOwners == 18 && moe::kRouterProjectionOwners == 12);
  23: 
  24: #ifdef __CCE_AICORE__
  25: #define DSV41_ROUTE_C_INLINE __aicore__ inline
  26: #else
  27: #define DSV41_ROUTE_C_INLINE inline
  28: #endif
  29: DSV41_ROUTE_C_INLINE constexpr int gate_l1(int panel)
  30: {
  31:     // Both HC projection slots stay owned by HC through its final FIX drain.
  32:     return panel == 0 ? 108 * 1024 : 236 * 1024 + (panel - 1) * GateWeightStep;
  33: }
  34: 
  35: DSV41_ROUTE_C_INLINE constexpr bool shared_owner(int cluster)
  36: {
  37:     return cluster < moe::kSharedProjectionOwners;
  38: }
  39: 
  40: DSV41_ROUTE_C_INLINE constexpr bool gate_owner(int cluster)
  41: {
  42:     return cluster >= moe::kSharedProjectionOwners
  43:         && cluster < moe::kSharedProjectionOwners + moe::kRouterProjectionOwners;
  44: }
  45: 
  46: DSV41_ROUTE_C_INLINE constexpr bool activation_owner(int cluster)
  47: {
  48: #ifdef DSV41_TARGET_HC_ASYNC
  49:     return cluster >= 8 && cluster < 13;
  50: #else
  51:     return cluster >= 6 && cluster < 11;
  52: #endif
  53: }
  54: 
  55: #undef DSV41_ROUTE_C_INLINE
  56: 
  57: static_assert(gate_l1(0) + GateWeightStep <= 176 * 1024);
  58: static_assert(gate_l1(4) + GateWeightStep <= 512 * 1024);
  59: 
  60: // FFTS IDs are per core type. All 32 Cubes arrive and retire Gate/Shared
  61: // #8/#9; all 64 vectors retire Top6 #14. FFN coefficients retire in the plan Mix.
  62: // Local flags use the paired partner's +16 index where appropriate.
  63: inline constexpr int GateFfts = 8;
  64: inline constexpr int SharedFfts = 9;
  65: 
```

## target_t8.hpp (lines 1-80) — H1 FFTS Flag Allocation
```cpp
   1: #pragma once
   2: 
   3: // Target-only, HC80 + Route C. Keep the baseline flag space free for
   4: // snapshots, fresh layers and the two Engram boundaries.
   5: #if defined(__CCE_AICORE__)
   6: namespace dsv41_k7::runtime::t8 {
   7: #ifdef DSV41_T8_LAYOUT
   8: // dav-c310 uses a 2 KiB preload unit. The PC is local to the actual
   9: // role's image. Never materialize a host pointer or assume a link address.
  10: template<int Blocks>
  11: __aicore__ __attribute__((always_inline)) inline void fetch_text()
  12: {
  13:     static_assert(Blocks > 0 && Blocks <= 6);
  14:     const uint64_t pc = get_pc() & 0xffffffffffffULL;
  15:     preload(reinterpret_cast<const void*>(pc), Blocks);
  16: }
  17: #endif
  18: 
  19: #ifdef DSV41_T8_WAVE2
  20: // These are role-private PCs in the running image. A/B are linked
  21: // separately, so never use host symbols or offsets from a previous ELF.
  22: // All slots start empty at launch. They are hints, never data addresses.
  23: struct HotText {
  24:     uint64_t attention{}, front{}, back{}, pull{}, route{};
  25:     __aicore__ __attribute__((always_inline)) static inline void remember(uint64_t& dst)
  26:     {
  27:         dst = get_pc() & 0xffffffffffffULL;
  28:     }
  29:     template<int Blocks>
  30:     __aicore__ __attribute__((always_inline)) static inline void issue(uint64_t pc)
  31:     {
  32:         static_assert(Blocks >= 1 && Blocks <= 3);
  33:         if (pc) preload(reinterpret_cast<const void*>(pc - 128), Blocks);
  34:     }
  35: };
  36: #endif
  37: 
  38: #ifdef DSV41_T8_FLOW
  39: // IDs 5 and 6 are vector FFTS generations. The carry consumes
  40: // 0..3 before the next H0, and Ready/H0 norm share 10 in sequence.
  41: #ifdef DSV41_T8_MOE_V6
  42: // Vec0 forwards the existing Top6/X4 #14. It is consumed on MTE2
  43: // before the first weight packet. No additional FFTS generation.
  44: constexpr int DictionaryLocal = 2;
  45: #endif
  46: constexpr int Plan = 5;
  47: constexpr int Activation = 6;
  48: constexpr int PlanLocal = 14;
  49: constexpr int ActivationLocal = 15;
  50: constexpr int InsertLocal = 11; // AIV1, consumed at 11+16
  51: 
  52: // The vector cohort is the sole producer. Each AIV0 forwards the
  53: // global completion to its own Cube. There is no reverse Cube quorum.
  54: template<int Event, int Local>
  55: __aicore__ __attribute__((always_inline)) inline void release_to_cube(int role)
  56: {
  57: #ifdef __DAV_VEC__
  58:     ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0, Event));
  59:     wait_flag_dev(PIPE_S, Event);
  60:     if (role == 1) set_intra_block(PIPE_S, Local);
  61: #elif defined(__DAV_CUBE__)
  62:     wait_intra_block(PIPE_S, Local);
  63: #endif
  64:     dsb(DSB_DDR);
  65: }
  66: #endif
  67: 
  68: #ifdef DSV41_T8_WAVE2
  69: // AIV FFTS 14, AIC FFTS 11 and local tickets 12/13. The cohorts
  70: // publish independently. Never wait for the other side before sending.
  71: __aicore__ inline void vector_fence()
  72: {
  73: #ifdef __DAV_VEC__
  74:     pipe_barrier(PIPE_ALL);
  75:     dsb(DSB_DDR);
  76:     ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0, pto::SYNC_AIV_ONLY_ALL));
  77:     wait_flag_dev(PIPE_S, pto::SYNC_AIV_ONLY_ALL);
  78:     dsb(DSB_DDR);
  79: #endif
  80: }
```

## target_onehop_device.hpp (lines 165-230, 675-745) — H1 Peer Gate & H2 Post/RMS
```cpp
 165:     const auto seq = target_hc80_seq(base, layer, ffn);
 166: #ifdef DSV41_T8_WAVE2
 167:     const int peer_id = first_source(packet.rank, lane);
 168:     bool source_ok = true;
 169: #endif
 170:     if (lane < kTpWorldSize - 1) {
 171:         auto& peer = hc80_ring(packet, packet.rank ^ (lane + 1));
 172:         if (!hc80_wait(peer.ready, peer.fault, seq)) {
 173:             auto& own = hc80_ring(packet, packet.rank);
 174:             hc80_write(own.fault, seq);
 175:             set_tag(local.failure, epoch);
 176: #ifdef DSV41_T8_WAVE2
 177:             source_ok = false;
 178: #endif
 179:         }
 180:     } else if (
 181: #ifdef DSV41_TARGET_HC_ASYNC
 182:                !ffn &&
 183: #endif
 184:                lane == Hc80Publisher * kAivPerCluster + 1) {
 185:         // The local stripe has the same producer completion proof as every
 186:         // remote stripe. C3 sends this event after the 32-Cube rendezvous.
 187:         wait_intra_block(PIPE_S, Hc80ProducerLocal);
 188:     }
 189:     ffts_cross_core_sync(PIPE_V, pto::getFFTSMsg(0x0, pto::SYNC_AIV_ONLY_ALL));
 190: #ifdef DSV41_T8_WAVE2
 191:     // Ready for the observed rank is enough to issue the first DMA.
 192:     // Non-observers consume local completion on MTE2 while the other
 193:     // observers may still be waiting for remote Ready. Lane 7 already
 194:     // consumed its own local ticket before sending the cohort event.
 195:     const auto issue = trace.begin();
 196:     if (lane >= kTpWorldSize) {
 197:         if (ffn) wait_flag_dev(PIPE_MTE2, HcAsyncAivReady);
 198:         else wait_intra_block(PIPE_MTE2, Hc80ProducerLocal);
 199:     }
 200:     // The observer read Ready via LD_DEV. Acquire DDR before the
 201:     // first remote MTE2, which now precedes the common #14 wait.
 202:     if (lane < kTpWorldSize - 1) dsb(DSB_DDR);
 203:     if (source_ok) pull_stripe(packet, peer_id, base, layer, ffn, lane);
 204:     trace.end(issue, kStageT8SlotA, layer, (ffn ? 128 : 0) | peer_id);
 205: #endif
 206:     wait_flag_dev(PIPE_S, pto::SYNC_AIV_ONLY_ALL);
 207: #ifdef DSV41_TARGET_HC_ASYNC
 208: #ifdef DSV41_T8_WAVE2
 209:     if (ffn && lane < kTpWorldSize - 1)
 210: #else
 211:     if (ffn && lane != Hc80Publisher * kAivPerCluster + 1)
 212: #endif
 213:         wait_flag_dev(PIPE_S, HcAsyncAivReady);
 214: #endif
 215:     dsb(DSB_DDR);
 216:     trace.end(start, kStageHcInputWait, layer, ffn);
 217:     const bool ok = !failed(local, epoch);
 218: #ifdef DSV41_T8_WAVE2
 219:     if (!ok) pipe_barrier(PIPE_ALL);
 220: #endif
 221:     return ok;
 222: }
 223: 
 224: #ifdef DSV41_TARGET_HC_ASYNC
 225: __aicore__ inline void publish_w2(const __gm__ TargetOneHop& packet, __gm__ TargetOneHopWindow& local,
 226:     uint32_t base, uint32_t epoch, int layer, int lane, TargetTrace& trace)
 227: {
 228:     const auto start = trace.begin();
 229:     // Vec0 returns from restore_local after MTE3->S and DDR. Vec1 does
 230:     // not write the wire and contributes its arrival from the same boundary.
```

## target_onehop_device.hpp (lines 675-745) — H2 squares -> statistics
```cpp
 675:     else t8::HotText::issue<2>(trace.hot.route);
 676: #endif
 677: #ifdef DSV41_TARGET_HC_ASYNC
 678:     if (ffn && packet.carry_z) {
 679: #ifdef DSV41_T8_WAVE2
 680:         // post() already formed [(r0*p0 + r1*p1) + (r2*p2 + r3*p3)]
 681:         // in Contracted and published four independent squares per row.
 682:         // Keep Z local. Only these four floats leave UB before the release.
 683:         dsv41::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
 684:         dsb(DSB_DDR);
 685:         trace.end(start, kStageHcAsyncCarry, layer, 0);
 686:         arrive_rms(pair);
 687: #else
 688:         publish_carry(work, addr<float>(packet.carry_z), pair, layer, trace);
 689: #endif
 690:         work.store_residual();
 691:     }
 692: #endif
 693:     if (!ffn) {
 694: #ifdef DSV41_TARGET_H0_PROJECT_AHEAD
 695:         work.store_residual();
 696: #endif
 697:         set_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
 698:         wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
 699:         dsb(DSB_DDR);
 700:         arrive_rms(pair);
 701: #if !defined(DSV41_TARGET_HC80_RMS) && !defined(DSV41_TARGET_H0_PROJECT_AHEAD)
 702:         // Residual and HC panel stores are independent of the RMS fan-in.
 703:         work.store_residual();
 704: #endif
 705:     }
 706:     trace.end(start, kStageHcConsumerExec, layer, 2 * ffn);
 707: #ifdef DSV41_TARGET_H0_PROJECT_AHEAD
 708:     if (!ffn) h0_release_projection(lane, layer, trace);
 709: #endif
 710: 
 711:     if (packet.next_squares
 712: #ifdef DSV41_TARGET_HC80_RMS
 713:         && ffn
 714: #endif
 715:     ) {
 716:         start = trace.begin();
 717:         store_hc_panels(work, addr<float>(packet.next_squares));
 718:         trace.end(start, kStageHcPostCompute, layer, ffn);
 719:     }
 720:     uint64_t tap_ticks = 0;
 721:     work.capture(resident::MeshTap{packet.tap, tap_ticks});
 722: #ifdef DSV41_T8_WAVE2
 723:     if (ffn && packet.carry_z) {
 724:         const auto wait = trace.begin();
 725:         wait_rms(pair);
 726:         dsb(DSB_DDR);
 727:         trace.end(wait, kStageHcAsyncCarry, layer, 1);
 728:         const auto norm = trace.begin();
 729:         work.load_statistics();
 730:         set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
 731:         wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
 732:         work.normalize();
 733:         if (work.last) {
 734:             constexpr int pad_rows = dsv41::M - kStepRows;
 735:             constexpr int scratch = 64 * 1024;
 736:             static_assert(pad_rows == 8 && scratch >= Work::End);
 737:             using Pad = Tile<TileType::Vec, uint8_t, pad_rows, 2*kColumns>;
 738:             Pad pad;
 739:             TASSIGN(pad, scratch);
 740:             TEXPANDS(pad, uint8_t{0});
 741:             set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
 742:             wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
 743:             auto* zero = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(scratch));
 744:             const int off = kStepRows * kHiddenSize + column;
 745:             pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint8_t*>(panel.rms.normalized + off),
```

## mk1_stage_oa.hpp (lines 145-210, 250-290) — M3 N=32 OA E8M0 Scale Writeback
```cpp
 145: }
 146: #endif
 147: 
 148: #ifdef __DAV_VEC__
 149: __tf__ __aicore__ inline void finish_split_panel(
 150:     FpPanel::TileDType __in__ low_arg, FpPanel::TileDType __in__ high_arg,
 151:     Vec64<F>::TileDType __out__ payload_arg, ScalePair::TileDType __out__ codes_arg, uint16_t rows)
 152: {
 153:     auto* low = (__ubuf__ float*)__cce_get_tile_ptr(low_arg);
 154:     auto* high = (__ubuf__ float*)__cce_get_tile_ptr(high_arg);
 155:     auto* payload = (__ubuf__ uint8_t*)__cce_get_tile_ptr(payload_arg);
 156:     auto* codes = (__ubuf__ uint16_t*)__cce_get_tile_ptr(codes_arg);
 157:     __VEC_SCOPE__ {
 158:         const MaskReg full = pset_b32(PAT_ALL);
 159:         const MaskReg lower = pset_b32(PAT_VL32);
 160:         const MaskReg one = pset_b16(PAT_VL1);
 161:         MaskReg upper;
 162:         pnot(upper, lower, full);
 163:         RegTensor<int32_t> ceiling;
 164:         vbr(ceiling, 254);
 165:         for (uint16_t row = 0; row < rows; ++row) {
 166:             RegTensor<float> value;
 167:             RegTensor<int32_t> exponent;
 168:             RegTensor<float> extra, magnitude, lo, hi, maximum;
 169:             RegTensor<bfloat16_t> rounded;
 170:             vlds(value, low, row * KTile, NORM);
 171:             vlds(extra, high, row * KTile, NORM);
 172:             vadd(value, value, extra, full, MODE_ZEROING);
 173:             vcvt(rounded, value, full, ROUND_R, RS_DISABLE, PART_EVEN);
 174:             vcvt(value, rounded, full, PART_EVEN);
 175:             vabs(magnitude, value, full);
 176:             vcmax(lo, magnitude, lower);
 177:             vcmax(hi, magnitude, upper);
 178:             vdup(lo, lo, full, POS_LOWEST, MODE_ZEROING);
 179:             vdup(hi, hi, full, POS_LOWEST, MODE_ZEROING);
 180:             vsel(maximum, lo, hi, lower);
 181:             RegTensor<float> scale_input;
 182:             vmaxs(scale_input, maximum, 1.0e-4f, full, MODE_ZEROING);
 183:             vmuls(scale_input, scale_input, 1.0f / 448.0f, full, MODE_ZEROING);
 184:             vadds(exponent, (RegTensor<int32_t>&)scale_input, 8388607, full, MODE_ZEROING);
 185:             vshrs(exponent, exponent, 23, full, MODE_ZEROING);
 186:             RegTensor<int32_t> reciprocal;
 187:             vsub(reciprocal, ceiling, exponent, full);
 188:             vshls(reciprocal, reciprocal, 23, full);
 189:             MaskReg positive;
 190:             vcmps_gt(positive, exponent, 0, full);
 191:             vmul(value, value, (RegTensor<float>&)reciprocal, positive, MODE_ZEROING);
 192:             vmaxs(value, value, -448.0f, full, MODE_ZEROING);
 193:             vmins(value, value, 448.0f, full, MODE_ZEROING);
 194:             vector_f8e4m3 fp8;
 195:             vcvt(fp8, value, full, ROUND_R, RS_ENABLE, PART_P0);
 196:             vsts((vector_u8&)fp8, payload, row * KTile, PK4_B32, full);
 197:             RegTensor<uint32_t> first, second;
 198:             vdup(first, (RegTensor<uint32_t>&)exponent, full, POS_LOWEST, MODE_ZEROING);
 199:             vdup(second, (RegTensor<uint32_t>&)exponent, full, POS_HIGHEST, MODE_ZEROING);
 200:             vshls(second, second, 8u, full, MODE_ZEROING);
 201:             vor(first, first, second, full);
 202:             vsts((RegTensor<uint16_t>&)first, codes, row, ONEPT_B16, one);
 203:         }
 204:     }
 205: }
 206: #endif
 207: 
 208: template <bool PublishAtJoin = false, bool PackedRight = false, bool DirectScaleRows = false,
 209:           bool StreamMerge = false, bool EarlyWeights = false, bool FourActivations = false>
 210: __aicore__ inline void run(mk1::StageArgs args)
```

## mk1_stage_oa.hpp (lines 250-290)
```cpp
 250:         }
 251:         set_intra_block(PIPE_FIX, Ready);
 252:         if constexpr (!PublishAtJoin) wait_intra_block(PIPE_FIX, Done);
 253: #elif defined(__DAV_VEC__)
 254:         auto* counts = mk1::data<int32_t>(args, 4);
 255:         dcci(counts, SINGLE_CACHE_LINE);
 256:         const int rows = counts[0] < M ? counts[0] : M;
 257:         BfPanel bf;
 258:         Vec64<F> fp;
 259:         Vec64<uint8_t> zero_payload;
 260:         ScalePair code;
 261:         Tile<TileType::Vec, float, 1, M> weights;
 262:         TASSIGN(bf, 0);
 263:         TASSIGN(fp, PayloadUb);
 264:         TASSIGN(zero_payload, PayloadUb);
 265:         TASSIGN(code, CodeUb);
 266:         TASSIGN(weights, CodeUb + 32);
 267:         TEXPANDS(zero_payload, static_cast<uint8_t>(0));
 268:         TEXPANDS(code, static_cast<uint8_t>(ScaleOne));
 269:         wait_intra_block(PIPE_V, Ready);
 270:         if (groups == 1) {
 271:             FpPanel low_vec, high_vec;
 272:             TASSIGN(low_vec, LowUb);
 273:             TASSIGN(high_vec, HighUb);
 274:             finish_split_panel(low_vec.data(), high_vec.data(), fp.data(), code.data(), rows);
 275:         } else {
 276:             quantize_panel<false, true>(
 277:                 fp.data(), code.data(), bf.data(), bf.data(), weights.data(), rows, KTile);
 278:         }
 279:         set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
 280:         wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
 281:         const int offset = group * n + col;
 282:         using Out = GM<F, M, KTile>;
 283:         Out output(mk1::data<F>(args, 5) + offset, typename Out::Shape(M, KTile), typename Out::Stride(M, groups * n));
 284:         GM<uint8_t, 1, M * Groups> scales(mk1::data<uint8_t>(args, 6) + offset / Group * M);
 285:         TSTORE(output, fp);
 286:         TSTORE(scales, code);
 287:         if constexpr (!PublishAtJoin) set_intra_block(PIPE_MTE3, Done);
 288: #endif
 289:         if (item + workers < groups * panels) pipe_barrier(PIPE_ALL);
 290:     }
```

## draft_direct.hpp (lines 1-60) — D1 Draft MoE Config
```cpp
   1: // Copyright (c) PyPTO Contributors.
   2: #pragma once
   3: 
   4: namespace track3::moe::draft_direct {
   5: 
   6: using dsv41_k7::draft::kDraftRouteEdges;
   7: 
   8: struct Job {
   9:     int expert;
  10:     int begin;
  11:     int width;
  12: };
  13: 
  14: __aicore__ inline Job panel(int owner, int count, int wave)
  15: {
  16:     if (count <= 11) {
  17:         if (wave) return {-1, 0, 0};
  18:         if (count == 5) {
  19:             const int part = owner % 6;
  20:             return owner < 30 ? Job{owner / 6, part < 3 ? 64 * part : 192 + 32 * (part - 3),
  21:                                     part < 3 ? 64 : 32} : Job{-1, 0, 0};
  22:         }
  23:         if (count <= 8) {
  24:             const int part = owner % 4;
  25:             return owner < 4 * count ? Job{owner / 4, 64 * part, part < 3 ? 64 : 96} : Job{-1, 0, 0};
  26:         }
  27:         if (owner < 3 * (count - (count == 11))) return {owner / 3, (owner % 3) * 96, 96};
  28:         return count == 11 ? Job{10, owner == 30 ? 0 : 128, owner == 30 ? 128 : 160} : Job{-1, 0, 0};
  29:     }
  30:     const bool narrow = count > 16;
  31:     const int ticket = w13_job(owner, count, wave, narrow);
  32:     if (ticket < 0) return {-1, 0, 0};
  33:     if (narrow) return {ticket / 2, ticket & 1 ? 96 : 0, ticket & 1 ? 192 : 96};
  34:     return {ticket / 2, ticket & 1 ? 128 : 0, ticket & 1 ? 160 : 128};
  35: }
  36: 
  37: #if defined(__DAV_CUBE__)
  38: template <int Width, int Step = 384>
  39: __aicore__ inline void prime(__gm__ int64_t* args, int expert, int column)
  40: {
  41:     auto* weight = ptr_of<uint8_t>(args, grouped_w13::Weight)
  42:         + expert * Hidden * 288 + column * 32;
  43:     auto* scale = ptr_of<E8>(args, grouped_w13::WeightScale)
  44:         + expert * 2 * (Hidden / 32) * 288 + column * (Hidden / 32);
  45:     grouped_w13::k192::prime_weights<Width, 288, Step>(weight, scale, grouped_w13::k192::FirstPrimeTiles);
  46: }
  47: 
  48: template <bool Prime>
  49: __aicore__ __attribute__((noinline)) void project(__gm__ int64_t* args, Job job, int expert, bool reused, int count)
  50: {
  51:     switch (job.width) {
  52: #define DRAFT_PANEL(width, step) \
  53:         if constexpr (Prime) prime<width, step>(args, expert, job.begin); \
  54:         else draft_window_panel<width, step>(args, job.expert, expert, job.begin, reused)
  55:         case 32: DRAFT_PANEL(32, 384); break;
  56:         case 64: DRAFT_PANEL(64, 384); break;
  57:         case 96:
  58:             if (count > 16) { DRAFT_PANEL(96, 512); }
  59:             else { DRAFT_PANEL(96, 384); }
  60:             break;
```

## draft_direct.hpp (lines 175-285) — D1 Draft MoE W13/W2 Loop (Why 53% AIC Scalar?!)
```cpp
 175: __aicore__ __attribute__((noinline)) inline uint32_t run_w13_cube(__gm__ int64_t* args, int owner)
 176: {
 177:     auto* header = ptr_of<int32_t>(args, Experts);
 178:     dcci(header, SINGLE_CACHE_LINE);
 179:     const int count = header[0], rows = header[1], jobs = header[2];
 180:     if (count <= 0 || count > kDraftRouteEdges || jobs != kDraftRouteEdges ||
 181:         rows < 16 * count || rows > W2BatchRows || rows % 16) {
 182:         write_fault(args, owner, 0, -103);
 183:         return 0;
 184:     }
 185:     auto* metadata = ptr_of<uint32_t>(args, CubeRows);
 186:     auto* last = metadata + (count - 1) * 16;
 187:     dcci(metadata, SINGLE_CACHE_LINE);
 188:     dcci(last, SINGLE_CACHE_LINE);
 189:     if (count > DraftW2Split) dcci(metadata + DraftW2Split * 16, SINGLE_CACHE_LINE);
 190:     const uint32_t first_rows = metadata[0], first_offset = metadata[1];
 191:     const uint32_t last_rows = last[0], last_offset = last[1];
 192:     const uint32_t first_cohort = count > DraftW2Split ?
 193:         metadata[DraftW2Split * 16 + 1] : static_cast<uint32_t>(rows);
 194:     if (first_offset != 0 || first_rows < 16 || first_rows > 48 || first_rows % 16 ||
 195:         last_rows < 16 || last_rows > 48 || last_rows % 16 || last_offset % 16 ||
 196:         last_offset > static_cast<uint32_t>(rows) || last_offset + last_rows != static_cast<uint32_t>(rows) ||
 197:         first_cohort < static_cast<uint32_t>(16 * (count < DraftW2Split ? count : DraftW2Split)) ||
 198:         first_cohort % 16 || first_cohort > static_cast<uint32_t>(rows) ||
 199:         (count > DraftW2Split && first_cohort > last_offset)) {
 200:         write_fault(args, owner, 0, -108);
 201:         return 0;
 202:     }
 203:     auto* experts = ptr_of<int32_t>(args, ExpertIndex);
 204:     dcci(experts, SINGLE_CACHE_LINE);
 205:     if (count > 16) dcci(experts + 16, SINGLE_CACHE_LINE);
 206:     const Job first = panel(owner, count, 0);
 207:     if (first.expert >= 0) {
 208:         const int e0 = experts[first.expert];
 209:         project<true>(args, first, e0, false, count);
 210:         project<false>(args, first, e0, false, count);
 211:         for (int wave = 1; wave < 3; ++wave) {
 212:             const Job next = panel(owner, count, wave);
 213:             if (next.expert < 0) break;
 214:             project<false>(args, next, experts[next.expert], true, count);
 215:         }
 216:         wait_intra_block(PIPE_FIX, grouped_w13::Free);
 217: #if DSV41_PROFILE_MODE == 1
 218:         if (count == 5 && args[dsv41_k7::draft::kPipelinePanelHitsArg]) {
 219:             auto* hits = reinterpret_cast<__gm__ uint32_t*>(args[dsv41_k7::draft::kPipelinePanelHitsArg]);
 220:             __builtin_cce_st_dev(1u, hits + owner * 16, 0);
 221:         }
 222: #endif
 223:     }
 224:     set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
 225:     wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
 226:     set_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
 227:     wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
 228:     set_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
 229:     wait_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
 230:     return static_cast<uint32_t>(count);
 231: }
 232: 
 233: __aicore__ __attribute__((noinline)) inline void run_w2_cube(__gm__ int64_t* args, int owner, int count)
 234: {
 235:     if (count <= 0) return;
 236:     auto* header = ptr_of<int32_t>(args, Experts);
 237:     const int rows = header[1];
 238:     down::stage_shared_and_weights(args, owner, count);
 239:     // Shared W2 writes TotalUb [176..182 KiB], disjoint from w13_vector [0..127 KiB]
 240:     // and LutUb [186..187.5 KiB] — run BEFORE DraftW2Intra to overlap 100% with W13 AIV!
 241:     shared_down(args, owner);
 242:     wait_intra_block(PIPE_S, DraftW2Intra);
 243:     down::run(args, owner, count, rows);
 244:     wait_intra_block(PIPE_FIX, Free);
 245:     if (count > 1) wait_intra_block(PIPE_FIX, Free + 2);
 246:     set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
 247:     wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
 248:     set_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
 249:     wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
 250:     set_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
 251:     wait_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
 252: }
 253: #endif
 254: 
 255: template <typename Coefficients = NoDraftCoeff>
 256: __aicore__ __attribute__((noinline)) inline uint32_t run(__gm__ int64_t* args, int owner, int role,
 257:                                                          const Coefficients& coeff = {})
 258: {
 259:     (void)coeff;
 260: #if defined(__DAV_CUBE__)
 261:     const uint32_t active = run_w13_cube(args, owner);
 262:     if (!active) return 0;
 263:     run_w2_cube(args, owner, static_cast<int>(active));
 264:     return active;
 265: #elif defined(__DAV_VEC__)
 266:     auto* header = ptr_of<int32_t>(args, Experts);
 267:     dcci(header, SINGLE_CACHE_LINE);
 268:     const int count = header[0], rows = header[1], jobs = header[2];
 269:     if (count <= 0 || count > kDraftRouteEdges || jobs != kDraftRouteEdges ||
 270:         rows < 16 * count || rows > W2BatchRows || rows % 16) {
 271:         write_fault(args, owner, role, -103);
 272:         return 0;
 273:     }
 274:     auto* metadata = ptr_of<uint32_t>(args, CubeRows);
 275:     auto* last = metadata + (count - 1) * 16;
 276:     dcci(metadata, SINGLE_CACHE_LINE);
 277:     dcci(last, SINGLE_CACHE_LINE);
 278:     if (count > DraftW2Split) dcci(metadata + DraftW2Split * 16, SINGLE_CACHE_LINE);
 279:     const uint32_t first_rows = metadata[0], first_offset = metadata[1];
 280:     const uint32_t last_rows = last[0], last_offset = last[1];
 281:     const uint32_t first_cohort = count > DraftW2Split ?
 282:         metadata[DraftW2Split * 16 + 1] : static_cast<uint32_t>(rows);
 283:     if (first_offset != 0 || first_rows < 16 || first_rows > 48 || first_rows % 16 ||
 284:         last_rows < 16 || last_rows > 48 || last_rows % 16 || last_offset % 16 ||
 285:         last_offset > static_cast<uint32_t>(rows) || last_offset + last_rows != static_cast<uint32_t>(rows) ||
```

## mla_stripe_front.hpp (lines 65-165) — M4a OA3/OB1 Prefetch Before QB
```cpp
  65:     Acc<mk1::QbTile> acc;
  66:     TASSIGN(acc, 0);
  67:     MxCubePipeline cube;
  68:     cube.start();
  69:     if constexpr (StreamQb) wait_flag_dev(PIPE_MTE2, QbInputGroup);
  70:     load_q<StreamQb, EarlyQb>(stage, q, qs, 0, 0);
  71:     if constexpr (StreamQb) wait_flag_dev(PIPE_MTE2, QbInputGroup + 1);
  72:     load_q<StreamQb, EarlyQb>(stage, q, qs, 512, 1);
  73:     compute_qb<512, PackedRight, StreamQb, EarlyQb>(stage, acc, cube, 0);
  74:     if constexpr (StreamQb) wait_flag_dev(PIPE_MTE2, QbInputGroup + 2);
  75:     load_q<StreamQb, EarlyQb>(tail, q, qs, 1024, 2);
  76:     compute_qb<512, PackedRight, StreamQb, EarlyQb>(stage, acc, cube, 1);
  77:     compute_qb<256, PackedRight, StreamQb, EarlyQb>(tail, acc, cube, 2);
  78:     cube.drain();
  79:     if (local_rope && block % 4 == 3) {
  80:         static_assert(QbTile == RopePanelCols);
  81:         RopePanel panel;
  82:         TASSIGN(panel, RopePanelUb);
  83:         PtoSetWaitFlag<PIPE_M, PIPE_FIX>();
  84:         constexpr auto lane = StreamQb ? AccToVecMode::SingleModeVec1 : AccToVecMode::SingleModeVec0;
  85:         TEXTRACT<RopePanel, Acc<mk1::QbTile>, lane>(panel, acc, 0, 0);
  86:         PtoSetWaitFlag<PIPE_FIX, PIPE_S>();
  87:         return;
  88:     }
  89:     auto* out = mk1::data<bfloat16_t>(args, 15) + block * QbTile;
  90:     store_acc(acc, out, QbWidth);
  91: }
  92: 
  93: }
  94: #endif
  95: template<class Overlap, class Probe>
  96: __aicore__ inline void front(const int64_t* in, mk1::StageArgs att, int block, int sub,
  97:                             __gm__ float* inv, const Overlap& overlap, const Probe& trace, bool fetch, const int64_t* out)
  98: {
  99: #ifdef __DAV_CUBE__
 100:     const int64_t p[] = {in[5], in[6], in[7], in[8], in[9], in[10], in[11], in[12],
 101:                           in[13], in[3], in[14], in[15], in[16], in[17], in[18], in[19]};
 102:     const mk1::StageArgs a{p, block, 32};
 103:     const int cohort = mk1::qnorm_panel_group(block);
 104:     const auto t0 = trace.begin();
 105:     const bool tail=(block&3)==3;
 106:     const int raw_owner=mk1::qa_raw_cohort(block,true);
 107:     for (int g=Raw;g<=mk1::RawTailFlag;++g)
 108:         if (g!=raw_owner) ffts_cross_core_sync(PIPE_FIX,pto::getFFTSMsg(0,g));
 109:     ffts_cross_core_sync(PIPE_FIX,pto::getFFTSMsg(0x0,tail ? PlainQ:RotatedQ));
 110:     mk1::qa_packed<false,false,true,true,true>(a,block,mk1::QbAfterFirstQa<true,true,true>{});
 111:     PtoSetWaitFlag<PIPE_FIX, PIPE_S>();
 112:     dsb(DSB_DDR);
 113:     ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0,raw_owner));
 114:     trace.end(t0, 0x91);
 115:     overlap.projection();
 116:     const auto raw = trace.begin();
 117:     for (int g = 0; g < 3; ++g)
 118:         if (g != cohort) ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, Payload + g));
 119:     if (block<8) {
 120:         wait_flag_dev(PIPE_S,RawKV);
 121:         set_intra_block(PIPE_S,mk1::RawLocal+16);
 122:         wait_flag_dev(PIPE_S,Raw);
 123:         set_intra_block(PIPE_S,mk1::RawLocal);
 124:         wait_flag_dev(PIPE_S,mk1::RawTailFlag);
 125:         set_intra_block(PIPE_S,mk1::RawTailLocal);
 126:     } else {
 127:         const bool tail_reader=block>=24 && block<28;
 128:         wait_flag_dev(PIPE_S,tail_reader ? mk1::RawTailFlag:Raw);
 129:         if (tail_reader) set_intra_block(PIPE_S,mk1::RawLocal+16);
 130:         wait_flag_dev(PIPE_S,tail_reader ? Raw:mk1::RawTailFlag);
 131:         wait_flag_dev(PIPE_S,RawKV);
 132:     }
 133:     trace.end(raw, 0x92);
 134:     if (out) {
 135:         const auto o=trace.begin();
 136:         // QA's last MTE1 reader precedes its FIX and is locally retired.
 137:         // Only the two disjoint slots above HC and below QB may be primed.
 138:         PtoSetWaitFlag<PIPE_MTE1,PIPE_MTE2>();
 139:         if (block<16) prime_oa<3,4>(out,block);
 140:         mk1::ob_weights<1,2,true,true,true,true>(out,block,block<16);
 141:         trace.end(o,0x9c);
 142:     }
 143:     if (cohort >= 0) {
 144:         wait_intra_block(PIPE_FIX, mk1::QNormReady + 16);
 145:         ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, Payload + cohort));
 146:     }
 147:     const auto qb = trace.begin();
 148:     qb_path::qb_stream<true, true, true>(a, block, true);
 149:     if ((block & 3) == 3) {
 150:         set_intra_block(PIPE_S, mk1::LocalRopeReady + 16);
 151:         wait_intra_block(PIPE_S, mk1::RopeRetired + 16);
 152:     }
 153:     PtoSetWaitFlag<PIPE_MTE1, PIPE_S>();
 154:     dsb(DSB_DDR);
 155:     // No all-Cube barrier. Query DMA consumes both cohorts on MTE2;
 156:     // meanwhile each cluster can already release K or begin its HC.
 157:     ffts_cross_core_sync(PIPE_FIX,pto::getFFTSMsg(0x0,tail ? RotatedQ:PlainQ));
 158:     if (!fetch) {
 159:         wait_flag_dev(PIPE_S,PlainQ);
 160:         wait_flag_dev(PIPE_S,RotatedQ);
 161:     }
 162:     trace.end(qb, 0x94);
 163: #elif defined(__DAV_VEC__)
 164:     const mk1::StageArgs a{in, block, 32};
 165:     const bool writer = sub == 0 && block < 8;
```
