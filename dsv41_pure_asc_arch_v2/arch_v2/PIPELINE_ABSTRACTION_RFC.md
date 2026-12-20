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
