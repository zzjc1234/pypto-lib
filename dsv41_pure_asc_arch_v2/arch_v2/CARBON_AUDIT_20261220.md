# Web Carbon 红队审计原文（2026-12-20 22:45 CST，待 Astra max 逐条证伪/核实）

### 总体审计结论

* **方向定性（保留）**：将 `publish / defer_wait / finalize` 三段通信解耦、RAW 与末读 WAR 分离、分域发票与编译期静态生命周期检查统一起来，完全契合 Ascend 950DT 六队列乱序硬件特性。
* **实现定性（当前 `arch_v2` 不可直接进 CCEC 主线；`patches/` 含真机性能与内存序硬伤，须先修再合）**：
  1. **`arch_v2` 图编译器存在 7 处底层硬伤**：包含跨层循环无状态拼接导致的 **L1 跨代踩踏与票据撞号**、空分支下 **`Kind::covered` 传递消边失真**、复合算子单 `At.first` 导致的 **多输入等错管线/WAR 退化到 `FIX`**、以及 **CCEC `-std=c++17` 工具链不兼容**。`decode.hpp` 目前只是单步玩具尺寸原型（仅声明 `148 KiB L1 / 106 KiB UB`，36/54 个节点为外部 `Pool::bound`，且漏掉了多处 `all(...)` 跨簇汇合）。
  2. **直接定位 `Slot 531`“普通层省 `217 µs`、整图仅省 `17.5 µs`（`4.2913 → 4.2738 ms`）”的真凶**：在 `slot531_astra_v1_gather.patch` 的 `publish_w2()` 中，代码把下一层 64 笔 320B 随机稀疏 KV Gather（含 `MTE2 → V → S` 标量阻塞）插在了 **`Hc80Publisher` 广播跨卡 `H1 Ready` 之前**，且塞进了 `Vec1` 顺序执行的 `PIPE_MTE2` 队列头部堵死了随后的 8 卡 `H1Pull` 远端直拉，导致 MLA 省下的时间几乎全被 `H1` 边界膨胀吃回。
  3. **`patches/` 其他交付缺陷**：`target_router_fast.hpp` 的 `run_compact_s8` 存在异步 `PIPE_MTE3` `TSTORE` 与同步 `PIPE_S` `__builtin_cce_st_dev(union_count)` 之间的 DDR 可见性竞态；`agy_hc_comm_v1.diff` 为 `0 bytes` 空文件。

---

## 一、`arch_v2`（`flow.hpp` / `decode.hpp` / `wire.hpp`）逐行代码审计

### 1. [P0 · 跨层踩踏与死锁] 单窗孤立编译 + `N ≤ 64` 位掩码上限，导致 40 层循环首尾直接撞槽与撞票
* **代码位置**：`flow.hpp:9, 60`、`decode.hpp:47-59, 100-108, 134-136`。
* **机制漏洞**：
  1. **L1 跨层无锁踩踏**：`layer_window()` 只编译单层局部视图。在层 ℓ 末尾，`X4` 写入 `key[2]`（物理偏移 `0 KiB`，别名 `key[0]`，在真实 MoE 多波 `W13` 期间持续驻留 L1），`SparseKey` 占用 `key[1]`（`32 KiB`）。而 `Core::V1` 在 `decode.hpp:106` 执行完 `Activation` 后不参与 `NextW2`（`Core::C`），在 40 层循环中会直接回绕到下一层 `decode.hpp:51-59`，立即在 `PIPE_MTE3` 上执行 `SparseKey(ℓ+1) → key[1]` 和 `EarlyKey(ℓ+1) → key[0]`。因为这两个节点在单窗图里 `inputs = {}` 且 `generation = 0`，编译器**未生成任何等待 `Core::C` 释放 L1 的 `wait_intra_block`**，会直接踩踏仍在跑 `W13/W2` 的 `Core::C` L1！（对比真机补丁 `slot531` `mla_stripe.hpp:368, 439`，真实核函数必须靠 `pipe::Open (#15)` 门控才敢让 `V1` 往 L1 `TINSERT`。）
  2. **跨窗拼接违反自身 RFC 禁令**：`PIPELINE_ABSTRACTION_RFC.md:49` 明确规定*“窗口拼接须携带未退槽与票，或由同一次编译展开相邻窗，禁止把两份局部分配表直接首尾相接”*。但 `flow.hpp:9, 60` 用 `uint64_t Mask` 硬限制 `N <= 64`，单层 `Source` 已占 `54` 节点、`Plain` 占 `51` 节点，根本无法把相邻两层合编（`51 + 54 = 105 > 64`）；同时 `Program` 没有任何导入/导出在飞票据与未退槽位的接口，`plain`（`L7`）切 `layer`（`L8`）时两边各自从 `event_id = 0`、`intra/FFTS id = 0` 重新分票，在飞的 `Activation → NextW2`（`Kind::pair`）与下层首拍票据无隔离保证。

### 2. [P0 · 真机竞态] 传递消边（`Kind::covered`）与票据复用在“空窗口/空专家跳过算术”路径下失真
* **代码位置**：`flow.hpp:101-103, 171, 195, 205, 245-253`、`PIPELINE_ABSTRACTION_RFC.md:68, 95`。
* **推导漏洞**：
  * `flow.hpp:205` 在连接 `i → m` 和 `m → j` 后令 `j.before |= bit(i)`，并在 `flow.hpp:171` 中据此判定 `precedes(i, j) == true`，将 WAR 返还边 `i → j` 标记为 `Kind::covered`（免发同步指令，Source 层 12 条 WAR 免发了 9 条），同时在 `flow.hpp:195` 允许 `j` 复用 `i` 的硬件票号。
  * **隐含前提破裂**：该传递性成立的充要条件是复合节点 `m`（`At{Core, pub_pipe, first_pipe}`）在运行时**每一条动态分支上都必须在硬件队列间建立 `first_pipe → pub_pipe` 的因果链**。
  * **真机反例**：`RFC.md:68` 规定*“空行与空专家只省算术，不跳参与协议”*。以 `slot531` `mla_stripe.hpp:365, 412` 为例，32 个簇中有 **8 个簇（`block % 4 == 0`）完全没有 Window 任务（`w0 == false, w1 == false`）**。在 `lower()`（`flow.hpp:245-253`）生成的序列中：
    1. `finalize` 在 `PIPE_MTE1` 上压入 `wait_intra_block`；
    2. `WindowPV` 的 `body()` 因无窗口分片跳过 `MTE1 → M → FIX` 算术；
    3. `publish` 立即在 `PIPE_FIX` 上压入 `set_intra_block`。
    此时 **`PIPE_FIX` 与仍卡在 `PIPE_MTE1` 上的 `wait_intra_block` 完全断链**，`PIPE_FIX` 会提前发令放行下游直至 `X4`，而 `WindowPV → X4` 的 WAR 边已被 `Kind::covered` 消掉，直接引发 `X4` 早覆写 `EarlyKey`（`key[0]`）及硬件票号二次置位死锁。

### 3. [P0 · 模型缺陷与漏同步] 单 `At.first` 无法表达多管线输入与真实末读管线，且 `decode.hpp` 存在多处跨簇裸读 GM
* **代码位置**：`flow.hpp:13-22, 169`、`decode.hpp:64, 75-87, 101`。
* **三处具体错误**：
  1. **多输入复合节点等错硬件队列（RAW 漏洞）**：`At` 只给节点配了一个 `first` 管线，而不是按输入边绑定消费管线。看 `decode.hpp:75-76`：`Score` 声明为 `from_l1`（`{Core::C, Pipe::FIX, Pipe::MTE1}`），同时消费 `Head`（在 GM 中，真实核需先用 `PIPE_MTE2` `TLOAD` 到 L1）和 `EarlyKey`（已在 L1 中，由 `PIPE_MTE1` 读取）。`flow.hpp` 把 `Head → Score` 的等待插在了 **`PIPE_MTE1`** 上，导致 `Score` 内部发往 **`PIPE_MTE2`** 的 `TLOAD(q)` 根本没等 `Head` 完成！反之若把 `Score` 改成 `from_gm`（`first = MTE2`），`EarlyKey → Score` 又会等在 `PIPE_MTE2` 上，漏保 `PIPE_MTE1`。
  2. **WAR 返还边违背 RFC、退化到 `FIX`/`MTE3` 末写管线**：`flow.hpp:169` 构造 WAR 边时写死 `At x{a.at.core, a.at.pipe}, y{b.at.core, b.at.first}`：
     * 发送端用了 `a.at.pipe`（最终发布管线 `FIX`）而非 `last_read_pipe`（`MTE1`），导致所有复合算子（如 `Score`、`WindowPV`）被迫等到 `FIX` 结束才释放 L1，无法像手工拆碎的 `W2Read` 那样在 `MTE1` 末读后立即还槽；
     * 接收端用了 `b.at.first` 而非 `first_write_pipe`：如 `X4`（`{Core::V, Pipe::MTE3, Pipe::V}`）先在 UB 用 `PIPE_V` 量化，最后才用 `PIPE_MTE3` 写 L1 `key[2]`，把 WAR 等在 `PIPE_V` 上白白禁止了 UB 量化与 Cube 末读并行；而若某复合节点内部用 `MTE2` 写 `out`、`first` 却是 `MTE1`，等在 `MTE1` 上甚至挡不住 `MTE2` 提前覆写 `out`。
  3. **`decode.hpp` 漏写跨簇 `all(...)` 汇合**：
     * `decode.hpp:78`：`g.publish(attn, Offers, gather, {IndexQ, H1K})` —— `IndexQ` 与 `H1K` 均是由 32 簇/64 AIV 分片写入 GM 的全行张量，此处未加 `all(...)`（对比第 66 行 `KReady` 用了 `all(H1K)`），导致本簇 AIV 仅等本簇 1/32 分片写完就去扫全行 `IndexQ/H1K`（跨簇未同步读脏数据）；
     * `decode.hpp:75-76`：`Head`（`QB + RoPE`）每行跨越 4 个簇且尾簇经 `AIV1` 旋转写回 GM（真机 `mla_stripe.hpp:375` 需等全秩 `PlainQ` + `RotatedQ` 两张 FFTS 票），`decode.hpp` 仅用同核 `Head → Score`（`FIX → MTE1`），漏掉了跨 4 簇汇合与 `AIV1` 旋转依赖。

### 4. [P0 · 工具链断层] `flow.hpp` / `decode.hpp` 强依赖 C++20，而真机 CCEC 编译链锁定 `-std=c++17`
* **代码位置**：`slot531_astra_v1_gather.patch` `Makefile:107`（`-xcce -O3 -std=c++17`） vs `flow.hpp` / `decode.hpp`。
* **不兼容项**：`consteval`（`decode.hpp:30, 112`）、`using enum`（`decode.hpp:31-32`）、结构体类类型非类型模板参数 NTTP（`template<Core L, S auto>` 中 `S` 为 `Signal<P>`、`Tile T`）、带显式模板参数列表的 Lambda（`[&]<unsigned i>()`）以及 `<bit>`（`std::countr_zero` / `std::has_single_bit`）。

### 5. [P1 · 容量与角色表达] 单 `Pool::UB` 混淆 `V0/V1` 物理空间、静态 bump 分配器拒绝异构尺寸复用、`Core::V ↔ Core::V1` 同核边被误判非法
* **单 `Pool::UB`（`flow.hpp:23, 25`）**：950DT 每簇有 **2 块独立 248 KiB UB（`V0` 与 `V1`）**。
* **同尺寸硬约束（`flow.hpp:77-90, 140`）**：`ring()` 只增不减，`rebind()` 强制要求 `a.offset == t.offset && a.bytes == t.bytes` 才允许复用；真机 L1 大量依赖异构尺寸复用（`Query 16 KiB → OB2/3 82.5 KiB`、`K0 32 KiB → OA 33 KiB`）。
* **`Core::V` 与 `Core::V0/V1` 断联（`flow.hpp:179-181`）**：`Ids` 在 `Core::V` 而 `SparseKey` 想跑在 `Core::V1` 时触发 `Error::endpoint`。

### 6. [P1 · 调度倒退] `decode.hpp` 滥用 8 处 `Pipe::S` 汇合点，人为打断 6 队列超前发射
* `decode.hpp:60, 66, 71, 83, 92, 94, 95, 102` 全声明在 `Pipe::S` 上，而真机 `slot531` 使用 `wait_flag_dev(PIPE_MTE2, id)` 硬件队列自等。每步 320 次标量断流。

### 7. [P2 · 细节缺陷] `rebind()` 多读者冗余分票与 `Kind::event` 未按核过滤
* `flow.hpp:144-147` 未剔除已被其他读者支配的前驱读者。
* `flow.hpp:193` `Kind::event` 分配 `0..6` 未按 `core` 过滤。

---

## 二、`patches/` 真机补丁审计

### 1. `Slot 531` 普通层省 `-217 µs` 整图仅省 `-72.6 µs (vs 527) / -17.5 µs (vs 530)` 根因
* 在 `slot531_astra_v1_gather.patch` `target_onehop_device.hpp:238-257` 中，`publish_w2()` 让 `lane == Hc80Publisher * kAivPerCluster + 1`（奇数核 `(lane&1)==1`）在 `wait_flag_dev(PIPE_S, HcAsyncAivReady)` 广播跨卡 `H1 Ready` **之前**先执行 `mla_stripe::carry::issue()`（64 笔 320B 随机 HBM Gather + `PIPE_MTE2 → PIPE_V → PIPE_S` 阻塞），且占满 32 个 `Vec1` 顺序 `PIPE_MTE2` FIFO 队头堵死随后 `H1Pull` 远端直拉。
* **建议两步修法**：① 把 `Hc80Publisher` 跨卡 `H1 Ready` 广播移到 `carry::issue()` 之前；② 把 `carry::issue` 拆成 `Indices`（256B）和 `Pull<0/1>`，将 64 笔重带宽 Gather 放到 `H1Pull` 8 笔远端 `MTE2` 入队之后。

### 2. `Slot 515/528/531` 同一 `ΣU` 漂移闭环方案
* 根因怀疑为 `L3..L7` 走 `mla_stripe` 的 8 面两层 Online Softmax `exp` 归约 vs `527` 的 21 面单层归约产生 `~1 ULP` 差在 `L8` Top-6 边界翻转。建议用 `mla_stripe.hpp:502` `Diagnostic` 导出分支在 `L3..L7` 跑离线张量对拍证毕后按 `AGENTS.md` 第 3 条放行。

### 3. `target_router_fast.hpp` 3 处隐患
* `run_compact_s8`（335–342 行）`PIPE_MTE3 TSTORE` 与 `PIPE_S __builtin_cce_st_dev(count)` 间缺 `MTE3→S` + `dsb(DSB_DDR)`；`kTop6BiasUb` 别名覆盖；单核 48 步标量去重及 `slot_map[e]` 缺 `[0,384)` 钳位。

---

## 三、四大激进跨阶段重叠 + 两层解耦契约 + `SciPy HiGHS MILP` 排程建议

1. **无条件 `Shared Expert`（W13+Act+Down）在 `H0Rms → Plan (180 µs)` 期间并行执行**（与 `Gate+Top6+PIPE_V 向量化 Compact` 重叠），预计省 `110–150 µs`；
2. **MoE `U < 32` 时按 `N-Tile` 静态 LPT 拆成 `32..48` 均衡包 + 紧凑 `22.5 KiB` `X4`**，预计省 `120–170 µs`；
3. **24 个非 Inverse 簇用 `Vec0 + Vec1` 双 AIV 分担跨层 Sparse Gather（排在 `H1Pull` 之后）+ Source 层 AIC 等 `Offers→Ids` 期间预取 `OA/OB (77.9 MB)`**，预计省 `60–90 µs`；
4. **128 MiB L2 驻留锁死双 LM 共享词表（`103.72 MB`）**：Draft 3L 权重用 `TLoadL2Hint::NotAllocKeep` 防冲刷 L2，预计省 `25–40 µs`；
5. **两层解耦契约（Two-Tier Contract）**：第一层 C++17 `flow_c17.hpp` 只管 ~20 个跨组边界端口 + **`(Layer ℓ, Layer ℓ+1)` 双层滑动窗** + `SciPy 1.17.1 HiGHS` 周期性 RCPSP MILP 自动求最优排程与队头顺序；第二层各组保留 `[[gnu::noinline]]` 原生 CCEC 核内循环 + `≤12 KiB` I-Cache 硬门禁。
