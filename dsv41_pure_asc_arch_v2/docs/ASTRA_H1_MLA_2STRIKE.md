# BLOCKED_ESCALATE · 515 / 528 同一轨迹漂移，停止原调度复跑
- 528 引擎 rc=0，审计 rc=1，Mode A 4370.574 µs 对 520 +8.535。配对 4429.444→4586.889，探针 157.445。首四、305、finite、fault=0、八秩配对同轨通过。五个阶段所有秩 steps.bin 和 B 逐层 U 均与 515 全同，六步相对 520 的差为 [16,−1,−117,+183,−2,−66]。没有原始张量证据把漂移归给 FP32 顺序，禁止合入。
- 37 次末 Restore→#2 末增加 108.066，另外三处 −0.498。#109→#95.3 增 121.324，#2→末 QA 反向移 102.591。真正末 Restore→QA 只增 5.475，至下一 wire 仅 +0.890。严禁直接相加 H1 和 qb。
- 30 层 QA→Front 同口径增 116.476。Raw +31.695，至 inverse 另 +94.045，panel +0.552，末端 −9.826。原报 +117.321 还含 #91.150 与 #91.148 边界差。240/240 最慢 inverse lane 在 Raw 后仍被 Gather 占用，暴露 85.602 µs。V1 进入 H1 比末 Restore 早 6.229 µs，V0 只有 0.543。保留 OA4，下一条路径将 K 准备交给前一层 V1，inverse 和 KV 尽早放行。
- [八秩拆账](build/astra-flow/critical.json) · [原始门禁](../../pure-asc-k7/results/slot_528_astra_mla_c_oa4_8c_4885d12_20261220_212716/agentx/astra-verdict.json) · 528 ELF 的 #109/QA 与最后消费者见 [PC](build/astra-c-oa4/graph-verified.json)，#67→#117→#46 原始等待完整。冻结原始数据不重写。
