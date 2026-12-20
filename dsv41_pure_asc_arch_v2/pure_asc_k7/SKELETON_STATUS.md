# Track 0 skeleton status

Sol xhigh owns the unified CPU and device build in the Track 0 pane. Scope is v0 build and interface bring-up for 1017, B=1, S=8, Pure TP8 and Device Engram. Source and evidence in the active tracks are read-only inputs. No NPU slot is requested by this build.

- Target stage and measured cost. Track 2's Slot 007 is an isolated communication result. Full-graph S8 Mode A/B and the real per-layer U waterfall are pending.
- Roofline floor and predicted saving. This integration makes no latency or utilization claim.
- ROI floor. This work establishes the v0 build and ABI. The 50/25 µs thresholds govern subsequent tuning.
- Falsification criterion. Both modes must link, the linked Mode A device image must have zero SYS_CNT, the MoE AIV leaf must fit 12,288 B, and CPU bindings must match the real 1017 manifests. Full runtime readiness requires the real steady-state packet binding and four hardware validity assertions.

## Build and verification

| Check | Result | Evidence |
|---|---|---|
| `make -j16 all` through `./build.sh all test-cpu` | Host executable and both dav-c310 fat shared libraries linked with defined device symbols. Access to the standalone MoE, LM-head and Markov control build artifacts is card-free. | [Build log](build/track0/final-build.log), [Mode A](build/track0/libdsv41_k7_modeA.so), [Mode B](build/track0/libdsv41_k7_modeB.so) |
| `make -j16 test-cpu` | ABI passed. The loader checked 90 real 1017 tensor records and eight Engram slabs, mapped sample windows for every rank read-only, and rejected a cross-rank mapping. | [Build and CPU log](build/track0/final-build.log) |
| Raw 1017 boundary-expert repack | 83,558,400 W13/W2 payload and scale bytes matched for all eight ranks at the first and last Target and Draft experts. The first supplemental attempt imported a different packer configuration and disagreed at layer 0. The audited run used the v15a reference loader with `--tp 8`. | [Matched CPU audit](build/track0/1017-expert-parity.log), [Initial attempt](build/track0/1017-expert-parity-wrong-import.log) |
| `make -j16 check-device` | MoE AIV standalone `.text` is **10,104 B** with zero `SYS_CNT`. The linked image check fails. Mode A contains **71** and Mode B contains **173** `SYS_CNT` instructions. The linked Mode A persistent entry omits its outer device clock reads. The complete linked image still includes native paths such as the Engram readiness and retirement watchdogs. | [Audit log](build/track0/final-device-audit.log), [Per-symbol counts](build/track0/device-audit.json), [Mode A disassembly](build/track0/modeA-image0.sass) |
| 8-card benchmark entry | `benchmarks/e2e_k7_tp8_8c --plan` passed on the CPU. Hardware mode exited at the binding gate with code 3. No device slot was submitted. | [Preflight log](build/track0/benchmark-preflight.log) |

The root interfaces are in `include/dsv41_k7/`. The 32-cluster entry is in `csrc/runtime/engine_device.cpp`. It builds with Track 1 Engram and control, Track 2's push/pull and HC code, and Track 3's MLA, MoE, B1 Indexer and LM-head code. The final device link includes the three-layer Draft orchestration, TP8 Draft context and controls. The target-head worker scans its strided tiles across the complete rank-local vocabulary and merges the final partial tile before the TP8 selection. The LM-head path still materializes rank-local FP32 logits. The full-decoder launch remains gated in the host wrapper until the steady-state device packet provider and its validated Draft buffers land.

Weights stay in their installed directories. Build and disassembly outputs are under `build/track0/` and temporary compiler files under `tmp/`. The IPC and timing host wrappers are compiled. The exporter reads paired receipts, 96-lane Mode B traces and matching PMU CSVs, and can export on the CPU with `prof/run_dual_mode.sh --export-only CAPTURE_DIRECTORY`.

**BLOCKED_ESCALATE** for the full Mode A image criterion and end-to-end runtime acceptance. The final Mode A image retains 71 clock reads after linking the Draft adapters. The readiness gate remains closed until the 1017 steady-state TP8 packet binder and validated Draft tail buffers are available. Full-graph parity, actual Mode A/B, PMU, MFU/MBU and probe overhead are pending. No performance advancement is claimed.

## Draft binder and Mode A audit experiment

- Target stage and measured cost. Draft tail binding and static Mode A probes. The linked image has 71 clock reads before this change. The full steady-state 8-card Draft waterfall remains unavailable.
- Roofline floor and predicted saving. This milestone has no latency estimate. The single-card gate is a correctness check.
- ROI floor. Only v0 binding and removal of non-watchdog timing probes are in scope.
- Falsification. ABI and 1017 packed shapes must match. Any missing path hit, fallback, nonfinite output or numerical parity failure rejects the smoke. The linked Mode A audit rejects every clock read beyond explicitly checked watchdog symbol budgets.

### Draft binder and current audit

| Check | Status | Evidence |
|---|---|---|
| Root build | `./build.sh all test-cpu check-device` exit 0. The CPU check validated the 8-rank geometry and real 1017 manifest. | [Build](build/track0/draft-final-build.log) |
| Mode A | 27 remaining reads, all in the explicit per-symbol wire-watchdog allowlist. Mode B retains 173. The standalone MoE and fused-HC AIV images contain zero reads and occupy 10,104 B and 11,768 B respectively. | [Disassembly audit](build/track0/device-audit.json) |
| Draft bind | The binder validates packed shapes/types, owns 44 named rank-local weight bindings and HBM workspaces, repacks each Draft layer’s routed banks without changing FP4 or E8M0 values, and binds the K7 Markov descriptors, accept and commit. It returns `DraftLaunchBinding` with the two launch addresses. The caller supplies the steady-state KV/history, lower-level activation and attention descriptors, and rank-symmetric windows. | [Host ABI](csrc/runtime/draft_binder.hpp), [Binder](csrc/runtime/draft_binder.cpp) |
| Device attempt 1 | Task `task_20261219_224957_317849724065` finished in 14 s. The LM Head passed all 113,120 logits under the frozen tolerance and seven exact argmaxes. Markov failed with ACL 507015. The Cube PC mapped to GM-to-L1 loads in `run_markov_k7` where the host had placed raw pointers in native Tensor descriptor slots. | [Run log](build/track0/draft-1c-attempt1.log), [Device fault](build/track0/draft-1c-attempt1-device.log) |
| Device retry | Task `task_20261219_225428_32545004832` completed on one 880 card with exit 0. The corrected native Tensor views passed 14,100,480 bit-exact bytes across six expert carriers in three Draft layers, 113,120 LM logits with max absolute error 0.0000123978 and seven exact LM argmaxes, and seven exact Markov IDs. The receipt reports two hits, zero fallback, finite results and zero fault. | [Frozen experiment](build/track0/draft-1c-fixture/question.json), [Retry log](build/track0/draft-1c-attempt2.log) |

The archived hidden rows are five real rows from Slot 71 and two real rows from the c6 request. They are valid for the isolated head computation. Full real-1017 three-layer Draft/Accept parity requires a restored and bound S8 Draft KV trajectory with the matching TP8 peer state. One card and the current archived head rows do not exercise those three layers' computations or their peer collectives.

## Filepin and compact Target W2 loader

- Target stage and measured cost. This milestone covers pre-decode weight binding. The Target leaf requires K288/N160 W2 and the installed TP8 checkpoint stores K320/N256. No steady-state timing is inferred.
- Roofline floor and predicted saving. One rank reads 13,369,344,000 raw W2 and scale bytes and uploads 12,032,409,600 compact bytes. Compare load, conversion and transfer wall time against the requested 12 s acceptance threshold.
- ROI floor. v0 transport and layout bring-up. No device kernel arithmetic changes.
- Falsification. Reject mismatched cache bytes, non-neutral K320 padding, any mismatch to the 1017 reference carrier, or failed H2D. A rank load of 12 s or more misses the timing target.

| Check | Status | Evidence |
|---|---|---|
| Filepin model mapping | 53 unique cached model files, representing 55 of the 90 tensor records, passed size and head/middle/tail SHA-256 checks. The three existing groups provide 346,945,880,064 bytes. The 35 absent unique files total 31,976,768 bytes and resolve to the installed manifest's disk directory. `wq_a.bin` also passed a complete comparison and SHA-256. | [Sample hashes](build/track0/filepin-w2/cache-samples.jsonl), [Whole wq_a check](build/track0/filepin-w2/wq-a-full.jsonl) |
| W2 compact converter | Seven real rank-0 experts spanning five Target layers matched all 5,483,520 compact payload and scale bytes against the independent Track 3 converter. Both W2 sources resolved to filepin. The production loader uses 16 workers, two pinned host slots, and two H2D streams that retire before a slot is reused. | [CPU parity](build/track0/filepin-w2/cpu-parity.log) |
| Root build | `./build.sh all test-cpu check-device w2-smoke-build` passed. Mode A keeps only the 27 allowlisted watchdog clock reads. Both AIV text checks passed. Track 1's Target W2 plan reports the per-rank compact payload and scale sizes. | [Build](build/track0/filepin-w2/final-build.log) |
| Full rank 0 W2 H2D | Task `task_20261219_231758_37385732290` passed on 880 device 1 in a 14 s allocation. Sixteen workers loaded all 40 layers and 15,360 experts in **0.430193 s** from first mmap through stream retirement, transferring 12,032,409,600 device bytes. Allocation and readback were outside that interval. All 5,483,520 reference bytes matched after H2D. The first queue attempt timed out before getting a card. | [Card result](build/track0/filepin-w2/board-retry.log), [Test criteria](build/track0/filepin-w2/question.json) |
| Engram RAM publication | `pto-filepin` exit 0. All eight slabs, totaling **202,760,814,592 bytes (188.84 GiB)**, and their manifest are published at `/mnt/pto-cache/shared/dsv41-engram-slabs/`. Head/middle/tail SHA-256 and sizes matched for all nine files. The loaded Engram path resolved to this group and all eight slab bindings passed the CPU check. Cache headroom is 98.92 GiB. | [Inventory](build/track0/filepin-w2/after-pin-inventory.log), [Slab checks](build/track0/filepin-w2/engram-samples.jsonl), [Resolver preflight](build/track0/filepin-w2/after-pin-parity.log) |

Engram resolves through `Weights::engram_path(rank)` and `engram_view`. The resolver selects the published group when its manifest and all eight slab samples match. The optional whole-file scan over every cached model carrier was stopped after 33 files to give the Engram publication the disk bandwidth. The sample hash audit covered every cache-backed model carrier.

The post-publication CPU and Engram checks passed. The final device audit picked up the concurrent HC640 v3 sidecar change. It measured fused HC AIV `.text` at **12,328 B**, 40 B above the 12,288 B limit. Linking directly from the production fused entry measured 12,352 B, so the audit wrapper does not explain the overage. MoE remains 10,104 B and Mode A has no profiling `SYS_CNT`. The device size gate remains in force. See [post-publication device check](build/track0/filepin-w2/pinned-build.log).

## Target W13 filepin loader and all-rank Draft binding

- Target stage and measured cost. Pre-decode weight preparation. The current Target MoE expects the compact K64 tiled W13 carrier, while the 1017 files store five N64 intermediate panels for each gate/up half. No steady-state timing claim.
- Roofline and savings. One rank reads 26,738,688,000 bytes and uploads 24,064,819,200 bytes. The loader acceptance threshold is 6 s before decode.
- ROI. v0 host layout and transfer bring-up. Device quantization math and full-graph placement stay fixed.
- Falsification. Reject any 1017 payload or scale mismatch, wrong Draft rank or Markov vocabulary slice, non-filepin Target source, or measured W13 transfer of 6 s or more.

| Check | Status | Evidence |
|---|---|---|
| Target W13 loader | Both packed carriers must resolve to filepin. The loader uses 16 CPU workers, two bounded ACL pinned slots and two asynchronous transfer streams. Destination slots use the Track 3 compact W13 layout. | [Loader API](csrc/runtime/w13_loader.hpp), [Shared transfer pipeline](csrc/runtime/stream_expert_weights.cpp) |
| CPU reference parity | All eight ranks passed for 32 Target W13 experts and 24 Draft experts. The independent Track 3 reference covered gate/up payload, E8M0 scales and Draft W2 payload/scales. | [CPU parity](build/track0/filepin-w13/cpu-parity.log) |
| Device audit | The canonical fused-HC build explicitly requires the assembled-direct metadata ABI. The audit compiles the same variant and includes retirement. Its AIV text is 10,400 B. MoE is 10,104 B. Both have zero `SYS_CNT`. Mode A retains its 27 allowlisted watchdog reads. The standalone Track 2 dual-layout path remains available. | [Build and device audit](build/track0/filepin-w13/acceptance-build.log), [W2 regression](build/track0/filepin-w13/w2-regression.log) |
| Physical-card sweep | Task `task_20261219_233312_40026093414` verified ranks 0 and 1 at **0.681335 s** and **0.750418 s** for W13, plus exact Draft carrier bytes and tail/head/Markov descriptor readbacks for both. The combined sweep reached the short cap and exited 124 before rank 2 completed. CPU parity covers all eight ranks. The urgent AgentX launch superseded further standalone sweeps. The readback test does not launch collectives or a full decode. | [Experiment](build/track0/filepin-w13/question.json), [Card log](build/track0/filepin-w13/board.log) |


## AgentX 16K end-to-end correctness gate

The actual AgentX prefill archive has eight committed 1017 rank caches at position 16,384. The materialized cache, S8 Prepare seed and all-rank reference token stream are in [AgentX e2e inputs](build/track0/agentx-e2e/inputs/reference.json). The first verification lane uses the real anchor 284 and seven recorded reference tokens. The persistent Draft tail supplies later proposals. The checker compares accepted token spans and the next anchor to the production reference, then requires matching A/B receipts before accepting timing.

The frozen executable passed the offline AgentX plan with eight ranks, eight active rows and 90 verified RAM-backed carriers. The candidate uses the native RingPull path. The independent fused-HC audit is red on the concurrent 17,304-byte variant; this launch does not select that fused path.

The user authorized the eight-card gate for the real HCCS topology. `slots/auto_queue/02_track1_v0.env` was published atomically at **23:56:32 CST** for the existing 880 feeder slots, with a 136-second command cap, an eight-second termination allowance, and a guard that rejects model starts at or after midnight CST. [Frozen launch artifacts](build/track0/agentx-e2e/frozen-launch/artifacts.sha256) · [Offline preflight](build/track0/agentx-e2e/frozen-launch/preflight.log).

At **00:00:00 CST**, both submitted 880 feeder slots were still pending and the AgentX candidate had no start marker. The deadline guard remained active. The expired queue entry was moved to [the frozen launch archive](build/track0/agentx-e2e/frozen-launch/02_track1_v0.expired.env). The real eight-card correctness gate, numerical parity, and A/B timing therefore remain unmeasured. [Deadline receipt](build/track0/agentx-e2e/deadline.log)
