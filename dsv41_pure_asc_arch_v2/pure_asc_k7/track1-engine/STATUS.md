# Track 1 · Milestone 1

Updated 2026-12-19 21:49 CST. Milestone in progress. The 8-card candidate is gated on the whole native K7/S8 Pure TP8 image and its real-1017 device checks.

| Component | Evidence | State |
|---|---|---|
| #2027 launchpad | `src/REF_COMMIT` pins `d8c0807763`. `resident_native_device.cpp` launches 32 mixed clusters and runs the native persistent loop. | Isolated fork created, reference image compiling off-card with `make -j16`. |
| Real 1017 single-card Engram | `build/engram-fixture/fixture.json` uses actual Slot 72 Repo Coding proposals at position 16385 and packed rows from both Engram banks. | Mode A/B images built. `task_20261219_214746_203784824612` is queued on 880. |
| Single-card collection | Same ACL stream and readonly buffers in one process, pure timing first, 96-lane trace second, then five independent PMU metric captures. | `run_engram_smoke.sh plan` passed. Awaiting hardware parity and PMU. |
| Native full graph | The #2027 launch uses K5/S6, EP8 and its own Engram table binding. Track B supplies the verified S8 TP8 weight and state contracts. | S8 Target/Draft/Markov/Commit bindings, TP8 expert and shared execution, full distributed Device Engram, and full-graph profiling remain open. |
| 8-card handoff | Coordinator owns replaceable slots. | Held until full native image, preflight and 1017 one-card gate. |

## 21:49 rule update

- Rule 11 permits dav-c310 assembly at a proven hotspot after the full-graph capture. Record llvm-objdump, PMU/Swimlane and 1017 parity together if used.
- Beyond bring-up, enter the four-line experiment ticket before implementation. Use the 50 µs ROI floor above 3 ms and the 25 µs floor below 3 ms. Record the first strike by component. Stop and write `BLOCKED_ESCALATE` after two failures on the same blocker or two iterations without real gain.
- For any reported onboard performance, require hit/fallback, real S8 state and per-layer U, distinct Mode A/B and probe delta, and 1017 parity with zero communications faults. A compact Engram fixture can verify the local path and profiling plumbing. Its scope cannot establish the full-graph assertions.
- Converge on `include/dsv41_k7/` and the unified build. Begin with shape/core constants and inspect layout before binding packets. The checked-in `kTopKExperts = 8` differs from the model's six Target and three Draft selections. The existing router output is padded to eight entries. Use real top-k for route/workspace validation.
- Re-read Chitu `91bf48b`, FlashMLA S8 Ascend instantiations, and DeepGEMM V4.1F and Mega MoE references before using their approaches. Hold further kernel tuning for a verified 880 8-card waterfall and U distribution.

## 21:55 evidence

- The isolated #2027 checkout's C++ host and device images linked in `build/libresident_{host,device}.so` with the legacy geometry. `nm -D` confirms both native launch functions. The installed Simpler moved the percounter headers under `a5/runtime/host_build_graph/runtime`. The fork's code generator also still required an unused mesh intermediate. The build recipe now uses the installed header paths and the generator produces the headers consumed by the current compiler.
- Audit `build/tp8-audit.log` verified **83,558,400** payload and scale bytes from both endpoints of the 40-layer Target and three-layer Draft expert banks. All eight rank slices matched a repack of the raw 1017 checkpoint byte for byte. `tp8_weights.py` exposes these file regions read-only. The existing TP8 pack uses narrow W13 and K320/N256 W2, so passing the slices to the EP8 resident kernel, which expects full width K2304 and N160/N640 W2, would misread them.
- `make -j16 check_markov_k7` built the seven-proposal Markov implementation against `dsv41_k7::kSpecDraftTokens`. C++ field offsets and Python packing agree at 536 bytes. The current native graph still calls its five-proposal ABI. K7 draft integration must allocate seven distinct mailboxes per peer and publish its full proposal state.
- **880 one-card component verification passed** on device 0 in a 23 s lease. Task `task_20261219_214746_203784824612` returned 0. Mode A and B each matched all 202,752 output payload/scale bytes, including padding, against real 1017 CPU reference. Both Engram banks used eight live rows at position 16385 derived from the first Slot 72 S8 dispatch. The ACL binaries launched 32 AIC lanes and 64 compute AIV lanes, with no local fallback. The fixture packs a compact lookup table of the real selected rows before device acquisition. Full Device Engram HCCS and MoE U are outside this fixture.
- Component smoke stats only in `build/engram-1c-a/summary.json`. The five distinct hardware PMU captures were exported with the CANN Python offline analyzer after lease release. The `PipeUtilization` operator row sees 32+64 blocks and 0 AIC MAC time for this vector lookup. CANN's `V6BlockPmu` export is empty, so these PMU rows support operator-level attribution only. Per-lane stage timestamps are in `engram-swimlane.json` and `waterfall-ms.svg`. No full-graph timing or 8c candidate has been published.

Sources reviewed for the later data-movement work include Chitu's `npu_distribute_dispatcher.py`, FlashMLA's `v41_h64_decode_sink_nonorm.asc` and corresponding gather code in `kernel_body.h`, and DeepGEMM's V4.1F QKV/output-projection entry points and SM100 Mega MoE scheduling. These paths serve as implementation references once real 880 profiling identifies the hotspot.

## 21:59 handoff state

- The K7 control compile check links the existing prepare/accept/commit logic to `kStepRows = 8` and `kSpecDraftTokens = 7`. The build includes the separate K7 device Engram feature calculation with a 16-word per-request state and the third historical token. Against the real S8 fixture, the old 12+12 hash grouping differs on 96/192 IDs in each bank. The K7 control object uses the Track B 8+8+8 grouping and explicit 64-bit wraparound. Hardware verification for this control object awaits its full-graph caller.
- The native Target, Draft, and mesh still have S6/S5 storage and work distribution. The whole graph additionally needs a bound route/weight interface for the designated in-place TP8 carrier, actual HCCS Engram windows/epochs, and the shared profiled `EnginePacket` path with exact per-layer U. The standalone PMU profiles are not an 8c gate. No candidate has been published to the coordinator.
- Scope-specific four assertions. The Engram fixture covers 8 rows at position 16385 and the 64 dispatched compute lanes, exercises both timing modes and captured PMU groups, and passes the real 1017 payload/scale comparison. The fixture lacks cross-rank communication and has no MoE or active-U field. The full timing gate stays pending.
- The locked Slot 72 replay sets Target `pure_tp8` and Draft `full` in `v3_full_replay.py:295`. The mandated TP8 pack instead contains rank-sharded Target and Draft experts. Reuse the Slot 72 inputs and warm S8 position to exercise the graph. Establish the candidate's numeric trajectory with a reference using matching Draft placement before treating any differences as a native arithmetic error.

## 22:01 v0 integration ticket

- Stage and evidence. Target 40L plus Device Engram and native dispatch. Slot 72 on 881 measured 5.2597 ms at S8 (28 steps). Its archived stage waterfall is the reset S1 capture, with 0.0564 ms Engram there. True 880 S8 stage spans and U remain pending.
- Roofline. Preserve 1017 TP8 quantization and raw Engram slab layout. At 4 TB/s per rank the hardware floor depends on actual per-layer expert unions and peer traffic, which this bring-up must measure.
- Predicted saving and ROI. v0 correctness and instrumentation bring-up only. No new micro-optimization or estimated speedup is being promoted. Subsequent tuning must clear 50 µs above 3 ms and 25 µs below 3 ms.
- Falsification. Any wrong real-1017 Engram byte, missing layer/participant, wrong TP layout, state mismatch or communication fault rejects this candidate. A trace without all 96 lanes, 40 Target U samples per S8 step and PMU evidence fails the profiling gate.

Track 3 owns the 3-layer Draft, LM Head, Accept/Commit and MoE L1I work. Track 1 owns the 40-layer Target, full distributed Device Engram and paired profiler. After the qualifying single-card checks and off-card plan, the authorized handoff is the atomic `slots/auto_queue/02_track1_v0.env` entry.

## 22:14 native bring-up evidence

| Component | Latest verified state |
|---|---|
| Shared routing configuration | Canonical `kTargetTopK=6`, `kDraftTopK=3`, `kRouterPadWidth=8`. Temporary aliases preserve the concurrently built Track 3 leaf. |
| Exact distributed Engram addressing | 880 task `task_20261219_220558_231609219706` passed in 8 s. The new lookup reused the two 1017 banks at the real S8 fixture position 16385, exercised all eight logical owners in sparse local VMM and real offsets up to 25,306,332,544 bytes, and matched 202,752 bytes. It checked logical peer addressing and device gather/scale math on one physical device. Real HCCS transport remains an eight-card check. |
| Engram HCCS binding | C++ reads the published peer-window bases, maps the rank's original 25,345,101,824-byte slab read-only, uploads directly into the window's immutable suffix, and publishes addresses after rank synchronization. The K7 Engram projection/exchange object compiled. Production HCCS layout and rank barrier are pending board verification. |
| Target S8 front | CCEC compiled the baseline geometry port and 40 logical window partitions over 32 physical clusters. The K7 source bridge uses the explicit source path before attention. The legacy S6 overlap specialized its occupancy assumptions and remains in the K5 reference build. S8 Target host descriptors, HC/mesh and TP8 routed/shared work still need the full caller. |
| Mode A/B | Device target trace ABI compiled in both modes. Native loop records Target, Engram, mesh and tail intervals and exact U in Mode B; has a single outer batch timestamp pair in Mode A. Offline exporter rejects incomplete lanes, unmatched trajectories, invalid U and missing same-variant PMU. The new whole-graph profiler is not yet exercised on hardware. |

DeepEP-Ascend `f5ea304` uses logical-owner addressing, 64-bit byte offsets, peer-window reads and separate scale loads in `deep_ep/include/deep_ep/impls/engram/engram_fetch.hpp`. The v0 Engram implementation preserves these semantics with the installed 1017 slab layout and existing native MXFP8 requantization. DeepInfer `cdd32f0` implements the Engram lifecycle in `engram.py`; its `graph_timer_asc.cpp` NPU timing methods throw unimplemented, so the driver uses the verified A5 device counter and explicit ACL PMU sessions. DeepGEMM-Ascend `fd5d22d` and DeepSelect `e90f113` were checked for QKV tensor layout and causal TopK validity. No later tuning selected before the true S8 capture.

## 22:29 integration boundary

- `build/combined-control-replay-link.log` linked Track 3's real `control_replay.o` with the single `native_k7_layers_a.o` provider. `launch_track3_control_k7` is exported and the duplicated common CCE symbols are gone. The engine may use one provider per mode for Prepare, Accept, Commit, Markov, Engram and Target adapters.
- The Mode A and B persistent driver objects compile as relocatable MIX objects. The Mode A driver body disassembles to exactly two outer `SYS_CNT` reads, and Mode B to 42 profiling and outer reads across Cube/Vector. Wait-protection clocks in nested communication code have a different purpose. Track 0's ACL event option records the batch in ACL rather than in Mode A's device counter. The exporter requires the same outer clock boundary in both modes.
- The K7 native Target baseline prepares a fresh K7 request and updates Source/HC epochs, runs the 40-layer loop, uses the original narrower full-row H0/H1 path, and retires the Engram projection and gated update before the next consumer. The Target gate/top-6/compaction adapter compiled directly from the retained Slot 72 CCE leaf bodies. The optimized MoE leaf and the original in-place TP8 carrier still require a matched packet/layout binding. The Draft tail still requires the real `EngineStages` adapter and the frozen 16K device state. No full 8c candidate has been published.

## 22:35 latest verified state

- Native K7 Prepare passed 880 single-card task `task_20261219_223353_287026929569` in 8 s. Real frozen Repo Coding state resumed at position 16385 with eight live rows and all released 384 Engram IDs matched the independent 1017 reference across both banks. Verified proposals, active state and 4-gram device preparation. Raw output in `build/k7-prepare-1c/task.log`.
- The direct IPC slab-bind entry `dsv41_upload_engram_ipc` accepts the eight peer-visible addresses of the common runtime's `IpcMesh` without a Simpler context. It compiles and keeps the immutable window outside mutable state reset. The lookup itself passed the exact single-card sparse fixture, but actual eight-card HCCS slab installation and gated projection still need end-to-end evidence.
- The shared trace publisher flushes only in Mode B. Mode A and Mode B use the same clock boundary when subtracted. CPU checks exercised paired ACL spans, all 96 lane completions, valid per-layer U and rejection of a missing lane. CANN operator-level PMU collection remains separate; a reported MBU requires attributed directional HBM bytes.
- Host root plan sees 90 real TP8 pack tensors and eight Engram slabs. This checks input inventory. Candidate admission still lacks the real Target/Draft activation, cache and MoE packet bindings and the runnable Draft tail. The root tail placeholder explicitly raises the receipt fault mask. Keep `slots/auto_queue/02_track1_v0.env` unpublished until the whole-graph gate passes.

## E2E v0 binder ticket

- Scope. Build real 1017 rank/layer bindings and restore the first Slot 72 S8 Repo Coding state. Historical 881 S8 median is 5.2597 ms. The first true 880 S8 stage waterfall is pending.
- Floor. Use the real TP8 layout and Device Engram ownership. HBM/Roofline claims require the measured per-layer U and actual byte counters.
- ROI. This round is v0 correctness bring-up, with no proposed micro-tuning.
- Falsification. Wrong immutable weight layout, a missing committed KV row at position 16384, a wrong history token, or incomplete Target/Draft stage bindings prohibit launch. Any fault, missing hit or parity divergence prohibits the eight-card handoff.

## E2E v0 packet binder and admission

- The unified build links the Target weight and packet binders and the `DraftLaunchBinding` attachment into Mode A/B. CPU plan validates 40 layers, eight Source/Indexer sites, two Engram sites and 1,378 read-only weight ranges per rank. The packet check resolves the complete 40-entry address table, verifies the Draft hook and rejects both a cold cache and a mismatched MoE carrier. The engine includes the Target Q/KV Front before the Track 3 MLA and binds the actual Slot 72 router selection/compaction CCE and VF bodies.
- The first genuine warm step uses prior tokens `[128804,128822,671]`. 671 is the prefill input anchor consumed by the preceding cold dispatch; 7408 is the next anchor. This corrects 96 Engram IDs in the previous fixture. 880 task `task_20261219_224759_315561220933` exited 0 in 25 s on the corrected fixture. Prepare matched all 384 IDs, the sharded lookup and both compact modes each matched 202,752 bytes, and the offline CANN export recovered all five PMU groups. These are component results.
- 880 task `task_20261219_225650_33066506434` exited 0 in 40 s. It verified every byte of 80 Target HC attention/FFN matrices spanning all 40 layers, for logical TP rank 3 on one physical card. The binder uses pitched H2D from read-only 1017 mmaps and writes only the final 640-column device shard. No replicated HC staging copy.
- The actual 16K archive has committed window, Source and Draft state through position 16384 exclusive. The frozen S8 step at 16385 requires the preceding input token's real device-produced state. The Slot 72 timing receipt supplies output proposals and the measured position, not those cache rows. The state plan rejects this archive for an S8 run. The current raw 1017 routed W2 file is physically K320/N256 (819,200 payload bytes per expert); the active Target leaf reads compact K288/N160 (737,280 bytes). A byte-preserving matching carrier or a reader of the original layout is still required. The binder rejects an incorrect view.
- Target and Draft one-card component checks have passed separately. A complete 40-layer steady-state smoke with true TP8 peer state has not run. The eight-card slot entry remains unpublished.

## 23:06 two-gate bring-up ticket

- Scope. Admit the real committed 16K prefill boundary at 16384 with eight real recorded token IDs. The historical Slot 72 warmed S8 span is 5.2597 ms. The first native 880 S8 model span still requires a completed rank session.
- Floor. Use the exact 1017 filepin sources, compact W2 and original MX payloads/scales. No HBM or speedup claim until matched Mode A/B and PMU.
- ROI. This is protocol, input and loader bring-up only. No kernel tuning is being promoted.
- Falsification. Reject any position beyond committed state, changed token/hash lineage, unnamed or unverified weight source, incorrectly converted W2, nonfinite output, missing Target/Draft path, or communication fault. Keep the slot entry private until a runnable 8-rank plan and the applicable real one-card smoke pass.

## 23:19 committed cache and filepin evidence

- The initial native verification starts at position 16384 with the real prefill anchor 671, the seven recorded verification IDs and the original three-token history. Use native warmup before sampling steady state. The old 16385 plan still rejects the 16384-only archive. The 880 Prepare and Engram component task `task_20261219_230708_3509998426` exited 0. All 384 Engram IDs and the 202,752-byte sharded result matched 1017. Both compact profiling modes also matched exactly. The task log and 96-lane trace with all five offline PMU exports are under `build/e2e-v0-prefill-1c/`.
- The archived rank state now exports 40 Target window rings, three Draft window rings, four committed compressed and index banks and the compressor state. The rolling mapping uses the original per-rank page tables and checks each committed row before exposing the manifest. The C++ plan validated 279,632,384 bytes across all eight ranks. On card 0, `task_20261219_231639_371099724536` read back all six native cache components for logical rank 3 with 34,954,016 exact bytes and exited 0. Evidence under `build/k7-native-prefill/` and `build/e2e-v0-prefill-cache-1c/`.
- The benchmark selects the checked pto-filepin W2 payload and scale mappings. The Target binder now stages the compact bank and provides the actual W2 and E8M0 descriptors to the MoE leaf. Samples from 53 filepin files matched the canonical 1017 pack at 41,680,896 compared bytes. Track 0's single-card task `task_20261219_231758_37385732290` loaded all 15,360 W2 experts of logical rank 0, with 12,032,409,600 bytes uploaded, zero fallbacks and 5,483,520 exact golden bytes at seven sampled experts. Evidence in `build/e2e-filepin-audit.json` and `../build/track0/filepin-w2/board-retry.log`.
- The unified build and the isolated single-card gates passed. Whole-graph admission still exits 3 in the benchmark's library check. The executable lacks a rank session that materializes all Target packets and live Draft packets and launches both modes. In particular the compact Target W13 carrier has no full-rank staging path, and the restored caches and W2 descriptors have yet to execute inside the persistent model. Whole-model finite output, collective fault mask, the live U distribution and the integrated Mode A/B trace remain unverified. `slots/auto_queue/02_track1_v0.env` stays unpublished.

## 23:21 combined single-card host staging

- 880 task `task_20261219_232100_37826858435` exited 0 on physical card 1, logical TP rank 3. One ACL context restored position 16384 with 34,954,016 exact cache bytes, uploaded 12,032,409,600 compact W2 bytes from RAM with zero fallback, and checked all 80 device descriptors across the 40 Target layers. `build/e2e-v0-prefill-w2-1c/task.log`.
- Track 0 published the Engram filepin slab group. The pack resolver's rank-0 check selected the published RAM path and both checked W2 carriers.
- `BLOCKED_ESCALATE` for eight-rank admission. The latest Mode A and Mode B libraries each return exit 3 under `--library` with the same missing-binding diagnostic. The benchmark can exercise the cache and W2 staging paths but has no persistent rank-session entry that constructs the full 40-layer activation/weight, Source and HCCS packets and live Draft tail. No whole-model smoke or slot launch was attempted.

## 23:27 first 8-card launch ticket

- Scope. Replace the unconditional launch rejection with validation of the real rank bindings and run the persistent Target and Draft on all eight contexts. Locked comparison is Slot 72 at 5.2597 ms. No new integrated measurement exists.
- Floor. Stage the real RAM-backed 1017 weights and Engram once, then restore the same committed 16K recurrence for both modes. Use measured direction-specific PMU traffic for any bandwidth attribution.
- ROI. Correctness and launch bring-up only. No micro-tuning or performance estimate before the first valid baseline.
- Falsification. Eight unique rank contexts, complete real packet bindings, exact reference replay, finite output, zero fallback and collective faults, live S8 and per-layer U, and matching Mode A/B receipts must pass. Require the applicable single-card smoke before atomic queue publication. 

## 23:56 AgentX slot published

- The requested AgentX archive commits 16,384 tokens on all eight ranks and uses the real anchor 284. Track 0 verified the 1,536-token #2027 stream across all ranks and supplied the frozen replay. The CPU runner resolves all 90 1017 filepin carriers plus the distributed Engram slabs. The linked host uses Stage RingPull, live Target and Draft bindings and the two frozen persistent images.
- At 23:56 Track 0 atomically published `slots/auto_queue/02_track1_v0.env` with a 137-second cap. The user authorized the first real 8-card topology as the correctness gate in place of single-card full-graph replay. The AgentX reference and cross-rank parity gate the measured A/B phases, with PipeUtilization and lane/U evidence in Mode B.
- `make -j16 all test-cpu` and the AgentX preflight passed. The full `check-device` reports 17,304 bytes in the separate fused HC640 AIV image. That image is outside the Stage RingPull path selected for this candidate. At publication, 880 still had all eight devices occupied and the feeder slots were pending. No complete on-board AgentX receipt is available yet.

## 2026-12-20 00:00 CST deadline

- `BLOCKED_ESCALATE`. Both 880 feeder slots were pending at the deadline while another job held all eight devices. The AgentX start marker was absent, so neither the on-board correctness gate nor Mode A/B executed.
- Track 0 archived the expired candidate with its not-after guard in `../build/track0/agentx-e2e/frozen-launch/02_track1_v0.expired.env`. The live queue entry is absent and the deadline candidate is disarmed.

## 00:04 active AgentX baseline and HC640 v4 preparation

- Target stage and evidence. The user restored the live AgentX candidate at 00:03 and clarified that midnight was a readiness milestone. Slot 027 waits for another job to release all 8 cards. Real Slot 007 transport and Slot 023 fused HC numbers apply to their respective fixtures. AgentX integrated Mode A/B stage spans are pending.
- Roofline and predicted saving. Verify the H0/H1 data dependency before fusing. The standalone 80 KiB pull is 3.28234 µs versus 28.55550 µs for ring, while v3 HC640 is 22.390 µs per isolated boundary on eight cards. V4 whole-graph exposure and save remain unmeasured.
- ROI and scope. Prepare an offline packet and lifetime contract and audit exact v4 reachable text. Keep the frozen AgentX baseline and active queue candidate unchanged. No optimization launch or promotion ahead of the integrated real baseline.
- Falsification. Confirm real S8 accepted-token and fault parity, distinct v4 counters and correct bank generations, current/next coefficients and producer/consumer rounding boundaries, 96 lanes per rank, and the 12,288 B per-hot-leaf limit in the selected Mode A and Mode B paths.

## 00:12 v1 offline evidence

- `HC640_V1_WIRING.md` maps the two Target producer edges and the residual, collapse and sidecar consumers. `target_hc640_v1.hpp` provides a typed two-bank packet builder and computes generations that stay continuous across warmup and timing. The Target IPC footprint is 487,424 bytes plus local scratch/counters. The legacy path collapses in FP32 before normalization. v4 rounds its all-gather collapse to BF16 and produces square sidecars from that BF16 value. Full parity needs this boundary isolated before replacing the consumers.
- The frozen large audit ELF emitted both Direct and Notify. Legacy `fused_vec<false>` is 4,000 B, `post_owned<false>` 2,100 B and the two legacy metadata variants 760/872 B. The counter-only standalone image measures 8,320 B including entry and retire, with zero `SYS_CNT`. The separately linked phase-profile image uses 8,464 B with 13 counter sites. MoE AIV remains 10,104 B. An isolated `make -j16 all test-cpu check-device` passed under `build/hc640-v1-audit/full/`, with the dual audit in `verify-dual.log`. Exact compatibility symbol counts are in `build/hc640-v1-audit/symbol-budget.tsv`. These are separate leaf measurements. The actual AgentX v1 caller, lane trace and I-cache PMU still need integrated validation.
- The offline AgentX exporter now derives per-layer U and stage-exclusive Top 1–3 on the slowest local rank per step, excludes nested Source from MLA, and exports a Mode B waterfall with whole-dispatch PipeUtilization. Cross-lane overlap and uncovered intervals are retained. Slot 027 still has no AgentX result at this update.

## 00:23 queue watch

- Slot 027 (`task_20261219_234722_17838627442`) is pending and the published AgentX entry has no clock-based expiry. `task_20261219_234433_13244217432` still occupies 880. A read-only results watcher triggers the existing offline exporter when the first slot completes. Freeze hashes for the executable, both images and LUT match.
- The CPU layout run checked both banks on all eight logical ranks, 5,120 consecutive handoffs through a 64-step batch, and rejection of duplicate peer bases. Output in `build/hc640-v1-audit/bank-layout.log`.
