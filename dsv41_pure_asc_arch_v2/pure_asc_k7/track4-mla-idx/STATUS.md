# Track 4 · 16K position 16,384 component baseline

Track 4 resumed while Track 1 continues the AgentX eight-card bring-up. The standalone job uses its own one-card lease.

1. **Stage and measured cost.** Establish Mode A/B and attributed PMU for S8 MLA gather/attend, merge and O-A/O-B, plus C2A/C1A Indexer. The latest published full-graph evidence remains pending.
2. **Roofline floor and predicted saving.** O-A/O-B read 9,732,096 payload and scale bytes per sparse layer per rank. The conditional 4 TB/s floor is 2.433 µs. Eight-card saving remains unset until measured.
3. **ROI floor.** Baseline correctness and profiling first. Tune a demonstrated bottleneck within the sprint's measured waterfall and whole-step ROI gates.
4. **Falsification.** Use the original eight verification IDs, exact real 1017 TP8 checkpoint and Track 1's verified cache. Accept a traceable native capture or an independently computed CPU reference replay of the actual model prefix. Require finite MLA with the established CPU wire criterion cosine ≥ 0.9999 and max absolute difference ≤ 0.01 per row, exact Indexer IDs/remap/run plan, exact Mode A/B outputs, positive path hits, zero local faults and no fallback. Require all 96 trace lanes and all five PMU groups. Native reference captures retain the exact BF16 H0 criterion.

[Archived standalone evidence](STATUS.standalone-history.md) · [Verified rank-3 cache](build/cache-16384-audit.json) · [Pinned weights](build/weight-16384-audit.json)

## CPU replay and 880 submission

- Recomputed the genuine eight-token continuation from the 1017 embedding rows through Target layers 0–20 using the real TP8 shards, the verified prefill caches, and both Engram banks. All 21 layers were finite. Reference route unions ranged from 24 to 44 and summed to 656 over that prefix. This is the Repo Coding continuation from the 34,954,016-byte restore. [Prefix log](build/cpu-prefix-16384.log) · [Input lineage](build/cpu-prefix-16384/prefix.json)
- Confirmed all four committed compressed and Indexer source banks agree byte-for-byte across all eight archived logical ranks. Prepared MLA and C2A for layer 2 and C1A for layer 20. The off-card 16K plan admitted all three replay cases. [Rank cache comparison](build/prefix-rank-coherence.json) · [Frozen plan](build/frozen-16384-cpu/plan.log)
- Submitted 880 one-card task `task_20261219_235332_5277237446` with the frozen Mode A/B images. The run checks parity before timing and retains independent valid cases if a numerical comparison fails. At submission all eight cards were occupied. [Task log](build/task-16384-cpu-v0.log) · [Linked mode audit](build/device-audit.json)

Component tuning will use the measured one-card stage and PMU data. Integration and eight-card claims require Track 1's matched full-graph evidence.

The independent CPU check decoded the final on-card byte buffers, evaluated 196,660 causal scores, and matched 8,192 Top512 IDs and their physical remaps across the two Indexer cases. Top512 includes 16 C2A and 35 C1A provisional selections. The SHA-256 fingerprints pin the input files used by the queued job. [Fixture audit](build/fixture-16384-cpu-audit.json)

The actual fixture's 4,096 compressed requests cover 1,076 unique physical rows. The 1,024 window requests cover 135. Perfect reuse removes at most 1,450,016 logical bytes from this rank-layer replay, a conditional 0.363 µs at 4 TB/s if every redundant read came from HBM. The current compressed chunks represent 1,512 order-preserving DMA runs. The sorted union has 354 runs before lane partitioning. PMU and swimlane data are needed to determine how much scalar/DMA issue overhead the union could remove. [Fixture footprint](build/fixture-kv-footprint.json)

Separate dav-c310 AIV links of the production leaves contain 8,248 B of MLA text and 8,672 B of Indexer text, including the linked helpers. Both are within the 12,288 B cap and have zero `SYS_CNT` instructions. [Footprint audit](build/footprint/aiv-text.json)

## Queue admission

At 00:04 CST the queue expired task `task_20261219_235332_5277237446` after 600 seconds without allocating a device. A retry with the queue wait timeout disabled returned 75 because the pending-job cap was full. The silicon runtime cap remains 54 seconds and the allocation request remains 120 seconds. The frozen binary hashes are intact. Awaiting a queue opening before submitting the same qualified inputs. [Original task log](build/task-16384-cpu-v0.log) · [Requeue result](build/task-16384-cpu-requeue.log)

## Shared-slot admission

Published `track4_mla_idx_16k_v1` atomically to the 880 one-card slot queue. It uses the frozen binaries and validated fixture with the slot's `TASK_DEVICE` and `OUT_DIR`, `RUN_ONCE=1`, a 60-second cap and a 30-second minimum remaining budget. The direct queue-opening watcher remains a backup. Both routes use the same lock and success receipt to avoid duplicate hardware runs. [Slot entry](../slots/auto_queue_1c/04_track4_mla_idx_16k.env) · [Replay wrapper](run_frozen_16384.sh)
