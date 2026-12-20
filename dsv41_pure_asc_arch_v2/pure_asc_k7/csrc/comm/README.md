# Ascend 950 TP8 communication and HC640

Build from the sprint root with the hw-native environment and `make -j16 track2-csrc`. The unified engine already builds `comm_device.cpp` into `build/track0/comm_A.o` and `comm_B.o`, which include the frozen implementation. The separate Track 2 objects support standalone linking. Device declarations and host packet layouts live in `include/dsv41_k7/comm_if.hpp`.

## H0 and H1 fused S8 boundary

1. Bind the rank-local HC residual and the input coefficients to `FusedHc640Packet::hc`. Bind the scatter producer to contiguous BF16 `[8][5120]` and the collapse source to the HC-owned BF16 `[8][640]`. Bind projection and both square outputs directly into the local `HcCompactMeta`.
2. Supply a bank per epoch parity. Every bank has separate mapped windows for the scatter inbox `[8 ranks][8][640]`, collapse gather `[8][5120]`, and metadata gather. Set `metadata_layout=kAssembledDirect` and point peer payloads at `HcAssembledMeta` to write the final ordered layout over HCCS. In that layout the three `next_*` pointers alias the corresponding fields in the local peer window. The existing `kCompactGather` binding uses `[8 ranks][HcCompactMeta]` and separate local next-input buffers. Each window has 16 ready lines and 16 credit lines. Allocate and clear one local `HcFusedScratch` per bank before its first use. Use distinct storage for the payloads, tags, and scratch.
3. After the S8 producer has retired its stores, all 32 AIC and 64 AIV roles call `run_fused_hc640` with the same bank, nonzero generation, and the prior generation for that bank, or zero on first use. The target loop is responsible for using this entry on S8 input and for propagating nonzero faults to its step receipt. A faulted bank can be recovered after all peers and lanes quiesce.
4. The return publishes the rank-local four-stream FP32 residual, the gathered BF16 collapse, and the next HC inputs. The next Sinkhorn reads the 32 HF32 partials at `stream * TP + source` and the 32 cached residual square panels at `rank * 4 + panel`. Projection rows 0–7 and coefficient columns 0–23 carry valid data. The gathered collapse square panels use the same rank/panel order.
5. After the last downstream reader has joined locally, the AIV roles call `retire_fused_hc640` for that bank and generation. The scatter inbox is retired inside the fused call. The separate collapse and sidecar credits protect late downstream consumers across bank reuse.

The shard path uses 14 remote WT_SHARE writers with ST_DEV generation tags and one local self writer. Independent row/stripe AIVs retire local HC rows. Five local groups aggregate the 15 wire receipts. C28–31 retain the original 320/64 HF32 partial calculation. The placement leaves C0–27's L1 addresses available to Track 1. The existing engine tracer can surround the fused call in Mode B. Stage timing and L1 overlap require a true integrated capture.

## Full hidden stripes

`run_collective_hop(..., kHccsStripedPull)` takes an `HccsPull64Packet`. Join the corresponding local AIV roles after each phase. Reserve the source bank before recycling it, then publish its generation after the producer retires. Acquire performs the 64-AIV flat 32-byte stripe split and returns credit to each source after its slice finishes. The consumer reads the rank's existing local producer output for the self slot and the rank-major inbox for the seven remote slots.

## Evidence

Slot 007 provides the standalone 8-card transport measurements. The production one-card fixture runs both builds, tests all 96 resident roles, validates both bank generations against the replicated 1017 computation, and checks the full-hidden payload and credits. The fixture's other seven logical owners are prepublished buffers on the same physical card. Device-window lifetime and fused performance across eight physical cards are tested by the integrated Target run.

## Opt-in A5 SoC SRAM coordination

Select `HcMetadataLayout::kAssembledNotify` and bind `hc.epoch_counters` to a device-resident `HcEpochCounters` table. Each entry is an aligned SET/read address from a live ACL CntNotify lease on the same rank. The lease provides its atomic ADD and OR aliases. Clear both banks before a new session and keep their leases through the final stream synchronization.

This layout shares the assembled sidecar storage with `kAssembledDirect`. It requires consecutive epoch numbers starting at 1. Use separate counters for odd and even bank reuse, with previous epoch `epoch - 2` once the same bank has been used. With `n = (epoch + 1) / 2`, each bank expects `8n` RS arrivals and `16n` completed post tiles per half, `2n` HF32 streams per metadata part, and `16n` wire completions. The two local halves have separate writers. Readers acquire the published data and the receiver still returns the exact HCCS bank credits.

The hardware benchmark enables this explicit layout and treats missing leases, wrong generation counts, and partial completion as errors. Its reference checks continue to compare ordered raw RS, BF16 and FP32 outputs, and replicated native sidecar data.
