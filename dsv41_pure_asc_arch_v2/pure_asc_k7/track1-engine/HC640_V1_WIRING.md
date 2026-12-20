# Target H0/H1 · HC640 v4 handoff

The published AgentX v0 uses `kHccsRingPull`. Its host builder creates separate `TargetMesh` send/post packets in `bind_target_model`, and the persistent dispatch calls `target_mesh0` after attention output and `target_mesh1` after MoE output. Both call `resident::mesh_resident<8,8>`. Those boundaries are the insertion points for v4. The v1 packet builder in `csrc/runtime/target_hc640_v1.hpp` is ready for offline wiring. No engine dispatch currently selects it.

| Boundary | v4 producer and input | Required next consumer |
| --- | --- | --- |
| H0 after Target MLA O-B | This rank's BF16 `[8,5120]` output, owned FP32 `[8,4,640]` residual, the same layer's attention pre/post/mix coefficients, and the layer's 640-column FFN HC weight | FFN normalization and routing consume the assembled collapse. FFN Sinkhorn consumes ordered HF32 projection and residual-square sidecars. |
| H1 after Target MoE | This rank's BF16 `[8,5120]` routed plus shared output, owned post-attention residual, FFN pre/post/mix coefficients, and the next attention HC shard | Next attention consumes the H1 state. Engram L1/L14, layer 36–38 Draft taps and the final LM Head are explicit state boundaries. Their existing full-width residual inputs need a parity-checked bridge or a shard-aware binding. |

1. Add a typed H0/H1 adapter that receives a `FusedHc640Packet` with `HcMetadataLayout::kAssembledNotify`. Call `run_fused_hc640` on all 96 physical roles after the producer's 32 output stripes retire. Distinguish this packet type from the existing `kHccsPush` and `kHccsStripedPull` standalone hop packets. The current fallback `run_mesh_stage` only performs a hop, so its output and completion scope cannot replace the legacy collective plus HC contract.
2. Use two 243,712-byte banks per rank, inside the existing 8 MiB Target mutable IPC prefix. The packet's scatter, collapse and assembled metadata addresses are symmetric offsets of the imported peer mappings. Keep Source and Engram windows disjoint, leave Draft at 8–16 MiB, and preserve the embedding and Engram slab suffix. The binder checks range and alignment and aliases the receiver sidecars with their final ordinal positions. It preserves `stream*8 + source` HF32 partial order and `rank*4 + panel` square order.
3. Lease the eight CntNotify words per bank from the rank's ACL context, following Track 2's `HcNotifyPool`. Zero the counters, flags and scratch at each A/B restore and preserve them between the warmup and timing dispatch. With H0 and H1 both enabled at every layer, derive the generation as `2*(target_epoch-1+layer)+1+is_h1`. The committed target epoch starts at 1 and advances by 40 per step. A hybrid test retaining RingPull boundaries needs a dense, rank-identical count of v4 calls per lease. Use `target_hc_epoch_for_ordinal` with that count. Skipping an ordinal would leave a CntNotify threshold unsatisfied. The previous same-bank generation is `max(epoch-2,0)`. Use the bound scratch and a rank-visible failure word through quiescence. Propagate any fault to the step receipt and retire both collapse and metadata only after their final readers have exited. One failed lane must not abandon peers in a live collective.
4. Preserve both the FP32 HC update and the normalization boundary. The legacy receivers collapse into FP32 before prenorm. `hc_detail::post_stripe` converts the collapse to BF16 before the v4 all-gather and derives its collapse-square sidecar from those BF16 values. A direct substitution can change RMS inputs even when the residual and HF32 projection match. Compare first divergence at FP32 residual, collapsed values and square panels, then BF16/FP8 normalization, the live Top6/U, and accepted AgentX IDs. Select or adapt the rounding boundary based on that evidence before promoting v4. Final H1 and Engram must supply the state their consumers actually read.
5. Use the Slot 007 standalone Stripe result for any stage that still needs full-hidden rank-major inputs. Its acquire performs 64-way 32-byte striped pulls into seven remote inbox slots, and the local slot reads the original producer. Reserve, publish, acquire and credit the produced epoch exactly once and preserve the ordered BF16 reduction. This retains transport and arithmetic as separately testable changes. The 8.70× comparison is 28.55550 µs ring versus 3.28234 µs striped for an 80 KiB transport fixture. It does not multiply through the HC recurrence. V4's Notify release evidence is static until its 880 task runs.

## AIV text audit

The old `check-device` audit compiled `fused_hc_vec_audit` with `DSV41_HC_DIRECT_ONLY`. That flag excluded the compact layout but still linked both AssembledDirect and AssembledNotify branches. The same ELF includes the following legacy functions and both Notify workers.

| ELF symbol | Text bytes |
| --- | ---: |
| `fused_vec<false>` | 4,000 |
| `post_owned<false>` | 2,100 |
| `metadata_half<true,false>` | 760 |
| `metadata_half<false,false>` | 872 |
| `wire_notify<false>` | 1,784 |
| `post_notify<false>` | 1,752 |

The four legacy entries contribute 7,732 B directly. The generic entry, inlined branches and alignment add further overhead. The old `.text` totals 17,304 B and carries zero `SYS_CNT`. The audit now adds `DSV41_HC_COUNTER_ONLY`, which is already used by Track 2's v4 build. In the standalone audit harness the selected AIV image uses 8,320 B including entry and retire, with zero `SYS_CNT`. Its separately built phase-profile image uses 8,464 B and contains 13 counter-read sites. The historical 8,492 B is Track 2's independently linked path. Current MoE AIV is 10,104 B.

Keep the v1 production communication object counter-only when the new adapter is selected. Retain the same selected transport and arithmetic in Mode A and B. Audit the actual linked v1 image with `llvm-objdump`, including caller/inlined text, the per-leaf 12,288 B ceiling, and Mode A's wait-only clock whitelist. Require an integrated Mode B `aiv_icache_miss_rate` for the real workload alongside the per-rank parity and probe delta. The standalone audit measures a specific reachable leaf and does not substitute for that integrated check.
