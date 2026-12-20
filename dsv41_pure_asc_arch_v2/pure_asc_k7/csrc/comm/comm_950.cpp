#include "hc_sharded_640.hpp"
#include "hccs_950.hpp"

#ifdef __CCE_AICORE__
namespace dsv41_k7::comm {
namespace {
using namespace hccs;

template <bool Profile>
__aicore__ inline void mark(__gm__ HcPhaseRecord* trace, HcPhasePoint point)
{
    if constexpr (Profile) trace->ticks[point] = get_sys_cnt();
}

__aicore__ inline bool lane_valid(int cluster, int role)
{
    return cluster >= 0 && cluster < kNumClusters && role >= 0 && role <= kAivPerCluster;
}

__aicore__ inline void finish(__gm__ HcLaneReceipt& slot, uint32_t epoch, uint32_t faults)
{
    __builtin_cce_st_dev((uint64_t{epoch} << 32) | faults, &slot.generation_fault, 0);
    dsb(DSB_DDR);
}

__aicore__ inline uint32_t wait_finished(__gm__ HcLaneReceipt& slot, uint32_t epoch, bool acquire = true)
{
    constexpr uint32_t tries = 8000000;
    for (uint32_t i = 0; i < tries; ++i) {
        const auto word = static_cast<uint64_t>(__builtin_cce_ld_dev(&slot.generation_fault, 0));
        if (word >> 32 == epoch) {
            if (acquire) dsb(DSB_DDR);
            return static_cast<uint32_t>(word);
        }
        if (word >> 32 > epoch) break;
    }
    return kTimeout;
}

__aicore__ inline bool wait_stage(__gm__ WireTag* stage, int count, uint32_t epoch)
{
    for (int i = 0; i < count; ++i)
        if (!wait_seen(stage[i], epoch)) return false;
    dsb(DSB_DDR);
    return true;
}

__aicore__ inline bool valid_fused(const __gm__ FusedHc640Packet& p)
{
    if (p.rank >= kTpWorldSize || !p.scratch || !p.next_parts ||
        !p.next_residual_squares || !p.next_collapse_squares)
        return false;
    const auto& hc = p.hc;
    const auto target = p.metadata.peer[p.rank].payload;
#if defined(DSV41_HC_SPLIT_GM)
    const bool assembled_layout = p.metadata_layout == HcMetadataLayout::kAssembledSplitGm;
#if defined(DSV41_HC_TARGET_FP32)
    if (!p.fp32_bridge) return false;
#if defined(DSV41_HC_STREAM_CONSUMER)
    if (p.consumer_partials && (!p.fp32_stats_bridge ||
        addr<const HcFp32Bridge>(p.fp32_stats_bridge)->peer[p.rank] != p.consumer_partials))
        return false;
#endif
#endif
#elif defined(DSV41_HC_NO_COUNTERS)
    const bool assembled_layout = p.metadata_layout == HcMetadataLayout::kAssembledDirect;
#else
    const bool assembled_layout = p.metadata_layout == HcMetadataLayout::kAssembledDirect ||
                                  p.metadata_layout == HcMetadataLayout::kAssembledNotify;
#endif
    const bool assembled = assembled_layout &&
        target && p.next_parts == target + __builtin_offsetof(HcAssembledMeta, projection) &&
        p.next_residual_squares == target + __builtin_offsetof(HcAssembledMeta, residual_squares) &&
        p.next_collapse_squares == target + __builtin_offsetof(HcAssembledMeta, collapse_squares);
#if defined(DSV41_HC_DIRECT_ONLY)
    const bool supported_layout = assembled;
#else
    const bool supported_layout = assembled || p.metadata_layout == HcMetadataLayout::kCompactGather;
#endif
    return supported_layout && hc.inbox_bf16 && hc.inbox_bf16 == p.scatter.peer[p.rank].payload &&
           hc.residual_in && hc.residual_out && hc.coeff_pre && hc.coeff_post && hc.coeff_mix &&
           hc.weight_fn && hc.collapse_bf16 && hc.collapse_bf16 == p.collapse.source &&
           p.metadata.source && hc.projection == p.metadata.source + __builtin_offsetof(HcCompactMeta, projection) &&
           hc.residual_squares == p.metadata.source + __builtin_offsetof(HcCompactMeta, residual_squares) &&
           hc.collapse_squares == p.metadata.source + __builtin_offsetof(HcCompactMeta, collapse_squares);
}

#if defined(__DAV_VEC__)
#if defined(DSV41_HC_SPLIT_GM)
__aicore__ inline Fragment sidecar_fragment(int rank, int lane)
{
    return lane == kPushLanes ? Fragment{rank, 1} : fragment(rank, lane);
}
#endif

template <bool Profile>
__aicore__ __attribute__((noinline)) uint32_t post_owned(const __gm__ FusedHc640Packet& p,
                                                        int work, uint32_t epoch, __gm__ HcPhaseRecord* trace)
{
    const auto& win = p.scatter.peer[p.rank];
    if (!valid_view(win)) return kBadPacket;
    const int row = work / kHcStripes, stripe = work % kHcStripes;
    const int half = row / (kStepRows / 2);
    auto* ready = addr<WireTag>(win.ready);
#if defined(DSV41_HC_SPLIT_GM)
    auto& split = *addr<HcSplitGmScratch>(p.scratch);
    if (work % (kHcPostLanes / 2) == 0) {
        for (int source = 0; source < kTpWorldSize; ++source)
            if (!wait_seen(ready[2 * source + half], epoch)) return kTimeout;
        dsb(DSB_DDR);
        set_tag(split.scatter_half_ready[half], epoch);
    } else if (!wait_tag(split.scatter_half_ready[half], epoch)) {
        return kTimeout;
    }
#else
    for (int source = 0; source < kTpWorldSize; ++source)
        if (!wait_seen(ready[2 * source + half], epoch)) return kTimeout;
    dsb(DSB_DDR);
#endif
    mark<Profile>(trace, kHcRsReady);
    const int col = stripe * kHcStripe * 2;
    for (int source = 0; source < kTpWorldSize; ++source)
        invalidate(addr<uint8_t>(win.payload) + (source * kStepRows + row) * kShardRowBytes + col,
                   kHcStripe * 2);
    dsb(DSB_DDR);
    mark<Profile>(trace, kHcRsCacheReady);
#if defined(DSV41_HC_STREAM_CONSUMER)
    if (p.prior_coeff && !wait_tag(addr<WireTag>(p.prior_coeff)[row], epoch - 1)) return kTimeout;
#endif
#if defined(DSV41_HC_STREAM_CONSUMER) && DSV41_PROFILE_MODE == 1
    auto& sample = split.work_span[kHcPostFirst + work];
    __builtin_cce_st_dev(get_sys_cnt(), &sample.ready_tick, 0);
#endif
#if defined(DSV41_HC_STREAM_CONSUMER)
    hc_detail::post_stripe<kShardedHcCols, false>(p.hc, stripe, row, row + 1);
#else
    hc_detail::post_stripe<kShardedHcCols>(p.hc, stripe, row, row + 1);
#endif
    mark<Profile>(trace, kHcPostOut);
#if defined(DSV41_HC_STREAM_CONSUMER) && DSV41_PROFILE_MODE == 1
    __builtin_cce_st_dev(get_sys_cnt(), &sample.sent_tick, 0);
#endif
    dsb(DSB_DDR);
    auto& scratch = *addr<HcFusedScratch>(p.scratch);
    set_tag(scratch.post_done[work], epoch);
    if (stripe == 0) {
        if (!wait_stage(scratch.post_done + work + 1, kHcStripes - 1, epoch)) return kTimeout;
        set_tag(scratch.row_done[row], epoch);
    }
    return 0;
}

// Send each half directly into the receiver's final ordered split/panel layout.
// Byte extents are identical to the compact wire. Padding is never transmitted.
constexpr int kMetaRows = kStepRows / 2;
constexpr int kPartBytes = kHcCoeffs * sizeof(float);
constexpr int kPartPitch = kHcCoeffPitch * sizeof(float);
constexpr int kPartUb = kMetaRows * kPartBytes;
constexpr int kSquareBytes = kHcStripes * sizeof(float);
constexpr int kSquareUb = kMetaRows * 32;
constexpr int kSquarePitch = (kHiddenSize / kHcStripe) * sizeof(float);

template <bool Publish, bool SplitStreams = false>
__aicore__ __attribute__((noinline)) uint32_t metadata_half(const __gm__ FusedHc640Packet& p,
                                                            int peer, int half, uint32_t epoch, uint32_t previous)
{
    const auto& self = p.metadata.peer[p.rank];
    const auto& remote = p.metadata.peer[peer];
    if (!valid_view(self) || !valid_view(remote)) return kBadPacket;
    const int local = 2 * peer + half, foreign = 2 * p.rank + half;
#if defined(DSV41_HC_STREAM_CONSUMER)
    constexpr bool keep_collapse_squares = false;
#else
    constexpr bool keep_collapse_squares = true;
#endif
    constexpr int meta_rows = SplitStreams ? kStepRows : kMetaRows;
    constexpr int streams = SplitStreams ? kHcStreams / 2 : kHcStreams;
    constexpr int part_ub = meta_rows * kPartBytes;
    const int first = SplitStreams ? 0 : half * kMetaRows;
    const int first_stream = SplitStreams ? half * streams : 0;
    constexpr auto residual = __builtin_offsetof(HcAssembledMeta, residual_squares);
    constexpr auto collapse = __builtin_offsetof(HcAssembledMeta, collapse_squares);
    const uint32_t fault = kTimeout | (1u << peer);
    if constexpr (Publish) {
        if (previous && !wait_tag(addr<WireTag>(self.retired)[local], previous)) return fault;
#if defined(DSV41_HC_TARGET_FP32) && !defined(DSV41_HC_SPLIT_GM)
        if (p.fp32_bridge) {
            const auto& bridge = *addr<const HcFp32Bridge>(p.fp32_bridge);
            const bool collapse = p.hc.collapse_fp32 != 0;
            const int rows = kMetaRows * (collapse ? 1 : kHcStreams);
            constexpr int shard_bytes = kShardedHcCols * sizeof(float);
            constexpr int width_bytes = kHiddenSize * sizeof(float);
            const uint64_t source = collapse ? p.hc.collapse_fp32 : p.hc.residual_out;
            wt_copy(addr<uint8_t>(bridge.peer[peer]) + half * rows * width_bytes + p.rank * shard_bytes,
                    addr<uint8_t>(source) + half * rows * shard_bytes,
                    rows, shard_bytes, shard_bytes, width_bytes);
        }
#endif
        auto* target = addr<uint8_t>(remote.payload);
        auto* source = addr<HcCompactMeta>(p.metadata.source);
        auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(0));
        constexpr int squares = streams * part_ub;
        constexpr uint8_t read_hint = static_cast<uint8_t>(pto::TLoadL2Hint::NotAllocKeep);
        constexpr uint8_t wt_share = 12;
        for (int stream = 0; stream < streams; ++stream)
            pto_copy_gm_to_ubuf_align_v2(ub + stream * part_ub,
                reinterpret_cast<__gm__ uint8_t*>(&source->projection[first_stream + stream][first][0]), 0, meta_rows, kPartBytes, 0, 0, false,
                read_hint, kPartBytes, kPartBytes);
        if (!SplitStreams || half == 0)
            pto_copy_gm_to_ubuf_align_v2(ub + squares,
                reinterpret_cast<__gm__ uint8_t*>(&source->residual_squares[first][0]), 0, meta_rows, kSquareBytes,
                0, 0, false, read_hint, kSquareBytes, 32);
        if (keep_collapse_squares && (!SplitStreams || half == 1))
            pto_copy_gm_to_ubuf_align_v2(ub + squares + (SplitStreams ? 0 : kSquareUb),
                reinterpret_cast<__gm__ uint8_t*>(&source->collapse_squares[first][0]), 0, meta_rows, kSquareBytes,
                0, 0, false, read_hint, kSquareBytes, 32);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        for (int stream = 0; stream < streams; ++stream) {
            const int index = hc_split_index(p.rank, first_stream + stream) * kHcPadRows + first;
            pto_copy_ubuf_to_gm_align_v2(target + index * kPartPitch, ub + stream * part_ub,
                0, meta_rows, kPartBytes, wt_share, kPartPitch, kPartBytes);
        }
        const int offset = first * kSquarePitch + p.rank * kSquareBytes;
        if (!SplitStreams || half == 0)
            pto_copy_ubuf_to_gm_align_v2(target + residual + offset, ub + squares,
                0, meta_rows, kSquareBytes, wt_share, kSquarePitch, 32);
        if (keep_collapse_squares && (!SplitStreams || half == 1))
            pto_copy_ubuf_to_gm_align_v2(target + collapse + offset, ub + squares + (SplitStreams ? 0 : kSquareUb),
                0, meta_rows, kSquareBytes, wt_share, kSquarePitch, 32);
        pipe_barrier(PIPE_ALL);
        dsb(DSB_DDR);
        set_tag(addr<WireTag>(remote.ready)[foreign], epoch);
    } else {
        if (!wait_seen(addr<WireTag>(self.ready)[local], epoch)) return fault;
        auto* data = addr<uint8_t>(self.payload);
        for (int stream = 0; stream < streams; ++stream) {
            const int index = hc_split_index(peer, first_stream + stream) * kHcPadRows + first;
            // Rows have 128-byte pitch and begin at a cacheline boundary.
            invalidate(data + index * kPartPitch, meta_rows * kPartPitch);
        }
        const int offset = first * kSquarePitch + peer * kSquareBytes;
        for (int row = 0; row < meta_rows; ++row) {
            if (!SplitStreams || half == 0)
                invalidate(data + residual + offset + row * kSquarePitch, kSquareBytes);
            if (keep_collapse_squares && (!SplitStreams || half == 1))
                invalidate(data + collapse + offset + row * kSquarePitch, kSquareBytes);
        }
        dsb(DSB_DDR);
    }
    return 0;
}

template <bool Publish>
__aicore__ inline uint32_t metadata_lane(const __gm__ FusedHc640Packet& p, int lane, uint32_t epoch,
                                         uint32_t previous)
{
    const auto f = fragment(p.rank, lane);
    auto fault = metadata_half<Publish>(p, f.peer, f.half, epoch, previous);
    if (lane == kPushRemoteLanes)
        fault |= metadata_half<Publish>(p, f.peer, 1, epoch, previous);
    return fault;
}

#if defined(DSV41_HC_SPLIT_GM)
template <bool Profile>
__aicore__ __attribute__((noinline)) uint32_t split_sidecar(const __gm__ FusedHc640Packet& p, int lane,
                                                            uint32_t epoch, uint32_t previous,
                                                            __gm__ HcPhaseRecord* trace)
{
    const auto f = sidecar_fragment(p.rank, lane);
    auto& s = addr<HcSplitGmScratch>(p.scratch)->common;
    constexpr int streams_per_group = kHcStreams / 2;
    if (!wait_stage(s.project_done + f.half * streams_per_group, streams_per_group, epoch)) return kTimeout;
    mark<Profile>(trace, kHcProjectOut);
    auto fault = metadata_half<true, true>(p, f.peer, f.half, epoch, previous);
    if (fault) return fault;
    mark<Profile>(trace, kHcMetaSent);
    fault = metadata_half<false, true>(p, f.peer, f.half, epoch, 0);
    mark<Profile>(trace, kHcMetaReady);
    return fault;
}
#endif

// Track 1 expansions that bind compact incoming buffers select this layout explicitly.
template <bool Publish>
__aicore__ __attribute__((noinline)) uint32_t compact_lane(const __gm__ FusedHc640Packet& p,
                                                          int lane, uint32_t epoch, uint32_t previous)
{
    if constexpr (Publish) {
        return push_lane<PushPayload::kMeta, WirePhase::kPublish>(p.metadata, p.rank, lane, epoch, previous);
    } else {
        const auto f = fragment(p.rank, lane);
        if (f.half) return 0;
        auto fault = push_fragment<PushPayload::kMeta, WirePhase::kAcquire>(p.metadata, p.rank, f.peer, 0, epoch, 0);
        fault |= push_fragment<PushPayload::kMeta, WirePhase::kAcquire>(p.metadata, p.rank, f.peer, 1, epoch, 0);
        if (fault) return fault;
        auto* m = addr<HcCompactMeta>(p.metadata.peer[p.rank].payload) + f.peer;
        for (int stream = 0; stream < kHcStreams; ++stream)
            wt_copy(addr<uint8_t>(p.next_parts) + hc_split_index(f.peer, stream) * kHcPadRows * kPartPitch,
                    reinterpret_cast<__gm__ uint8_t*>(&m->projection[stream][0][0]),
                    kStepRows, kPartBytes, kPartBytes, kPartPitch);
        // Each 16-byte source row is packed, the UB row is 32-byte aligned.
        auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(0));
        constexpr uint8_t load = static_cast<uint8_t>(pto::TLoadL2Hint::NotAllocKeep);
        pto_copy_gm_to_ubuf_align_v2(ub, reinterpret_cast<__gm__ uint8_t*>(&m->residual_squares[0][0]),
            0, kStepRows, kSquareBytes, 0, 0, false, load, kSquareBytes, 32);
        pto_copy_gm_to_ubuf_align_v2(ub + 32 * kStepRows, reinterpret_cast<__gm__ uint8_t*>(&m->collapse_squares[0][0]),
            0, kStepRows, kSquareBytes, 0, 0, false, load, kSquareBytes, 32);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        pto_copy_ubuf_to_gm_align_v2(addr<uint8_t>(p.next_residual_squares) + f.peer * kSquareBytes,
            ub, 0, kStepRows, kSquareBytes, 12, kSquarePitch, 32);
        pto_copy_ubuf_to_gm_align_v2(addr<uint8_t>(p.next_collapse_squares) + f.peer * kSquareBytes,
            ub + 32 * kStepRows, 0, kStepRows, kSquareBytes, 12, kSquarePitch, 32);
        pipe_barrier(PIPE_ALL);
        dsb(DSB_DDR);
    }
    return 0;
}

// The all-source row completion or fused done receipt is the acquire proof.
// Neither peer can overwrite this bank until these credits are published.
__aicore__ inline void credit_after_read(const __gm__ HcPushBank& bank, int rank, Fragment f, uint32_t epoch)
{
    auto* tag = addr<WireTag>(bank.peer[f.peer].retired) + 2 * rank + f.half;
    __builtin_cce_st_dev(epoch, &tag->epoch, 0);
}

#if defined(DSV41_HC_SPLIT_GM) && defined(DSV41_HC_TARGET_FP32)
#if defined(DSV41_HC_STREAM_CONSUMER)
constexpr int kRmsPeerParts = kHcRmsPartsPerPeer;
using PeerCollapse = pto::Tile<pto::TileType::Vec, float, kMetaRows, kShardedHcCols>;
using PeerPartials = pto::Tile<pto::TileType::Vec, float, kMetaRows, kRmsPeerParts>;

__tf__ __aicore__ void peer_fp32_partials(PeerCollapse::TileDType __in__ collapse,
                                          PeerPartials::TileDType __out__ partials)
{
    auto* input = (__ubuf__ float*)__cce_get_tile_ptr(collapse);
    auto* output = (__ubuf__ float*)__cce_get_tile_ptr(partials);
    __VEC_SCOPE__ {
        const auto all = pset_b32(PAT_ALL);
        const auto scalar = pset_b32(PAT_VL1);
        for (uint16_t row = 0; row < kMetaRows; ++row) {
            for (uint16_t part = 0; part < kRmsPeerParts; ++part) {
                const uint16_t col = row * kShardedHcCols + part / 4 * 320 + part % 4 * 64;
                RegTensor<float> value, sum;
                vlds(value, input, col, NORM);
                vmul(value, value, value, all, MODE_ZEROING);
                vbr(sum, 0.0f);
                vadd(sum, sum, value, all, MODE_ZEROING);
                if (part % 4 == 3) {
                    vlds(value, input, col + 64, NORM);
                    vmul(value, value, value, all, MODE_ZEROING);
                    vadd(sum, sum, value, all, MODE_ZEROING);
                }
                vcadd(sum, sum, all, MODE_ZEROING);
                vsts(sum, output, row * kRmsPeerParts + part, ONEPT_B32, scalar);
            }
        }
    }
}

// The self-receive owner forms the ordered partials once per source, so
// all destination ranks can consume bytes from the same calculation.
__aicore__ __attribute__((noinline)) uint32_t produce_peer_partials(
    const __gm__ FusedHc640Packet& p, int half, uint32_t epoch)
{
    using namespace pto;
    auto& scratch = *addr<HcSplitGmScratch>(p.scratch);
    if (!wait_stage(scratch.common.row_done + half * kMetaRows, kMetaRows, epoch)) return kTimeout;
    PeerCollapse collapse;
    PeerPartials partials;
    TASSIGN(collapse, 0);
    TASSIGN(partials, kMetaRows * kShardedHcCols * sizeof(float));
    using In = GlobalTensor<float, TileShape2D<float, kMetaRows, kShardedHcCols>,
                            BaseShape2D<float, kMetaRows, kShardedHcCols>>;
    In source(addr<float>(p.hc.collapse_fp32) + half * kMetaRows * kShardedHcCols);
    TLOAD(collapse, source);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    peer_fp32_partials(collapse.data(), partials.data());
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    using Out = GlobalTensor<float, TileShape2D<float, kMetaRows, kRmsPeerParts>,
                             BaseShape2D<float, kMetaRows, kRmsPeerParts>>;
    Out dest(&scratch.outgoing_partials[half * kMetaRows][0]);
    TSTORE(dest, partials);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    set_tag(scratch.outgoing_partials_ready[half], epoch);
    return 0;
}

__aicore__ __attribute__((noinline)) bool push_activation_with_partials(
    const __gm__ FusedHc640Packet& p, Fragment f, uint32_t epoch,
    __gm__ uint8_t* payload, __gm__ uint8_t* source)
{
    using namespace pto;
    const auto& stats = *addr<const HcFp32Bridge>(p.fp32_stats_bridge);
    auto& scratch = *addr<HcSplitGmScratch>(p.scratch);
    constexpr int shard_bytes = kShardedHcCols * sizeof(float);
    constexpr int hidden_bytes = kHiddenSize * sizeof(float);
    constexpr int part_bytes = kRmsPeerParts * sizeof(float);
    constexpr int pitch = kTpWorldSize * part_bytes;
    constexpr auto hint = static_cast<uint8_t>(TLoadL2Hint::NormalFirstVictim);
    constexpr uint8_t wt_share = 12;
    auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(0));
    auto* stats_ub = ub + kMetaRows * shard_bytes;
    pto_copy_gm_to_ubuf_align_v2(ub, source, 0, kMetaRows, shard_bytes, 0, 0, false, hint, shard_bytes, shard_bytes);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    pto_copy_ubuf_to_gm_align_v2(payload, ub, 0, kMetaRows, shard_bytes, wt_share, hidden_bytes, shard_bytes);
    // Enqueue the payload before waiting for the source-side reduction. Both
    // transfers are retired before the sender publishes the destination tag.
    if (!wait_tag(scratch.outgoing_partials_ready[f.half], epoch)) {
        pipe_barrier(PIPE_ALL);
        dsb(DSB_DDR);
        return false;
    }
    auto* local = reinterpret_cast<__gm__ uint8_t*>(&scratch.outgoing_partials[f.half * kMetaRows][0]);
    auto* remote = addr<uint8_t>(stats.peer[f.peer]) + f.half * kMetaRows * pitch + p.rank * part_bytes;
    pto_copy_gm_to_ubuf_align_v2(stats_ub, local, 0, kMetaRows, part_bytes, 0, 0, false, hint, part_bytes, part_bytes);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    pto_copy_ubuf_to_gm_align_v2(remote, stats_ub, 0, kMetaRows, part_bytes, wt_share, pitch, part_bytes);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    return true;
}
#endif

template <bool Publish>
__aicore__ __attribute__((noinline)) uint32_t target_fp32_fragment(const __gm__ FusedHc640Packet& p,
                                                                  Fragment f, uint32_t epoch, uint32_t previous)
{
    const auto& bridge = *addr<const HcFp32Bridge>(p.fp32_bridge);
    const auto& local = p.collapse.peer[p.rank];
    const auto& remote = p.collapse.peer[f.peer];
    const auto group = 2 * f.peer + f.half;
    const auto fault = kTimeout | (1u << f.peer);
    const bool collapse = p.hc.collapse_fp32 != 0;
    const int rows = kMetaRows * (collapse ? 1 : kHcStreams);
    constexpr int shard_bytes = kShardedHcCols * sizeof(float);
    constexpr int width_bytes = kHiddenSize * sizeof(float);
    const int row_offset = f.half * rows * width_bytes;
    if constexpr (Publish) {
        if (previous && !wait_tag(addr<WireTag>(local.retired)[group], previous)) return fault;
        const auto source = collapse ? p.hc.collapse_fp32 : p.hc.residual_out;
        auto* target = addr<uint8_t>(bridge.peer[f.peer]) + row_offset + p.rank * shard_bytes;
        auto* input = addr<uint8_t>(source) + f.half * rows * shard_bytes;
#if defined(DSV41_HC_STREAM_CONSUMER)
        if (p.consumer_partials) {
            if (!push_activation_with_partials(p, f, epoch, target, input)) return fault;
        } else
#endif
            wt_copy(target, input, rows, shard_bytes, shard_bytes, width_bytes);
        set_tag(addr<WireTag>(remote.ready)[2 * p.rank + f.half], epoch);
    } else {
        if (!wait_seen(addr<WireTag>(local.ready)[group], epoch)) return fault;
        auto* input = addr<uint8_t>(bridge.peer[p.rank]) + row_offset + f.peer * shard_bytes;
        for (int row = 0; row < rows; ++row) invalidate(input + row * width_bytes, shard_bytes);
#if defined(DSV41_HC_STREAM_CONSUMER)
        if (p.consumer_partials) {
            constexpr int part_bytes = kRmsPeerParts * sizeof(float);
            constexpr int pitch = kTpWorldSize * part_bytes;
            auto* stats = addr<uint8_t>(p.consumer_partials) + f.half * kMetaRows * pitch + f.peer * part_bytes;
            for (int row = 0; row < kMetaRows; ++row) invalidate(stats + row * pitch, part_bytes);
        }
#endif
        dsb(DSB_DDR);
#if defined(DSV41_HC_STREAM_CONSUMER)
        set_tag(addr<HcSplitGmScratch>(p.scratch)->precision_ready[f.half][f.peer], epoch);
#endif
    }
    return 0;
}

template <bool Publish>
__aicore__ inline uint32_t target_fp32_lane(const __gm__ FusedHc640Packet& p, int lane,
                                             uint32_t epoch, uint32_t previous)
{
    const auto f = fragment(p.rank, lane);
    auto fault = target_fp32_fragment<Publish>(p, f, epoch, previous);
    if (lane == kPushRemoteLanes)
        fault |= target_fp32_fragment<Publish>(p, {static_cast<int>(p.rank), 1}, epoch, previous);
    return fault;
}
#endif

#if defined(DSV41_HC_STREAM_CONSUMER)
__aicore__ __attribute__((noinline)) uint32_t push_scatter_tiles(
    const __gm__ FusedHc640Packet& p, Fragment f, uint32_t epoch, uint32_t previous, int lane)
{
    auto* producer = addr<HcProducerStripe>(p.producer_ready) + f.peer * kHcStripes;
    for (int stripe = 0; stripe < kHcStripes; ++stripe)
        if (!wait_seen(producer[stripe].ready, epoch)) return kTimeout | (1u << f.peer);
    dsb(DSB_DDR);
#if DSV41_PROFILE_MODE == 1
    if (f.peer != static_cast<int>(p.rank) || f.half == 0) {
        uint64_t latest = 0;
        for (int stripe = 0; stripe < kHcStripes; ++stripe) {
            const auto tick = static_cast<uint64_t>(__builtin_cce_ld_dev(&producer[stripe].ready_tick, 0));
            if (tick > latest) latest = tick;
        }
        auto& span = addr<HcSplitGmScratch>(p.scratch)->rs_span[lane];
        __builtin_cce_st_dev(latest, &span.ready_tick, 0);
    }
#endif
    return push_fragment<PushPayload::kScatter, WirePhase::kPublish>(p.scatter, p.rank, f.peer, f.half, epoch, previous);
}

__aicore__ __attribute__((noinline)) uint32_t publish_activation_ready(
    const __gm__ FusedHc640Packet& p, int half, uint32_t epoch)
{
    auto& scratch = *addr<HcSplitGmScratch>(p.scratch);
    for (int source = 0; source < kTpWorldSize; ++source)
        if (!wait_seen(scratch.precision_ready[half][source], epoch)) return kTimeout;
    dsb(DSB_DDR);
    set_tag(scratch.consumer_ready[half], epoch);
    return 0;
}
__aicore__ __attribute__((noinline)) uint32_t receive_activation(
    const __gm__ FusedHc640Packet& p, int part, uint32_t epoch)
{
    const auto f = sidecar_fragment(p.rank, part);
    if (p.consumer_partials && f.peer == static_cast<int>(p.rank)) {
        const auto status = produce_peer_partials(p, f.half, epoch);
        if (status) return status;
    }
    const auto status = target_fp32_fragment<false>(p, f, epoch, 0);
    if (status) return status;
    if (part == 0 || part == kPushRemoteLanes / 2)
        return publish_activation_ready(p, f.half, epoch);
    return 0;
}
#endif

template <bool Profile>
__aicore__ __attribute__((noinline)) uint32_t fused_vec(const __gm__ FusedHc640Packet& p,
                                                       int lane, uint32_t epoch, uint32_t previous,
                                                       __gm__ HcPhaseRecord* trace)
{
    auto& scratch = *addr<HcFusedScratch>(p.scratch);
    const auto f = fragment(p.rank, lane);
#if defined(DSV41_HC_STREAM_CONSUMER)
    if (!p.producer_ready) return kBadPacket;
    auto faults = push_scatter_tiles(p, f, epoch, previous, lane);
    if (!faults && lane == kPushRemoteLanes)
        faults = push_scatter_tiles(p, {static_cast<int>(p.rank), 1}, epoch, previous, lane);
#else
    auto faults = push_lane<PushPayload::kScatter, WirePhase::kPublish>(p.scatter, p.rank, lane, epoch, previous);
#endif
    if (faults) return faults;
#if defined(DSV41_HC_TILE_STREAMING) && DSV41_PROFILE_MODE == 1
    auto& span = addr<HcSplitGmScratch>(p.scratch)->rs_span[lane];
    __builtin_cce_st_dev(get_sys_cnt(), &span.sent_tick, 0);
#endif
    mark<Profile>(trace, kHcRsSent);
    const int rows = lane == kPushRemoteLanes ? kStepRows : kStepRows / 2;
    if (!wait_stage(scratch.row_done + f.half * (kStepRows / 2), rows, epoch)) return kTimeout;
    mark<Profile>(trace, kHcRowsReady);
    credit_after_read(p.scatter, p.rank, f, epoch);
    if (lane == kPushRemoteLanes) credit_after_read(p.scatter, p.rank, {static_cast<int>(p.rank), 1}, epoch);
#if !defined(DSV41_HC_SPLIT_GM)
    dsb(DSB_DDR);
#endif
#if defined(DSV41_HC_STREAM_CONSUMER) && DSV41_PROFILE_MODE == 1
    auto& ag = addr<HcSplitGmScratch>(p.scratch)->work_span[lane];
    __builtin_cce_st_dev(get_sys_cnt(), &ag.ready_tick, 0);
#endif
#if defined(DSV41_HC_SPLIT_GM) && defined(DSV41_HC_TARGET_FP32)
    faults = target_fp32_lane<true>(p, lane, epoch, previous);
#else
    faults = push_lane<PushPayload::kCollapse, WirePhase::kPublish>(p.collapse, p.rank, lane, epoch, previous);
#endif
    if (faults) return faults;
    mark<Profile>(trace, kHcCollapseSent);
#if defined(DSV41_HC_STREAM_CONSUMER)
#if DSV41_PROFILE_MODE == 1
    __builtin_cce_st_dev(get_sys_cnt(), &ag.sent_tick, 0);
    dsb(DSB_DDR);
#endif
    return 0;
#elif defined(DSV41_HC_SPLIT_GM)
#if defined(DSV41_HC_TARGET_FP32)
    faults = target_fp32_lane<false>(p, lane, epoch, 0);
#else
    faults = push_lane<PushPayload::kCollapse, WirePhase::kAcquire>(p.collapse, p.rank, lane, epoch, 0);
#endif
    if (faults) return faults;
    mark<Profile>(trace, kHcCollapseReady);
    auto* sidecar = addr<HcSplitGmScratch>(p.scratch)->sidecar_done;
    faults = wait_finished(sidecar[lane], epoch, false);
    if (lane == kPushRemoteLanes) faults |= wait_finished(sidecar[kPushLanes], epoch, false);
    return faults;
#else
    if (!wait_stage(scratch.project_done, kHcStreams, epoch)) return kTimeout;
    mark<Profile>(trace, kHcProjectOut);
#if defined(DSV41_HC_DIRECT_ONLY)
    constexpr bool direct = true;  // valid_fused already requires assembled metadata.
#else
    const bool direct = p.metadata_layout == HcMetadataLayout::kAssembledDirect;
#endif
    faults = direct ? metadata_lane<true>(p, lane, epoch, previous)
                    : compact_lane<true>(p, lane, epoch, previous);
    if (faults) return faults;
    mark<Profile>(trace, kHcMetaSent);
    faults = push_lane<PushPayload::kCollapse, WirePhase::kAcquire>(p.collapse, p.rank, lane, epoch, 0);
    if (faults) return faults;

    mark<Profile>(trace, kHcCollapseReady);
    faults = direct ? metadata_lane<false>(p, lane, epoch, 0)
                    : compact_lane<false>(p, lane, epoch, 0);
    mark<Profile>(trace, kHcMetaReady);
    if (faults) return faults;
    return 0;
#endif
}
#endif
}  // namespace

__aicore__ uint32_t run_collective_hop(uint64_t packet, int cluster, int role, uint32_t transport_id)
{
    if (!packet || !lane_valid(cluster, role)) return hccs::kBadPacket;
    if (transport_id != static_cast<uint32_t>(CommTransport::kHccsPush) &&
        transport_id != static_cast<uint32_t>(CommTransport::kHccsStripedPull))
        return hccs::kBadTransport;
#if defined(__DAV_VEC__)
    if (!role) return hccs::kBadPacket;
    const int lane = cluster * kAivPerCluster + role - 1;
    if (transport_id == static_cast<uint32_t>(CommTransport::kHccsStripedPull)) {
        const auto& p = *hccs::addr<const HccsPull64Packet>(packet);
        if (p.rank >= kTpWorldSize || !hccs::valid_epoch(p.epoch, p.previous_bank_epoch))
            return hccs::kBadPacket;
        return hccs::pull_standalone(p, lane);
    }
    if (lane >= kPushLanes) return 0;
    const auto& p = *hccs::addr<const HccsPush14Packet>(packet);
    if (p.rank >= kTpWorldSize || !hccs::valid_epoch(p.epoch, p.previous_bank_epoch))
        return hccs::kBadPacket;
    switch (p.kind) {
    case PushPayload::kScatter: return hccs::push_standalone<PushPayload::kScatter>(p, lane);
    case PushPayload::kCollapse: return hccs::push_standalone<PushPayload::kCollapse>(p, lane);
    case PushPayload::kMeta: return hccs::push_standalone<PushPayload::kMeta>(p, lane);
    }
    return hccs::kBadPacket;
#else
    return 0;
#endif
}

__aicore__ void run_hc_sharded_640(uint64_t hc_pkt, int cluster, int role)
{
    if (hc_pkt && lane_valid(cluster, role)) run_hc_tile(hc_pkt, cluster, role);
}

#if !defined(DSV41_HC_NO_COUNTERS)
#include "hc_notify_950.hpp"
#endif

template <bool Profile>
__aicore__ uint32_t fused(uint64_t packet, uint32_t epoch, uint32_t previous, int cluster, int role,
                         __gm__ HcPhaseRecord* trace)
{
    mark<Profile>(trace, kHcEnter);
    using namespace hccs;
    if (!packet || !valid_epoch(epoch, previous) || !lane_valid(cluster, role)) return kBadPacket;
    const auto& p = *addr<const FusedHc640Packet>(packet);
    if (!valid_fused(p)) return kBadPacket;
#if !defined(DSV41_HC_NO_COUNTERS)
    if (p.metadata_layout == HcMetadataLayout::kAssembledNotify) return fused_notify<Profile>(p, epoch, previous, cluster, role, trace);
#endif
#if defined(DSV41_HC_COUNTER_ONLY)
    return kBadPacket;
#else
    auto& scratch = *addr<HcFusedScratch>(p.scratch);
#if defined(__DAV_VEC__)
    if (!role) return kBadPacket;
#if defined(DSV41_HC_TILE_STREAMING)
    const int lane = hc_streaming_lane(cluster, role);
#else
    const int lane = cluster * kAivPerCluster + role - 1;
#endif
    uint32_t aggregate = 0;
    if (lane < kPushLanes) {
        const auto faults = fused_vec<Profile>(p, lane, epoch, previous, trace);
#if defined(DSV41_HC_STREAM_CONSUMER)
        return faults;
#else
        if (lane % kHcJoinWidth == 0) {
            aggregate = faults;
            for (int offset = 1; offset < kHcJoinWidth; ++offset)
                aggregate |= wait_finished(scratch.lane_done[lane + offset], epoch, false);
            dsb(DSB_DDR);
            finish(scratch.group_done[lane / kHcJoinWidth], epoch, aggregate);
        } else {
            finish(scratch.lane_done[lane], epoch, faults);
        }
#endif
    }
    if (lane >= kHcPostFirst && lane < kHcPostFirst + kHcPostLanes) {
        const auto post_fault = post_owned<Profile>(p, lane - kHcPostFirst, epoch, trace);
        if (post_fault) return post_fault;
    }
#if defined(DSV41_HC_STREAM_CONSUMER)
    if (lane >= kHcSidecarFirst)
        return receive_activation(p, lane - kHcSidecarFirst, epoch);
#elif defined(DSV41_HC_SPLIT_GM)
    if (lane >= kHcSidecarFirst) {
        const int part = lane - kHcSidecarFirst;
        auto& sidecar = addr<HcSplitGmScratch>(p.scratch)->sidecar_done[part];
        const auto fault = split_sidecar<Profile>(p, part, epoch, previous, trace);
        finish(sidecar, epoch, fault);
#if defined(DSV41_HC_STREAM_CONSUMER)
        return fault;
#endif
    }
#endif
    mark<Profile>(trace, kHcLocalDone);
#if !defined(DSV41_HC_STREAM_CONSUMER)
    if (!lane) {
        for (int i = 1; i < kHcJoinGroups; ++i)
            aggregate |= wait_finished(scratch.group_done[i], epoch, false);
        dsb(DSB_DDR);
        finish(scratch.done, epoch, aggregate);
        mark<Profile>(trace, kHcFusedDone);
        return aggregate;
    }
#endif
#elif defined(__DAV_CUBE__)
    if (role != 0) return kBadPacket;
#if !defined(DSV41_HC_STREAM_CONSUMER)
    if (cluster >= kHcProjectionAic) {
        const auto stream = cluster - kHcProjectionAic;
        if (!wait_stage(scratch.row_done, kStepRows, epoch)) return kTimeout;
        mark<Profile>(trace, kHcProjectInput);
        hc_detail::project_split<kHcStreams * kShardedHcCols, kHcStreams * kShardedHcCols, kHcCoeffs>(
            addr<float>(p.hc.residual_out) + stream * kShardedHcCols,
            addr<float>(p.hc.weight_fn) + stream * kShardedHcCols,
            addr<float>(p.hc.projection) + stream * kStepRows * kHcCoeffs);
        dsb(DSB_DDR);
        set_tag(scratch.project_done[stream], epoch);
        mark<Profile>(trace, kHcProjectOut);
    }
#endif
#endif
#if defined(DSV41_HC_STREAM_CONSUMER)
    return 0;
#else
    const uint32_t result = wait_finished(scratch.done, epoch);
    mark<Profile>(trace, kHcFusedDone);
    return result;
#endif
#endif
}

#if defined(DSV41_HC_STREAM_CONSUMER)
__aicore__ uint32_t run_hc640_producer_lanes(uint64_t packet, uint32_t epoch, uint32_t previous, int cluster, int role)
#else
__aicore__ uint32_t run_fused_hc640(uint64_t packet, uint32_t epoch, uint32_t previous, int cluster, int role)
#endif
{
    return fused<false>(packet, epoch, previous, cluster, role, nullptr);
}

#ifdef HC_ENABLE_PHASE_PROFILE
__aicore__ uint32_t run_fused_hc640_profiled(uint64_t packet, uint32_t epoch, uint32_t previous,
                                            int cluster, int role, uint64_t trace)
{
    return fused<true>(packet, epoch, previous, cluster, role, hccs::addr<HcPhaseRecord>(trace));
}
#endif

#if defined(DSV41_HC_STREAM_CONSUMER)
__aicore__ void run_hc640_projection(uint64_t packet, uint32_t epoch, int cluster)
{
#if defined(__DAV_CUBE__)
    if (cluster < kHcProjectionAic) return;
    const auto& p = *addr<const FusedHc640Packet>(packet);
    auto& scratch = *addr<HcSplitGmScratch>(p.scratch);
    const int stream = cluster - kHcProjectionAic;
    if (!wait_stage(scratch.common.row_done, kStepRows, epoch)) {
        set_tag(scratch.stream_failure, epoch);
        return;
    }
    hc_detail::project_split<kHcStreams * kShardedHcCols, kHcStreams * kShardedHcCols, kHcCoeffs>(
        addr<float>(p.hc.residual_out) + stream * kShardedHcCols,
        addr<float>(p.hc.weight_fn) + stream * kShardedHcCols,
        addr<float>(p.hc.projection) + stream * kStepRows * kHcCoeffs);
    dsb(DSB_DDR);
    set_tag(scratch.common.project_done[stream], epoch);
#endif
}

__aicore__ void run_hc640_sidecar_lanes(uint64_t packet, uint32_t epoch, uint32_t previous, int cluster, int role)
{
#if defined(__DAV_VEC__)
    const int lane = hc_streaming_lane(cluster, role);
    if (lane < kHcSidecarFirst) return;
    const auto& p = *addr<const FusedHc640Packet>(packet);
    auto& scratch = *addr<HcSplitGmScratch>(p.scratch);
    const int part = lane - kHcSidecarFirst;
    const auto error = split_sidecar<false>(p, part, epoch, previous, nullptr);
    finish(scratch.sidecar_done[part], epoch, error);
    if (part != 0) return;
    uint32_t failed = error;
    for (int other = 1; other < kHcSidecarLanes; ++other)
        failed |= wait_finished(scratch.sidecar_done[other], epoch, false);
    dsb(DSB_DDR);
    if (failed) set_tag(scratch.stream_failure, epoch);
    else set_tag(scratch.sidecars_ready, epoch);
#endif
}
#endif

__aicore__ uint32_t retire_fused_hc640(uint64_t packet, uint32_t epoch, int cluster, int role, HcRetire what)
{
#if defined(__DAV_VEC__)
    using namespace hccs;
    if (!packet || !epoch || !lane_valid(cluster, role) || !role) return kBadPacket;
#if defined(DSV41_HC_TILE_STREAMING)
    const int lane = hc_streaming_lane(cluster, role);
#else
    const int lane = cluster * kAivPerCluster + role - 1;
#endif
    const auto& p = *addr<const FusedHc640Packet>(packet);
    if (p.rank >= kTpWorldSize || !p.scratch) return kBadPacket;
#if defined(DSV41_HC_NO_COUNTERS)
#if defined(DSV41_HC_SPLIT_GM)
    if (p.metadata_layout != HcMetadataLayout::kAssembledSplitGm) return kBadPacket;
#else
    if (p.metadata_layout != HcMetadataLayout::kAssembledDirect) return kBadPacket;
#endif
    if (lane >= kPushLanes) return 0;
    constexpr bool notify = false;
#if defined(DSV41_HC_STREAM_CONSUMER)
    // The sole local closing join follows all consumer reads. Its separate
    // failure epoch is authoritative for v7; there is no rank-done fan-in.
    const auto failed = __builtin_cce_ld_dev(&addr<HcSplitGmScratch>(p.scratch)->stream_failure.epoch, 0);
    const auto faults = failed == epoch ? kBadPacket : 0u;
#elif defined(DSV41_HC_SPLIT_GM)
    // Successful run_fused already acquired this epoch, and retirement is
    // called after all consumers have finished. Recheck the epoch as control.
    const auto done = static_cast<uint64_t>(__builtin_cce_ld_dev(
        &addr<HcFusedScratch>(p.scratch)->done.generation_fault, 0));
    const auto faults = (done >> 32) == epoch ? static_cast<uint32_t>(done) : kBadPacket;
#else
    const auto faults = wait_finished(addr<HcFusedScratch>(p.scratch)->done, epoch);
#endif
    const auto f = fragment(p.rank, lane);
#else
    const bool notify = p.metadata_layout == HcMetadataLayout::kAssembledNotify;
    if (lane >= (notify ? kNotifyWireLanes : kPushLanes)) return 0;
    const auto faults = notify ? notify_retire(p, epoch) :
        wait_finished(addr<HcFusedScratch>(p.scratch)->done, epoch);
    const auto f = notify ? notify_fragment(p.rank, lane) : fragment(p.rank, lane);
#endif
    if (faults) return faults;
    const bool activation = what != HcRetire::kSidecar;
    const bool sidecar = what != HcRetire::kActivation;
    if (activation) credit_after_read(p.collapse, p.rank, f, epoch);
    if (sidecar) credit_after_read(p.metadata, p.rank, f, epoch);
    if (!notify && lane == kPushRemoteLanes) {
        const Fragment self{static_cast<int>(p.rank), 1};
        if (activation) credit_after_read(p.collapse, p.rank, self, epoch);
        if (sidecar) credit_after_read(p.metadata, p.rank, self, epoch);
    }
    dsb(DSB_DDR);
    return 0;
#else
    return 0;
#endif
}
}  // namespace dsv41_k7::comm
#endif
