#pragma once

#include "comm/hccs_950.hpp"
#include "target_stage_bindings.hpp"

#ifdef DSV41_TARGET_ROUTE_C
#include "target_route_c.hpp"
#endif

namespace dsv41_k7::runtime {
namespace {
using comm::hccs::addr;
using comm::hccs::set_tag;

constexpr int kRowPair = 2;
constexpr int kColumns = 320;
constexpr int kHcPanelCols = comm::kHcStripe;
constexpr int kColumnBlocks = kHiddenSize / kColumns;
static_assert(kColumnBlocks * kOneHopRowPairs == kNumClusters * kAivPerCluster);
static_assert(kColumns == 2 * kHcPanelCols);
static_assert(kOneHopConsumersPerGroup == 2 * kOneHopRowPairs);

__aicore__ inline bool failed(__gm__ TargetOneHopWindow& local, uint32_t epoch)
{
    return static_cast<uint32_t>(__builtin_cce_ld_dev(&local.failure.epoch, 0)) == epoch;
}

__aicore__ __attribute__((noinline)) bool onehop_wait(__gm__ comm::WireTag& tag,
                                                      __gm__ TargetOneHopWindow& local,
                                                      uint32_t wanted, uint32_t epoch)
{
    for (uint32_t i = 0; i < 8000000; ++i) {
        const auto seen = static_cast<uint32_t>(__builtin_cce_ld_dev(&tag.epoch, 0));
        if (seen == wanted) return true;
        if (seen > wanted || (!(i & 127u) && failed(local, epoch))) break;
    }
    return false;
}

__aicore__ inline __gm__ TargetOneHopWindow& local_window(const __gm__ TargetOneHop& packet)
{
    return *addr<TargetOneHopWindow>(packet.peers[packet.rank]);
}

#if defined(__DAV_CUBE__) && !defined(DSV41_TARGET_HC80)
__aicore__ __attribute__((noinline)) bool open_pull_group(const __gm__ TargetOneHop& packet,
    __gm__ TargetOneHopWindow& local, int group, uint32_t epoch)
{
    auto* producer = addr<comm::HcProducerStripe>(packet.producer_ready) + group * comm::kHcStripes;
    for (int part = 0; part < comm::kHcStripes; ++part)
        if (!onehop_wait(producer[part].ready, local, epoch, epoch)) return false;
    dsb(DSB_DDR);
    for (int target = 0; target < kTpWorldSize; ++target) {
        auto& ready = addr<TargetOneHopWindow>(packet.peers[target])->ready[group][packet.rank];
        __builtin_cce_st_dev(epoch, &ready.epoch, 0);
    }
    dsb(DSB_DDR);
    for (int peer = 0; peer < kTpWorldSize; ++peer)
        if (!onehop_wait(local.ready[group][peer], local, epoch, epoch)) return false;
    dsb(DSB_DDR);
    set_tag(local.group_ready[group], epoch);
    return true;
}

__aicore__ __attribute__((noinline)) void close_pull_group(const __gm__ TargetOneHop& packet,
    __gm__ TargetOneHopWindow& local, int group, uint32_t epoch, uint16_t layer, bool ffn, TargetTrace& trace)
{
    for (int member = 0; member < kOneHopConsumersPerGroup; ++member) {
        if (!onehop_wait(local.read_done[group * kOneHopConsumersPerGroup + member], local, epoch, epoch)) {
            set_tag(local.failure, epoch);
            return;
        }
    }
    // The readers' receipts follow completed MTE2. Only this bank's next
    // producer acquires these credits, four boundaries after this release.
    const auto start = trace.begin();
    dsb(DSB_DDR);
    for (int source = 0; source < kTpWorldSize; ++source) {
        auto& credit = addr<TargetOneHopWindow>(packet.peers[source])->credits[group][packet.rank];
        __builtin_cce_st_dev(epoch, &credit.epoch, 0);
    }
    dsb(DSB_DDR);
    trace.end(start, kStageHcOneHopLease, layer, ffn);
}

#endif

#ifdef DSV41_TARGET_HC80
constexpr int Hc80Publisher = 3;
constexpr int Hc80ProducerLocal = 10;
#ifdef DSV41_TARGET_HC_ASYNC
// The same AIV FFTS bit has disjoint lifetimes: H0 norm ends before
// the MoE plan, and H1 producer-ready is drained before H1 post.
constexpr int HcAsyncAivReady = 10;
constexpr int HcAsyncNormLocal = 6;
#ifdef DSV41_T8_WAVE2
// FFTS numbers are per core type. Gate uses AIV #9 between the
// peer gate and #10. Cube #9 remains the independent Shared quorum.
constexpr int GateBfAll = 9;
constexpr int GateBfLocal = 7;
static_assert(GateBfAll != HcAsyncAivReady && GateBfLocal != HcAsyncNormLocal);
#endif
#endif
static_assert(Hc80ProducerLocal != pto::SYNC_AIC_FLAG && Hc80ProducerLocal != pto::SYNC_AIV_FLAG);
static_assert(pto::SYNC_AIV_ONLY_ALL == 14);

__aicore__ inline __gm__ TargetHc80Ring& hc80_ring(const __gm__ TargetOneHop& packet, unsigned rank)
{
    return *addr<TargetHc80Ring>(packet.ring[rank]);
}

__aicore__ inline uint64_t hc80_read(__gm__ TargetHc80Tag& tag)
{
    return __builtin_cce_ld_dev(&tag.seq, 0);
}

__aicore__ inline void hc80_write(__gm__ TargetHc80Tag& tag, uint64_t seq)
{
    __builtin_cce_st_dev(seq, &tag.seq, 0);
    dsb(DSB_DDR);
}

__aicore__ __attribute__((noinline)) bool hc80_wait(__gm__ TargetHc80Tag& tag,
    __gm__ TargetHc80Tag& fault, uint64_t seq)
{
    const uint64_t step = seq & ~uint64_t{255};
    for (unsigned attempt = 0; attempt < 8000000; ++attempt) {
        if (hc80_read(tag) >= seq) return true;
        if (!(attempt & 127u) && hc80_read(fault) >= step) return false;
    }
    return false;
}

#ifdef __DAV_VEC__
#ifdef DSV41_T8_WAVE2
using Work = dsv41::mesh_ub::FusedPanelWork<kColumns, kRowPair, true, true, 0, 0, true>;
static_assert(Work::RemoteRowBytes == 8 * kColumns * sizeof(uint16_t));
static_assert(Hc80Publisher * kAivPerCluster + 1 == kTpWorldSize - 1);

__aicore__ inline int first_source(unsigned rank, unsigned lane)
{
    return rank ^ (lane < kTpWorldSize - 1 ? lane + 1 : 0u);
}

__aicore__ inline void pull_stripe(const __gm__ TargetOneHop& packet, int peer,
                                   uint32_t base, int layer, bool ffn, unsigned lane)
{
    const int row = lane % kOneHopRowPairs * kRowPair;
    const int col = lane / kOneHopRowPairs * kColumns;
    constexpr int bytes = kColumns * sizeof(uint16_t);
    constexpr auto hint = static_cast<uint8_t>(pto::TLoadL2Hint::NotAllocKeep);
    auto* src = addr<uint16_t>(target_hc80_wire(packet.ring[peer], base, layer, ffn))
                + row*kHiddenSize + col;
    auto* dst = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(Work::RemoteOff + peer*bytes));
    pto_copy_gm_to_ubuf_align_v2(dst, src, 0, kRowPair, bytes, 0, 0, false, hint,
                                kHiddenSize*sizeof(uint16_t), Work::RemoteRowBytes);
}
#endif

__aicore__ inline bool hc80_peer_gate(const __gm__ TargetOneHop& packet,
    __gm__ TargetOneHopWindow& local, unsigned lane, uint32_t epoch,
    uint32_t base, uint16_t layer, bool ffn, TargetTrace& trace)
{
    const auto start = trace.begin();
    const auto seq = target_hc80_seq(base, layer, ffn);
#ifdef DSV41_T8_WAVE2
    const int peer_id = first_source(packet.rank, lane);
    bool source_ok = true;
#endif
    if (lane < kTpWorldSize - 1) {
        auto& peer = hc80_ring(packet, packet.rank ^ (lane + 1));
        if (!hc80_wait(peer.ready, peer.fault, seq)) {
            auto& own = hc80_ring(packet, packet.rank);
            hc80_write(own.fault, seq);
            set_tag(local.failure, epoch);
#ifdef DSV41_T8_WAVE2
            source_ok = false;
#endif
        }
    } else if (
#ifdef DSV41_TARGET_HC_ASYNC
               !ffn &&
#endif
               lane == Hc80Publisher * kAivPerCluster + 1) {
        // The local stripe has the same producer completion proof as every
        // remote stripe. C3 sends this event after the 32-Cube rendezvous.
        wait_intra_block(PIPE_S, Hc80ProducerLocal);
    }
    ffts_cross_core_sync(PIPE_V, pto::getFFTSMsg(0x0, pto::SYNC_AIV_ONLY_ALL));
#ifdef DSV41_T8_WAVE2
    // Ready for the observed rank is enough to issue the first DMA.
    // Non-observers consume local completion on MTE2 while the other
    // observers may still be waiting for remote Ready. Lane 7 already
    // consumed its own local ticket before sending the cohort event.
    const auto issue = trace.begin();
    if (lane >= kTpWorldSize) {
        if (ffn) wait_flag_dev(PIPE_MTE2, HcAsyncAivReady);
        else wait_intra_block(PIPE_MTE2, Hc80ProducerLocal);
    }
    // The observer read Ready via LD_DEV. Acquire DDR before the
    // first remote MTE2, which now precedes the common #14 wait.
    if (lane < kTpWorldSize - 1) dsb(DSB_DDR);
    if (source_ok) pull_stripe(packet, peer_id, base, layer, ffn, lane);
    trace.end(issue, kStageT8SlotA, layer, (ffn ? 128 : 0) | peer_id);
#endif
    wait_flag_dev(PIPE_S, pto::SYNC_AIV_ONLY_ALL);
#ifdef DSV41_TARGET_HC_ASYNC
#ifdef DSV41_T8_WAVE2
    if (ffn && lane < kTpWorldSize - 1)
#else
    if (ffn && lane != Hc80Publisher * kAivPerCluster + 1)
#endif
        wait_flag_dev(PIPE_S, HcAsyncAivReady);
#endif
    dsb(DSB_DDR);
    trace.end(start, kStageHcInputWait, layer, ffn);
    const bool ok = !failed(local, epoch);
#ifdef DSV41_T8_WAVE2
    if (!ok) pipe_barrier(PIPE_ALL);
#endif
    return ok;
}

#ifdef DSV41_TARGET_HC_ASYNC
__aicore__ inline void publish_w2(const __gm__ TargetOneHop& packet, __gm__ TargetOneHopWindow& local,
    uint32_t base, uint32_t epoch, int layer, int lane, TargetTrace& trace)
{
    const auto start = trace.begin();
    // Vec0 returns from restore_local after MTE3->S and DDR. Vec1 does
    // not write the wire and contributes its arrival from the same boundary.
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, HcAsyncAivReady));
    if (lane == Hc80Publisher * kAivPerCluster + 1) {
        const auto publish = trace.begin();
        wait_flag_dev(PIPE_S, HcAsyncAivReady);
        auto& own = hc80_ring(packet, packet.rank);
        const auto seq = target_hc80_seq(base, layer, true);
        if (failed(local, epoch)) hc80_write(own.fault, seq);
        else hc80_write(own.ready, seq);
        trace.end(publish, kStageHcRsPublish, layer, true);
    }
    trace.end(start, kStageHcAsyncEvent, layer, 2);
}

__aicore__ inline void release_h0_input(int lane, int layer, TargetTrace& trace)
{
    const auto start = trace.begin();
    dsv41::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, HcAsyncAivReady));
    wait_flag_dev(PIPE_S, HcAsyncAivReady);
    if ((lane & 1) == 0) set_intra_block(PIPE_S, HcAsyncNormLocal);
    trace.end(start, kStageHcAsyncEvent, layer, 0);
}
#endif
#endif
#endif

// The existing MIX rendezvous. The AIV's only outstanding GM writes here
// are MTE3 stores. Drain and release them once, then signal on PIPE_S.
__aicore__ inline void join_onehop()
{
#ifdef __DAV_VEC__
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    dsb(DSB_DDR);
    set_intra_block(PIPE_S, pto::SYNC_AIV_FLAG);
    wait_intra_block(PIPE_S, pto::SYNC_AIC_AIV_FLAG);
#elif defined(__DAV_CUBE__)
    wait_intra_block(PIPE_S, pto::SYNC_AIV_FLAG);
    wait_intra_block(PIPE_S, pto::SYNC_AIV_FLAG + pto::SYNC_FLAG_ID_MAX);
    ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, pto::SYNC_AIC_FLAG));
    wait_flag_dev(PIPE_S, pto::SYNC_AIC_FLAG);
    set_intra_block(PIPE_S, pto::SYNC_AIC_AIV_FLAG);
    set_intra_block(PIPE_S, pto::SYNC_AIC_AIV_FLAG + pto::SYNC_FLAG_ID_MAX);
#endif
}

#ifdef DSV41_TARGET_HC80
// A fast AIV can send the successor's Mix arrival before its local Cube
// consumes the preceding H1 arrival. Reserve an independent local bit.
constexpr int Hc80H1Local = 5;
static_assert(Hc80H1Local != pto::SYNC_AIV_FLAG && Hc80H1Local != Hc80ProducerLocal);
__aicore__ inline void join_hc80_h1()
{
#ifdef __DAV_VEC__
    // Rank-local consumers of the next collapse need all 64 completed GM
    // stripes. The Cube has only local L1 work until the next layer's Mix.
    dsv41::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
    set_intra_block(PIPE_S, Hc80H1Local);
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, pto::SYNC_AIV_ONLY_ALL));
    wait_flag_dev(PIPE_S, pto::SYNC_AIV_ONLY_ALL);
#elif defined(__DAV_CUBE__)
    wait_intra_block(PIPE_S, Hc80H1Local);
    wait_intra_block(PIPE_S, Hc80H1Local + pto::SYNC_FLAG_ID_MAX);
#endif
}
#endif

#ifdef DSV41_TARGET_H0_PROJECT_AHEAD
constexpr int H0ResidualAll = 9;
constexpr int H0ResidualLocal = 6;
static_assert(H0ResidualAll != pto::SYNC_AIV_ONLY_ALL && H0ResidualAll > 3);
static_assert(H0ResidualLocal != Hc80H1Local && H0ResidualLocal != Hc80ProducerLocal);

#ifdef __DAV_VEC__
__aicore__ inline void h0_release_projection(int lane, int layer, TargetTrace& trace)
{
    // The MTE3-to-S fence covers both the partials and the FP32 residual
    // for this lane. The odd lane can continue RMS and drain later.
    const auto start = trace.begin();
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, H0ResidualAll));
    if (lane % kAivPerCluster == 0) {
        wait_flag_dev(PIPE_S, H0ResidualAll);
        set_intra_block(PIPE_S, H0ResidualLocal);
    }
    trace.end(start, kStageH0ResidualRelease, layer);
}
#endif
#endif

#if defined(__DAV_VEC__)
// AIV events 0..3 belong to the four H0 row pairs. All 64 AIVs
// arrive on every event; unrelated pairs pre-arrive before issuing pulls.
constexpr int kFirstRmsFlag = 0;
static_assert(kFirstRmsFlag + kOneHopRowPairs <= mk1::ObGroupFlag);

__aicore__ inline void pre_arrive_rms(int own_pair)
{
#pragma unroll
    for (int pair = 0; pair < kOneHopRowPairs; ++pair)
        if (pair != own_pair)
            ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, kFirstRmsFlag + pair));
}

__aicore__ inline void arrive_rms(int own_pair)
{
#pragma unroll
    for (int pair = 0; pair < kOneHopRowPairs; ++pair)
        if (pair == own_pair)
            ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, kFirstRmsFlag + pair));
}

__aicore__ inline void wait_rms(int own_pair)
{
#pragma unroll
    for (int pair = 0; pair < kOneHopRowPairs; ++pair)
        if (pair == own_pair) wait_flag_dev(PIPE_S, kFirstRmsFlag + pair);
}

__aicore__ inline void retire_other_rms(int own_pair)
{
#pragma unroll
    for (int pair = 0; pair < kOneHopRowPairs; ++pair)
        if (pair != own_pair) wait_flag_dev(PIPE_S, kFirstRmsFlag + pair);
}

static_assert(kColumnBlocks * 4 == dsv41::mesh_prenorm::resident::ArrivalSlots);
#ifndef DSV41_T8_WAVE2
using Work = dsv41::mesh_ub::FusedPanelWork<kColumns, kRowPair, true, true, 0, 0, true>;
#endif

#ifdef DSV41_TARGET_HC_ASYNC
using CarryPanel = dsv41::mesh_prenorm::resident::Rows<float, kRowPair, kColumns>;
static_assert(Work::End <= 64 * 1024 && Work::Contracted + 2 * kColumns * sizeof(float) <= Work::Partials);
static_assert(kFirstRmsFlag == mk1_stage_rms::CarryZFirst);

__aicore__ inline void pre_arrive_statistics(int lane)
{
    const int reducer_pair = lane % 2 == 0 && lane / 2 < kStepRows ? lane / 2 / kRowPair : -1;
#pragma unroll
    for (int pair = 0; pair < kOneHopRowPairs; ++pair)
        if (pair != reducer_pair)
            ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, mk1_stage_rms::CarryStatsFirst + pair));
}

__tf__ __aicore__ void collapse_h1_panel(Work::ResRow::TileDType __in__ residual,
    dsv41::comm::PostCoeff::TileDType __in__ pre, CarryPanel::TileDType __out__ output, uint16_t row)
{
    auto* x = (__ubuf__ float*)__cce_get_tile_ptr(residual);
    auto* mix = (__ubuf__ float*)__cce_get_tile_ptr(pre);
    auto* z = (__ubuf__ float*)__cce_get_tile_ptr(output) + row * kColumns;
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        const auto full = pset_b32(PAT_ALL);
        RegTensor<float> m0, m1, m2, m3;
        vlds(m0, mix, 0, BRC_B32);
        vlds(m1, mix, 1, BRC_B32);
        vlds(m2, mix, 2, BRC_B32);
        vlds(m3, mix, 3, BRC_B32);
        for (uint16_t col = 0; col < kColumns; col += 64) {
            RegTensor<float> a, b, c, d;
            vlds(a, x, col, NORM);
            vlds(b, x, kColumns + col, NORM);
            vlds(c, x, 2 * kColumns + col, NORM);
            vlds(d, x, 3 * kColumns + col, NORM);
            vmul(a, a, m0, full, MODE_ZEROING);
            vmul(b, b, m1, full, MODE_ZEROING);
            vmul(c, c, m2, full, MODE_ZEROING);
            vmul(d, d, m3, full, MODE_ZEROING);
            vadd(a, a, b, full, MODE_ZEROING);
            vadd(c, c, d, full, MODE_ZEROING);
            vadd(a, a, c, full, MODE_ZEROING);
            vsts(a, z, col, NORM_B32, full);
        }
    }
}

__aicore__ __attribute__((noinline)) void publish_carry(
    const Work& work, __gm__ float* z, int pair, int layer, TargetTrace& trace)
{
    const auto start = trace.begin();
    CarryPanel tile(kRowPair);
    TASSIGN(tile, Work::Contracted);
    for (int row = 0; row < kRowPair; ++row) {
        Work::ResRow residual;
        dsv41::comm::PostCoeff pre;
        TASSIGN(residual, Work::Result + row * Work::ResRowBytes);
        TASSIGN(pre, Work::PreOff + row * 32);
        collapse_h1_panel(residual.data(), pre.data(), tile.data(), row);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    Work::ResAllGM target(z + work.first * kHiddenSize + work.column,
                         {kRowPair, kColumns}, {kRowPair, kHiddenSize});
    TSTORE(target, tile);
    dsv41::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
    trace.end(start, kStageHcAsyncCarry, layer, 0);
    arrive_rms(pair);
}
#endif

// Pack the two canonical stream-major 160-column panels from the live post
// result. The old residual_squares<160> VMULA/VCADD chain is kept verbatim.
__tf__ __aicore__ void pack_hc_panel(Work::ResRow::TileDType __in__ residual,
    dsv41::comm::Residual<kHcPanelCols>::TileDType __out__ packed, int part)
{
    auto* in = (__ubuf__ float*)__cce_get_tile_ptr(residual);
    auto* out = (__ubuf__ float*)__cce_get_tile_ptr(packed);
    __VEC_SCOPE__ {
        mem_bar(VST_VLD);
        const auto full = pset_b32(PAT_ALL);
        const auto half = pset_b32(PAT_VL32);
        for (uint16_t stream = 0; stream < comm::kHcStreams; ++stream) {
            const int from = stream * kColumns + part * kHcPanelCols;
            const int to = stream * kHcPanelCols;
            RegTensor<float> x;
            vlds(x, in, from, NORM);
            vsts(x, out, to, NORM_B32, full);
            vlds(x, in, from + 64, NORM);
            vsts(x, out, to + 64, NORM_B32, full);
            vlds(x, in, from + 128, NORM);
            vsts(x, out, to + 128, NORM_B32, half);
        }
    }
}

__aicore__ __attribute__((noinline)) void store_hc_panels(const Work& work, __gm__ float* squares)
{
    using namespace pto;
    constexpr int packed_bytes = comm::kHcStreams * kHcPanelCols * sizeof(float);
    dsv41::comm::Residual<kHcPanelCols> packed;
    for (int row = 0; row < kRowPair; ++row) {
        Work::ResRow result;
        TASSIGN(result, Work::Result + row * Work::ResRowBytes);
        for (int part = 0; part < 2; ++part) {
            Work::Partial partial;
            // The BF16 inbox has no remaining readers after post.
            TASSIGN(packed, Work::RemoteOff + part * packed_bytes);
            TASSIGN(partial, Work::RemoteOff + 2 * packed_bytes + (2 * row + part) * 32);
            pack_hc_panel(result.data(), packed.data(), part);
            dsv41::mesh_ub::residual_squares<kHcPanelCols>(packed.data(), partial.data());
        }
    }
    static_assert(2 * packed_bytes + 4 * 32 <= kRowPair * Work::RemoteRowBytes);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    const int panel = work.column / kHcPanelCols;
    for (int part = 0; part < 2; ++part) {
        const auto ub = static_cast<uintptr_t>(Work::RemoteOff + 2 * packed_bytes + part * 32);
        pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint8_t*>(squares + work.first * kNumClusters + panel + part),
            reinterpret_cast<__ubuf__ uint8_t*>(ub), 0, kRowPair,
            sizeof(float), 0, kNumClusters * sizeof(float), 64);
    }
}

#ifdef DSV41_T8_WAVE2
__aicore__ inline void gate_signal(int lane, bool sent = false)
{
    if (!sent) ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0, GateBfAll));
    wait_flag_dev(PIPE_S, GateBfAll);
    if ((lane & 1) == 0 && route_c::gate_owner(lane / 2))
        set_intra_block(PIPE_S, GateBfLocal);
}

__aicore__ inline void normalize_gate_first(const Work& work, int lane, int layer, TargetTrace& trace)
{
    using namespace dsv41::mesh_prenorm::resident;
    using namespace pto;
    using Layout = Work::Layout;
    static_assert(kRowPair == 2 && kStepRows == 8 && kStepRows >= Layout::StoredRows);
    const auto& rms = work.panel.rms;
    const auto start = trace.begin();
    const int off = work.first * kHiddenSize + work.column;
    RmsRow<bfloat16_t, kColumns> gain, norm;
    RmsRow<float, kColumns> z;
    StatisticsTile<1> partial;
    RmsRow<dsv41::F, kColumns> payload;
    ScalePanel<kColumns> codes;
    TASSIGN(gain, Work::Scratch);
    TASSIGN(z, Work::Contracted);
    TASSIGN(partial, Work::Statistics);
    TASSIGN(norm, Work::Scratch + Layout::Norm);
    TASSIGN(payload, Work::Scratch + Layout::Payload);
    TASSIGN(codes, Work::Scratch + Layout::Scales);
    normalize_rows<kColumns, 1, true>(gain.data(), z.data(), partial.data(), norm.data(),
        payload.data(), codes.data(), rms.active, rms.epsilon, kRowPair, work.first);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    dsv41::mesh_prenorm::resident::Rows<bfloat16_t, kRowPair, kColumns> bf(kRowPair);
    TASSIGN(bf, Work::Scratch + Layout::Norm);
    RowsGM<bfloat16_t, kColumns> dst(rms.normalized + off, {kRowPair,kColumns}, {kRowPair,kHiddenSize});
    TSTORE(dst, bf);
    // V can read the same rounded buffer while MTE3 publishes it.
    normalize_rows<kColumns, 1, false, true>(gain.data(), z.data(), partial.data(), norm.data(),
        payload.data(), codes.data(), rms.active, rms.epsilon, kRowPair, work.first);
    dsv41::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
    trace.end(start, kStageT8GateInput, layer);
    // Queue payload and scales behind the BF16 release before the
    // scalar pipe waits for the other stripes.
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0, GateBfAll));
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    dsv41::mesh_prenorm::resident::Rows<dsv41::F, kRowPair, kColumns> fp(kRowPair);
    TASSIGN(fp, Work::Scratch + Layout::Payload);
    RowsGM<dsv41::F, kColumns> out(rms.payload + off, {kRowPair,kColumns}, {kRowPair,kHiddenSize});
    TSTORE(out, fp);
    store_resident_scales<kColumns>(rms, work.column, codes, kRowPair, work.first, work.last);
    gate_signal(lane, true);
}
#endif

__aicore__ __attribute__((noinline)) bool pull_and_post(const __gm__ TargetOneHop& packet,
    __gm__ TargetOneHopWindow& local, const dsv41::mesh_ub::MeshPanel& panel, int lane,
    uint32_t epoch, uint16_t layer, bool ffn, TargetTrace& trace)
{
    using namespace pto;
    const int stripe = lane / kOneHopRowPairs;
    const int pair = lane % kOneHopRowPairs;
    const int first = pair * kRowPair;
    const int column = stripe * kColumns;
#ifdef DSV41_T8_WAVE2
    t8::HotText::remember(trace.hot.pull);
    t8::fetch_text<2>();
#endif
    Work work{panel, column, stripe * Work::PartialWords, kRowPair, first, kStepRows, first == kStepRows - kRowPair};
    work.preload_gain();
    work.load_residual();
#if defined(DSV41_TARGET_HC80) && !defined(DSV41_TARGET_HC80_RMS) && !defined(DSV41_TARGET_HC_ASYNC)
    if (ffn) work.load_coefficients();
#endif
#ifdef DSV41_TARGET_HC80_RMS
    // Route C retired H1 coefficients before W13 during the plan Mix.
    if (ffn) work.load_coefficients();
#endif
#ifdef DSV41_TARGET_HC80
#ifdef DSV41_T8_WAVE2
    const auto base = trace.hc_base;
#else
    const auto base = static_cast<uint32_t>(__builtin_cce_ld_dev(addr<uint32_t>(packet.epoch_snapshot), 0));
#endif
    const bool ready = hc80_peer_gate(packet, local, lane, epoch, base, layer, ffn, trace);
    auto start = trace.begin();
#ifdef DSV41_TARGET_HC_ASYNC
    if (ffn && packet.carry_z) {
        // This ticket carries the common gate outcome. Front's real input
        // admission waits for all AIVs to retire their stores.
        set_intra_block(PIPE_S, Hc80H1Local);
        if (ready) {
            pre_arrive_rms(pair);
#ifndef DSV41_T8_WAVE2
            pre_arrive_statistics(lane);
#endif
        }
    }
#endif
    if (!ready) return false;
#ifdef DSV41_TARGET_HC_ASYNC
    // The Ready event also covers the deferred coefficient write.
    if (ffn) work.load_coefficients();
#endif
#else
    auto start = trace.begin();
    const int group = lane / kOneHopConsumersPerGroup;
    if (!onehop_wait(local.group_ready[group], local, epoch, epoch)) {
        set_tag(local.failure, epoch);
        return false;
    }
    dsb(DSB_DDR);
    trace.end(start, kStageHcInputWait, layer, ffn);
    start = trace.begin();
#endif
#ifdef DSV41_T8_WAVE2
    const int first_peer = first_source(packet.rank, lane);
    const auto bulk = trace.begin();
#pragma unroll
    for (int step = 1; step < kTpWorldSize; ++step)
        pull_stripe(packet, first_peer ^ step, base, layer, ffn, lane);
    trace.end(bulk, kStageT8SlotB, layer, ffn);
#else
    constexpr auto hint = static_cast<uint8_t>(TLoadL2Hint::NotAllocKeep);
    constexpr int bytes = kColumns * sizeof(uint16_t);
#ifdef DSV41_TARGET_HC80
#pragma unroll
#endif
    for (int step = 0; step < kTpWorldSize; ++step) {
        const int peer = packet.rank ^ step;
#ifdef DSV41_TARGET_HC80
        auto* source = addr<uint16_t>(target_hc80_wire(packet.ring[peer], base, layer, ffn))
            + first * kHiddenSize + column;
#else
        auto* source = &addr<TargetOneHopWindow>(packet.peers[peer])->wire[first][column];
#endif
        auto* ub = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(Work::RemoteOff + peer * bytes));
        pto_copy_gm_to_ubuf_align_v2(ub, source, 0, kRowPair, bytes, 0, 0, false, hint,
                                   kHiddenSize * sizeof(uint16_t), Work::RemoteRowBytes);
    }
#endif
    if (panel.rms.payload) work.prime_codes();
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
#ifndef DSV41_TARGET_HC80
    // Use MTE2->S as well: observing V's wait alone does not order ST_DEV.
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    set_tag(local.read_done[lane], epoch);
#endif
    trace.end(start, kStageHcOneHopPull, layer, ffn);
    start = trace.begin();
#ifdef DSV41_TARGET_HC80_RMS
    if (!ffn) {
#endif
#ifndef DSV41_TARGET_HC80
#ifdef DSV41_TARGET_ROUTE_C
    // The collective plan frontier now guarantees all eight FFN
    // coefficient stores retired before any rank-local W13 entered.
    if (!ffn)
#endif
        for (int row = first; row < first + kRowPair; ++row) {
            if (!onehop_wait(local.coeff_ready[row], local, epoch, epoch)) {
                set_tag(local.failure, epoch);
                return false;
            }
        }
#endif
    // The HC80 H0 AIV gate includes every coefficient writer after its
    // stores retire. The Route C plan Mix provides the same edge for H1.
    dsb(DSB_DDR);
    trace.end(start, kStageHcSidecarWait, layer, ffn);
#if defined(DSV41_TARGET_HC80) && !defined(DSV41_TARGET_HC80_RMS)
    if (!ffn)
#endif
        work.load_coefficients();
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
#ifdef DSV41_TARGET_HC80_RMS
    }
#endif
    start = trace.begin();
    work.post();
#ifdef DSV41_T8_WAVE2
    if (ffn) t8::HotText::issue<2>(trace.hot.attention);
    else t8::HotText::issue<2>(trace.hot.route);
#endif
#ifdef DSV41_TARGET_HC_ASYNC
    if (ffn && packet.carry_z) {
#ifdef DSV41_T8_WAVE2
        // post() already formed [(r0*p0 + r1*p1) + (r2*p2 + r3*p3)]
        // in Contracted and published four independent squares per row.
        // Keep Z local. Only these four floats leave UB before the release.
        dsv41::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
        dsb(DSB_DDR);
        trace.end(start, kStageHcAsyncCarry, layer, 0);
        arrive_rms(pair);
#else
        publish_carry(work, addr<float>(packet.carry_z), pair, layer, trace);
#endif
        work.store_residual();
    }
#endif
    if (!ffn) {
#ifdef DSV41_TARGET_H0_PROJECT_AHEAD
        work.store_residual();
#endif
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
        dsb(DSB_DDR);
        arrive_rms(pair);
#if !defined(DSV41_TARGET_HC80_RMS) && !defined(DSV41_TARGET_H0_PROJECT_AHEAD)
        // Residual and HC panel stores are independent of the RMS fan-in.
        work.store_residual();
#endif
    }
    trace.end(start, kStageHcConsumerExec, layer, 2 * ffn);
#ifdef DSV41_TARGET_H0_PROJECT_AHEAD
    if (!ffn) h0_release_projection(lane, layer, trace);
#endif

    if (packet.next_squares
#ifdef DSV41_TARGET_HC80_RMS
        && ffn
#endif
    ) {
        start = trace.begin();
        store_hc_panels(work, addr<float>(packet.next_squares));
        trace.end(start, kStageHcPostCompute, layer, ffn);
    }
    uint64_t tap_ticks = 0;
    work.capture(resident::MeshTap{packet.tap, tap_ticks});
#ifdef DSV41_T8_WAVE2
    if (ffn && packet.carry_z) {
        const auto wait = trace.begin();
        wait_rms(pair);
        dsb(DSB_DDR);
        trace.end(wait, kStageHcAsyncCarry, layer, 1);
        const auto norm = trace.begin();
        work.load_statistics();
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        work.normalize();
        if (work.last) {
            constexpr int pad_rows = dsv41::M - kStepRows;
            constexpr int scratch = 64 * 1024;
            static_assert(pad_rows == 8 && scratch >= Work::End);
            using Pad = Tile<TileType::Vec, uint8_t, pad_rows, 2*kColumns>;
            Pad pad;
            TASSIGN(pad, scratch);
            TEXPANDS(pad, uint8_t{0});
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            auto* zero = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(scratch));
            const int off = kStepRows * kHiddenSize + column;
            pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint8_t*>(panel.rms.normalized + off),
                zero, 0, pad_rows, 2*kColumns, 0, kHiddenSize*2, 2*kColumns);
            pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint8_t*>(panel.rms.payload + off),
                zero, 0, pad_rows, kColumns, 0, kHiddenSize, kColumns);
        }
        retire_other_rms(pair);
        trace.end(norm, kStageHcAsyncCarry, layer, 2);
        // Retire the tap, HC160, payload, scales and M16 padding before
        // the next Q-A FIX may overwrite UB 28 KiB. Do this here, before
        // loading the next descriptors or entering the Front wrapper.
        const auto ready_tick = trace.begin();
        dsv41::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
        dsb(DSB_DDR);
        trace.end(ready_tick, kStageT8QaInput, layer);
        set_intra_block(PIPE_S, mk1::InputRmsReady);
        return true;
    }
#endif
    if (ffn) return true;

    start = trace.begin();
    wait_rms(pair);
    dsb(DSB_DDR);
    trace.end(start, kStageHcInputWait, layer, 2);
    if (failed(local, epoch)) {
#ifdef DSV41_T8_WAVE2
        gate_signal(lane);
#endif
        return true;
    }
    start = trace.begin();
    work.load_statistics();
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
#ifdef DSV41_T8_WAVE2
    normalize_gate_first(work, lane, layer, trace);
#else
    work.normalize();
#endif
    trace.end(start, kStageHcConsumerExec, layer, 1);
#ifdef DSV41_TARGET_HC80_RMS
    // Work::Result is below Scratch and survives normalize(). These
    // residual and HC160 stores feed only the post-Mix consumers.
    work.store_residual();
    if (packet.next_squares) {
        start = trace.begin();
        store_hc_panels(work, addr<float>(packet.next_squares));
        trace.end(start, kStageHcPostCompute, layer, ffn);
    }
#endif
    return true;
}

namespace cached_coeff {
#define get_block_idx(args) get_block_idx()
#define get_block_num(args) dsv41_k7::kStepRows
#define DSPARK_RESIDENT_HC_CACHED_PANELS 32
#define kernel_entry onehop_coeff_entry
#include "kernels/hc_sinkhorn.cpp"
#undef kernel_entry
#undef DSPARK_RESIDENT_HC_CACHED_PANELS
#undef get_block_num
#undef get_block_idx
}
#endif
} // namespace

__aicore__ bool target_onehop_failed(uint64_t boundary, uint32_t epoch)
{
    return boundary && failed(local_window(*addr<const TargetOneHop>(boundary)), epoch);
}

#ifdef DSV41_TARGET_HC_ASYNC
__aicore__ void target_onehop_fail(uint64_t boundary, uint32_t epoch)
{
    auto& local = local_window(*addr<const TargetOneHop>(boundary));
    set_tag(local.failure, epoch);
}
#endif

__aicore__ void target_onehop_attention(uint64_t packet, uint64_t boundary, int layer,
                                        int cluster, int role, TargetTrace& trace)
{
    const auto& p = *addr<const TargetOneHopAttention>(packet);
#ifdef DSV41_T8_WAVE2
    // The front retains the MTE3->S/DDR edge and all InputRmsReady
    // signals. The ordinary H1 already issued the full payload in UB.
    if (p.carry_front) return;
#else
    const auto& mesh = *addr<const TargetOneHop>(boundary);
    const auto epoch = target_hc_generation(__builtin_cce_ld_dev(addr<uint32_t>(mesh.epoch_snapshot), 0), layer, false);
#endif
#if defined(__DAV_CUBE__)
    if (p.fresh) {
        const auto& hw = *addr<const resident::HcProjectionPacket>(p.coeff);
        resident_hc_linear::project(addr<int64_t>(hw.linear_args), kNumClusters, 0, 128 * 1024);
    }
#elif defined(__DAV_VEC__)
#if defined(DSV41_TARGET_HC_ASYNC) && !defined(DSV41_T8_WAVE2)
    if (p.carry_front) {
        const auto start = trace.begin();
        const bool reducer = role == 1 && cluster < kStepRows;
        const int pair = reducer ? cluster / kRowPair : -1;
        if (reducer) {
            wait_rms(pair);
            dsb(DSB_DDR);
            const auto squares = trace.begin();
            const auto* collapse = addr<const uint64_t>(p.collapse);
            resident_prepare::finish_collapsed(addr<float>(collapse[2]), addr<float>(collapse[3]), cluster);
            dsv41::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
            dsb(DSB_DDR);
            trace.end(squares, kStageHcAsyncCarry, layer, 1);
            ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, mk1_stage_rms::CarryStatsFirst + pair));
        }
        const auto* norm = addr<const int64_t>(p.carry_front);
        int64_t rms[10];
        for (int i = 0; i < 10; ++i) rms[i] = norm[i];
        mk1_stage_rms::run_carry({rms, cluster * kAivPerCluster + role - 1, kNumClusters * kAivPerCluster},
                                pair);
        trace.end(start, kStageHcAsyncCarry, layer, 2);
        return;
    } else
#endif
    if (role == 1 && cluster < kStepRows) resident_prepare::run(addr<const uint64_t>(p.collapse), cluster);
    if (p.fresh) resident::hc_fresh_squares(p.coeff, cluster, role);
#endif
#if defined(DSV41_TARGET_HC_ASYNC) && defined(__DAV_CUBE__)
    if (p.carry_front) return;
#endif
#ifdef DSV41_T8_WAVE2
    // Independent collapse and projection. Only six Sinkhorn readers
    // need the projection. Every RMS reader needs the vector stores.
#ifdef __DAV_CUBE__
    t8::cube_fence();
    if (cluster < 6) set_intra_block(PIPE_S, 13);
#else
    t8::vector_fence();
    if (role == 1 && cluster < 6) {
        wait_intra_block(PIPE_S, 13);
        dsb(DSB_DDR);
    }
#endif
#else
    resident::join();
#endif
#if defined(__DAV_VEC__)
    // Fresh Sinkhorn retains its original six owners and their row strides.
    if (p.fresh && role == 1 && cluster < 6) {
        const auto start = trace.begin();
        const auto& hw = *addr<const resident::HcProjectionPacket>(p.coeff);
        resident_hc_coeff::resident_hc_coeff_entry(addr<int64_t>(hw.coefficient_args));
        pipe_barrier(PIPE_ALL);
        dsb(DSB_DDR);
#ifndef DSV41_TARGET_HC80
        auto& local = local_window(mesh);
        for (int row = cluster; row < kStepRows; row += 6) set_tag(local.coeff_ready[row], epoch);
#endif
        trace.end(start, kStageHcCoeff, layer);
    }
#endif
}

__aicore__ void target_onehop_reserve(uint64_t boundary, uint32_t epoch, int layer, bool ffn,
                                      int cluster, TargetTrace& trace)
{
#if defined(__DAV_CUBE__) && !defined(DSV41_TARGET_HC80)
    if (cluster >= kTpWorldSize || epoch <= kOneHopBanks) return;
    const auto& mesh = *addr<const TargetOneHop>(boundary);
    auto& local = local_window(mesh);
    const auto start = trace.begin();
    for (int peer = 0; peer < kTpWorldSize; ++peer) {
        if (!onehop_wait(local.credits[cluster][peer], local, epoch - kOneHopBanks, epoch)) {
            set_tag(local.failure, epoch);
            break;
        }
    }
    dsb(DSB_DDR);
    trace.end(start, kStageHcInputWait, layer, ffn ? 4 : 3);
#endif
}

__aicore__ void target_onehop_project(uint64_t boundary, int layer, bool ffn, TargetTrace& trace)
{
#if defined(__DAV_CUBE__)
    const auto& mesh = *addr<const TargetOneHop>(boundary);
    const auto start = trace.begin();
    const auto& hw = *addr<const resident::HcProjectionPacket>(mesh.coeff);
    constexpr int base = 48 * 1024;
    constexpr int stride = 128 * 1024;
    static_assert(base + resident_hc_linear::L1_SLOT_BYTES == 108 * 1024);
    // project() consumes both last MTE1 -> M events and drains FIX/PIPE_ALL
    // before returning. Only the following MLA Back or MoE W13 may reuse L1.
    resident_hc_linear::project(addr<int64_t>(hw.linear_args), kNumClusters, base, stride);
    dsb(DSB_DDR);
    trace.end(start, kStageHcProjection, layer, ffn);
#endif
}

__aicore__ void target_onehop_projection_ready(uint64_t boundary, uint32_t epoch, int cluster)
{
#if defined(__DAV_CUBE__)
    if (cluster == 0) set_tag(local_window(*addr<const TargetOneHop>(boundary)).projection_ready, epoch);
#endif
}

__aicore__ void target_onehop_coeff(uint64_t boundary, uint32_t epoch, int layer, bool ffn,
                                    int cluster, int role, TargetTrace& trace, bool hardware_ready)
{
#if defined(__DAV_VEC__)
    if (role == 2 && cluster < kStepRows) {
        auto start = trace.begin();
        const auto& mesh = *addr<const TargetOneHop>(boundary);
        auto& local = local_window(mesh);
        if (!hardware_ready && !onehop_wait(local.projection_ready, local, epoch, epoch)) {
            set_tag(local.failure, epoch);
            return;
        }
        dsb(DSB_DDR);
        trace.end(start, kStageHcSidecarWait, layer, 2 + ffn);
        start = trace.begin();
        const auto& hw = *addr<const resident::HcProjectionPacket>(mesh.coeff);
        cached_coeff::onehop_coeff_entry(addr<int64_t>(hw.coefficient_args));
        pipe_barrier(PIPE_ALL);
        dsb(DSB_DDR);
#ifndef DSV41_TARGET_HC80
        set_tag(local_window(mesh).coeff_ready[cluster], epoch);
#endif
        trace.end(start, kStageHcCoeff, layer, ffn);
    }
#endif
}

#ifdef DSV41_TARGET_ROUTE_C
__aicore__ void target_route_c_coeff(uint64_t boundary, int layer, TargetTrace& trace)
{
#ifdef __DAV_VEC__
    auto start = trace.begin();
    wait_intra_block(PIPE_S, route_c::CoeffLocal);
    dsb(DSB_DDR);
    trace.end(start, kStageHcSidecarWait, layer, 3);
    start = trace.begin();
    const auto& mesh = *addr<const TargetOneHop>(boundary);
    const auto& hw = *addr<const resident::HcProjectionPacket>(mesh.coeff);
    cached_coeff::onehop_coeff_entry(addr<int64_t>(hw.coefficient_args));
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    trace.end(start, kStageHcCoeff, layer, true);
#endif
}
#endif

__aicore__ uint32_t target_onehop(uint64_t boundary, int layer, bool ffn, int cluster, int role,
                                  TargetTrace& trace, uint64_t next_attention, uint64_t h0_moe,
                                  uint64_t reserve_h1, uint64_t draft_tail)
{
#ifdef DSV41_TARGET_HC80
    const bool draft_ahead = draft_tail && draft_hc80_overlap(draft_tail);
#else
    (void)draft_tail;
#endif
    const auto& packet = *addr<const TargetOneHop>(boundary);
    auto& local = local_window(packet);
#ifdef DSV41_T8_WAVE2
    const auto base = trace.hc_base;
#else
    const auto base = static_cast<uint32_t>(__builtin_cce_ld_dev(addr<uint32_t>(packet.epoch_snapshot), 0));
#endif
    const auto epoch = target_hc_generation(base, layer, ffn);
#if defined(__DAV_CUBE__)
#ifdef DSV41_TARGET_HC80
#ifdef DSV41_TARGET_HC_ASYNC
    const bool cube_publishes = !ffn;
#else
    // H0 arrives after each Cube's final OB FIX plus DDR fence. H1
    // first consumes the corresponding AIV0's completed W2 output.
    constexpr bool cube_publishes = true;
    if (ffn) wait_intra_block(PIPE_S, Hc80ProducerLocal);
    pipe_barrier(PIPE_ALL);
#endif
#ifdef DSV41_T8_WAVE2
    if (ffn) t8::HotText::issue<3>(trace.hot.attention);
    else t8::HotText::issue<2>(trace.hot.route);
#endif
    if (cube_publishes) {
        ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, pto::SYNC_AIC_FLAG));
        if (cluster == Hc80Publisher) {
            const auto start = trace.begin();
            wait_flag_dev(PIPE_S, pto::SYNC_AIC_FLAG);
            auto& own = hc80_ring(packet, packet.rank);
            const auto seq = target_hc80_seq(base, layer, ffn);
            if (failed(local, epoch)) hc80_write(own.fault, seq);
            else hc80_write(own.ready, seq);
            set_intra_block(PIPE_S, Hc80ProducerLocal + pto::SYNC_FLAG_ID_MAX);
            trace.end(start, kStageHcRsPublish, layer, ffn);
        }
#ifdef DSV41_T8_WAVE2
        else if (cluster >= kTpWorldSize / kAivPerCluster) {
            // C4..31 own the 56 non-observer vectors. FFTS #11 is
            // consumed exactly once on FIX, leaving MTE2 free to prime.
            wait_flag_dev(PIPE_FIX, pto::SYNC_AIC_FLAG);
            set_intra_block(PIPE_FIX, Hc80ProducerLocal);
            set_intra_block(PIPE_FIX, Hc80ProducerLocal + pto::SYNC_FLAG_ID_MAX);
        }
#endif
    }
#ifndef DSV41_T8_WAVE2
    if (next_attention && cluster >= kTpWorldSize) {
        const auto& next = *addr<const resident::TargetLayer>(next_attention);
        resident::prime_attention_layout<true, true>(next.layer.base.mk1, cluster);
        pipe_barrier(PIPE_MTE2);
    }
#endif
    if (h0_moe && !ffn && !failed(local, epoch))
        target_route_c_preload(h0_moe, layer, cluster, trace);
#ifdef DSV41_T8_WAVE2
    if (cube_publishes && cluster < Hc80Publisher) wait_flag_dev(PIPE_S, pto::SYNC_AIC_FLAG);
#else
    if (cube_publishes && cluster != Hc80Publisher) wait_flag_dev(PIPE_S, pto::SYNC_AIC_FLAG);
#endif
#ifdef DSV41_TARGET_H0_PROJECT_AHEAD
    if (!ffn) {
        wait_intra_block(PIPE_S, H0ResidualLocal);
        dsb(DSB_DDR);
        if (!failed(local, epoch)) target_onehop_project(reserve_h1, layer, true, trace);
    }
#endif
#else
    if (!failed(local, epoch)) {
        if (cluster < kTpWorldSize) {
            if (open_pull_group(packet, local, cluster, epoch)) {
#ifdef DSV41_TARGET_ROUTE_C
                // Opening H0 proves all peers reached the current OB.
                // Their prior H1 (two layers back) has already retired.
                // Reserve that bank while H0 AIVs pull the published group.
                if (!ffn && h0_moe)
                    target_onehop_reserve(reserve_h1, target_hc_generation(base, layer, true),
                                          layer, true, cluster, trace);
#endif
                close_pull_group(packet, local, cluster, epoch, layer, ffn, trace);
            } else {
                set_tag(local.failure, epoch);
            }
        } else if (next_attention) {
            const auto& next = *addr<const resident::TargetLayer>(next_attention);
            resident::prime_attention_layout<true>(next.layer.base.mk1, cluster);
            pipe_barrier(PIPE_MTE2);
        }
#ifdef DSV41_TARGET_ROUTE_C
        if (h0_moe && !ffn && !failed(local, epoch))
            target_route_c_preload(h0_moe, layer, cluster, trace);
#endif
    }
#endif
#elif defined(__DAV_VEC__)
#ifdef DSV41_TARGET_HC_ASYNC
    const int lane = cluster * kAivPerCluster + role - 1;
#ifdef DSV41_T8_WAVE2
    t8::HotText::issue<2>(trace.hot.pull);
#endif
    if (ffn) publish_w2(packet, local, base, epoch, layer, lane, trace);
#else
#ifdef DSV41_TARGET_HC80
    if (ffn && role == 1) {
        // W2 combine already consumed MTE3->S and DSB for the full stripe.
        set_intra_block(PIPE_S, Hc80ProducerLocal);
    }
#endif
    const int lane = cluster * kAivPerCluster + role - 1;
#endif
    const int pair = lane % kOneHopRowPairs;
    if (!ffn) pre_arrive_rms(pair);
    bool posted = false;
#ifdef DSV41_TARGET_HC80
    {  // Every AIV must consume the same #14 generation, even on failure.
#else
    if (!failed(local, epoch)) {
#endif
        using namespace dsv41;
        mesh_prenorm::resident::ResidentRms rms{};
#ifdef DSV41_T8_WAVE2
        if (!ffn || packet.carry_z) {
            const auto& n = packet.rms;
            rms = {addr<float>(n.squares), addr<bfloat16_t>(n.gain), addr<bfloat16_t>(n.norm),
                   addr<F>(n.payload), addr<uint8_t>(n.scales),
                   static_cast<uint16_t>(__builtin_cce_ld_dev(addr<uint32_t>(n.active), 0)), 1e-20f};
        }
#else
        if (!ffn) {
            auto* norm = addr<int64_t>(packet.normalize);
            rms = {data<float>(norm, 1), data<bfloat16_t>(norm, 2), data<bfloat16_t>(norm, 4), data<F>(norm, 5),
                   data<uint8_t>(norm, 6), static_cast<uint16_t>(__builtin_cce_ld_dev(data<int32_t>(norm, 3), 0)),
                   *reinterpret_cast<__gm__ float*>(norm + 9)};
        }
#endif
        bool defer_residual = !ffn;
#ifdef DSV41_TARGET_HC_ASYNC
        defer_residual = defer_residual || packet.carry_z;
#endif
        const mesh_ub::MeshPanel panel{nullptr, nullptr, addr<float>(packet.residual), addr<float>(packet.pre),
            addr<float>(packet.post), addr<float>(packet.mix), addr<float>(packet.output), nullptr,
            rms, static_cast<int>(packet.rank), kTpWorldSize, 0, defer_residual};
        posted = pull_and_post(packet, local, panel, lane, epoch, layer, ffn, trace);
    }
    if (!ffn) {
        if (!posted) {
            // A signalled failure must still contribute all FFTS arrivals.
            arrive_rms(pair);
#ifdef DSV41_TARGET_H0_PROJECT_AHEAD
            h0_release_projection(lane, layer, trace);
#endif
            wait_rms(pair);
#ifdef DSV41_T8_WAVE2
            gate_signal(lane);
#endif
        }
        retire_other_rms(pair);
#ifdef DSV41_TARGET_H0_PROJECT_AHEAD
        if (role == 2) wait_flag_dev(PIPE_S, H0ResidualAll);
#endif
    }
#endif
    const auto retire_start = trace.begin();
#ifdef DSV41_TARGET_HC_ASYNC
    if (!ffn) {
#if defined(__DAV_CUBE__)
#ifdef DSV41_T8_WAVE2
        // Gate begins on the BF16 frontier. Shared and the subsequent
        // projection need the full FP8/scale frontier. A rank fault is
        // visible after #14, so drain both tickets even on that path.
        const bool gate = route_c::gate_owner(cluster);
        const bool shared = route_c::shared_owner(cluster);
        if (gate) {
            wait_intra_block(PIPE_S, GateBfLocal);
            dsb(DSB_DDR);
            if (!failed(local, epoch)) {
                const auto begin = trace.begin();
                const auto& binding = *addr<const TargetMoeBinding>(h0_moe);
                const auto& router = *addr<const moe::TargetRouterS8>(binding.router);
                target_route_c_gate(router.gate, cluster);
                dsb(DSB_DDR);
                trace.end(begin, kStageRouteCGateReady, layer);
            }
        }
#endif
        wait_intra_block(PIPE_S, HcAsyncNormLocal);
        trace.end(retire_start, kStageHcAsyncEvent, layer, 1);
#ifdef DSV41_T8_WAVE2
        if (!failed(local, epoch)) {
            // Every Cube sends both arrivals, with its real writes
            // preceding the corresponding event. Top6 needs only Gate.
            route_c::arrive_cube(route_c::GateFfts);
            if (cluster < route_c::Top6Rows) {
                wait_flag_dev(PIPE_FIX, route_c::GateFfts);
                set_intra_block(PIPE_FIX, route_c::GateLocal);
            }
            if (shared) {
                const auto begin = trace.begin();
                const auto& binding = *addr<const TargetMoeBinding>(h0_moe);
                target_route_c_shared(binding.shared, cluster);
                dsb(DSB_DDR);
                trace.end(begin, kStageT8Shared, layer);
            }
            route_c::arrive_cube(route_c::SharedFfts);
        }
#endif
#elif defined(__DAV_VEC__)
        release_h0_input(lane, layer, trace);
#endif
    } else if (packet.carry_z) {
#if defined(__DAV_CUBE__)
        wait_intra_block(PIPE_S, Hc80H1Local);
        wait_intra_block(PIPE_S, Hc80H1Local + pto::SYNC_FLAG_ID_MAX);
#ifdef DSV41_T8_WAVE2
        if (!failed(local, epoch)) {
            wait_intra_block(PIPE_FIX, mk1::InputRmsReady);
            wait_intra_block(PIPE_FIX, mk1::InputRmsReady + pto::SYNC_FLAG_ID_MAX);
            ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0, pto::SYNC_AIC_FLAG));
        }
#endif
#endif
        trace.end(retire_start, kStageHcAsyncEvent, layer, 3);
    } else
#endif
    {
#ifdef DSV41_T8_WAVE2
        // L0/L13 require both Engram lookahead and the post stores.
        // For L39 only the reader side needs to reach Done first.
        if (layer + 1 == kTargetLayers) t8::release_vector_stores();
        else t8::exchange_ready();
#else
#ifdef DSV41_TARGET_HC80
        if (ffn && next_attention) join_hc80_h1();
        else
#endif
            join_onehop();
#endif
        trace.end(retire_start, kStageHcRetire, layer, ffn);
    }
#ifdef DSV41_TARGET_HC80
    if (ffn && layer + 1 == kTargetLayers) {
#if defined(__DAV_CUBE__)
        if (cluster == Hc80Publisher) {
            const auto start = trace.begin();
            auto& own = hc80_ring(packet, packet.rank);
            const auto seq = target_hc80_seq(base, 0, false);
            if (!failed(local, epoch)) {
                // The final release covers every local reader. A peer's
                // Done proves its last read before either bank can be reused.
                hc80_write(own.done, seq);
                for (unsigned rank = 0; rank < kTpWorldSize; ++rank) {
                    if (rank == packet.rank) continue;
                    auto& peer = hc80_ring(packet, rank);
                    if (!hc80_wait(peer.done, peer.fault, seq)) {
                        set_tag(local.failure, epoch);
                        hc80_write(own.fault, seq);
                        break;
                    }
                }
            }
            trace.end(start, kStageHcAgReceive, layer, true);
        }
#elif defined(__DAV_VEC__)
        // The first Mix already closed every writer of the final residual.
        if (draft_ahead && !failed(local, epoch))
            draft_target_norm_ahead(draft_tail, cluster, role, trace);
#endif
#ifdef DSV41_T8_WAVE2
        t8::release_done();
#else
        join_onehop();
#endif
    }
#endif
    return failed(local, epoch) ? comm::hccs::kTimeout | kHcFailedEpoch : 0;
}
} // namespace dsv41_k7::runtime
