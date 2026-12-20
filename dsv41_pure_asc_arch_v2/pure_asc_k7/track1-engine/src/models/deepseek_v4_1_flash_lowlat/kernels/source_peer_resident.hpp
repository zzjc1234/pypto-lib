// Exact fine Source all-gather. Each sender owns both epoch banks.
#pragma once

namespace dsv41::aux::source_scan {
#ifdef __DAV_VEC__
constexpr int SourceOffersFlag = 8;
constexpr int SourcePeersFlag = pto::SYNC_AIV_ONLY_ALL;
constexpr int SourcePublishLane = 7;
#if defined(DSV41_K7_SOURCE_V7_PIPE)
constexpr int SourceLogicalReady = 9;
#endif

#include "source_coarse_resident.hpp"

__aicore__ inline __gm__ uint32_t* source_ready(const __gm__ Mesh& mesh)
{
    static_assert(SignalWords == dsv41_k7::source_peer_layout::kWordsPerRank);
    static_assert(MaxRanks == dsv41_k7::source_peer_layout::kWorld);
    const auto word = dsv41_k7::source_peer_layout::ready_word(mesh.phase, mesh.epoch);
    return pointer<uint32_t>(mesh.flags) + word;
}

__aicore__ inline void source_arrive(int flag)
{
    ffts_cross_core_sync(PIPE_V, pto::getFFTSMsg(0x0, flag));
}

__aicore__ __attribute__((noinline)) inline bool observe_source_ready(
    const __gm__ Mesh& mesh, int peer, uint32_t epoch)
{
    auto* remote = peer_address(source_ready(mesh), mesh, peer);
    for (uint32_t attempts = 0; attempts < 1000000; ++attempts) {
        if (__builtin_cce_ld_dev(remote, 0) >= epoch) return true;
    }
    return false;
}

__aicore__ inline __gm__ uint32_t* peer_offer(const __gm__ Mesh& mesh, int row, int peer)
{
    auto* own = direct_offer(mesh, row);
    return peer == mesh.rank ? own : peer_address(own, mesh, peer);
}

#if DSV41_PROFILE_MODE == 1
__aicore__ inline uint32_t source_prefix_tail_mask(ScoreSort& sort)
{
    // A real 129th element is needed exactly when it reaches the final
    // 512th priority. Valid priorities include the unique logical ID.
    WordTile<2 * ScoreWords> result;
    TASSIGN(result, 3 * ScoreBytes);
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
    const auto cutoff = __builtin_bit_cast(float, result.GetValue(2 * (Top - 1)));
    uint32_t mask = 0;
    for (unsigned peer = 0; peer < MaxRanks; ++peer) {
        const auto tail = sort.records.GetValue(peer * Top + ScanPage);
        if (tail != InvalidPriority && __builtin_bit_cast(float, tail) >= cutoff) mask |= 1u << peer;
    }
    return mask;
}
#endif

template <typename Trace>
__aicore__ __attribute__((noinline)) inline void merge_source_offers(
    __gm__ int64_t* args, const __gm__ Mesh& mesh, int row, const Trace& trace)
{
    static_assert(MaxRanks == 8 && ScoreWords == MaxRanks * Top);
    ScoreSort sort;
    WordTile<Top> ids;
    TASSIGN(ids, SelectedUb);
    const auto pull = trace.begin_peer();
    for (int hop = 0; hop < MaxRanks; ++hop) {
        const int peer = mesh.rank ^ ((row + hop) & (MaxRanks - 1));
        Tile<TileType::Vec, uint32_t, 1, Top> offer;
        TASSIGN(offer, peer * Top * sizeof(uint32_t));
        GM<uint32_t, 1, Top> source(peer_offer(mesh, row, peer));
        TLOAD<TLoadL2Hint::NotAllocKeep>(offer, source);
    }
    PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
    trace.end_direct_peer(pull, false);
    const auto global = trace.begin_peer();
    rank_scores<Top, true, false, 0, Top>(sort.records.data(), sort.ids.data(), sort.keys.data(),
                                          sort.a.data(), sort.b.data(), MaxRanks * Top);
    unpack_priorities(sort.a.data(), ids.data());
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
    WordTile<Top> keys;
    WordTile<2 * Top> a,b;
    TASSIGN(keys, 2 * ScoreBytes);
    TASSIGN(a, 3 * ScoreBytes);
    TASSIGN(b, 5 * ScoreBytes);
#if DSV41_PROFILE_MODE == 1
    const auto tail_mask = source_prefix_tail_mask(sort);
#endif
    sort_selected<Top>(ids.data(), keys.data(), a.data(), b.data(), Top);
    GlobalRow<Top> output(phase2_data<int32_t>(args, 3) + row * Top);
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    TSTORE(output, ids);
    trace.end_direct_peer(global, true);
#if DSV41_PROFILE_MODE == 1
    trace.record_source_tail(tail_mask);
#endif
}

#endif

template <typename Window, typename Trace>
__aicore__ inline void source_direct_exchange(const __gm__ SourceArgs& args, const Window& overlap,
                                               int block, Trace& trace)
{
#ifdef __DAV_VEC__
    const auto& fine = args.fine;
    const unsigned lane = 2 * block + get_subblockid();
    const uint32_t epoch = fine.epoch;
    auto* failure = pointer<uint32_t>(fine.flags) +
        dsv41_k7::source_peer_layout::failure_word(fine.phase, epoch);
    finish_long_scan<true>(args, block);
    if (args.coarse_enabled && role() == 2 && block < args.rows) publish_source_coarse(args, block);
    // The eight row owners and optional coarse writers have separately
    // retired their MTE3 stores before announcing this site.
    PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
    source_arrive(SourceOffersFlag);
    if (lane == SourcePublishLane) {
        wait_flag_dev(PIPE_S, SourceOffersFlag);
        dsb(DSB_DDR);
        __builtin_cce_st_dev(epoch, source_ready(fine), 0);
        dsb(DSB_DDR);
    }
    trace.next(SourcePhase::LocalTop, true);
    if (lane < MaxRanks - 1) {
        const auto peer = static_cast<int>(fine.rank ^ (lane + 1));
        if (!observe_source_ready(fine, peer, epoch)) {
            __builtin_cce_st_dev(epoch, failure, 0);
            dsb(DSB_DDR);
        }
    }
    // Window workers pre-arrive. The observers and row merge can make
    // progress while those workers are using their independent UB tiles.
    source_arrive(SourcePeersFlag);
#else
    trace.next(SourcePhase::LocalTop, true);
#endif
    if (args.reindex && !overlap.source_front) overlap.during_local_top();
    overlap.during_peer_merge();
#ifdef __DAV_VEC__
    wait_flag_dev(PIPE_S, SourcePeersFlag);
    if (lane != SourcePublishLane) wait_flag_dev(PIPE_S, SourceOffersFlag);
    dsb(DSB_DDR);
    const bool failed = static_cast<uint32_t>(__builtin_cce_ld_dev(failure, 0)) == epoch;
    if (!failed && role() == 1) {
        if (block < args.rows) merge_source_offers(pointer<int64_t>(args.merge_fine), fine, block, trace);
        else if (args.coarse_enabled && block >= M && block - M < args.rows) {
            const auto start = trace.begin_peer();
            const auto row = block - M;
            const bool compact = merge_source_coarse(args, row);
            if (!compact) merge_long_pool<true>(pointer<int64_t>(args.merge_coarse), args.coarse, row);
            trace.record_source_coarse(start, compact);
        }
    }
#endif
#if defined(DSV41_K7_SOURCE_V7_PIPE)
    if (overlap.stream_output()) {
#ifdef __DAV_VEC__
        // All writers publish after their last GM store. Each sparse AIV
        // then owns the two plans it consumes, so Cube need not wait here.
        PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
        dsb(DSB_DDR);
        source_arrive(SourceLogicalReady);
        wait_flag_dev(PIPE_S, SourceLogicalReady);
        dsb(DSB_DDR);
        if (failed) trap();
#endif
        trace.next(SourcePhase::PeerMerge, true);
#ifdef __DAV_VEC__
        publish_long_fine(pointer<int64_t>(args.merge_fine), block, get_subblockid(), true);
        PtoSetWaitFlag<PIPE_MTE3, PIPE_MTE2>();
        dsb(DSB_DDR);
#endif
        trace.next(SourcePhase::Remap, true);
        return;
    }
#endif
#ifdef DSV41_T8_WAVE2
    if (overlap.source_front) {
        // Only the vector remappers read the merged peer offers.
        // Cube can drain its independent folded Window in parallel.
        dsv41_k7::runtime::t8::vector_fence();
    } else
#endif
        join();
#ifdef __DAV_VEC__
    if (failed) trap();
#endif
    trace.next(SourcePhase::PeerMerge, true);
#ifdef __DAV_VEC__
    publish_long_fine(pointer<int64_t>(args.merge_fine), block, get_subblockid());
#endif
#ifdef DSV41_T8_WAVE2
    // Window 0..7 may execute on physical clusters 24..31. Its
    // cross-cluster output must commit before the row retirement below.
    if (overlap.source_front) dsv41_k7::runtime::t8::exchange_ready();
    else
#endif
        join();
    trace.next(SourcePhase::Remap, true);
}
} // namespace dsv41::aux::source_scan
