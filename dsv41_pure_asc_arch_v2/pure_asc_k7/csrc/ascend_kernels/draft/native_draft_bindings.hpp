// Copyright (c) PyPTO Contributors.
#pragma once

#include "resident_native_target.hpp"
#include "target_stage_bindings.hpp"
#include "target_dispatch.hpp"
#include <dsv41_k7/moe_if.hpp>
#include "draft_lm_k7.hpp"
#ifdef DSV41_K7_DRAFT_HC640
#include "hc640_k7.hpp"
#endif
#include "draft_fast_kernels.hpp"

#ifdef __DAV_VEC__
namespace dsv41_k7::draft::k7_publish {
#define get_block_idx(args) (get_block_idx() % dsv41_k7::kStepRows)
#define get_block_num(args) dsv41_k7::kStepRows
#define kernel_entry publish_window
#include "kernels/window_publish.cpp"
#undef kernel_entry
#undef get_block_num
#undef get_block_idx
}
#endif

namespace dsv41_k7::draft {

__aicore__ void EngineStages::target_norm(uint64_t packet, int cluster, int role) const {
#if defined(__DAV_VEC__)
    if (role == 1 && cluster < dsv41::M)
        dsv41::aux::lm_rms::mk_aux_lm_rms(dsv41::aux::pointer<int64_t>(bind<HeadPacket>(packet).norm));
#endif
}

__aicore__ void EngineStages::draft_norm(uint64_t packet, uint64_t markov, int cluster, int role) const {
    target_norm(packet, cluster, role);
#if defined(__DAV_VEC__) && defined(DSV41_K7_DRAFT_FIRST_MARKOV)
    if (role == 2 && cluster == 0)
        dsv41::aux::markov_embed(bind<dsv41::aux::MarkovPacket<kSpecDraftTokens>>(markov), 0);
#endif
}

namespace {

#ifdef DSV41_K7_DRAFT_CONTEXT_LOOKAHEAD
inline constexpr int TargetLogitsBase = 16 * 1024;
inline constexpr int QuantizedTapsReady = 13;
#else
inline constexpr int TargetLogitsBase = 0;
#endif

struct TargetHeadEpilogue {
    static constexpr bool inline_select = true;
    static constexpr bool stage_bias = false;
    const __gm__ DraftSelectBinding& select;

#ifdef __DAV_CUBE__
    template <int Columns>
    __aicore__ inline void publish(pto::TileAcc<float, head::M, Columns>& logits, int tile) const
    {
        using namespace dsv41::aux::lm_projection;
        using Lane = pto::Tile<pto::TileType::Vec, float, head::M, Columns / 2>;
        Lane local;
        const int slot = tile % 2;
        const int ready = LogitsReady + 2 * slot;
        if (tile >= 2) release_slot(slot);
        TASSIGN(local, TargetLogitsBase + slot * LogitsSlotBytes);
        pto::TINSERT<Lane, pto::TileAcc<float, head::M, Columns>, pto::AccToVecMode::DualModeSplitN>(
            local, logits, 0, 0);
        set_intra_block(PIPE_FIX, ready);
        set_intra_block(PIPE_FIX, ready + LaneEventOffset);
    }

    __aicore__ inline void release_slot(int slot) const
    {
        const int free = dsv41::aux::lm_projection::LogitsFree + 2 * slot;
        wait_intra_block(PIPE_FIX, free);
        wait_intra_block(PIPE_FIX, free + LaneEventOffset);
    }

    __aicore__ inline void retire(int tiles) const
    {
        for (int slot = 0; slot < 2 && slot < tiles; ++slot) release_slot(slot);
    }
#elif defined(__DAV_VEC__)
    template <int Columns>
    __aicore__ inline void update(const __gm__ HeadPacket& packet, int col, int tile,
                                  dsv41::WorkerWinners<kStepRows>& winners) const
    {
        using namespace dsv41::aux::lm_projection;
        constexpr int Half = Columns / 2;
        pto::Tile<pto::TileType::Vec, float, head::M, Half> logits;
        const int slot = tile % 2;
        TASSIGN(logits, TargetLogitsBase + slot * LogitsSlotBytes);
        wait_intra_block(PIPE_S, LogitsReady + 2 * slot);
        pto::PtoSetWaitFlag<PIPE_S, PIPE_V>();
        const int base = packet.rank * kVocabPerRank + col + get_subblockid() * Half;
        merge_tile_winners<Half>(reinterpret_cast<__ubuf__ float*>(logits.data()),
            reinterpret_cast<__ubuf__ float*>(winners.scores.data()),
            reinterpret_cast<__ubuf__ int32_t*>(winners.tokens.data()), base, packet.rows, tile == 0);
        pto::PtoSetWaitFlag<PIPE_V, PIPE_S>();
        set_intra_block(PIPE_S, LogitsFree + 2 * slot);
    }

    __aicore__ inline void consume(const __gm__ HeadPacket& packet, int cluster, int role) const
    {
        dsv41::WorkerWinners<kStepRows> winners;
        int tile = 0;
        for (int col = cluster * head::N; col < kVocabPerRank; col += kNumClusters * head::N, ++tile) {
            if (col + head::N <= kVocabPerRank) update<head::N>(packet, col, tile, winners);
            else update<kVocabPerRank % head::N>(packet, col, tile, winners);
        }
        winners.publish(dsv41::aux::pointer<float>(select.candidate_scores),
                        dsv41::aux::pointer<int32_t>(select.candidate_ids),
                        2 * cluster + role - 1, 2 * kNumClusters, packet.rows);
    }
#endif
};

#ifdef DSV41_K7_DRAFT_FIRST_MARKOV
struct FirstMarkovEpilogue : dsv41::aux::DraftFirstMarkov {
    static constexpr bool retain_logits = true;
    static constexpr bool inline_select = true;
    static constexpr bool stage_bias = true;

#ifdef __DAV_CUBE__
    static_assert(MarkovL1 >= head::ActBytes + kL1HeadSlots * head::K * head::N * sizeof(bfloat16_t));
    static_assert(dsv41::aux::markov_projection::VocabTile == head::N);

    template <int Columns>
    __aicore__ inline void publish(pto::TileAcc<float, head::M, Columns>& logits, int tile) const {
        consume_cube<Columns, retain_logits>(logits, tile);
    }
#elif defined(__DAV_VEC__)
    __aicore__ inline void consume(const __gm__ HeadPacket&, int cluster, int) const {
        dsv41::WorkerWinners<1> winners;
        int tile = 0;
        for (int col = cluster * head::N; col < kVocabPerRank; col += kNumClusters * head::N, ++tile) {
            if (col + head::N <= kVocabPerRank) consume_vector<head::N, retain_logits>(col, tile, winners);
            else consume_vector<kVocabPerRank % head::N, retain_logits>(col, tile, winners);
        }
        publish(winners);
    }
#endif
};
#endif

// Inline Round-0 Markov table argmax overlapped with Draft LM Head projection!
// Reuses DraftSelectBinding::candidate_scores/candidate_ids (dead after Target LM Head).
struct InlineMarkovTable0Epilogue {
    static constexpr bool inline_select = true;
    static constexpr bool stage_bias = false;
    const __gm__ float* table_row;
    __gm__ uint32_t* cand_scores;
    __gm__ uint32_t* cand_ids;

#ifdef __DAV_CUBE__
    template <int Columns>
    __aicore__ inline void publish(pto::TileAcc<float, head::M, Columns>& logits, int tile) const
    {
        using namespace dsv41::aux::lm_projection;
        using Lane = pto::Tile<pto::TileType::Vec, float, head::M, Columns / 2>;
        Lane local;
        const int slot = tile % 2;
        const int ready = LogitsReady + 2 * slot;
        if (tile >= 2) release_slot(slot);
        TASSIGN(local, TargetLogitsBase + slot * LogitsSlotBytes);
        pto::TINSERT<Lane, pto::TileAcc<float, head::M, Columns>, pto::AccToVecMode::DualModeSplitN>(
            local, logits, 0, 0);
        set_intra_block(PIPE_FIX, ready);
        set_intra_block(PIPE_FIX, ready + LaneEventOffset);
    }

    __aicore__ inline void release_slot(int slot) const
    {
        const int free = dsv41::aux::lm_projection::LogitsFree + 2 * slot;
        wait_intra_block(PIPE_FIX, free);
        wait_intra_block(PIPE_FIX, free + LaneEventOffset);
    }

    __aicore__ inline void retire(int tiles) const
    {
        for (int slot = 0; slot < 2 && slot < tiles; ++slot) release_slot(slot);
    }
#elif defined(__DAV_VEC__)
    static constexpr int BiasUb = 48 * 1024;       // 64 * 4 = 256 B
    static constexpr int BestScoreUb = 49 * 1024;  // 64 B
    static constexpr int BestIdUb = 49 * 1024 + 64;

    template <int Columns>
    __aicore__ inline void update(const __gm__ HeadPacket& packet, int col, int tile) const
    {
        using namespace dsv41::aux::lm_projection;
        constexpr int Half = Columns / 2;
        const int slot = tile % 2;
        const int sub_col = col + get_subblockid() * Half;
        pto_copy_gm_to_ubuf_align_v2(
            reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(BiasUb)),
            reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ float*>(table_row + sub_col)),
            0, 1, Half * sizeof(float), 0, 0, false,
            static_cast<uint8_t>(pto::TLoadL2Hint::NotAllocKeep), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_intra_block(PIPE_S, LogitsReady + 2 * slot);
        pto::PtoSetWaitFlag<PIPE_S, PIPE_V>();
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        const int32_t base = static_cast<int32_t>(packet.rank * kVocabPerRank + sub_col);
        markov_table::merge_markov_tile_vf<Half>(
            reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(TargetLogitsBase + slot * LogitsSlotBytes)),
            reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(BiasUb)),
            reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(BestScoreUb)),
            reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(BestIdUb)),
            base, tile == 0);
        pto::PtoSetWaitFlag<PIPE_V, PIPE_S>();
        set_intra_block(PIPE_S, LogitsFree + 2 * slot);
    }

    __aicore__ inline void consume(const __gm__ HeadPacket& packet, int cluster, int role) const
    {
        int tile = 0;
        for (int col = cluster * head::N; col < kVocabPerRank; col += kNumClusters * head::N, ++tile) {
            if (col + head::N <= kVocabPerRank) update<head::N>(packet, col, tile);
            else update<kVocabPerRank % head::N>(packet, col, tile);
        }
        const int worker = 2 * cluster + role - 1;
        const uint32_t best_s = *reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(BestScoreUb));
        const uint32_t best_id = *reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(BestIdUb));
        __builtin_cce_st_dev(best_s, cand_scores + worker, 0);
        __builtin_cce_st_dev(best_id, cand_ids + worker, 0);
        dsb(DSB_DDR);
        pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
    }
#endif
};

}  // namespace

__aicore__ void EngineStages::target_project(uint64_t packet, uint64_t head_packet, uint64_t context,
                                            int cluster, int role, runtime::TargetTrace* trace) const {
#if defined(DSV41_K7_DRAFT_CONTEXT_LOOKAHEAD) && defined(__DAV_VEC__)
    const auto& ctx = bind<DraftContextBinding>(context);
    // Tap quantization uses low UB while Cube produces the Target logits.
    dsv41::aux::engram_quant_parallel::resident_engram_quant_parallel(
        dsv41::aux::pointer<int64_t>(ctx.main_quant));
    pipe_barrier(PIPE_MTE3);
    dsb(DSB_DDR);
    pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
    if (role == 1) set_intra_block(PIPE_S, QuantizedTapsReady);
#endif
    run_head_k7(bind<HeadPacket>(head_packet), cluster, role, TargetHeadEpilogue{bind<DraftSelectBinding>(packet)});
#if defined(DSV41_K7_DRAFT_CONTEXT_LOOKAHEAD) && defined(__DAV_CUBE__)
    wait_intra_block(PIPE_S, QuantizedTapsReady);
    const auto& ctx = bind<DraftContextBinding>(context);
    const auto start = trace ? trace->begin() : 0;
    dsv41::aux::engram_project::resident_engram_project(dsv41::aux::pointer<int64_t>(ctx.main_project));
    if (trace && cluster < kShardedHcCols / 64) trace->end(start, kStageDraftTapProjectWithVocab, kTraceNoLayer);
#endif
}

__aicore__ void EngineStages::draft_project(uint64_t packet, uint64_t markov, int cluster, int role,
                                           uint64_t table, uint64_t select_scratch) const {
    if (table && markov && select_scratch) {
#ifdef __DAV_VEC__
        const auto& m = bind<dsv41::aux::MarkovPacket<kSpecDraftTokens>>(markov);
        const auto& sel = bind<DraftSelectBinding>(select_scratch);
        const int anchor = dsv41::aux::clamp_markov_token(static_cast<int32_t>(
            __builtin_cce_ld_dev(dsv41::aux::pointer<uint32_t>(m.anchor), 0)));
        const auto* row = reinterpret_cast<const __gm__ float*>(table) + int64_t{anchor} * kVocabPerRank;
        InlineMarkovTable0Epilogue epilogue{
            row,
            reinterpret_cast<__gm__ uint32_t*>(sel.candidate_scores),
            reinterpret_cast<__gm__ uint32_t*>(sel.candidate_ids),
        };
#else
        InlineMarkovTable0Epilogue epilogue{nullptr, nullptr, nullptr};
#endif
        run_head_k7(bind<HeadPacket>(packet), cluster, role, epilogue);
#ifdef __DAV_CUBE__
        // Retire all 32 AICs' GM Draft LM Head logits for Markov Rounds 1..6
        // without blocking Round 0 (which already finished inline in UB!).
        ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, pto::SYNC_AIC_FLAG));
        wait_flag_dev(PIPE_S, pto::SYNC_AIC_FLAG);
        dsb(DSB_DDR);
        set_intra_block(PIPE_S, 12);
        set_intra_block(PIPE_S, 12 + 16);
#endif
        return;
    }
    if (markov == 0) {
        run_head_k7(bind<HeadPacket>(packet), cluster, role);
        return;
    }
#ifdef DSV41_K7_DRAFT_FIRST_MARKOV
    const auto& args = bind<dsv41::aux::MarkovPacket<kSpecDraftTokens>>(markov);
    const FirstMarkovEpilogue epilogue{{dsv41::aux::pointer<int64_t>(args.score[0])}};
    run_head_k7(bind<HeadPacket>(packet), cluster, role, epilogue);
#else
    run_head_k7(bind<HeadPacket>(packet), cluster, role);
#endif
}

__aicore__ void EngineStages::prime_markov(uint64_t markov, uint64_t table, int cluster, int role,
                                           runtime::TargetTrace* trace) const
{
    (void)markov; (void)table; (void)cluster; (void)role; (void)trace;
}

__aicore__ bool EngineStages::propose(uint64_t markov, int cluster, int role, uint64_t table,
                                      runtime::TargetTrace* trace, uint64_t select_scratch) const {
    const auto& args = bind<dsv41::aux::MarkovPacket<kSpecDraftTokens>>(markov);
    if (table) {
        const auto& sel = bind<DraftSelectBinding>(select_scratch);
        markov_table::propose(args, table, sel.candidate_scores, sel.candidate_ids,
                              cluster, role, trace, true);
    } else {
#ifdef DSV41_K7_DRAFT_FIRST_MARKOV
    // The Cube epilogue has retired both UB credits. Publish the rank-local
    // scores before any of the seven links folds the already computed row.
    dsv41::aux::wait_vocab_workers();
    resident::run_markov_k7(args, true);
#else
    dsv41_k7::draft::join();
    resident::run_markov_k7(args, false);
#endif
    }
    const bool failed = args.mesh.fault == 0 ||
        __builtin_cce_ld_dev(dsv41::aux::pointer<uint32_t>(args.mesh.fault), 0) != 0;
    if (failed && cluster == 0 && role == 1)
        __builtin_cce_st_dev(0x100u, dsv41::aux::pointer<uint32_t>(fault), 0);
    return !failed;
}

__aicore__ void EngineStages::target_select(uint64_t packet, uint64_t head_packet,
                                            int cluster, int role) const {
    const auto& plan = bind<DraftSelectBinding>(packet);
    const auto& head = bind<HeadPacket>(head_packet);
    dsv41::aux::wait_vocab_workers();
    dsv41::aux::target_vocab_join(bind<dsv41::aux::LmHeadArgs>(plan.native_head));
#if defined(__DAV_VEC__)
    const auto& mesh = bind<dsv41::aux::LmHeadArgs>(plan.native_head).mesh;
    if (role == 2 && cluster < head.rows && mesh.fault &&
        __builtin_cce_ld_dev(dsv41::aux::pointer<uint32_t>(mesh.fault) + cluster * dsv41::aux::SignalWords, 0))
        __builtin_cce_st_dev(0x10u, dsv41::aux::pointer<uint32_t>(fault), 0);
#endif
}

namespace {

#if defined(__DAV_VEC__)
constexpr int HistoryWindow = 128;
constexpr int KeyPositions = 192;
using QueryPositionTile = pto::Tile<pto::TileType::Vec, int32_t, 1, kPaddedRows>;
using KeyPositionTile = pto::Tile<pto::TileType::Vec, int32_t, 1, KeyPositions>;

__tf__ __aicore__ inline void make_context_positions(QueryPositionTile::TileDType __out__ query,
    KeyPositionTile::TileDType __out__ keys, int next)
{
    auto* query_rows = reinterpret_cast<__ubuf__ int32_t*>(__cce_get_tile_ptr(query));
    auto* key_rows = reinterpret_cast<__ubuf__ int32_t*>(__cce_get_tile_ptr(keys));
    __VEC_SCOPE__ {
        uint32_t query_width = kPaddedRows, live_queries = kSpecDraftTokens;
        const auto store_query = plt_b32(query_width, POST_UPDATE);
        const auto active_query = plt_b32(live_queries, POST_UPDATE);
        const auto full = pset_b32(PAT_ALL);
        RegTensor<int32_t> invalid, lanes;
        vbr(invalid, -1);
        vci(lanes, next, INC_ORDER);
        vsel(lanes, lanes, invalid, active_query);
        vsts(lanes, query_rows, 0, NORM_B32, store_query);
        for (uint16_t col = 0; col < KeyPositions; col += 64) {
            uint32_t live_keys = col < HistoryWindow ? 64 : kSpecDraftTokens;
            const auto active_keys = plt_b32(live_keys, POST_UPDATE);
            vci(lanes, next - HistoryWindow + col, INC_ORDER);
            MaskReg nonnegative;
            vcmps_ge(nonnegative, lanes, 0, active_keys);
            vsel(lanes, lanes, invalid, nonnegative);
            vsts(lanes, key_rows, col, NORM_B32, full);
        }
    }
}

__aicore__ inline void publish_context_positions(const __gm__ DraftContextBinding& ctx)
{
    using namespace pto;
    using dsv41::aux::pointer;
    QueryPositionTile query;
    KeyPositionTile keys;
    TASSIGN(query, 0);
    TASSIGN(keys, kPaddedRows * sizeof(int32_t));
    const int next = __builtin_cce_ld_dev(pointer<uint32_t>(ctx.position_word), 0);
    make_context_positions(query.data(), keys.data(), next);
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    dsv41::GM<int32_t, 1, kPaddedRows> q(pointer<int32_t>(ctx.query_positions));
    dsv41::GM<int32_t, 1, KeyPositions> k(pointer<int32_t>(ctx.key_positions));
    TSTORE(q, query);
    TSTORE(k, keys);
}

__aicore__ inline void gather_main_context(const __gm__ DraftContextBinding& ctx, uint64_t fault,
                                         int cluster, int role, int first_sender) {
    using namespace dsv41::aux;
    constexpr int Shard = kShardedHcCols, Rows = kStepRows;
    constexpr int words = Rows * Shard * sizeof(bfloat16_t) / sizeof(int32_t);
    const auto& mesh = bind<Mesh>(ctx.main_mesh);
    if (role == 1 && cluster >= first_sender)
        send_aux<words>(mesh, pointer<int32_t>(ctx.main_partial), mesh.phase, cluster - first_sender);
    if (role == 2 && cluster < kTpWorldSize) {
        const int peer = cluster;
        if (peer == static_cast<int>(mesh.rank) || wait_aux_peer(mesh, mesh.phase, peer, cluster)) {
            auto* source = peer == static_cast<int>(mesh.rank) ? pointer<bfloat16_t>(ctx.main_partial) :
                reinterpret_cast<__gm__ bfloat16_t*>(payload_slot<words>(mesh, mesh.phase, peer));
            pto::Tile<pto::TileType::Vec, bfloat16_t, Rows, Shard> tile;
            TASSIGN(tile, 0);
            dsv41::GM<bfloat16_t, Rows, Shard> src(source);
            dsv41::GM<bfloat16_t, Rows, Shard> dst(pointer<bfloat16_t>(ctx.main_full) + peer * Shard,
                {Rows, Shard}, {Rows, kHiddenSize});
            TLOAD(tile, src);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            TSTORE(dst, tile);
        } else {
            __builtin_cce_st_dev(0x20u, pointer<uint32_t>(fault), 0);
        }
    }
}

#endif

#ifdef DSV41_K7_DRAFT_CONTEXT_LOOKAHEAD
struct GatherWhileAccepting {
    uint64_t context;
    uint64_t fault;

#if defined(__DAV_VEC__)
    __aicore__ inline void prepare(int cluster, int role) const {
        // Cluster 0's first AIV accepts. Other first AIVs own the seven
        // sends; the second AIVs gather one peer shard each.
        gather_main_context(bind<DraftContextBinding>(context), fault, cluster, role, 1);
    }
#endif
    __aicore__ inline void project(int, int) const {}
};
#endif

}  // namespace

__aicore__ void EngineStages::accept(uint64_t packet, uint64_t context, int cluster, int role) const {
    const auto& args = bind<dsv41::aux::AcceptArgs>(packet);
#ifdef DSV41_K7_DRAFT_CONTEXT_LOOKAHEAD
    // Accept + gather_main_context + promote are 100% AIV-only!
    // Replace 2 full-MIX join() barriers (~11 us) with AIVOnly + local flag 14 to Cube!
#ifdef __DAV_VEC__
    if (cluster == 0 && role == 1)
        ::resident_state::accept_impl::resident_accept(dsv41::aux::pointer<int64_t>(args.accept));
    else
        gather_main_context(bind<DraftContextBinding>(context), fault, cluster, role, 1);
    pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
    pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
    ::resident_state::promote_impl::resident_promote(dsv41::aux::pointer<int64_t>(args.promote));
    pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
    pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
    if (role == 1) set_intra_block(PIPE_S, 14);
#elif defined(__DAV_CUBE__)
    wait_intra_block(PIPE_S, 14);
    dsb(DSB_DDR);
#endif
#else
    resident::accept_k7(args, cluster, role);
#endif
}

__aicore__ void EngineStages::prepare_context(uint64_t packet, uint64_t first_attention,
                                             int mode, int cluster, int role) const {
    const auto& ctx = bind<DraftContextBinding>(packet);
    using namespace dsv41::aux;
    constexpr int ContextQuantLocal = 13;
    constexpr int ContextProjLocal = 12;
#ifndef DSV41_K7_DRAFT_CONTEXT_LOOKAHEAD
#ifdef __DAV_VEC__
    engram_quant_parallel::resident_engram_quant_parallel(pointer<int64_t>(ctx.main_quant));
#endif
    dsv41_k7::draft::join();
#ifdef __DAV_CUBE__
    engram_project::resident_engram_project(pointer<int64_t>(ctx.main_project));
#endif
    dsv41_k7::draft::join();
#endif
#ifdef __DAV_VEC__
#ifndef DSV41_K7_DRAFT_CONTEXT_LOOKAHEAD
    gather_main_context(ctx, fault, cluster, role, 0);
#endif
    // Phase 1 (AIV-only, zero MIX):
    //   role 1 (cluster 0..7): compute inv_rms[row] directly from 10 KB main_full row
    //   role 2: draft_identity + publish_context_positions + prepare_draft_embedding!
    if (role == 1 && cluster < kStepRows)
        fast::context_rms_inv_row(pointer<const int64_t>(ctx.main_rms), cluster);
    if (role == 2) {
        if (cluster == 0) {
            if (ctx.position_word && ctx.query_positions && ctx.key_positions)
                publish_context_positions(ctx);
            if (mode == kDraftPropose)
                resident::draft_identity::resident_draft_identity(pointer<int64_t>(ctx.query_identity));
        }
        if (mode == kDraftPropose && cluster < kSpecDraftTokens)
            resident::prepare_draft_embedding(pointer<int64_t>(ctx.query_embed),
                pointer<const uint64_t>(ctx.first_prepare), cluster);
    }
    pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
    pto::SYNCALL<pto::SyncCoreType::AIVOnly>();

    // Phase 2: 64-AIV fused RMSNorm + MXFP8 quantize (eliminates 160 KB hidden GM round-trip!)
    fast::context_rms_quant_all(pointer<const int64_t>(ctx.main_rms),
                                pointer<const int64_t>(ctx.context_quant),
                                2 * cluster + role - 1);
    pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
    pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
    if (role == 1) set_intra_block(PIPE_S, ContextQuantLocal);

    // Phase 3 (overlapped with AIC draft_context_project[0..2]!):
    if (first_attention) {
        const auto* descriptors = pointer<const int64_t>(bind<DraftAttentionBinding>(first_attention).mk1);
        const int64_t input[] = {descriptors[0], descriptors[1], descriptors[2], descriptors[3],
                                 descriptors[4], descriptors[5], descriptors[6]};
        mk1::prepare_front_input(input, cluster);
    }
    if (role == 1 && cluster < kDraftLayers * kStepRows) {
        wait_intra_block(PIPE_S, ContextProjLocal);
        dsb(DSB_DDR);
        k7_publish::publish_window(pointer<int64_t>(ctx.context_publish[cluster / kStepRows]));
    }
#elif defined(__DAV_CUBE__)
    constexpr int cubes_per_layer = 8;
    wait_intra_block(PIPE_S, ContextQuantLocal);
    dsb(DSB_DDR);
    if (cluster < kDraftLayers * cubes_per_layer) {
        resident::draft_context_project::project(pointer<int64_t>(ctx.context_project[cluster / cubes_per_layer]));
        pipe_barrier(PIPE_ALL);
        dsb(DSB_DDR);
        ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, pto::SYNC_AIC_FLAG));
        wait_flag_dev(PIPE_S, pto::SYNC_AIC_FLAG);
        set_intra_block(PIPE_S, ContextProjLocal);
        if (first_attention) {
            const auto& first = bind<DraftAttentionBinding>(first_attention);
            if (first.mla_v9) resident::prime_attention_layout<true>(first.mk1, cluster);
            else resident::prime_attention(first.mk1, cluster);
        }
    } else {
        ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, pto::SYNC_AIC_FLAG));
        if (first_attention) {
            const auto& first = bind<DraftAttentionBinding>(first_attention);
            if (first.mla_v9) resident::prime_attention_layout<true>(first.mk1, cluster);
            else resident::prime_attention(first.mk1, cluster);
        }
        wait_flag_dev(PIPE_S, pto::SYNC_AIC_FLAG);
    }
#endif
    // Lightweight AIV->AIC handoff replaces final full-MIX join() (~5 us saved).
#ifdef __DAV_VEC__
    pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
    pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
    if (role == 1) set_intra_block(PIPE_S, 14);
#else
    wait_intra_block(PIPE_S, 14);
    dsb(DSB_DDR);
#endif
}

namespace {
struct DraftMlaFront : mk1::NoFrontOverlap {
    __aicore__ void window_history() const {}
};

#if defined(__DAV_CUBE__)
__aicore__ __attribute__((noinline)) void stage_draft_o(const int64_t* back, int block)
{
    PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
    mk1::prefetch_rebound_output(back, block);
    if (block < mk1::OaOwners) mk1::ob_weights<2, 4, true, true, true>(back, block, true);
}
#endif

__aicore__ __attribute__((noinline)) void draft_mla_v9(
    const __gm__ DraftAttentionBinding& slot, int layer, int block,
    const resident::HcMergeHook& hc, __gm__ bfloat16_t* wire, bool primed
#if defined(DSV41_K7_DRAFT_FRONTIERS) && DSV41_PROFILE_MODE == 1
    , uint64_t* frontiers
#endif
    )
{
    using namespace dsv41;
    static_assert(kDraftMlaDescriptors == mk1_abi::FullDescriptorCount);
    const auto& source = bind<DraftMlaPacket>(slot.mk1);
    int64_t in[mk1_abi::FullDescriptorCount];
    for (int i = 0; i < mk1_abi::FullDescriptorCount; ++i) in[i] = source.descriptors[i];
    const auto scale = source.merge_scale_rows;
    auto* inverse = reinterpret_cast<__gm__ float*>(source.query_inverse);
    // Layer 0 was normalized during prepare_context (prenorm_ready=true).
    // Layers 1..2 receive direct in-UB InputRmsReady from preceding H1!
    const bool prenorm_ready = (layer == 0);
    const bool input_rms_ready = (layer > 0);
    mk1::front<true, true, DraftMlaFront, mk1::NoFrontProbe, true, false, true, false, true>(
        in, block, false, prenorm_ready, primed, {}, true, {}, inverse, input_rms_ready);
#if defined(__DAV_VEC__)
    // Retire carried H1 deferred residual (already finished ~12 us ago during Q-A/QNorm!)
    // before pre_arrive_attend (FFTS 0..7) so hc(block, 0) has 0.0 us wait!
    if (layer > 0) {
        wait_flag_dev(PIPE_S, hc640::H1ResidualReadyAiv);
        dsb(DSB_DDR);
        if (get_subblockid() == 1) set_intra_block(PIPE_S, hc640::H0ResidualReadyLocal);
    }
#elif defined(__DAV_CUBE__)
    // Move hc(block, 0) OUT of Q-B -> Window critical path! Start Window immediately
    // after 4-group QueryGroup retirement + WindowLocal (~4.5 us/L earlier!).
    constexpr int QueryGroup = 11;
    const int own = block / 8;
    for (int group = 0; group < 4; ++group)
        if (group != own) ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, QueryGroup + group));
    if (block % 4 == 3) wait_intra_block(PIPE_S, mk1::RopeRetired + 16);
    dsb(DSB_DDR);
    ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, QueryGroup + own));
    for (int group = 0; group < 4; ++group) wait_flag_dev(PIPE_MTE2, QueryGroup + group);
    wait_intra_block(PIPE_S, mk1::WindowLocal + 16);
    dsb(DSB_DDR);
#endif
#if defined(DSV41_K7_DRAFT_FRONTIERS) && DSV41_PROFILE_MODE == 1
    if (frontiers) frontiers[0] = get_sys_cnt();
#endif
    auto* window = reinterpret_cast<__gm__ Tensor*>(in[24]);
    const auto rows_dim = static_cast<int64_t>(__builtin_cce_ld_dev(
        reinterpret_cast<__gm__ uint32_t*>(&window->shapes[window->ndims - 2]), 0));
    const int64_t attention[] = {in[19], in[24], in[40], in[41], in[42], in[43], in[44],
        in[26], in[27], in[28], in[29], in[21], in[22], kStepRows, 8, 16,
        rows_dim, rows_dim};
    const int64_t back[] = {in[26], in[27], in[28], in[29], in[30], in[21], in[22], in[3],
        in[31], in[32], in[33], in[34], in[35], in[36], in[37], in[38], in[39]};
    mk1_stage_attend::pre_arrive_attend(block);
    mk1_stage_attend::window_k7({attention, block, mk1::Clusters}, block, true);
    // Producer-driven early dispatch: wake AIV Merge IMMEDIATELY after Window!
    // Overlap hc(block, 0) + stage_draft_o + stage_first_ob_right with AIV Merge (~6 us)!
    mk1_stage_attend::row_attend_ready(block);
#if defined(__DAV_CUBE__)
    if (layer > 0) {
        wait_intra_block(PIPE_S, hc640::H0ResidualReadyLocal + 16);
        dsb(DSB_DDR);
    }
    PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
    hc(block, 0);
    stage_draft_o(back, block);
    if (block >= mk1::OaOwners) mk1::stage_first_ob_right();
#endif
#if defined(DSV41_K7_DRAFT_FRONTIERS) && DSV41_PROFILE_MODE == 1
    if (frontiers) frontiers[1] = get_sys_cnt();
#endif
    const resident::ResidentMerge merge{hc, 0
#if defined(__DAV_VEC__) && defined(DSPARK_RESIDENT_MERGE_ROW_HEAD)
        , scale, true
#endif
    };
    mk1::back<true, true, true, true, true, true>(back, block, mk1_stage_attend::PartialHeads,
        true, merge, kStepRows, wire, {}, 0, 0, scale);
    mk1_stage_attend::retire_attend(block);
}
}  // namespace

__aicore__ void EngineStages::attention(uint64_t packet, int layer, int cluster, int role
#if defined(DSV41_K7_DRAFT_FRONTIERS) && DSV41_PROFILE_MODE == 1
                                       , uint64_t* frontiers
#endif
                                       ) const {
    using namespace dsv41::aux;
    const auto& slot = bind<DraftAttentionBinding>(packet);
    const auto epoch = static_cast<uint32_t>(__builtin_cce_ld_dev(pointer<uint32_t>(slot.hc_epoch), 0)) + 2 * layer;
    if (layer == 0) resident::hc_fresh_squares(slot.hc, cluster, role);
    __gm__ bfloat16_t* wire = nullptr;
#if defined(__DAV_CUBE__)
    wire = hc640::wire(slot.mesh_post, epoch);
#endif
    const resident::HcMergeHook hc{slot.hc, slot.hc_notice, epoch, layer != 0};
    const bool primed = layer == 0 || slot.input_ready != 0;
    if (slot.mla_v9) {
        draft_mla_v9(slot, layer, cluster, hc, wire, primed
#if defined(DSV41_K7_DRAFT_FRONTIERS) && DSV41_PROFILE_MODE == 1
            , frontiers
#endif
        );
#ifdef DSV41_K7_DRAFT_HC640
        if (pointer<int64_t>(slot.mesh_post)[16] == 1) {
            hc640::publish_attn_wire(cluster);
            return;
        }
#endif
    } else resident::resident_attention(slot.mk1, cluster, kStepRows, false, 0,
        hc, resident::NoSourceBridge{}, false, wire, primed
#if defined(DSV41_K7_DRAFT_FRONTIERS) && DSV41_PROFILE_MODE == 1
        , frontiers
#endif
        );
    resident::release_wire();
}

__aicore__ __attribute__((noinline)) void EngineStages::collective(
    uint64_t packet, int phase, int cluster, int role, runtime::TargetTrace* trace) const {
    const auto& binding = bind<runtime::DraftCollectiveBinding>(packet);
    const auto& slot = binding.layout;
    using namespace dsv41::aux;
    const uint32_t epoch = static_cast<uint32_t>(__builtin_cce_ld_dev(pointer<uint32_t>(slot.hc_epoch), 0));
#if defined(__DAV_CUBE__)
    // The preceding W2 has retired, so the next attention owns these L1 slots.
    // Its activation is acquired separately after the H1 AIV writers finish.
    if (binding.next_moe) {
        const auto& next = bind<DraftMoeBinding>(binding.next_moe);
        dsv41::mk2::Lane lane(dsv41::mk2::stage_args(next.native_descriptors), cluster, role, true);
        dsv41::mk2::gate_and_shared<kDraftExperts, ::GateOperandState::PrefetchWeights>(lane);
    }
    if (binding.next_attention_packed)
        resident::prime_attention_layout<true>(binding.next_attention, cluster);
    else
        resident::prime_attention(binding.next_attention, cluster);
#endif
#ifdef DSV41_K7_DRAFT_HC640
#if defined(__DAV_VEC__)
    if (binding.streamed) {
        hc640::consume(binding, cluster, role, epoch + phase, fault, {trace, phase});
    } else if (cluster == 0 && role == 1) {
        __builtin_cce_st_dev(0x40u, pointer<uint32_t>(fault), 0);
    }
#endif
    const hc640::Trace boundary{trace, phase};
    const auto begin = boundary.begin();
    hc640::retire(role);
    boundary.end(begin, kStageDraftHcRetire);
#else
    resident::mesh_resident<kStepRows, kStepRows>(slot.send, slot.post, slot.normalize,
        cluster, role, slot.notice, epoch + phase, slot.squares, slot.tap);
#if defined(__DAV_VEC__)
    auto* post = reinterpret_cast<__gm__ int64_t*>(slot.post);
    auto* mesh_fault = resident::mesh_data<uint32_t>(post, 15);
    if (__builtin_cce_ld_dev(mesh_fault + cluster, 0))
        __builtin_cce_st_dev(0x40u, pointer<uint32_t>(fault), 0);
#endif
#endif
}

#if defined(__DAV_VEC__)
__aicore__ inline bool select_route_row(dsv41::mk2::Lane& lane, int row, uint32_t scale_bits,
    pto::Tile<pto::TileType::Vec, int32_t, 1, kDraftRouteWords>& output)
{
    using namespace dsv41::mk2;
    mk2_route::Table<int32_t, mk2_route::MaxRows, mk2_route::RouteStride> ids(1);
    mk2_route::Table<float, mk2_route::MaxRows, mk2_route::RouteStride> gains(1);
    TASSIGN(ids, mk2_route::IdsUb);
    TASSIGN(gains, mk2_route::WeightsUb);
    mk2_route::select<kDraftExperts, true>(dsv41::data<float>(lane.args, GateParts) + row * kDraftExperts,
        dsv41::data<float>(lane.args, Bias), 1, kDraftTopK, __builtin_bit_cast(float, scale_bits), ids, gains);
    TASSIGN(output, 0);
    bool valid = true;
    for (int choice = 0; choice < kDraftTopK; ++choice) {
        const int id = ids.GetValue(choice);
        const auto gain = __builtin_bit_cast(uint32_t, gains.GetValue(choice));
        const bool legal = static_cast<uint32_t>(id) < kDraftExperts && (gain & 0x7f800000u) != 0x7f800000u;
        output.SetValue(choice, legal ? id : -1);
        output.SetValue(kDraftTopK + choice, legal ? __builtin_bit_cast(int32_t, gain) : 0);
        valid &= legal;
    }
    for (int word = 2 * kDraftTopK; word < kDraftRouteWords; ++word) output.SetValue(word, 0);
    return valid;
}

__aicore__ __attribute__((noinline)) void publish_route_row(dsv41::mk2::Lane& lane, int row,
                                        const __gm__ DraftMoeBinding& slot, uint64_t fault)
{
    using namespace pto;
    Tile<TileType::Vec, int32_t, 1, kDraftRouteWords> output;
    if (!select_route_row(lane, row, slot.route_scale_bits, output))
        __builtin_cce_st_dev(0x80u, dsv41::aux::pointer<uint32_t>(fault), 0);
    dsv41::GM<int32_t, 1, kDraftRouteWords> destination(
        dsv41::aux::pointer<int32_t>(slot.route_rows) + row * kDraftRouteWords);
    PtoSetWaitFlag<PIPE_S, PIPE_MTE3>();
    TSTORE(destination, output);
}

using DraftRouteRows = pto::Tile<pto::TileType::Vec, uint32_t, 1, kSpecDraftTokens * kDraftRouteWords>;

__aicore__ __attribute__((noinline)) void publish_direct_plan(__gm__ int64_t* args, DraftRouteRows& route,
    const uint32_t (&present)[kDraftExperts / 32], const uint8_t (&first)[kDraftExperts],
    const uint8_t (&next)[kDraftRouteEdges])
{
    auto* counts = dsv41::data<uint32_t>(args, 8);
    auto* indices = dsv41::data<uint32_t>(args, 2);
    auto* masks = dsv41::data<uint32_t>(args, 9);
    auto* restore = reinterpret_cast<__gm__ uint64_t*>(dsv41::data<uint32_t>(args, 16));
    auto* geometry = reinterpret_cast<__gm__ uint64_t*>(dsv41::data<uint32_t>(args, 17));
    int active = 0, rows = 0, jobs = 0;
    for (int word = 0; word < kDraftExperts / 32; ++word) {
        for (uint32_t bits = present[word]; bits; bits &= bits - 1) {
            const auto expert = static_cast<uint32_t>(word * 32 + __builtin_ctz(bits));
            uint32_t mask = 0;
            uint32_t gain[kSpecDraftTokens]{};
            for (int edge = first[expert]; edge != kDraftRouteEdges; edge = next[edge]) {
                const int token = edge / kDraftTopK, choice = edge % kDraftTopK;
                mask |= 1u << token;
                gain[token] = route.GetValue(token * kDraftRouteWords + kDraftTopK + choice);
            }
            int packed = 0;
            for (uint32_t left = mask; left; left &= left - 1) {
                const auto token = static_cast<uint32_t>(__builtin_ctz(left));
                const uint64_t pair = (uint64_t{gain[token]} << 32) | token;
                __builtin_cce_st_dev(pair, restore + active * kStepRows + packed, 0);
                ++packed;
            }
            // combine() stops at the first sentinel, so trailing records are dead.
            __builtin_cce_st_dev(uint64_t{UINT32_MAX}, restore + active * kStepRows + packed, 0);
            const int physical = (packed * kTopKExperts + 15) / 16 * 16;
            const uint64_t shape = (uint64_t{static_cast<uint32_t>(rows)} << 32) | static_cast<uint32_t>(physical);
            __builtin_cce_st_dev(shape, geometry + active * kStepRows, 0);
            __builtin_cce_st_dev(expert, indices + active, 0);
            __builtin_cce_st_dev(mask, masks + active, 0);
            rows += physical;
            jobs += packed;
            ++active;
        }
    }
    const uint64_t totals = (uint64_t{static_cast<uint32_t>(jobs)} << 32) | static_cast<uint32_t>(rows);
    __builtin_cce_st_dev(totals, geometry + 1, 0);
    __builtin_cce_st_dev(static_cast<uint32_t>(rows), counts + 1, 0);
    __builtin_cce_st_dev(static_cast<uint32_t>(jobs), counts + 2, 0);
    dsb(DSB_DDR);
    bool valid = active > 0 && jobs == kDraftRouteEdges && rows >= active * 16 && rows <= kDraftW2Rows;
    if (valid) {
        const uint64_t head = __builtin_cce_ld_dev(geometry, 0);
        const uint64_t tail = __builtin_cce_ld_dev(geometry + (active - 1) * kStepRows, 0);
        valid = (head >> 32) == 0 && static_cast<uint32_t>(head) >= 16 &&
                (tail >> 32) + static_cast<uint32_t>(tail) == static_cast<uint32_t>(rows);
    }
    __builtin_cce_st_dev(valid ? static_cast<uint32_t>(active) : 0u, counts, 0);
    dsb(DSB_DDR);
}

__aicore__ __attribute__((noinline)) void compact_draft_routes(__gm__ int64_t* args, uint64_t route_rows, bool pipeline)
{
    using namespace pto;
    constexpr int Edges = kSpecDraftTokens * kDraftTopK;
    constexpr int RowWords = kSpecDraftTokens * kDraftRouteWords;
    DraftRouteRows route;
    TASSIGN(route, 0);
    dsv41::GM<uint32_t, 1, RowWords> source(dsv41::aux::pointer<uint32_t>(route_rows));
    TLOAD(route, source);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_S>();

    // Link the picks for each expert, visiting only the present IDs.
    // Prepend in reverse choice order to preserve the original last gain
    // if the selector ever repeats an expert for the same row.
    uint32_t present[kDraftExperts / 32]{};
    uint8_t first[kDraftExperts], next[Edges];
    for (int edge = Edges - 1; edge >= 0; --edge) {
        const int row = edge / kDraftTopK, choice = edge % kDraftTopK;
        const uint32_t expert = route.GetValue(row * kDraftRouteWords + choice);
        if (expert >= kDraftExperts) continue;
        const uint32_t bit = 1u << (expert % 32);
        auto& bits = present[expert / 32];
        next[edge] = bits & bit ? first[expert] : Edges;
        first[expert] = edge;
        bits |= bit;
    }

    if (pipeline) {
        publish_direct_plan(args, route, present, first, next);
        return;
    }

    constexpr int Aligned = (Edges + 7) / 8 * 8;
    static_assert(Aligned <= dsv41::mk2::RouteSlots && kStepRows <= 16);
    using PackedIds = Tile<TileType::Vec, uint32_t, 1, Aligned>;
    using PackedGains = Tile<TileType::Vec, uint32_t, Aligned, 16, BLayout::RowMajor, DYNAMIC, 16>;
    PackedIds indices, masks;
    int active_rows = 0;
    for (const auto bits : present) active_rows += __builtin_popcount(bits);
    auto* counts = dsv41::data<uint32_t>(args, 8);
    if (!active_rows) {
        __builtin_cce_st_dev(0u, counts, 0);
        dsb(DSB_DDR);
        return;
    }
    PackedGains gains(active_rows);
    TASSIGN(indices, 256);
    TASSIGN(masks, 512);
    TASSIGN(gains, 768);
    TEXPANDS(indices, 0u);
    TEXPANDS(masks, 0u);
    TEXPANDS(gains, 0u);
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
    int active = 0;
    for (int word = 0; word < kDraftExperts / 32; ++word) {
        for (uint32_t bits = present[word]; bits; bits &= bits - 1) {
            const int expert = word * 32 + __builtin_ctz(bits);
            uint32_t mask = 0;
            uint32_t gain[kStepRows]{};
            for (int edge = first[expert]; edge != Edges; edge = next[edge]) {
                const int row = edge / kDraftTopK, choice = edge % kDraftTopK;
                mask |= 1u << row;
                gain[row] = route.GetValue(row * kDraftRouteWords + kDraftTopK + choice);
            }
            indices.SetValue(active, static_cast<uint32_t>(expert));
            masks.SetValue(active, mask);
            for (int row = 0; row < kStepRows; ++row)
                gains.SetValue(active * 16 + row, gain[row]);
            ++active;
        }
    }
    using GainRows = dsv41::GM<uint32_t, DYNAMIC, 16>;
    dsv41::GM<uint32_t, 1, Aligned> indices_gm(dsv41::data<uint32_t>(args, 2));
    dsv41::GM<uint32_t, 1, Aligned> masks_gm(dsv41::data<uint32_t>(args, 9));
    GainRows gains_gm(dsv41::data<uint32_t>(args, 14), {active, 16}, {active, 16});
    PtoSetWaitFlag<PIPE_S, PIPE_MTE3>();
    TSTORE(indices_gm, indices);
    TSTORE(masks_gm, masks);
    TSTORE(gains_gm, gains);
    PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    __builtin_cce_st_dev(static_cast<uint32_t>(active), counts, 0);
    dsb(DSB_DDR);
}

#endif

__aicore__ uint32_t EngineStages::moe(uint64_t packet, int layer, int cluster, int role) const {
    const auto& slot = bind<DraftMoeBinding>(packet);
    using namespace dsv41::mk2;
    Lane lane(stage_args(slot.native_descriptors), cluster, role, true);
    if (!slot.route_rows) {
        if (cluster == 0 && role == 1)
            __builtin_cce_st_dev(0x80u, dsv41::aux::pointer<uint32_t>(fault), 0);
        return 0;
    }
    const auto epoch = static_cast<uint32_t>(
        __builtin_cce_ld_dev(dsv41::aux::pointer<uint32_t>(slot.hc_epoch), 0)) + layer * 2 + 1;
    const resident::HcMergeHook hc{slot.hc, slot.hc_notice, epoch, true};

    if (slot.reserved) {
        // Pillar A: Full async Draft MoE pipeline (Step 2.5):
        //   1. Decouple Top3+Compact (0.98 us, DraftRouteFfts=12) from SharedActivation (SharedActFfts=13)
        //      so W13 launches ~10 us earlier without waiting for SharedActivation, H0Residual, or hc(0)!
        //   2. Hide hc(cluster, 0) (4.5 us) + shared_down (2.5 us) inside the W13->W2 gap!
        //   3. AIV1 fires publish_moe_wire() BEFORE hc(cluster, 2) so H1 MoeWireReady never stalls on Sinkhorn!
        constexpr int GateFfts = 8;
        constexpr int SharedFfts = 9;
        constexpr int GateLocal = 8;
        constexpr int SharedLocal = 9;
        constexpr int DraftRouteFfts = 12;
        constexpr int SharedActFfts = 13;
#if defined(__DAV_CUBE__)
        const bool is_gate = cluster < 16;  // GateCubes = 4 * 4 = 16
        if (!is_gate) ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, GateFfts));
        if (is_gate) ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, SharedFfts));
        gate_and_shared<kDraftExperts, GateOperandState::WeightsStaged>(lane);
        dsb(DSB_DDR);
        ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, is_gate ? GateFfts : SharedFfts));
        wait_flag_dev(PIPE_FIX, SharedFfts);
        if (cluster >= Rows && cluster < Rows + SharedWidth / dsv41::KTile)
            set_intra_block(PIPE_FIX, SharedLocal);
        wait_flag_dev(PIPE_FIX, GateFfts);
        if (cluster == 0) set_intra_block(PIPE_FIX, GateLocal);

        // Start W13 the instant 1-AIV Top3+Compact retires (0.98 us)!
        wait_intra_block(PIPE_S, DraftRouteFfts);
        dsb(DSB_DDR);
        const auto active = dsv41_k7::moe::run_draft_w13_cube(slot.grouped_tp8, cluster);

        // Hide hc_projection:1 inside the W13 -> W2 wait bubble (L1 is free after W13!).
        wait_intra_block(PIPE_S, hc640::H0ResidualReadyLocal + 16);
        dsb(DSB_DDR);
        hc(cluster, 0);

        // Acquire SharedActivation (already finished during W13) and run W2 (shared_down before DraftW2Intra!).
        wait_intra_block(PIPE_S, SharedActFfts);
        dsb(DSB_DDR);
        dsv41_k7::moe::run_draft_w2_cube(slot.grouped_tp8, cluster, active);
        return active;
#elif defined(__DAV_VEC__)
        auto* grouped = stage_args(slot.grouped_tp8);
        const bool is_router = (role == 1 && cluster == 0);
        const bool is_shared_act = (role == 1 && cluster >= Rows && cluster < Rows + SharedWidth / dsv41::KTile);
        if (!is_router) {
            ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, DraftRouteFfts));
        } else {
            if (slot.mesh_post) {
                auto* post = reinterpret_cast<__gm__ int64_t*>(slot.mesh_post);
                const auto index = post[16] == 1 ? 0 : draft_hc_bank(resident::mesh_expected(post));
                __builtin_cce_st_dev(uint64_t{index * kStepRows},
                                     reinterpret_cast<__gm__ uint64_t*>(grouped) + 26, 0);
            }
            wait_intra_block(PIPE_S, GateLocal);
            dsb(DSB_DDR);
            fast::draft_select_and_compact_128(
                dsv41::data<float>(lane.args, GateParts),
                dsv41::data<float>(lane.args, Bias),
                grouped, slot.route_scale_bits, fault);
            ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, DraftRouteFfts));
        }
        wait_flag_dev(PIPE_S, DraftRouteFfts);
        if (role == 1) set_intra_block(PIPE_S, DraftRouteFfts);

        // Balance H0ResidualReadyAiv (#7) on Vec0 (Vec1 consumed it in H0).
        if (role == 1) wait_flag_dev(PIPE_S, hc640::H0ResidualReadyAiv);

        if (!is_shared_act) {
            ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, SharedActFfts));
        } else {
            wait_intra_block(PIPE_S, SharedLocal);
            dsb(DSB_DDR);
            mk2_shared_activation::mk2_shared_activate_entry(stage_args(slot.shared_activation));
            pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
            dsb(DSB_DDR);
            ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, SharedActFfts));
        }
        wait_flag_dev(PIPE_S, SharedActFfts);
        if (role == 1) set_intra_block(PIPE_S, SharedActFfts);

        const auto active = dsv41_k7::moe::run_draft_mk2_tp8_s8(slot.grouped_tp8, cluster, role);
        // AIV1 does not write MoE wire: publish MoeWireReady IMMEDIATELY before hc(cluster, 2)
        // so H1 never stalls on hc_sinkhorn (~5 us/L saved across 3L)!
        hc640::publish_moe_wire();
        if (role == 2) hc(cluster, role);
        if (cluster == 0 && role == 1 && !active)
            __builtin_cce_st_dev(0x200u, dsv41::aux::pointer<uint32_t>(fault), 0);
        return active;
#endif
    }

#if defined(__DAV_CUBE__)
    gate_and_shared<kDraftExperts, GateOperandState::LoadAll>(lane);
#elif defined(__DAV_VEC__)
    if (role == 2 && cluster < kStepRows)
        dsv41_k7::moe::prepare_draft_moe_token(slot.grouped_tp8, cluster);
#endif
    resident::release_wire();
#if defined(__DAV_VEC__)
    constexpr int DraftRouteCredit = 6;
    if (role == 1 && cluster < kSpecDraftTokens) {
        publish_route_row(lane, cluster, slot, fault);
        pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
        dsb(DSB_DDR);
    }
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, DraftRouteCredit));
    if (cluster == Router && role == 1) {
        wait_flag_dev(PIPE_S, DraftRouteCredit);
        auto* grouped = stage_args(slot.grouped_tp8);
        compact_draft_routes(grouped, slot.route_rows, grouped[kPipelineLayoutArg] != 0);
    }
#endif
    hc(cluster, role);
#if defined(__DAV_VEC__)
    if (role == 1 && cluster >= Rows && cluster < Rows + SharedWidth / dsv41::KTile)
        mk2_shared_activation::mk2_shared_activate_entry(stage_args(slot.shared_activation));
    if (cluster != Router || role != 1) wait_flag_dev(PIPE_S, DraftRouteCredit);
#endif
#if defined(__DAV_VEC__)
    if (cluster == 0 && role == 1 && slot.mesh_post) {
        auto* post = reinterpret_cast<__gm__ int64_t*>(slot.mesh_post);
        const auto index = post[16] == 1 ? 0 : draft_hc_bank(resident::mesh_expected(post));
        auto* args = stage_args(slot.grouped_tp8);
        __builtin_cce_st_dev(uint64_t{index * kStepRows},
                             reinterpret_cast<__gm__ uint64_t*>(args) + 26, 0);
    }
#endif
    resident::join();
    const auto active = dsv41_k7::moe::run_draft_mk2_tp8_s8(slot.grouped_tp8, cluster, role);
    resident::release_wire_aiv();
    return active;
}

}  // namespace dsv41_k7::draft
