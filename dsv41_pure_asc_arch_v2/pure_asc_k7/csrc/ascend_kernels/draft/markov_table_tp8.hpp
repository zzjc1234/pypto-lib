#pragma once
#include <dsv41_k7/draft_if.hpp>

#ifdef __CCE_AICORE__
namespace dsv41_k7::draft::markov_table {
using namespace dsv41;
using namespace dsv41::aux;
using namespace dsv41::aux::markov_projection;

constexpr int Vocabulary = kVocabPerRank;
constexpr int GlobalVocabulary = kMarkovPredecessorRows;
static_assert(Vocabulary % 64 == 32 && GlobalVocabulary % M == 0);
static_assert(GlobalVocabulary == ModelVocabSize);
using Packet = MarkovPacket<kSpecDraftTokens>;

#ifdef __DAV_CUBE__
template <int Columns>
__aicore__ inline void store_panel(__gm__ float* output, int tile)
{
    Acc<Columns> result;
    TASSIGN(result, 0);
    project_retained(result, tile, 0);
    store_acc<float, Columns, M, pto::TStoreL2Hint::NotAllocClean>(result, output, Vocabulary);
}

__aicore__ __attribute__((noinline)) inline void build(
    __gm__ bfloat16_t* previous, __gm__ bfloat16_t* weight, __gm__ float* table, int cluster)
{
    int tile = 0;
    for (int col = cluster * VocabTile; col < Vocabulary; col += kNumClusters * VocabTile, ++tile) {
        if (col + VocabTile <= Vocabulary) prime_panel<VocabTile>(weight + col * Rank, tile);
        else prime_panel<32>(weight + col * Rank, tile);
    }
    for (int row = 0; row < GlobalVocabulary; row += M) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            MatNZ<bfloat16_t, M, Chunk> a;
            TASSIGN(a, half * M * Chunk * sizeof(bfloat16_t));
            dsv41::GM<bfloat16_t, M, Chunk> source(previous + row * Rank + half * Chunk, {M, Chunk}, {M, Rank});
            TLOAD(a, source);
        }
        PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE1>();
        int slot = 0;
        for (int col = cluster * VocabTile; col < Vocabulary; col += kNumClusters * VocabTile, ++slot) {
            auto* out = table + int64_t{row} * Vocabulary + col;
            if (col + VocabTile <= Vocabulary) store_panel<VocabTile>(out, slot);
            else store_panel<32>(out, slot);
        }
        PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
    }
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
}
#endif

#ifdef __DAV_VEC__
using ShardTile = pto::Tile<pto::TileType::Vec, float, 1, 512>;
using WinnerTile = pto::Tile<pto::TileType::Vec, uint32_t, 1, 8>;

// Vector argmax over `width` (<= 512, multiple of 32) columns of (bias + logits)
// starting at `base_col`, keeping lowest token ID on exact ties.
__tf__ __aicore__ inline void shard_argmax_vf(
    ShardTile::TileDType __in__ bias,
    ShardTile::TileDType __in__ logits,
    WinnerTile::TileDType __out__ result,
    uint32_t base_col, uint16_t width)
{
    auto* b = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(bias));
    auto* x = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(logits));
    auto* output = reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(result));
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
        const auto tail = pset_b32(PAT_VL32);
        const auto scalar = pset_b32(PAT_VL1);
        RegTensor<float> best, left, right, sum;
        RegTensor<int32_t> ids, run, invalid, picked;
        vbr(invalid, INT32_MAX);
        vci(run, static_cast<int32_t>(base_col), INC_ORDER);
        vlds(left, b, 0, NORM);
        vlds(right, x, 0, NORM);
        vadd(best, left, right, full, MODE_ZEROING);
        ids = run;
        const uint16_t full_end = width & ~uint16_t{63};
        for (uint16_t col = 64; col < full_end; col += 64) {
            vlds(left, b, col, NORM);
            vlds(right, x, col, NORM);
            vadd(sum, left, right, full, MODE_ZEROING);
            vadds(run, run, 64, full, MODE_ZEROING);
            MaskReg improved;
            vcmp_gt(improved, sum, best, full);
            vsel(ids, run, ids, improved);
            vsel(best, sum, best, improved);
        }
        if (width > full_end) {
            vlds(left, b, full_end, NORM);
            vlds(right, x, full_end, NORM);
            vadd(sum, left, right, tail, MODE_ZEROING);
            vadds(run, run, 64, full, MODE_ZEROING);
            MaskReg improved;
            vcmp_gt(improved, sum, best, tail);
            vsel(ids, run, ids, improved);
            vsel(best, sum, best, improved);
        }
        MaskReg ties;
        vcmax(sum, best, full);
        vdup(sum, sum, full, POS_LOWEST, MODE_ZEROING);
        vcmp_eq(ties, best, sum, full);
        vsel(ids, ids, invalid, ties);
        vcmin(picked, ids, full, MODE_ZEROING);
        vsts(reinterpret_cast<RegTensor<uint32_t>&>(picked), output, 0, ONEPT_B32, scalar);
        vsts(reinterpret_cast<RegTensor<uint32_t>&>(sum), output + 1, 0, ONEPT_B32, scalar);
    }
}

// Inline per-tile argmax accumulator used during Draft LM Head for Round 0!
// Supports Half == 64 (full 128-col tile) and Half == 16 (tail 32-col tile).
template <int Half>
__tf__ __aicore__ inline void merge_markov_tile_vf(
    __ubuf__ float* logits_row0, __ubuf__ float* bias_slice,
    __ubuf__ float* best_score_ub, __ubuf__ int32_t* best_id_ub,
    int32_t base_col, bool first_tile)
{
    static_assert(Half == 64 || Half == 16);
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
        MaskReg active;
        if constexpr (Half == 64) active = pset_b32(PAT_ALL);
        else active = pset_b32(PAT_VL16);
        const auto scalar = pset_b32(PAT_VL1);
        RegTensor<float> best, left, right, sum;
        RegTensor<int32_t> ids, run, invalid, picked;
        vbr(invalid, INT32_MAX);
        vci(run, base_col, INC_ORDER);
        vlds(left, bias_slice, 0, NORM);
        vlds(right, logits_row0, 0, NORM);
        vadd(best, left, right, active, MODE_ZEROING);
        ids = run;
        if constexpr (Half < 64) {
            RegTensor<float> neg_inf;
            vbr(neg_inf, -3.402823466e38f);
            vsel(best, best, neg_inf, active);
        }
        MaskReg ties;
        vcmax(sum, best, full);
        vdup(sum, sum, full, POS_LOWEST, MODE_ZEROING);
        vcmp_eq(ties, best, sum, full);
        vsel(ids, ids, invalid, ties);
        vcmin(picked, ids, full, MODE_ZEROING);

        if (!first_tile) {
            RegTensor<float> prev_s;
            RegTensor<int32_t> prev_id;
            vlds(prev_s, best_score_ub, 0, BRC_B32);
            vlds(prev_id, best_id_ub, 0, BRC_B32);
            MaskReg better, eq, smaller_id, take_new;
            vcmp_gt(better, sum, prev_s, scalar);
            vcmp_eq(eq, sum, prev_s, scalar);
            vcmp_lt(smaller_id, picked, prev_id, scalar);
            pand(take_new, eq, smaller_id, scalar);
            por(take_new, better, take_new, scalar);
            vsel(sum, sum, prev_s, take_new);
            vsel(picked, picked, prev_id, take_new);
        }
        vsts(sum, best_score_ub, 0, ONEPT_B32, scalar);
        vsts(picked, best_id_ub, 0, ONEPT_B32, scalar);
    }
}

using RowTile = Tile<TileType::Vec, float, 1, Vocabulary, BLayout::RowMajor, 1, Vocabulary>;
using Cand64Tile = Tile<TileType::Vec, float, 1, 64, BLayout::RowMajor, 1, 64>;
using Cand64IdTile = Tile<TileType::Vec, int32_t, 1, 64, BLayout::RowMajor, 1, 64>;
inline constexpr int RowBytes = Vocabulary * sizeof(float);
static_assert(3 * RowBytes + 32 <= 248 * 1024);

__tf__ __aicore__ inline void fold_64_winners_vf(
    Cand64Tile::TileDType __in__ scores_arg,
    Cand64IdTile::TileDType __in__ ids_arg,
    WinnerTile::TileDType __out__ out_arg)
{
    auto* sc = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(scores_arg));
    auto* id = reinterpret_cast<__ubuf__ int32_t*>(__cce_get_tile_ptr(ids_arg));
    auto* out = reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(out_arg));
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
        const auto scalar = pset_b32(PAT_VL1);
        RegTensor<float> vals, best;
        RegTensor<int32_t> ids, invalid, picked;
        vbr(invalid, INT32_MAX);
        vlds(vals, sc, 0, NORM);
        vlds(ids, id, 0, NORM);
        vcmax(best, vals, full);
        vdup(best, best, full, POS_LOWEST, MODE_ZEROING);
        MaskReg ties;
        vcmp_eq(ties, vals, best, full);
        vsel(ids, ids, invalid, ties);
        vcmin(picked, ids, full, MODE_ZEROING);
        vsts(reinterpret_cast<RegTensor<uint32_t>&>(picked), out, 0, ONEPT_B32, scalar);
        vsts(reinterpret_cast<RegTensor<uint32_t>&>(best), out + 1, 0, ONEPT_B32, scalar);
    }
}

__tf__ __aicore__ inline void rank_argmax(
    RowTile::TileDType __in__ bias, RowTile::TileDType __in__ logits,
    WinnerTile::TileDType __out__ result)
{
    auto* b = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(bias));
    auto* x = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(logits));
    auto* output = reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(result));
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
        const auto tail = pset_b32(PAT_VL32);
        const auto scalar = pset_b32(PAT_VL1);
        constexpr uint16_t Half = Vocabulary / 128 * 64;
        static_assert(2 * Half + 32 == Vocabulary);
        RegTensor<float> best, upper, left, right, sum, left1, right1, sum1;
        RegTensor<int32_t> ids, ids1, run, run1, invalid, picked;
        vbr(invalid, INT32_MAX);
        vci(run, 0, INC_ORDER);
        vci(run1, Half, INC_ORDER);
        vlds(left, b, 0, NORM);
        vlds(right, x, 0, NORM);
        vlds(left1, b, Half, NORM);
        vlds(right1, x, Half, NORM);
        vadd(best, left, right, full, MODE_ZEROING);
        vadd(upper, left1, right1, full, MODE_ZEROING);
        ids = run;
        ids1 = run1;
        for (uint16_t col = 64; col < Half; col += 64) {
            vlds(left, b, col, NORM);
            vlds(left1, b, col + Half, NORM);
            vlds(right, x, col, NORM);
            vlds(right1, x, col + Half, NORM);
            vadd(sum, left, right, full, MODE_ZEROING);
            vadd(sum1, left1, right1, full, MODE_ZEROING);
            vadds(run, run, 64, full, MODE_ZEROING);
            vadds(run1, run1, 64, full, MODE_ZEROING);
            MaskReg improved, improved1;
            vcmp_gt(improved, sum, best, full);
            vcmp_gt(improved1, sum1, upper, full);
            vsel(ids, run, ids, improved);
            vsel(ids1, run1, ids1, improved1);
            vsel(best, sum, best, improved);
            vsel(upper, sum1, upper, improved1);
        }
        vlds(left1, b, 2 * Half, NORM);
        vlds(right1, x, 2 * Half, NORM);
        vadd(sum1, left1, right1, tail, MODE_ZEROING);
        vadds(run1, run1, 64, full, MODE_ZEROING);
        MaskReg improved, ties;
        vcmp_gt(improved, sum1, upper, tail);
        vsel(ids1, run1, ids1, improved);
        vsel(upper, sum1, upper, improved);
        vcmp_gt(improved, upper, best, full);
        vsel(ids, ids1, ids, improved);
        vsel(best, upper, best, improved);
        vcmax(sum, best, full);
        vdup(sum, sum, full, POS_LOWEST, MODE_ZEROING);
        vcmp_eq(ties, best, sum, full);
        vsel(ids, ids, invalid, ties);
        vcmin(picked, ids, full, MODE_ZEROING);
        vsts(reinterpret_cast<RegTensor<uint32_t>&>(picked), output, 0, ONEPT_B32, scalar);
        vsts(reinterpret_cast<RegTensor<uint32_t>&>(sum), output + 1, 0, ONEPT_B32, scalar);
    }
}

__aicore__ inline void prime(const __gm__ Packet&, __gm__ const float*, runtime::TargetTrace*) {}

// Hybrid Markov 7-round scan on cluster 0 role 2 (ZERO per-round SYNCALL, ZERO LD.IO loops!):
//   - Round 0: 1-DMA TLOAD(256 B) + single vcmax/vcmin fold of 64 inline winners (~0.25 us)
//   - Rounds 1..6: double-buffered single-core rank_argmax (~3.8 us/round)
__aicore__ __attribute__((noinline)) inline void scan_hybrid(
    const __gm__ Packet& packet, __gm__ const float* table,
    __gm__ uint32_t* cand_scores, __gm__ uint32_t* cand_ids,
    runtime::TargetTrace* trace, bool inline_round0)
{
    constexpr int Stride = RowBytes + 128;
    static_assert(3 * Stride + 640 <= kAivUbUsableBytes);
    const auto& mesh = packet.mesh;
    auto* score_args = pointer<int64_t>(packet.score[0]);
    auto* logits = data<float>(score_args, 2);
    auto* fault = pointer<uint32_t>(mesh.fault);
    if (mesh.ranks != kTpWorldSize || mesh.rank >= kTpWorldSize ||
        score_args[6] != mesh.rank * Vocabulary || score_args[7] != Vocabulary) {
        __builtin_cce_st_dev(0x80u, fault, 0);
        return;
    }

    auto token = clamp_markov_token(static_cast<int32_t>(__builtin_cce_ld_dev(pointer<uint32_t>(packet.anchor), 0)));
    RowTile bias, current, next;
    WinnerTile result;
    TASSIGN(bias, 0);
    TASSIGN(result, 3 * Stride);

    if (!inline_round0) {
        TASSIGN(current, Stride);
        dsv41::GM<float, 1, Vocabulary> first(logits);
        TLOAD(current, first);
    }

    for (int step = 0; step < kSpecDraftTokens; ++step) {
        const auto start = trace ? trace->begin() : 0;
        uint32_t local_token = 0;
        uint32_t local_score = 0;
        if (step == 0 && inline_round0) {
            // Single 256-byte TLOAD + vector vcmax/vcmin fold of the 64 inline winners!
            Cand64Tile sc_ub;
            Cand64IdTile id_ub;
            TASSIGN(sc_ub, 3 * Stride + 64);
            TASSIGN(id_ub, 3 * Stride + 320);
            dsv41::GM<float, 1, 64> g_sc(reinterpret_cast<__gm__ float*>(cand_scores));
            dsv41::GM<int32_t, 1, 64> g_id(reinterpret_cast<__gm__ int32_t*>(cand_ids));
            TLOAD(sc_ub, g_sc);
            TLOAD(id_ub, g_id);
            PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
            fold_64_winners_vf(sc_ub.data(), id_ub.data(), result.data());
            PtoSetWaitFlag<PIPE_V, PIPE_S>();
            local_token = result.GetValue(0);  // already includes mesh.rank * Vocabulary!
            local_score = result.GetValue(1);
        } else {
            const int slot = (step & 1) + 1;
            TASSIGN(current, slot * Stride);
            dsv41::GM<float, 1, Vocabulary> source(const_cast<__gm__ float*>(table) + int64_t{token} * Vocabulary);
            TLOAD(bias, source);
            PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
            if (step + 1 < kSpecDraftTokens) {
                TASSIGN(next, (3 - slot) * Stride);
                dsv41::GM<float, 1, Vocabulary> upcoming(logits + (step + 1) * Vocabulary);
                TLOAD(next, upcoming);
            }
            rank_argmax(bias.data(), current.data(), result.data());
            PtoSetWaitFlag<PIPE_V, PIPE_S>();
            local_token = result.GetValue(0) + mesh.rank * Vocabulary;
            local_score = result.GetValue(1);
        }

        const int phase = mesh.phase + step;
        const uint32_t tag = markov_tag(mesh.epoch) << MarkovTokenBits;
        const uint64_t word = (uint64_t{tag | local_token} << 32) | local_score;
        auto* own = payload_slot<PairWords>(mesh, phase, mesh.rank);
        for (int peer = 0; peer < kTpWorldSize; ++peer) {
            if (peer != mesh.rank)
                __builtin_cce_st_dev(word, reinterpret_cast<__gm__ uint64_t*>(peer_address(own, mesh, peer)), 0);
        }
        dsb(DSB_DDR);
        // Overlap Round-1 logits[1] 64 KiB DMA with Round-0 HCCS peer wait!
        if (step == 0 && inline_round0) {
            wait_intra_block(PIPE_S, 12);
            dsb(DSB_DDR);
            TASSIGN(next, 2 * Stride);
            dsv41::GM<float, 1, Vocabulary> first1(logits + Vocabulary);
            TLOAD(next, first1);
        }
        const VocabWinner local{__builtin_bit_cast(float, local_score), static_cast<int>(local_token)};
        const auto winner = receive_markov_word(mesh, local, phase);
        const uint32_t score = __builtin_bit_cast(uint32_t, winner.score);
        const bool valid = static_cast<uint32_t>(winner.token) < GlobalVocabulary &&
                           (score & 0x7f800000u) != 0x7f800000u &&
                           (local_score & 0x7f800000u) != 0x7f800000u;
        if (!valid) __builtin_cce_st_dev(0x200u, fault, 0);
        token = valid ? winner.token : 0;
        const uint64_t predecessor = (uint64_t{mesh.epoch} << 32) | static_cast<uint32_t>(token);
        const auto& select = packet.select[step];
        __builtin_cce_st_dev(predecessor, pointer<uint64_t>(select.winner_ids), 0);
        __builtin_cce_st_dev(score, pointer<uint32_t>(select.winner_scores), 0);
        dsb(DSB_DDR);
        if (trace) trace->end(start, kStageMarkovTableRound, step);
    }
    dsb(DSB_DDR);
}
__aicore__ __attribute__((noinline)) inline bool wait_markov_winner(
    __gm__ uint64_t* winner_word, __gm__ uint32_t* fault, uint32_t epoch)
{
    const auto deadline = get_sys_cnt() + dsv41::aux::MeshTimeoutTicks;
    for (unsigned polls = 32;;) {
        const uint64_t w = __builtin_cce_ld_dev(winner_word, 0);
        if (static_cast<uint32_t>(w >> 32) == epoch) return true;
        if (--polls == 0) {
            if (get_sys_cnt() >= deadline || __builtin_cce_ld_dev(fault, 0)) return false;
            polls = 32;
        }
    }
}
#endif

__aicore__ inline void propose(const __gm__ Packet& packet, uint64_t table,
                              uint64_t cand_scores_addr, uint64_t cand_ids_addr,
                              int cluster, int role, runtime::TargetTrace* trace, bool inline_round0)
{
#ifdef __DAV_VEC__
    if (cluster == 0 && role == 2) {
        scan_hybrid(packet, reinterpret_cast<__gm__ const float*>(table),
                    reinterpret_cast<__gm__ uint32_t*>(cand_scores_addr),
                    reinterpret_cast<__gm__ uint32_t*>(cand_ids_addr),
                    trace, inline_round0);
    } else {
        if (inline_round0) {
            // Consume AIC Draft LM Head GM retirement credit on all other 63 AIVs.
            wait_intra_block(PIPE_S, 12);
            dsb(DSB_DDR);
        }
        // Overlap Rounds 0..5 confidence_from_predecessor on clusters 1..6 role 2!
        // (Step 6 runs right after Round 6; saves ~5 us post-round tail!)
        if (role == 2 && cluster >= 1 && cluster <= kSpecDraftTokens) {
            const int step = cluster - 1;
            const uint32_t epoch = packet.mesh.epoch;
            auto* fault = pointer<uint32_t>(packet.mesh.fault);
            auto* winner_word = pointer<uint64_t>(packet.select[step].winner_ids);
            if (wait_markov_winner(winner_word, fault, epoch) && !__builtin_cce_ld_dev(fault, 0)) {
                confidence_from_predecessor(packet, step);
                pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
                dsb(DSB_DDR);
            }
        }
    }
    pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
#else
    (void)packet; (void)table; (void)cand_scores_addr; (void)cand_ids_addr;
    (void)cluster; (void)role; (void)trace; (void)inline_round0;
#endif
}
}  // namespace dsv41_k7::draft::markov_table
#endif
