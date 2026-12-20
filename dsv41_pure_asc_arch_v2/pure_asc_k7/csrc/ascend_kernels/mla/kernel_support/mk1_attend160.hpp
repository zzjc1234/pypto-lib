// Copyright (c) PyPTO Contributors.
// SPDX-License-Identifier: CANN-Open-Software-License-2.0
#pragma once

namespace attend160 {
using namespace pto;

constexpr int WideKeys = 128;
constexpr int TailKeys = 32;
constexpr int ScorePitch = 192;
constexpr int Heads = SMALL_CUBE_HEADS;
constexpr int WindowL1 = 160 * 1024;
constexpr int ProbabilityWideL1 = 192 * 1024;
constexpr int ProbabilityTailL1 = 196 * 1024;
constexpr int L1End = 208 * 1024;
constexpr int FirstReady = FLAG_KV_READY + 1;
constexpr int SecondReady = FLAG_KV_READY;
constexpr int WindowReady = FLAG_SCORE_FREE;
constexpr int ProbabilityWideUB = SCORE_UB + Heads * ScorePitch * sizeof(float);
constexpr int ProbabilityTailUB = ProbabilityWideUB + (Heads + 1) * WideKeys * sizeof(bfloat16_t);
constexpr int IdsUB = UB_USED;
constexpr int PvColumns = 64;
constexpr int PvSlotBytes = 32 * 1024;
static_assert((WideKeys + TailKeys) * PvColumns * sizeof(bfloat16_t) <= PvSlotBytes);

using WideScore = Vec<float, Heads, ScorePitch>;
using TailKv = Mat<TailKeys, DIM>;
using WideProb = Mat<Heads, WideKeys>;
using TailProb = Mat<Heads, TailKeys>;
template <int Cols>
using CompactProb = Tile<TileType::Vec, bfloat16_t, Heads, Cols, BLayout::ColMajor, Heads, Cols,
                         SLayout::RowMajor, 512, PadValue::Null, CompactMode::RowPlusOne>;
using Ids = Vec<int32_t, 1, ScorePitch>;

static_assert(WindowL1 == KV_UPPER_BASE + KEY_HALF * DIM * sizeof(bfloat16_t));
static_assert(WindowL1 + TailKeys * DIM * sizeof(bfloat16_t) == ProbabilityWideL1);
static_assert(ProbabilityWideL1 + Heads * WideKeys * sizeof(bfloat16_t) == ProbabilityTailL1);
static_assert(ProbabilityTailL1 + Heads * TailKeys * sizeof(bfloat16_t) <= L1End);
static_assert(ProbabilityTailUB + (Heads + 1) * TailKeys * sizeof(bfloat16_t) <= MAX_STATE_UB);
static_assert(IdsUB + ScorePitch * sizeof(int32_t) <= PTO_UBUF_SIZE_BYTES);

#if defined(__DAV_CUBE__) && !defined(__CPU_SIM)
using QueryChunk = Left<Heads, KEY_CHUNK>;
template <int Keys>
__aicore__ inline void qk(QueryChunk (&query)[QK_CHUNKS], int l1, WideScore& output, int column,
                          int ready, int fix_event) {
    TransposedMat<DIM, Keys> key;
    TASSIGN(key, l1);
    Right<KEY_CHUNK, Keys> rhs[4];
    Acc<Heads, Keys> result;
    TASSIGN(result, QK_ACC_BASE + column * Heads * sizeof(float));
    wait_both<PIPE_MTE1>(ready);
    for (int chunk = 0; chunk < QK_CHUNKS; ++chunk) {
        const int stage = chunk & 3;
        const auto event = static_cast<event_t>(EV_L0B_BASE + stage);
        TASSIGN(rhs[stage], stage * 8192);
        wait_flag(PIPE_M, PIPE_MTE1, event);
        if constexpr (Keys == KEY_HALF) extract_qk_right_64(rhs[stage], key, chunk);
        else TEXTRACT(rhs[stage], key, chunk * KEY_CHUNK, 0);
        set_flag(PIPE_MTE1, PIPE_M, event);
        wait_flag(PIPE_MTE1, PIPE_M, event);
        if (chunk == 0) TMATMUL(result, query[chunk], rhs[stage]);
        else TMATMUL_ACC(result, query[chunk], rhs[stage]);
        set_flag(PIPE_M, PIPE_MTE1, event);
    }
    const auto event = static_cast<event_t>(fix_event);
    set_flag(PIPE_M, PIPE_FIX, event);
    wait_flag(PIPE_M, PIPE_FIX, event);
    TINSERT<WideScore, Acc<Heads, Keys>, AccToVecMode::SingleModeVec0>(output, result, 0, column);
}

__aicore__ inline void pv(__gm__ int64_t* args, int block) {
    static_assert(PvColumns == 64);
    const int parts = 4 * static_cast<int>(args[ARG_TOKENS]);
    const int part = block;
    auto* partials = data<float>(args, ARG_PARTIALS);
    using Shape = TileShape2D<float, DYNAMIC, PvColumns>;
    using Pitch = pto::Stride<1, 1, 1, DYNAMIC, 1>;
    WideProb p_wide_l1;
    TailProb p_tail_l1;
    KVTile kv_lo, kv_hi;
    TailKv kv_tail;
    TASSIGN(p_wide_l1, ProbabilityWideL1);
    TASSIGN(p_tail_l1, ProbabilityTailL1);
    TASSIGN(kv_lo, KV_LOWER_BASE);
    TASSIGN(kv_hi, KV_UPPER_BASE);
    TASSIGN(kv_tail, WindowL1);
    Left<Heads, WideKeys> p_wide;
    Left<Heads, TailKeys> p_tail;
    TASSIGN(p_wide, 0);
    TASSIGN(p_tail, Heads * WideKeys * sizeof(bfloat16_t));
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_intra_block(PIPE_MTE1, FLAG_P_READY);
    TEXTRACT(p_wide, p_wide_l1, 0, 0);
    TEXTRACT(p_tail, p_tail_l1, 0, 0);

    using Result = Acc<Heads, PvColumns>;
    for (int group = 0; group < 2; ++group) {
        constexpr int Slices = 256 / PvColumns;
        for (int i = 0; i < Slices; ++i) {
            const int slice = group * Slices + i;
            const int col = slice * PvColumns;
            const int stage = slice & 1;
            const auto event = static_cast<event_t>(EV_L0B_BASE + stage);
            const int slot = stage * PvSlotBytes;
            wait_flag(PIPE_M, PIPE_MTE1, event);
            Right<KEY_HALF, PvColumns> lo, hi;
            Right<WideKeys, PvColumns> wide;
            Right<TailKeys, PvColumns> tail;
            TASSIGN(lo, slot);
            TASSIGN(hi, slot + KEY_HALF * PvColumns * sizeof(bfloat16_t));
            TASSIGN(wide, slot);
            TASSIGN(tail, slot + WideKeys * PvColumns * sizeof(bfloat16_t));
            TEXTRACT(lo, kv_lo, 0, col);
            TEXTRACT(hi, kv_hi, 0, col);
            TEXTRACT(tail, kv_tail, 0, col);
            set_flag(PIPE_MTE1, PIPE_M, event);
            wait_flag(PIPE_MTE1, PIPE_M, event);
            Result acc;
            TASSIGN(acc, slice * PV_ACC_STRIDE);
            const int lock = PV_ACC_LOCK_BASE + slice;
            get_buf(PIPE_M, lock, false);
            TMATMUL(acc, p_wide, wide);
            TMATMUL_ACC(acc, p_tail, tail);
            rls_buf(PIPE_M, lock, false);
            set_flag(PIPE_M, PIPE_MTE1, event);
            get_buf(PIPE_FIX, lock, false);
            Tile<TileType::Acc, float, Heads, PvColumns, BLayout::ColMajor,
                 DYNAMIC, PvColumns, SLayout::RowMajor, 1024> output(SMALL_LIVE_HEADS);
            TASSIGN(output, slice * PV_ACC_STRIDE);
            const int plane = group * SMALL_LIVE_HEADS * Slices + i;
            GlobalTensor<float, Shape, Pitch> gm(
                partials + (plane * parts + part) * PvColumns, Shape(SMALL_LIVE_HEADS, PvColumns),
                Pitch(1, 1, 1, Slices * parts * PvColumns, 1));
            TSTORE(gm, output);
            rls_buf(PIPE_FIX, lock, false);
        }
    }
    set_flag(PIPE_FIX, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_FIX, PIPE_S, EVENT_ID3);
    dsb(DSB_DDR);
    set_intra_block(PIPE_S, FLAG_PV_READY + 1);
}

__aicore__ inline void cube(__gm__ int64_t* args, int block) {
    const int token = block / 4;
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(EV_Q_TAIL));
    for (int stage = 0; stage < 4; ++stage) {
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(EV_L0B_BASE + stage));
    }
    set_ctrl(sbitset0(get_ctrl(), 51));
    load_q_wide(args, token, 0);
    load_q_tail(args, token);
    QWideView wide;
    QTailView tail;
    TASSIGN(wide, Q_WIDE_LOWER_BASE);
    TASSIGN(tail, Q_TAIL_LOWER);
    QueryChunk q[QK_CHUNKS];
    for (int chunk = 0; chunk < QK_CHUNKS; ++chunk) TASSIGN(q[chunk], chunk * 2048);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    for (int chunk = 0; chunk < 6; ++chunk) TEXTRACT(q[chunk], wide, 0, chunk * KEY_CHUNK);
    wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(EV_Q_TAIL));
    for (int chunk = 6; chunk < QK_CHUNKS; ++chunk) TEXTRACT(q[chunk], tail, 0, (chunk - 6) * KEY_CHUNK);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

    WideScore score;
    TASSIGN(score, SCORE_UB);
    qk<KEY_HALF>(q, KV_LOWER_BASE, score, 0, FirstReady, 0);
    qk<TailKeys>(q, WindowL1, score, WideKeys, WindowReady, 2);
    qk<KEY_HALF>(q, KV_UPPER_BASE, score, KEY_HALF, SecondReady, 1);
    set_intra_block(PIPE_FIX, FLAG_SCORE_READY);
    // Keep the O projection weight reads behind the KV fetches. The panels
    // are still issued before waiting for the vector softmax and P tile.
    mk1_back_fused::preload_after_q(args, block);

    set_ctrl(sbitset1(get_ctrl(), 51));
    pv(args, block);
    for (int stage = 0; stage < 4; ++stage) {
        wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(EV_L0B_BASE + stage));
    }
}
#endif

#if defined(__DAV_VEC__) && !defined(__CPU_SIM)
__tf__ __aicore__ inline void softmax(
    CompactProb<WideKeys>::TileDType __out__ p_wide_arg, CompactProb<TailKeys>::TileDType __out__ p_tail_arg,
    State::TileDType __out__ max_arg, State::TileDType __out__ den_arg,
    WideScore::TileDType __in__ score_arg, Ids::TileDType __in__ ids_arg,
    uint16_t active_heads) {
    auto* wide = (__ubuf__ uint16_t*)__cce_get_tile_ptr(p_wide_arg);
    auto* tail = (__ubuf__ uint16_t*)__cce_get_tile_ptr(p_tail_arg);
    auto* maximum = (__ubuf__ float*)__cce_get_tile_ptr(max_arg);
    auto* denominator = (__ubuf__ float*)__cce_get_tile_ptr(den_arg);
    auto* score = (__ubuf__ float*)__cce_get_tile_ptr(score_arg);
    auto* ids = (__ubuf__ int32_t*)__cce_get_tile_ptr(ids_arg);
    __VEC_SCOPE__ {
        MaskReg all = pset_b32(PAT_ALL);
        MaskReg all16 = pset_b16(PAT_ALL);
        MaskReg tail32 = pset_b32(PAT_VL32);
        MaskReg tail16 = pset_b16(PAT_VL32);
        MaskReg one = pset_b32(PAT_VL1);
        RegTensor<int32_t> i0, i1, i2;
        RegTensor<uint32_t> first;
        RegTensor<float> zero, invalid;
        vdup(first, 0u, all, MODE_ZEROING);
        vdup(zero, 0.0f, all, MODE_ZEROING);
        vdup(invalid, -1e30f, all, MODE_ZEROING);
        vlds(i0, ids, 0, NORM);
        vlds(i1, ids, 64, NORM);
        vlds(i2, ids, 128, NORM);
        MaskReg valid0, valid1, valid2;
        vcmps_ge(valid0, i0, 0, all);
        vcmps_ge(valid1, i1, 0, all);
        vcmps_ge(valid2, i2, 0, tail32);
        for (uint16_t row = 0; row < active_heads; ++row) {
            RegTensor<float> x0, x1, x2, peak, sum0, sum1, sum2;
            vlds(x0, score, row * ScorePitch, NORM);
            vlds(x1, score, row * ScorePitch + 64, NORM);
            vlds(x2, score, row * ScorePitch + 128, NORM);
            vmuls(x0, x0, 0.0441941731f, all, MODE_ZEROING);
            vmuls(x1, x1, 0.0441941731f, all, MODE_ZEROING);
            vmuls(x2, x2, 0.0441941731f, tail32, MODE_ZEROING);
            vsel(x0, x0, invalid, valid0);
            vsel(x1, x1, invalid, valid1);
            vsel(x2, x2, invalid, valid2);
            // Use the original compressed partition's peak where possible.
            // A guard on the window shift bounds exp(score - peak) by exp(4).
            // An empty compressed partition uses the window peak itself.
            RegTensor<float> compressed_peak, window_peak, window_floor;
            MaskReg have_compressed;
            vmax(compressed_peak, x0, x1, all, MODE_ZEROING);
            vcmax(compressed_peak, compressed_peak, all, MODE_ZEROING);
            vcmax(window_peak, x2, all, MODE_ZEROING);
            vselr((RegTensor<uint32_t>&)compressed_peak, (RegTensor<uint32_t>&)compressed_peak, first);
            vselr((RegTensor<uint32_t>&)window_peak, (RegTensor<uint32_t>&)window_peak, first);
            vcmps_gt(have_compressed, compressed_peak, -1e30f, all);
            vadds(window_floor, window_peak, -4.0f, all, MODE_ZEROING);
            vmax(peak, compressed_peak, window_floor, all, MODE_ZEROING);
            vsel(peak, peak, window_peak, have_compressed);
            vsts(peak, maximum, row, ONEPT_B32, one);
            vsub(x0, x0, peak, all, MODE_ZEROING);
            vsub(x1, x1, peak, all, MODE_ZEROING);
            vsub(x2, x2, peak, tail32, MODE_ZEROING);
            vexp(x0, x0, all, MODE_ZEROING);
            vexp(x1, x1, all, MODE_ZEROING);
            vexp(x2, x2, tail32, MODE_ZEROING);
            vsel(x0, x0, zero, valid0);
            vsel(x1, x1, zero, valid1);
            vsel(x2, x2, zero, valid2);
            vcadd(sum0, x0, all, MODE_ZEROING);
            vcadd(sum1, x1, all, MODE_ZEROING);
            vcadd(sum2, x2, all, MODE_ZEROING);
            vadd(sum0, sum0, sum1, one, MODE_ZEROING);
            vadd(sum0, sum0, sum2, one, MODE_ZEROING);
            vsts(sum0, denominator, row, ONEPT_B32, one);
            RegTensor<bfloat16_t> b0, b1, b2, packed, unused;
            vcvt(b0, x0, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(b1, x1, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(b2, x2, tail32, ROUND_R, RS_DISABLE, PART_EVEN);
            vdintlv(packed, unused, b0, b1);
            auto* wide_row = wide + row * 16;
            vsstb((RegTensor<uint16_t>&)packed, wide_row, (uint32_t)((Heads + 1) << 16), all16, POST_UPDATE);
            vdintlv(packed, unused, b2, b2);
            auto* tail_row = tail + row * 16;
            vsstb((RegTensor<uint16_t>&)packed, tail_row, (uint32_t)((Heads + 1) << 16), tail16, POST_UPDATE);
        }
    }
}

__aicore__ inline void invalidate(__gm__ const int32_t* indices, int count) {
    constexpr uint64_t line_bytes = 64;
    uint64_t addr = reinterpret_cast<uint64_t>(indices) & ~(line_bytes - 1);
    const uint64_t end = reinterpret_cast<uint64_t>(indices + count - 1);
    for (; addr <= end; addr += line_bytes) {
        dcci(reinterpret_cast<__gm__ void*>(addr), cache_line_t::SINGLE_CACHE_LINE);
    }
}


#ifndef TRACK3_MLA_RUN_CONTROL
template <bool Compressed, int Rows>
__aicore__ __attribute__((noinline)) void gather_plan(
    __gm__ int64_t* args, int token, int part, int lane, int chunk, int raw_base
) {
    constexpr int RowBytes = Compressed ? 320 : 544;
    constexpr int Source = Compressed ? ARG_COMPRESSED : ARG_WINDOW;
    using TileRows = Tile<TileType::Vec, uint8_t, Rows, 544, BLayout::RowMajor, DYNAMIC, RowBytes>;
    using SourceShape = Shape<1, 1, 1, DYNAMIC, RowBytes>;
    using SourceStride = pto::Stride<1, 1, 1, DYNAMIC, 1>;
    using SourceRows = GlobalTensor<uint8_t, SourceShape, SourceStride>;
    const int index = ((token * 4 + part) * 2 + lane) * 3 + chunk;
    auto* runs = reinterpret_cast<__gm__ const track3::mla::KvChunkPlan*>(
        args[ARG_RUN_PLAN])[index].runs;
    auto* cache = data<uint8_t>(args, Source);
    for (int i = 0; i < Rows; ++i) {
        if (i % 4 == 0) {
            dcci(const_cast<__gm__ track3::mla::KvRun*>(runs + i), cache_line_t::SINGLE_CACHE_LINE);
            dsb(DSB_DDR);
        }
        const int count = runs[i].rows;
        if (count == 0) break;
        TileRows raw(count);
        TASSIGN(raw, raw_base + runs[i].destination * 544);
        SourceRows input(cache + int64_t(runs[i].source) * RowBytes,
                         SourceShape(1, 1, 1, count, RowBytes),
                         SourceStride(1, 1, 1, int64_t(runs[i].step) * RowBytes, 1));
        if constexpr (Compressed) TLOAD<TLoadL2Hint::NormalLastVictim>(raw, input);
        else TLOAD(raw, input);
    }
}
#endif

__aicore__ inline void gather_window(__gm__ int64_t* args, __gm__ int32_t* ids,
                                     int token, int part, int lane) {
    constexpr int Rows = TailKeys / 2;
    ChunkIds id_tile;
    TASSIGN(id_tile, GATHER_ID_UB + 2 * GATHER_ID_STRIDE);
    GM<int32_t, 1, Rows> ids_gm(ids);
    TLOAD(id_tile, ids_gm);
#ifdef TRACK3_MLA_RUN_CONTROL
    gather_rows_nodcci<false, Rows>(data<uint8_t>(args, ARG_WINDOW), ids, RAW_UB + 2 * RAW_STRIDE);
#else
    gather_plan<false, Rows>(args, token, part, lane, 2, RAW_UB + 2 * RAW_STRIDE);
#endif
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(EV_RAW2));
}

__aicore__ inline void publish_window(int lane) {
    ChunkIds ids;
    NzChunk nz;
    Vec<uint8_t, 16, 544> packed;
    TailKv kv;
    TASSIGN(ids, GATHER_ID_UB + 2 * GATHER_ID_STRIDE);
    TASSIGN(nz, NZ_UB);
    TASSIGN(packed, RAW_UB + 2 * RAW_STRIDE);
    TASSIGN(kv, WindowL1);
    wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(EV_RAW2));
    // The first compressed half has published this NZ lease.
    wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV_NZ0));
    sparse_dequant::decode_nz<false, NzChunk, decltype(packed), ChunkIds>(nz.data(), packed.data(), ids.data());
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(EV_NZ0));
    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(EV_NZ0));
    TINSERT(kv, nz, lane * 16, 0);
    set_intra_block(PIPE_MTE3, WindowReady);
    set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV_NZ0));
}

__aicore__ inline void vector(__gm__ int64_t* args, int token, int part, int lane) {
    auto* compressed_ids = data<int32_t>(args, ARG_COMPRESSED_INDICES) +
        token * row_stride(args, ARG_COMPRESSED_INDICES) + part * WideKeys;
    auto* window_ids = data<int32_t>(args, ARG_WINDOW_INDICES) +
        token * row_stride(args, ARG_WINDOW_INDICES) + part * TailKeys;
    invalidate(compressed_ids, WideKeys);
    invalidate(window_ids, TailKeys);
    dsb(DSB_DDR);
    TileTask task{};
    task.compressed = true;
    for (int h = 0; h < 2; ++h) {
        auto* part_ids = compressed_ids + h * KEY_HALF + lane * VEC_KEYS;
        GatherIds ids;
        TASSIGN(ids, GATHER_ID_UB + h * GATHER_ID_STRIDE);
        GM<int32_t, 1, VEC_KEYS> gm_ids(part_ids);
        TLOAD(ids, gm_ids);
#ifdef TRACK3_MLA_RUN_CONTROL
        gather_rows_nodcci<true>(data<uint8_t>(args, ARG_COMPRESSED), part_ids, RAW_UB + h * RAW_STRIDE);
#else
        gather_plan<true, VEC_KEYS>(args, token, part, lane, h, RAW_UB + h * RAW_STRIDE);
#endif
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(EV_RAW0 + h));
        if (h == 0) {
            dequant_half_interleaved(task, 0, lane);
            set_intra_block(PIPE_MTE3, FirstReady);
            // The 32-window-key QK can run while the second compressed half
            // is being issued. Write the same score columns as before.
            gather_window(args, window_ids + lane * 16, token, part, lane);
            publish_window(lane);
        }
    }
    if (lane == 0) {
        Vec<int32_t, 1, WideKeys> id_wide;
        Vec<int32_t, 1, TailKeys> id_tail;
        TASSIGN(id_wide, IdsUB);
        TASSIGN(id_tail, IdsUB + WideKeys * sizeof(int32_t));
        GM<int32_t, 1, WideKeys> src_wide(compressed_ids);
        GM<int32_t, 1, TailKeys> src_tail(window_ids);
        TLOAD(id_wide, src_wide);
        TLOAD(id_tail, src_tail);
        set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(EV_SOFTMAX_ID));
    }
    dequant_half_interleaved(task, 1, lane);
    set_intra_block(PIPE_MTE3, SecondReady);
    if (lane != 0) {
        pipe_barrier(PIPE_ALL);
        return;
    }

    WideScore score;
    Ids ids;
    State maximum, denominator;
    CompactProb<WideKeys> p_wide;
    CompactProb<TailKeys> p_tail;
    TASSIGN(score, SCORE_UB);
    TASSIGN(ids, IdsUB);
    TASSIGN(maximum, MAX_STATE_UB);
    TASSIGN(denominator, DEN_STATE_UB);
    TASSIGN(p_wide, ProbabilityWideUB);
    TASSIGN(p_tail, ProbabilityTailUB);
    wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(EV_SOFTMAX_ID));
    wait_intra_block(PIPE_V, FLAG_SCORE_READY);
    // Only AIV0 reaches the softmax. The native S8 packet already validates eight heads.
    softmax(p_wide.data(), p_tail.data(), maximum.data(), denominator.data(),
            score.data(), ids.data(), SMALL_LIVE_HEADS);

    WideProb p_wide_l1;
    TailProb p_tail_l1;
    TASSIGN(p_wide_l1, ProbabilityWideL1);
    TASSIGN(p_tail_l1, ProbabilityTailL1);
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(EV_P_STAGE));
    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(EV_P_STAGE));
    TINSERT(p_wide_l1, p_wide, 0, 0);
    TINSERT(p_tail_l1, p_tail, 0, 0);
    set_intra_block(PIPE_MTE3, FLAG_P_READY);

#ifdef ASTRA_MERGE_PACK
    constexpr int LiveHeads = SMALL_LIVE_HEADS;
    const int parts = 4 * static_cast<int>(args[ARG_TOKENS]);
    const int part_row = token * 4 + part;
    auto* base = data<float>(args, ARG_PARTIALS);
    auto* stat = base + parts * LiveHeads * DIM;
    Vec<float, 1, LiveHeads> max_tile, den_tile;
    TASSIGN(max_tile, MAX_STATE_UB);
    TASSIGN(den_tile, DEN_STATE_UB);
    GM<float, 1, LiveHeads> max_out(stat + part_row * LiveHeads);
    GM<float, 1, LiveHeads> den_out(stat + (parts + part_row) * LiveHeads);
    TSTORE(max_out, max_tile);
    TSTORE(den_out, den_tile);
    wait_intra_block(PIPE_MTE3, FLAG_PV_READY + 1);
#else
    const int64_t stride = row_stride(args, ARG_PARTIALS);
    auto* base = data<float>(args, ARG_PARTIALS) + (token * 4 + part) * stride;
    const int64_t stat = stride - 128;
    using Base = BaseShape2D<float, CUBE_HEADS, DIM>;
    using Shape = TileShape2D<float, DYNAMIC, 256>;
    for (int channel = 0; channel < 2; ++channel) {
        wait_intra_block(PIPE_MTE3, FLAG_PV_READY + channel);
        Tile<TileType::Vec, float, VEC_HEADS, 256, BLayout::RowMajor, DYNAMIC, 256> value(heads);
        TASSIGN(value, channel * PV_CHANNEL_BYTES);
        GlobalTensor<float, Shape, Base> num(base + channel * 256, Shape(heads, 256));
        TSTORE(num, value);
        if (channel == 0) {
            GM<float, 1, VEC_HEADS> max_out(base + stat);
            GM<float, 1, VEC_HEADS> den_out(base + stat + CUBE_HEADS);
            TSTORE(max_out, maximum);
            TSTORE(den_out, denominator);
        }
    }
#endif
    pipe_barrier(PIPE_ALL);
}
#endif
} // namespace attend160
