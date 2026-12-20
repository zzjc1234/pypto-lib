// Copyright (c) PyPTO Contributors.
#pragma once

#include <pto/pto-inst.hpp>
#include <dsv41_k7/draft_if.hpp>
#include <dsv41_k7/prof_trace.hpp>

namespace dsv41_k7::draft {
using namespace pto;

namespace head {
inline constexpr int N = kHeadTileN;
inline constexpr int K = kL1HeadPanelK;
inline constexpr int M = kPaddedRows;
inline constexpr int D = kHiddenSize;

struct StoreLogits {
    static constexpr bool inline_select = false;
    static constexpr bool stage_bias = false;
};

#ifdef __DAV_CUBE__
inline constexpr int Steps = D / K;
inline constexpr int ActPanelBytes = M * K * sizeof(bfloat16_t);
inline constexpr int ActBytes = Steps * ActPanelBytes;
inline constexpr int L0BankBytes = 32768;
static_assert(ActBytes + kL1HeadSlots * K * N * sizeof(bfloat16_t) <= kAicL1Bytes);
static_assert(K * N * sizeof(bfloat16_t) <= L0BankBytes && D % K == 0);

template <int Rows, int Cols>
using Mat = Tile<TileType::Mat, bfloat16_t, Rows, Cols, BLayout::ColMajor, Rows, Cols, SLayout::RowMajor, 512>;

template <int Columns, bool Packed>
__aicore__ inline void issue(__gm__ bfloat16_t* x, __gm__ bfloat16_t* weight, int column,
                             int step, int slot, bool first_tile) {
    if (first_tile) {
        Mat<M, K> a;
        TASSIGN(a, step * ActPanelBytes);
        GlobalTensor<bfloat16_t, Shape<1, 1, 1, M, K>, pto::Stride<M * D, M * D, M * D, D, 1>>
            src(x + step * K);
        TLOAD(a, src);
    }

    // The existing 1017 bank is [N/16, K/16, 16, 16]. Step K is contiguous
    // within an N16 slab, and different slabs retain the full K stride.
    Mat<K, Columns> b;
    TASSIGN(b, ActBytes + slot * K * Columns * sizeof(bfloat16_t));
    using WeightShape = Shape<1, Columns / kHeadFractal, K / kHeadFractal, kHeadFractal, kHeadFractal>;
    constexpr int slab_pitch = (Packed ? K : D) * kHeadFractal;
    using WeightStride = pto::Stride<Columns * (Packed ? K : D), slab_pitch, 256, 16, 1>;
    const int panel = step * K * (Packed ? Columns : kHeadFractal);
    GlobalTensor<bfloat16_t, WeightShape, WeightStride, Layout::NZ> src(weight + column * D + panel);
    TLOAD<TLoadL2Hint::NotAllocKeep>(b, src);
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
}

template <int Columns, bool Packed, typename Epilogue>
__aicore__ inline void project(const __gm__ HeadPacket& packet, int column, int tile, const Epilogue& epilogue) {
    auto* x = reinterpret_cast<__gm__ bfloat16_t*>(packet.normalized);
    auto* weight = reinterpret_cast<__gm__ bfloat16_t*>(packet.weights);
    auto* logits = reinterpret_cast<__gm__ float*>(packet.logits);
    if constexpr (Epilogue::stage_bias) epilogue.template stage<Columns>(column, tile);
    TileAcc<float, M, Columns> accumulator;
    TASSIGN(accumulator, 0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
    for (int slot = 0; slot < kL1HeadSlots; ++slot) {
        issue<Columns, Packed>(x, weight, column, slot, slot, tile == 0);
    }
    for (int step = 0; step < Steps; ++step) {
        const int slot = step % kL1HeadSlots;
        const int l0 = step & 1;
        const auto ready = static_cast<event_t>(slot);
        const auto free = static_cast<event_t>(l0);
        Mat<M, K> ma;
        Mat<K, Columns> mb;
        TileLeft<bfloat16_t, M, K> a;
        TileRight<bfloat16_t, K, Columns> b;
        TASSIGN(ma, step * ActPanelBytes);
        TASSIGN(mb, ActBytes + slot * K * Columns * sizeof(bfloat16_t));
        TASSIGN(a, l0 * L0BankBytes);
        TASSIGN(b, l0 * L0BankBytes);
        wait_flag(PIPE_MTE2, PIPE_MTE1, ready);
        wait_flag(PIPE_M, PIPE_MTE1, free);
        TEXTRACT(a, ma, 0, 0);
        TEXTRACT(b, mb, 0, 0);
        set_flag(PIPE_MTE1, PIPE_M, free);
        wait_flag(PIPE_MTE1, PIPE_M, free);
        if (step == 0) {
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
            TMATMUL(accumulator, a, b);
        } else {
            TMATMUL_ACC(accumulator, accumulator, a, b);
        }
        set_flag(PIPE_M, PIPE_MTE1, free);

        if (step + kL1HeadSlots < Steps) {
            set_flag(PIPE_MTE1, PIPE_MTE2, ready);
            wait_flag(PIPE_MTE1, PIPE_MTE2, ready);
            issue<Columns, Packed>(x, weight, column, step + kL1HeadSlots, slot, tile == 0);
        }
    }

    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    using Rows = Shape<1, 1, 1, DYNAMIC, Columns>;
    using Pitch = pto::Stride<1, 1, 1, kVocabPerRank, 1>;
    TileAcc<float, M, Columns, DYNAMIC, Columns> live(packet.rows);
    TASSIGN(live, 0);
    GlobalTensor<float, Rows, Pitch> dst(logits + column, Rows(1, 1, 1, packet.rows, Columns));
    TSTORE(dst, live);
    if constexpr (Epilogue::inline_select) epilogue.template publish<Columns>(accumulator, tile);
}

template <bool Packed, typename Epilogue>
__aicore__ inline void project_all(const __gm__ HeadPacket& packet, int cluster, const Epilogue& epilogue) {
    int tile = 0;
    constexpr int tail = kVocabPerRank % N;
    for (int col = cluster * N; col < kVocabPerRank; col += kNumClusters * N, ++tile) {
        if (col + N <= kVocabPerRank) project<N, Packed>(packet, col, tile, epilogue);
        else project<tail, Packed>(packet, col, tile, epilogue);
    }
    if constexpr (Epilogue::inline_select) epilogue.retire(tile);
}
#endif
}  // namespace head

template <typename Epilogue>
__aicore__ inline void run_head_k7(const __gm__ HeadPacket& packet, int cluster, int role,
                                  const Epilogue& epilogue) {
    if (packet.rows == 0 || packet.rows > kStepRows || packet.rank >= kTpWorldSize ||
        packet.normalized == 0 || packet.weights == 0 || packet.logits == 0 ||
        packet.weight_layout > kHeadKPanels) {
        auto* fault = reinterpret_cast<__gm__ uint32_t*>(packet.fault);
        if (fault && cluster == 0) __builtin_cce_st_dev(1u, fault, 0);
        return;
    }
#if defined(__DAV_CUBE__)
#if DSV41_PROFILE_MODE == 1
    CoreTracer trace;
    trace.init(packet.trace, packet.trace_capacity, cluster);
    auto t0 = DSV41_PROF_BEGIN(trace);
#endif
    set_atomic_none();
    if constexpr (Epilogue::inline_select) {
        head::project_all<true>(packet, cluster, epilogue);
    } else if (packet.weight_layout == kHeadKPanels) {
        head::project_all<true>(packet, cluster, epilogue);
    } else {
        head::project_all<false>(packet, cluster, epilogue);
    }
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
#if DSV41_PROFILE_MODE == 1
    DSV41_PROF_END(trace, t0, kStageLmHead, packet.rows);
#endif
#elif defined(__DAV_VEC__)
    if constexpr (Epilogue::inline_select) epilogue.consume(packet, cluster, role);
#endif
}

__aicore__ void run_head_k7(const __gm__ HeadPacket& packet, int cluster, int role) {
    run_head_k7(packet, cluster, role, head::StoreLogits{});
}

}  // namespace dsv41_k7::draft
