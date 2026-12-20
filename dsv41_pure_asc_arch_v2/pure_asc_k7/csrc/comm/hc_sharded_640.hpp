#pragma once

#include "dsv41_k7/comm_if.hpp"

#ifdef __CCE_AICORE__
#include <pto/pto-inst.hpp>
#if defined(__DAV_VEC__)
#include "kernels/comm_hc_post.hpp"
#endif

namespace dsv41_k7::comm {
namespace hc_detail {

template <typename T>
__aicore__ inline __gm__ T* at(uint64_t address)
{
    return reinterpret_cast<__gm__ T*>(address);
}

#if defined(__DAV_CUBE__)
// Match resident hc_linear.cpp at d8c08077. Changing the 320/64
// partition or the HF32 mode can change the partials before Sinkhorn.
template <int RowStride, int WeightStride, int OutputStride>
__aicore__ inline void project_split(__gm__ float* x, __gm__ float* weight, __gm__ float* output)
{
    using namespace pto;
    constexpr int kRows = kStepRows, kM = kHcPadRows, kN = kHcCoeffPitch, kK = 320, kInner = 64;
    using AM = Tile<TileType::Mat, float, kM, kK, BLayout::ColMajor, DYNAMIC, kK, SLayout::RowMajor>;
    using BM = Tile<TileType::Mat, float, kK, kN, BLayout::RowMajor, kK, kHcCoeffs, SLayout::ColMajor>;
    using AL = TileLeftCompact<float, kM, kInner, DYNAMIC, kInner>;
    using BR = TileRight<float, kInner, kN, kInner, kHcCoeffs>;
    using ACC = TileAccCompact<float, kM, kN, DYNAMIC, kHcCoeffs>;
    using AS = TileShape2D<float, DYNAMIC, kK>;
    using AR = BaseShape2D<float, DYNAMIC, RowStride>;
    using BS = TileShape2D<float, kK, kHcCoeffs, Layout::DN>;
    using BRD = BaseShape2D<float, WeightStride, kHcCoeffs, Layout::DN>;
    constexpr int a_bytes = kM * kK * sizeof(float);
    constexpr int slot_bytes = (kM + kN) * kK * sizeof(float);

    set_atomic_none();
    const uint64_t saved_ctrl = get_ctrl();
    ACC acc(kRows);
    TASSIGN(acc, 0);
    acc.SetMadTF32Mode(RoundMode::CAST_ROUND);

    for (int slot = 0; slot < 2; ++slot) {
        const auto event = static_cast<event_t>(slot);
        set_flag(PIPE_M, PIPE_MTE1, event);
        AM a(kRows);
        BM b;
        TASSIGN(a, slot * slot_bytes);
        TASSIGN(b, slot * slot_bytes + a_bytes);
        GlobalTensor<float, AS, AR> ag(x + slot * kK, AS(kRows, kK), AR(kRows, RowStride));
        GlobalTensor<float, BS, BRD, Layout::DN> bg(weight + slot * kK);
        TLOAD(a, ag);
        TLOAD<TLoadL2Hint::NotAllocKeep>(b, bg);
        set_flag(PIPE_MTE2, PIPE_MTE1, event);
    }
    for (int slot = 0; slot < 2; ++slot) {
        const auto event = static_cast<event_t>(slot);
        AM a(kRows);
        BM b;
        TASSIGN(a, slot * slot_bytes);
        TASSIGN(b, slot * slot_bytes + a_bytes);
        wait_flag(PIPE_MTE2, PIPE_MTE1, event);
        for (int kb = 0; kb < kK / kInner; ++kb) {
            const int inner = (slot * (kK / kInner) + kb) % 2;
            const auto inner_event = static_cast<event_t>(inner);
            AL left(kRows);
            BR right;
            TASSIGN(left, inner * kM * kInner * sizeof(float));
            TASSIGN(right, inner * kInner * kN * sizeof(float));
            wait_flag(PIPE_M, PIPE_MTE1, inner_event);
            TEXTRACT(left, a, 0, kb * kInner);
            TEXTRACT(right, b, kb * kInner, 0);
            set_flag(PIPE_MTE1, PIPE_M, inner_event);
            wait_flag(PIPE_MTE1, PIPE_M, inner_event);
            if (slot == 0 && kb == 0) TMATMUL(acc, left, right);
            else TMATMUL_ACC(acc, acc, left, right);
            set_flag(PIPE_M, PIPE_MTE1, inner_event);
        }
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    using OS = TileShape2D<float, DYNAMIC, kHcCoeffs>;
    using OR = BaseShape2D<float, DYNAMIC, OutputStride>;
    GlobalTensor<float, OS, OR> out(output, OS(kRows, kHcCoeffs), OR(kRows, OutputStride));
    TSTORE(out, acc);
    pipe_barrier(PIPE_ALL);
    set_ctrl(saved_ctrl);
}
#endif

#if defined(__DAV_VEC__)
using namespace pto;
using namespace dsv41::comm;
using Narrow = Tile<TileType::Vec, bfloat16_t, 1, kHcStripe>;
using Wide = Tile<TileType::Vec, float, 1, kHcStripe>;
using Sum = Tile<TileType::Vec, float, 1, 16>;

template <bool Collapse = true>
__tf__ __aicore__ inline void square_partials(
    Sum::TileDType __out__ stats, typename Residual<kHcStripe>::TileDType __in__ residual,
    Narrow::TileDType __in__ collapsed)
{
    auto* out = (__ubuf__ float*)__cce_get_tile_ptr(stats);
    auto* res = (__ubuf__ float*)__cce_get_tile_ptr(residual);
    auto* z = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(collapsed);
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
        const auto tail = pset_b32(PAT_VL32);
        const auto scalar = pset_b32(PAT_VL1);
        RegTensor<float> squares, value, zsum;
        vbr(squares, 0.0f);
        for (uint16_t col = 0; col < kHcStreams * kHcStripe; col += 64) {
            vlds(value, res, col, NORM);
            vmula(squares, value, value, full, MODE_ZEROING);
        }
        vcadd(squares, squares, full, MODE_ZEROING);
        vsts(squares, out, 0, ONEPT_B32, scalar);
        if constexpr (Collapse) {
            vbr(zsum, 0.0f);
            for (uint16_t col = 0; col < kHcStripe; col += 64) {
                const auto mask = col + 64 <= kHcStripe ? full : tail;
                RegTensor<bfloat16_t> packed;
                vlds(packed, z, col, UNPK_B16);
                vcvt(value, packed, mask, PART_EVEN);
                vmul(value, value, value, mask, MODE_ZEROING);
                vadd(zsum, zsum, value, full, MODE_ZEROING);
            }
            vcadd(zsum, zsum, full, MODE_ZEROING);
            vsts(zsum, out, 8, ONEPT_B32, scalar);
        }
    }
}

template <int Cols, bool KeepBf16 = true>
__aicore__ inline void post_stripe(__gm__ const Hc640Packet& p, int stripe,
                                   int first_row = 0, int end_row = kStepRows)
{
    constexpr int panels = Cols / kHcStripe;
    constexpr int cols = kHcStripe;
    const int column = stripe * cols;
    using RS = TileShape2D<float, kHcStreams, cols>;
    using RR = BaseShape2D<float, kHcStreams, Cols>;
    using IS = TileShape2D<bfloat16_t, DYNAMIC, cols>;
    using IR = BaseShape2D<bfloat16_t, DYNAMIC, kStepRows * Cols>;
    using CS = TileShape2D<float, 1, kHcStreams>;
    using CR = BaseShape2D<float, 1, kHcStreams>;
    using MS = TileShape2D<float, 1, kHcStreams * kHcStreams>;
    using MR = BaseShape2D<float, 1, kHcStreams * kHcStreams>;
    using ZS = TileShape2D<bfloat16_t, 1, cols>;
    using ZR = BaseShape2D<bfloat16_t, 1, cols>;

    Inbox<bfloat16_t, cols> inbox(kTpWorldSize);
    WirePanel<bfloat16_t, cols> own;
    Residual<cols> res, out;
    PostCoeff pre, post;
    Mix mix;
    Wide collapsed;
    Narrow wire;
    Sum ignored, stats;
    TASSIGN(inbox, 0);
    TASSIGN(own, 2560);
    TASSIGN(res, 2880);
    TASSIGN(out, 5440);
    TASSIGN(pre, 8000);
    TASSIGN(post, 8032);
    TASSIGN(mix, 8064);
    TASSIGN(collapsed, 8128);
    TASSIGN(wire, 8768);
    TASSIGN(ignored, 9088);
    TASSIGN(stats, 9152);
    for (int row = first_row; row < end_row; ++row) {
        GlobalTensor<bfloat16_t, IS, IR> input(at<bfloat16_t>(p.inbox_bf16) + row * Cols + column,
            IS(kTpWorldSize, cols), IR(kTpWorldSize, kStepRows * Cols));
        GlobalTensor<float, RS, RR> x(at<float>(p.residual_in) + row * kHcStreams * Cols + column);
        GlobalTensor<float, RS, RR> out_gm(at<float>(p.residual_out) + row * kHcStreams * Cols + column);
        GlobalTensor<float, CS, CR> pg(at<float>(p.coeff_pre) + row * kHcStreams);
        GlobalTensor<float, CS, CR> qg(at<float>(p.coeff_post) + row * kHcStreams);
        GlobalTensor<float, MS, MR> mg(at<float>(p.coeff_mix) + row * kHcStreams * kHcStreams);
        GlobalTensor<bfloat16_t, ZS, ZR> zg(at<bfloat16_t>(p.collapse_bf16) + row * Cols + column);
        TLOAD(inbox, input);
        TLOAD(res, x);
        TLOAD(pre, pg);
        TLOAD(post, qg);
        TLOAD(mix, mg);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        reduce_post<bfloat16_t, cols, Source::Mesh, false, true, true, kTpWorldSize>(
            out.data(), own.data(), inbox.data(), res.data(), post.data(), mix.data(),
            0, kTpWorldSize, 8000, 8128, 9088);
        // Residual squares read the post result even when the BF16 path is elided.
        set_flag(PIPE_V, PIPE_S, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
        if constexpr (KeepBf16) {
            TCVT(wire, collapsed, RoundMode::CAST_RINT);
            set_flag(PIPE_V, PIPE_S, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
        }
        square_partials<KeepBf16>(stats.data(), out.data(), wire.data());
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        TSTORE(out_gm, out);
        if constexpr (KeepBf16) TSTORE(zg, wire);
#if defined(DSV41_HC_TARGET_FP32)
        if (p.collapse_fp32) {
            using Fp32 = GlobalTensor<float, TileShape2D<float, 1, cols>, BaseShape2D<float, 1, cols>>;
            Fp32 target(at<float>(p.collapse_fp32) + row * Cols + column);
            TSTORE(target, collapsed);
        }
#endif
        auto* sums = reinterpret_cast<__ubuf__ float*>(stats.data());
        const int i = row * panels + stripe;
        pto_copy_ubuf_to_gm_align_v2(at<float>(p.residual_squares) + i, sums, 0, 1, 4, 0, 0, 32);
        if constexpr (KeepBf16)
            pto_copy_ubuf_to_gm_align_v2(at<float>(p.collapse_squares) + i, sums + 8, 0, 1, 4, 0, 0, 32);
        pipe_barrier(PIPE_ALL);
    }
}
#endif
}  // namespace hc_detail

__aicore__ inline void run_hc_tile(uint64_t hc_pkt, int cluster, int role)
{
    const auto& p = *hc_detail::at<const Hc640Packet>(hc_pkt);
#if defined(__DAV_CUBE__)
    if (role == 0 && p.phase == HcPhase::kProject && cluster >= kHcProjectionAic && cluster < kNumClusters) {
        const int stream = cluster - kHcProjectionAic;
        hc_detail::project_split<kHcStreams * kShardedHcCols, kHcStreams * kShardedHcCols, kHcCoeffs>(
            hc_detail::at<float>(p.residual_out) + stream * kShardedHcCols,
            hc_detail::at<float>(p.weight_fn) + stream * kShardedHcCols,
            hc_detail::at<float>(p.projection) + stream * kStepRows * kHcCoeffs);
    }
#elif defined(__DAV_VEC__)
    const int stripe = cluster * kAivPerCluster + role - 1;
    if (p.phase == HcPhase::kPost && role >= 1 && stripe >= 0 && stripe < kHcStripes)
        hc_detail::post_stripe<kShardedHcCols>(p, stripe);
#endif
}
}  // namespace dsv41_k7::comm
#endif
