// Copyright (c) PyPTO Contributors.
// Hardware-native rewritten kernels for Draft 3L + Tail:
//   1. Fused Draft context RMSNorm + MXFP8 quantize (zero 160 KB hidden GM round-trip)
//   2. Fused 1-AIV Draft Top3(128) + DirectPlan compact (zero DraftRouteCredit / route_rows GM round-trip)
#pragma once

#include <cstdint>
#include <dsv41_k7/config.hpp>
#include <dsv41_k7/draft_if.hpp>
#include <pto/pto-inst.hpp>
#include "kernels/activation_mxfp8_m16.hpp"

#ifdef __DAV_VEC__
namespace dsv41_k7::draft::fast {

using namespace pto;
using namespace dsv41;

// ============================================================================
// 1. Fused Draft Context RMSNorm + MXFP8 Quantize
//    Pass 1 (8 AIVs, role==1, cluster 0..7): 1 row = 5120 BF16 (10 KB) per AIV
//      -> writes inv_rms[row] (0.0f if slots[row] < 0) to hidden_f32[row].
//    Pass 2 (64 AIVs, 80 tiles of 64 cols): loads 16x64 full + 64 norm + 8 inv_rms
//      -> scales in UB + rounds BF16 + calls encode_activation_group directly!
// ============================================================================
using ContextRowBf = Tile<TileType::Vec, bfloat16_t, 1, kHiddenSize>;
using ContextInvTile = Tile<TileType::Vec, float, 1, M>;
using ContextNorm64 = Tile<TileType::Vec, bfloat16_t, 1, KTile>;

__tf__ __aicore__ inline void draft_row_inv_rms_vf(
    ContextRowBf::TileDType __in__ row_arg,
    ContextInvTile::TileDType __out__ inv_arg)
{
    auto* x = reinterpret_cast<__ubuf__ bfloat16_t*>(__cce_get_tile_ptr(row_arg));
    auto* out = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(inv_arg));
    constexpr float kInvWidth = 1.0f / static_cast<float>(kHiddenSize);
    constexpr float kEps = 1.0e-6f;
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
        const auto one = pset_b32(PAT_VL1);
        RegTensor<float> acc, unity;
        vbr(acc, 0.0f);
        vbr(unity, 1.0f);
        for (uint16_t col = 0; col < kHiddenSize; col += 64) {
            RegTensor<bfloat16_t> raw;
            RegTensor<float> v;
            vlds(raw, x, col, UNPK_B16);
            vcvt(v, raw, full, PART_EVEN);
            vmula(acc, v, v, full, MODE_ZEROING);
        }
        RegTensor<float> total;
        vcadd(total, acc, full, MODE_ZEROING);
        vmuls(total, total, kInvWidth, one, MODE_ZEROING);
        vadds(total, total, kEps, one, MODE_ZEROING);
        vsqrt(total, total, one, MODE_ZEROING);
        vdiv(total, unity, total, one, MODE_ZEROING);
        vsts(total, out, 0, ONEPT_B32, one);
    }
}

__aicore__ __attribute__((noinline)) void context_rms_inv_row(
    const __gm__ int64_t* main_rms_args, int row)
{
    auto* slots = data<int32_t>(const_cast<__gm__ int64_t*>(main_rms_args), 0);
    auto* full_gm = data<bfloat16_t>(const_cast<__gm__ int64_t*>(main_rms_args), 1);
    auto* hidden_f32 = reinterpret_cast<__gm__ uint32_t*>(
        data<bfloat16_t>(const_cast<__gm__ int64_t*>(main_rms_args), 3));
    const int slot = static_cast<int>(__builtin_cce_ld_dev(
        reinterpret_cast<__gm__ uint32_t*>(slots + row), 0));
    if (row >= 6 || slot < 0) {
        __builtin_cce_st_dev(0u, hidden_f32 + row, 0);
        return;
    }
    ContextRowBf row_ub;
    ContextInvTile inv_ub;
    TASSIGN(row_ub, 0);
    TASSIGN(inv_ub, kHiddenSize * sizeof(bfloat16_t));
    using GmRow = GlobalTensor<bfloat16_t, Shape<1, 1, 1, 1, kHiddenSize>,
                               pto::Stride<kHiddenSize, kHiddenSize, kHiddenSize, kHiddenSize, 1>, Layout::ND>;
    GmRow src(full_gm + row * kHiddenSize);
    TLOAD(row_ub, src);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    draft_row_inv_rms_vf(row_ub.data(), inv_ub.data());
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    const float inv = inv_ub.GetValue(0);
    __builtin_cce_st_dev(__builtin_bit_cast(uint32_t, inv), hidden_f32 + row, 0);
}

__tf__ __aicore__ inline void fused_rms_quant_panel_vf(
    Vec64<F>::TileDType __out__ payload_arg,
    ScalePair::TileDType __out__ scales_arg,
    Vec64<bfloat16_t>::TileDType __in__ full_arg,
    ContextNorm64::TileDType __in__ norm_arg,
    ContextInvTile::TileDType __in__ inv_arg,
    uint16_t rows)
{
    auto* payload = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(payload_arg));
    auto* codes = reinterpret_cast<__ubuf__ uint16_t*>(__cce_get_tile_ptr(scales_arg));
    auto* full_in = reinterpret_cast<__ubuf__ bfloat16_t*>(__cce_get_tile_ptr(full_arg));
    auto* norm_in = reinterpret_cast<__ubuf__ bfloat16_t*>(__cce_get_tile_ptr(norm_arg));
    auto* inv_in = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(inv_arg));
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
        const auto lower = pset_b32(PAT_VL32);
        MaskReg upper;
        pnot(upper, lower, full);
        const auto one = pset_b32(PAT_VL1);
        RegTensor<int32_t> scale_one, max_recip_exponent;
        vbr(scale_one, static_cast<int32_t>(ScaleOne));
        vbr(max_recip_exponent, 254);
        RegTensor<bfloat16_t> norm_bf;
        RegTensor<float> norm_f, zero;
        vlds(norm_bf, norm_in, 0, UNPK_B16);
        vcvt(norm_f, norm_bf, full, PART_EVEN);
        vbr(zero, 0.0f);
        for (uint16_t row = 0; row < M; ++row) {
            RegTensor<float> value = zero;
            const bool active = row < rows && row < kStepRows;
            if (active) {
                RegTensor<bfloat16_t> x_bf, rounded;
                RegTensor<float> inv_r;
                vlds(x_bf, full_in, row * KTile, UNPK_B16);
                vlds(inv_r, inv_in, row, BRC_B32);
                vcvt(value, x_bf, full, PART_EVEN);
                vmul(value, value, inv_r, full, MODE_ZEROING);
                vmul(value, value, norm_f, full, MODE_ZEROING);
                // Match draft_main_full_rms BF16 rounding before MXFP8 quantization.
                vcvt(rounded, value, full, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(value, rounded, full, PART_EVEN);
            }
            encode_activation_group(value, payload, codes, row * KTile, row,
                                    KTile, row >= rows, full, lower, upper, one,
                                    scale_one, max_recip_exponent);
        }
    }
}

__aicore__ __attribute__((noinline)) void context_rms_quant_all(
    const __gm__ int64_t* main_rms_args, const __gm__ int64_t* quant_args, int worker)
{
    auto* full_gm = data<bfloat16_t>(const_cast<__gm__ int64_t*>(main_rms_args), 1);
    auto* norm_gm = data<bfloat16_t>(const_cast<__gm__ int64_t*>(main_rms_args), 2);
    auto* inv_gm = reinterpret_cast<__gm__ float*>(
        data<bfloat16_t>(const_cast<__gm__ int64_t*>(main_rms_args), 3));
    auto* counts = data<int32_t>(const_cast<__gm__ int64_t*>(quant_args), 3);
    auto* payload_gm = data<F>(const_cast<__gm__ int64_t*>(quant_args), 4);
    auto* scales_gm = data<uint8_t>(const_cast<__gm__ int64_t*>(quant_args), 5);
    const int rows = static_cast<int>(__builtin_cce_ld_dev(
        reinterpret_cast<__gm__ uint32_t*>(counts), 0));
    if (rows <= 0) return;

    constexpr int FullUb = 0;       // 16 * 64 * 2 = 2048 B
    constexpr int NormUb = 2048;    // 64 * 2 = 128 B
    constexpr int InvUb = 2176;     // 16 * 4 = 64 B
    constexpr int OutUb = 2240;     // 16 * 64 = 1024 B
    constexpr int ScaleUb = 3264;   // 16 * 2 = 32 B
    Vec64<bfloat16_t> full_ub;
    ContextNorm64 norm_ub;
    ContextInvTile inv_ub;
    Vec64<F> out_ub;
    ScalePair scale_ub;
    TASSIGN(full_ub, FullUb);
    TASSIGN(norm_ub, NormUb);
    TASSIGN(inv_ub, InvUb);
    TASSIGN(out_ub, OutUb);
    TASSIGN(scale_ub, ScaleUb);

    using GmInv = GlobalTensor<float, Shape<1, 1, 1, 1, M>, pto::Stride<M, M, M, M, 1>, Layout::ND>;
    GmInv inv_src(inv_gm);
    TLOAD(inv_ub, inv_src);

    constexpr int kTiles = kHiddenSize / KTile;  // 80
    using Input = dsv41::GM<bfloat16_t, M, KTile>;
    using GmNorm = GlobalTensor<bfloat16_t, Shape<1, 1, 1, 1, KTile>,
                                pto::Stride<KTile, KTile, KTile, KTile, 1>, Layout::ND>;
    using Output = dsv41::GM<F, M, KTile>;
    using Scales = GlobalTensor<uint8_t, Shape<1, 1, 1, 1, M * Groups>,
                                pto::Stride<1, 1, 1, 1, 1>, Layout::ND>;

    for (int tile = worker; tile < kTiles; tile += kNumClusters * kAivPerCluster) {
        const int col = tile * KTile;
        Input gm_full(full_gm + col, typename Input::Shape(M, KTile), typename Input::Stride(M, kHiddenSize));
        GmNorm gm_norm(norm_gm + col);
        TLOAD(full_ub, gm_full);
        TLOAD(norm_ub, gm_norm);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        fused_rms_quant_panel_vf(out_ub.data(), scale_ub.data(), full_ub.data(),
                                 norm_ub.data(), inv_ub.data(), static_cast<uint16_t>(rows));
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        Output gm_out(payload_gm + col, typename Output::Shape(M, KTile), typename Output::Stride(M, kHiddenSize));
        Scales gm_sc(scales_gm + (col / Group) * M);
        TSTORE(gm_out, out_ub);
        TSTORE(gm_sc, scale_ub);
        if (tile + kNumClusters * kAivPerCluster < kTiles) {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        }
    }
}

// ============================================================================
// 2. Fused 1-AIV Draft Top3(128) + DirectPlan Compact (cluster 0, role 1)
//    Replaces 7-AIV publish_route_row + DraftRouteCredit FFTS + route_rows GM
//    round-trip + compact_draft_routes in ONE single UB pass (< 0.8 us!).
// ============================================================================
constexpr int kDraftRows = kSpecDraftTokens;  // 7
constexpr int kDraftExp = kDraftExperts;      // 128
constexpr int kDraftK = kDraftTopK;           // 3
static_assert(kDraftRows == 7 && kDraftExp == 128 && kDraftK == 3);

using DraftPartTile = Tile<TileType::Vec, float, kDraftRows, kDraftExp, BLayout::RowMajor, kDraftRows, kDraftExp>;
using DraftBiasTile = Tile<TileType::Vec, float, 1, kDraftExp, BLayout::RowMajor, 1, kDraftExp>;
using DraftIdsTile = Tile<TileType::Vec, int32_t, kDraftRows, 8, BLayout::RowMajor, kDraftRows, 8>;
using DraftGainsTile = Tile<TileType::Vec, float, kDraftRows, 8, BLayout::RowMajor, kDraftRows, 8>;

__tf__ __aicore__ inline void draft_score_and_top3_vf(
    DraftPartTile::TileDType __in__ p0_arg,
    DraftPartTile::TileDType __in__ p1_arg,
    DraftPartTile::TileDType __in__ p2_arg,
    DraftPartTile::TileDType __in__ p3_arg,
    DraftBiasTile::TileDType __in__ bias_arg,
    DraftPartTile::TileDType __out__ scores_arg,
    DraftIdsTile::TileDType __out__ ids_arg,
    DraftGainsTile::TileDType __out__ gains_arg,
    float route_scale)
{
    auto* p0 = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(p0_arg));
    auto* p1 = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(p1_arg));
    auto* p2 = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(p2_arg));
    auto* p3 = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(p3_arg));
    auto* bias = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(bias_arg));
    auto* scores_ub = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(scores_arg));
    auto* ids_ub = reinterpret_cast<__ubuf__ int32_t*>(__cce_get_tile_ptr(ids_arg));
    auto* gains_ub = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(gains_arg));
    constexpr float kSuppressed = -3.402823e38f;
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
        const auto one = pset_b32(PAT_VL1);
        const auto route = pset_b32(PAT_VL8);
        RegTensor<float> b0, b1, suppressed, zero, unity;
        RegTensor<int32_t> idx0, idx1, sentinel, routes;
        vlds(b0, bias, 0, NORM);
        vlds(b1, bias, 64, NORM);
        vbr(suppressed, kSuppressed);
        vbr(zero, 0.0f);
        vbr(unity, 1.0f);
        vci(idx0, 0, INC_ORDER);
        vci(idx1, 64, INC_ORDER);
        vbr(sentinel, 2147483647);
        vci(routes, 0, INC_ORDER);

        for (uint16_t row = 0; row < kDraftRows; ++row) {
            RegTensor<float> cand[2];
            #pragma unroll
            for (uint16_t ch = 0; ch < 2; ++ch) {
                const uint16_t pos = row * kDraftExp + ch * 64;
                RegTensor<float> x, t, y, z;
                vlds(x, p0, pos, NORM);
                vlds(t, p1, pos, NORM); vadd(x, x, t, full, MODE_ZEROING);
                vlds(t, p2, pos, NORM); vadd(x, x, t, full, MODE_ZEROING);
                vlds(t, p3, pos, NORM); vadd(x, x, t, full, MODE_ZEROING);
                // Exact same softplus-sqrt scoring as moe_gate_route.cpp::score_rows!
                vabs(y, x, full);
                vmuls(y, y, -1.0f, full, MODE_ZEROING);
                vexp(y, y, full, MODE_ZEROING);
                RegTensor<float> ex = y;
                vadds(y, y, 1.0f, full, MODE_ZEROING);
                vln(y, y, full, MODE_ZEROING);
                vmaxs(t, x, 0.0f, full, MODE_ZEROING);
                vadd(y, y, t, full, MODE_ZEROING);
                vmuls(z, x, -1.0f, full, MODE_ZEROING);
                vadds(z, z, -10.0f, full, MODE_ZEROING);
                vmaxs(z, z, 0.0f, full, MODE_ZEROING);
                vmins(z, z, 1.0f, full, MODE_ZEROING);
                vmul(z, z, ex, full, MODE_ZEROING);
                vmax(y, y, z, full, MODE_ZEROING);
                vsqrt(y, y, full, MODE_ZEROING);
                vsts(y, scores_ub, pos, NORM_B32, full);
                vadd(cand[ch], y, ch == 0 ? b0 : b1, full, MODE_ZEROING);
            }
            mem_bar(VST_VLD);

            RegTensor<float> sum = zero, selected = zero;
            RegTensor<int32_t> picked_ids;
            vbr(picked_ids, -1);
            #pragma unroll
            for (uint16_t choice = 0; choice < kDraftK; ++choice) {
                MaskReg larger;
                vcmp_gt(larger, cand[1], cand[0], full);
                RegTensor<int32_t> first;
                RegTensor<float> maxima;
                vsel(first, idx1, idx0, larger);
                vmax(maxima, cand[0], cand[1], full, MODE_ZEROING);

                RegTensor<float> best;
                vcmax(best, maxima, full, MODE_ZEROING);
                vdup(best, best, full, POS_LOWEST, MODE_ZEROING);
                MaskReg match;
                vcmp_eq(match, maxima, best, full);
                vsel(first, first, sentinel, match);
                RegTensor<int32_t> winner;
                vcmin(winner, first, full, MODE_ZEROING);

                RegTensor<int32_t> safe;
                vmins(safe, winner, kDraftExp - 1, one, MODE_ZEROING);
                RegTensor<float> sc;
                vgather2(sc, scores_ub + row * kDraftExp, (RegTensor<uint32_t>&)safe, one);
                vadd(sum, sum, sc, one, MODE_ZEROING);

                MaskReg out_lane;
                vcmps_eq(out_lane, routes, static_cast<int32_t>(choice), route);
                vdup(picked_ids, winner, out_lane, POS_LOWEST, MODE_MERGING);
                vdup(selected, sc, out_lane, POS_LOWEST, MODE_MERGING);

                if (choice + 1 < kDraftK) {
                    vdup(winner, winner, full, POS_LOWEST, MODE_ZEROING);
                    MaskReg c0, c1;
                    vcmp_eq(c0, idx0, winner, full);
                    vcmp_eq(c1, idx1, winner, full);
                    vsel(cand[0], suppressed, cand[0], c0);
                    vsel(cand[1], suppressed, cand[1], c1);
                }
            }
            vdup(sum, sum, route, POS_LOWEST, MODE_ZEROING);
            vdiv(sum, unity, sum, route);
            vmul(selected, selected, sum, route, MODE_ZEROING);
            vmuls(selected, selected, route_scale, route, MODE_ZEROING);
            vsts(picked_ids, ids_ub, row * 8, NORM_B32, route);
            vsts(selected, gains_ub, row * 8, NORM_B32, route);
        }
    }
}

__aicore__ __attribute__((noinline)) void draft_select_and_compact_128(
    __gm__ float* gate_parts, __gm__ float* bias, __gm__ int64_t* grouped_args,
    uint32_t route_scale_bits, uint64_t fault)
{
    set_mask_norm();
    set_vector_mask(-1, -1);
    constexpr int PartBytes = kDraftRows * kDraftExp * sizeof(float);  // 3584 B
    constexpr int P0Ub = 0;
    constexpr int P1Ub = PartBytes;
    constexpr int P2Ub = 2 * PartBytes;
    constexpr int P3Ub = 3 * PartBytes;
    constexpr int ScoresUb = 4 * PartBytes;
    constexpr int BiasUb = 5 * PartBytes;          // 17920 B
    constexpr int IdsUb = BiasUb + 512;            // 18432 B
    constexpr int GainsUb = IdsUb + 256;           // 18688 B

    DraftPartTile p0, p1, p2, p3, sc;
    DraftBiasTile bias_ub;
    DraftIdsTile ids_ub;
    DraftGainsTile gains_ub;
    TASSIGN(p0, P0Ub); TASSIGN(p1, P1Ub); TASSIGN(p2, P2Ub); TASSIGN(p3, P3Ub);
    TASSIGN(sc, ScoresUb); TASSIGN(bias_ub, BiasUb);
    TASSIGN(ids_ub, IdsUb); TASSIGN(gains_ub, GainsUb);

    using GmPart = dsv41::GM<float, kDraftRows, kDraftExp>;
    using GmBias = GlobalTensor<float, Shape<1, 1, 1, 1, kDraftExp>,
                                pto::Stride<kDraftExp, kDraftExp, kDraftExp, kDraftExp, 1>, Layout::ND>;
    GmPart g0(gate_parts, {kDraftRows, kDraftExp}, {M, kDraftExp});
    GmPart g1(gate_parts + M * kDraftExp, {kDraftRows, kDraftExp}, {M, kDraftExp});
    GmPart g2(gate_parts + 2 * M * kDraftExp, {kDraftRows, kDraftExp}, {M, kDraftExp});
    GmPart g3(gate_parts + 3 * M * kDraftExp, {kDraftRows, kDraftExp}, {M, kDraftExp});
    GmBias gb(bias);
    TLOAD(p0, g0); TLOAD(p1, g1); TLOAD(p2, g2); TLOAD(p3, g3); TLOAD(bias_ub, gb);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    draft_score_and_top3_vf(p0.data(), p1.data(), p2.data(), p3.data(), bias_ub.data(),
                            sc.data(), ids_ub.data(), gains_ub.data(),
                            __builtin_bit_cast(float, route_scale_bits));
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

    auto* ids_ptr = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(IdsUb));
    auto* gains_ptr = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(GainsUb));

    // Validate & link present experts in exact sorted expert-ID order!
    constexpr int Edges = kDraftRouteEdges;  // 21
    uint32_t present[kDraftExp / 32] = {0, 0, 0, 0};
    uint8_t first[kDraftExp];
    uint8_t next[Edges];
    bool all_legal = true;
    for (int edge = Edges - 1; edge >= 0; --edge) {
        const int r = edge / kDraftK, ch = edge % kDraftK;
        const int idx = r * 8 + ch;
        const uint32_t expert = static_cast<uint32_t>(ids_ptr[idx]);
        const uint32_t gain_bits = gains_ptr[idx];
        const bool legal = expert < kDraftExp && (gain_bits & 0x7f800000u) != 0x7f800000u;
        all_legal &= legal;
        if (!legal) continue;
        const uint32_t bit = 1u << (expert & 31u);
        auto& bits = present[expert >> 5];
        next[edge] = (bits & bit) ? first[expert] : static_cast<uint8_t>(Edges);
        first[expert] = static_cast<uint8_t>(edge);
        bits |= bit;
    }
    if (!all_legal) {
        __builtin_cce_st_dev(0x80u, reinterpret_cast<__gm__ uint32_t*>(fault), 0);
    }

    auto* counts = dsv41::data<uint32_t>(grouped_args, 8);
    auto* indices = dsv41::data<uint32_t>(grouped_args, 2);
    auto* masks = dsv41::data<uint32_t>(grouped_args, 9);
    auto* restore = reinterpret_cast<__gm__ uint64_t*>(dsv41::data<uint32_t>(grouped_args, 16));
    auto* geometry = reinterpret_cast<__gm__ uint64_t*>(dsv41::data<uint32_t>(grouped_args, 17));
    int active = 0, rows = 0, jobs = 0;
    for (int word = 0; word < kDraftExp / 32; ++word) {
        for (uint32_t bits = present[word]; bits; bits &= bits - 1) {
            const uint32_t expert = static_cast<uint32_t>(word * 32 + __builtin_ctz(bits));
            uint32_t mask = 0;
            uint32_t gain[kDraftRows]{};
            for (int edge = first[expert]; edge != Edges; edge = next[edge]) {
                const int token = edge / kDraftK, choice = edge % kDraftK;
                mask |= 1u << token;
                gain[token] = gains_ptr[token * 8 + choice];
            }
            int packed = 0;
            for (uint32_t left = mask; left; left &= left - 1) {
                const uint32_t token = static_cast<uint32_t>(__builtin_ctz(left));
                const uint64_t pair = (uint64_t{gain[token]} << 32) | token;
                __builtin_cce_st_dev(pair, restore + active * kStepRows + packed, 0);
                ++packed;
            }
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
    const bool valid = all_legal && active > 0 && jobs == Edges && rows >= active * 16 && rows <= kDraftW2Rows;
    __builtin_cce_st_dev(valid ? static_cast<uint32_t>(active) : 0u, counts, 0);
    dsb(DSB_DDR);
}

}  // namespace dsv41_k7::draft::fast
#endif
