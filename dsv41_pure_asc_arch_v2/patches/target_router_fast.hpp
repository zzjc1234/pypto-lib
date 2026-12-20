#pragma once

#include <cstdint>
#include <pto/pto-inst.hpp>
#include <dsv41_k7/config.hpp>
#include "tensor.h"
#include "intrinsic.h"

#ifdef __DAV_VEC__
namespace dsv41_k7::moe::fast_router {

using namespace pto;

constexpr int kTargetExp = kTargetExperts; // 384
constexpr int kTopK = kTargetTopK;         // 6
constexpr int kPadW = kRouterPadWidth;     // 8
constexpr int kRows = kStepRows;           // 8
constexpr int kMaxUnion = kRows * kTopK;   // 48

// UB layout for fast_top6_s8 (total = 5,120 B = 5 KiB):
//   [0 .. 1536)    : logits[384] (float)
//   [1536 .. 3072) : bias[384]   (float, preloaded BEFORE GateLocal wait!)
//   [3072 .. 4608) : score[384]  (float, raw poly9 scores)
//   [4608 .. 4640) : out_ids[8]  (int32)
//   [4640 .. 4672) : out_gains[8](float)
constexpr int kTop6LogitsUb = 0;
constexpr int kTop6BiasUb   = 1536;
constexpr int kTop6ScoreUb  = 3072;
constexpr int kTop6IdsUb    = 4608;
constexpr int kTop6GainsUb  = 4640;

template <typename T>
__aicore__ inline __gm__ T* tensor_ptr(__gm__ int64_t* args, int idx)
{
    auto* t = reinterpret_cast<__gm__ Tensor*>(args[idx]);
    return reinterpret_cast<__gm__ T*>(t->buffer.addr) + t->start_offset;
}

__tf__ __aicore__ inline void top6_score_select_vf(
    Tile<TileType::Vec, float, 1, kTargetExp>::TileDType __in__ logits_tile,
    Tile<TileType::Vec, float, 1, kTargetExp>::TileDType __in__ bias_tile,
    Tile<TileType::Vec, float, 1, kTargetExp>::TileDType __out__ score_tile,
    Tile<TileType::Vec, int32_t, 1, kPadW>::TileDType __out__ ids_tile,
    Tile<TileType::Vec, float, 1, kPadW>::TileDType __out__ gains_tile)
{
    auto* logits_ub = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(logits_tile));
    auto* bias_ub   = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(bias_tile));
    auto* score_ub  = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(score_tile));
    auto* ids_ub    = reinterpret_cast<__ubuf__ int32_t*>(__cce_get_tile_ptr(ids_tile));
    auto* gains_ub  = reinterpret_cast<__ubuf__ float*>(__cce_get_tile_ptr(gains_tile));

    __VEC_SCOPE__ {
        const MaskReg full = pset_b32(PAT_ALL);
        const MaskReg top8 = pset_b32(PAT_VL8);
        uint32_t six = kTopK;
        const MaskReg top6 = plt_b32(six, POST_UPDATE);

        RegTensor<float> zero, one, neg_inf;
        vbr(zero, 0.0f);
        vbr(one, 1.0f);
        vbr(neg_inf, -3.402823466e38f);

        // Exact Horner poly9 constants from track_b_top6_s8_0.pto
        RegTensor<float> c0, c1, c2, c3, c4, c5, c6, c7, c8, c9;
        vbr(c0,  4.71802573883906007e-4f);
        vbr(c1, -4.22692392021417618e-4f);
        vbr(c2, -8.53642850415781140e-5f);
        vbr(c3,  2.19207606278359890e-3f);
        vbr(c4,  2.92900949716567993e-4f);
        vbr(c5,  4.98603982850909233e-3f);
        vbr(c6,  1.11446101218461990e-2f);
        vbr(c7,  3.28707918524742126e-2f);
        vbr(c8,  1.15995183587074280e-1f);
        vbr(c9,  8.32554638385772705e-1f);

        RegTensor<float> b0, b1, b2, b3, b4, b5;

#define DSV41_FAST_TOP6_EVAL_CHUNK(seg, biased_out) \
        do { \
            const int off = (seg) * 64; \
            RegTensor<float> x, bv, ax, h, he, sq, t, p, neg, relu, psq, pv, sc, tmp; \
            vlds(x, logits_ub, off, NORM); \
            vlds(bv, bias_ub, off, NORM); \
            MaskReg pos; \
            vcmps_gt(pos, x, 0.0f, full); \
            vabs(ax, x, full); \
            vmuls(h, ax, -0.5f, full, MODE_ZEROING); \
            vexp(he, h, full, MODE_ZEROING); \
            vmul(sq, he, he, full, MODE_ZEROING); \
            vsub(t, one, sq, full, MODE_ZEROING); \
            p = c0; \
            tmp = c1; vmula(tmp, p, t, full, MODE_ZEROING); p = tmp; \
            tmp = c2; vmula(tmp, p, t, full, MODE_ZEROING); p = tmp; \
            tmp = c3; vmula(tmp, p, t, full, MODE_ZEROING); p = tmp; \
            tmp = c4; vmula(tmp, p, t, full, MODE_ZEROING); p = tmp; \
            tmp = c5; vmula(tmp, p, t, full, MODE_ZEROING); p = tmp; \
            tmp = c6; vmula(tmp, p, t, full, MODE_ZEROING); p = tmp; \
            tmp = c7; vmula(tmp, p, t, full, MODE_ZEROING); p = tmp; \
            tmp = c8; vmula(tmp, p, t, full, MODE_ZEROING); p = tmp; \
            tmp = c9; vmula(tmp, p, t, full, MODE_ZEROING); p = tmp; \
            vmul(neg, he, p, full, MODE_ZEROING); \
            vmax(relu, x, zero, full, MODE_ZEROING); \
            psq = relu; \
            vmula(psq, neg, neg, full, MODE_ZEROING); \
            vsqrt(pv, psq, full, MODE_ZEROING); \
            vsel(sc, pv, neg, pos); \
            vsts(sc, score_ub, off, NORM_B32, full); \
            vadd(biased_out, sc, bv, full, MODE_ZEROING); \
        } while (0)

        DSV41_FAST_TOP6_EVAL_CHUNK(0, b0);
        DSV41_FAST_TOP6_EVAL_CHUNK(1, b1);
        DSV41_FAST_TOP6_EVAL_CHUNK(2, b2);
        DSV41_FAST_TOP6_EVAL_CHUNK(3, b3);
        DSV41_FAST_TOP6_EVAL_CHUNK(4, b4);
        DSV41_FAST_TOP6_EVAL_CHUNK(5, b5);
#undef DSV41_FAST_TOP6_EVAL_CHUNK

        RegTensor<int32_t> id0, id1, id2, id3, id4, id5, invalid_id, top6_ids;
        vci(id0, 0, INC_ORDER);
        vci(id1, 64, INC_ORDER);
        vci(id2, 128, INC_ORDER);
        vci(id3, 192, INC_ORDER);
        vci(id4, 256, INC_ORDER);
        vci(id5, 320, INC_ORDER);
        vbr(invalid_id, INT32_MAX);
        vbr(top6_ids, 0);

        // 6-pass in-register exact top-6 (strict '>' across chunks + vcmin tie-break = smallest index wins)
        #pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            RegTensor<float> best_v = b0;
            RegTensor<int32_t> best_id = id0;
            MaskReg gt;
            vcmp_gt(gt, b1, best_v, full); vsel(best_v, b1, best_v, gt); vsel(best_id, id1, best_id, gt);
            vcmp_gt(gt, b2, best_v, full); vsel(best_v, b2, best_v, gt); vsel(best_id, id2, best_id, gt);
            vcmp_gt(gt, b3, best_v, full); vsel(best_v, b3, best_v, gt); vsel(best_id, id3, best_id, gt);
            vcmp_gt(gt, b4, best_v, full); vsel(best_v, b4, best_v, gt); vsel(best_id, id4, best_id, gt);
            vcmp_gt(gt, b5, best_v, full); vsel(best_v, b5, best_v, gt); vsel(best_id, id5, best_id, gt);

            RegTensor<float> gmax;
            vcmax(gmax, best_v, full);
            vdup(gmax, gmax, full, POS_LOWEST, MODE_ZEROING);
            MaskReg ties;
            vcmp_eq(ties, best_v, gmax, full);
            RegTensor<int32_t> cand_id, win_id, win_brc;
            vsel(cand_id, best_id, invalid_id, ties);
            vcmin(win_id, cand_id, full, MODE_ZEROING);
            vdup(win_brc, win_id, full, POS_LOWEST, MODE_ZEROING);

            MaskReg k_slot;
            vcmps_eq(k_slot, id0, k, top8);
            vsel(top6_ids, win_brc, top6_ids, k_slot);

            MaskReg hit;
            vcmp_eq(hit, id0, win_brc, full); vsel(b0, neg_inf, b0, hit);
            vcmp_eq(hit, id1, win_brc, full); vsel(b1, neg_inf, b1, hit);
            vcmp_eq(hit, id2, win_brc, full); vsel(b2, neg_inf, b2, hit);
            vcmp_eq(hit, id3, win_brc, full); vsel(b3, neg_inf, b3, hit);
            vcmp_eq(hit, id4, win_brc, full); vsel(b4, neg_inf, b4, hit);
            vcmp_eq(hit, id5, win_brc, full); vsel(b5, neg_inf, b5, hit);
        }

        vsts(top6_ids, ids_ub, 0, NORM_B32, top8);

        // Gather raw poly9 scores for the 6 selected experts and normalize with exact xor-4/2/1 sum order
        mem_bar(VST_VLD);
        RegTensor<float> raw_sc, val;
        vgather2(raw_sc, score_ub, (RegTensor<uint32_t>&)top6_ids, top6);
        vsel(val, raw_sc, zero, top6);

        // Exact same 3-step butterfly reduction (xor 4, xor 2, xor 1) as __pypto_vf_track_b_top6_s8_2
        RegTensor<uint32_t> lane_u = (RegTensor<uint32_t>&)id0;
        RegTensor<uint32_t> bit4, bit2, bit1, shuf_idx;
        RegTensor<float> shuf, sum;
        vbr(bit4, 4u); vxor(shuf_idx, lane_u, bit4, top8);
        vselr((RegTensor<uint32_t>&)shuf, (RegTensor<uint32_t>&)val, shuf_idx);
        vadd(sum, val, shuf, top8, MODE_ZEROING);

        vbr(bit2, 2u); vxor(shuf_idx, lane_u, bit2, top8);
        vselr((RegTensor<uint32_t>&)shuf, (RegTensor<uint32_t>&)sum, shuf_idx);
        vadd(sum, sum, shuf, top8, MODE_ZEROING);

        vbr(bit1, 1u); vxor(shuf_idx, lane_u, bit1, top8);
        vselr((RegTensor<uint32_t>&)shuf, (RegTensor<uint32_t>&)sum, shuf_idx);
        vadd(sum, sum, shuf, top8, MODE_ZEROING);

        MaskReg pos_sum;
        vcmps_gt(pos_sum, sum, 0.0f, top8);
        vsel(sum, sum, one, pos_sum);
        RegTensor<float> scaled, gains;
        vmuls(scaled, val, 1.5f, top8, MODE_ZEROING);
        vdiv(gains, scaled, sum, top8, MODE_ZEROING);
        vsts(gains, gains_ub, 0, NORM_B32, top8);
    }
}

__aicore__ inline void preload_top6_bias(__gm__ int64_t* args)
{
    Tile<TileType::Vec, float, 1, kTargetExp> bias;
    TASSIGN(bias, kTop6BiasUb);
    GlobalTensor<float, TileShape2D<float, 1, kTargetExp>, BaseShape2D<float, 1, kTargetExp>> bias_gm(
        tensor_ptr<float>(args, 1));
    TLOAD(bias, bias_gm);
}

// Assumes bias was preloaded (or preloads if bias_preloaded == false)
__aicore__ __attribute__((noinline)) void run_top6_s8(__gm__ int64_t* args, int row, bool bias_preloaded = true)
{
    set_mask_norm();
    set_vector_mask(-1, -1);
    Tile<TileType::Vec, float, 1, kTargetExp> logits, bias, score;
    Tile<TileType::Vec, int32_t, 1, kPadW> out_ids;
    Tile<TileType::Vec, float, 1, kPadW> out_gains;
    TASSIGN(logits, kTop6LogitsUb);
    TASSIGN(bias, kTop6BiasUb);
    TASSIGN(score, kTop6ScoreUb);
    TASSIGN(out_ids, kTop6IdsUb);
    TASSIGN(out_gains, kTop6GainsUb);

    if (!bias_preloaded) preload_top6_bias(args);
    GlobalTensor<float, TileShape2D<float, 1, kTargetExp>, BaseShape2D<float, 1, kTargetExp>> logits_gm(
        tensor_ptr<float>(args, 0) + row * kTargetExp);
    TLOAD(logits, logits_gm);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    top6_score_select_vf(logits.data(), bias.data(), score.data(), out_ids.data(), out_gains.data());

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    GlobalTensor<int32_t, TileShape2D<int32_t, 1, kPadW>, BaseShape2D<int32_t, 1, kPadW>> ids_gm(
        tensor_ptr<int32_t>(args, 2) + row * kPadW);
    GlobalTensor<float, TileShape2D<float, 1, kPadW>, BaseShape2D<float, 1, kPadW>> gains_gm(
        tensor_ptr<float>(args, 3) + row * kPadW);
    TSTORE(ids_gm, out_ids);
    TSTORE(gains_gm, out_gains);
}

// Native zero-BAR.ALL, zero-dcci(ENTIRE_DATA_CACHE) Compact kernel on C0 AIV0.
// Identical ABI & bit-exact output to track_b_compact_s8:
//   args[0]: all_ids[8][8]   (in, int32)
//   args[1]: all_gains[8][8] (in, float)
//   args[2]: ids[48]         (out, int32, unused = -1)
//   args[3]: masks[48]       (out, int32, unused = 0)
//   args[4]: coeffs[48][16]  (out, float, unused = 0.0f)
//   args[5]: union_count[1]  (out, int32, written via st_dev!)
__aicore__ __attribute__((noinline)) void run_compact_s8(__gm__ int64_t* args)
{
    // UB layout (total = 4,864 B < 5 KiB):
    //   [0 .. 256)     : in_ids[64]     (int32)
    //   [256 .. 512)   : in_gains[64]   (float)
    //   [512 .. 768)   : out_ids[64]    (int32, store first 48)
    //   [768 .. 1024)  : out_masks[64]  (int32, store first 48)
    //   [1024 .. 1792) : slot_of[384]   (int16, init -1)
    //   [1792 .. 4864) : out_coeffs[48*16] (float, init 0.0f)
    constexpr int kInIdsUb    = 0;
    constexpr int kInGainsUb  = 256;
    constexpr int kOutIdsUb   = 512;
    constexpr int kOutMasksUb = 768;
    constexpr int kSlotOfUb   = 1024;
    constexpr int kCoeffsUb   = 1792;

    set_mask_norm();
    set_vector_mask(-1, -1);

    Tile<TileType::Vec, int32_t, 1, 64> in_ids, out_ids, out_masks;
    Tile<TileType::Vec, float, 1, 64> in_gains;
    Tile<TileType::Vec, int16_t, 1, kTargetExp> slot_of;
    Tile<TileType::Vec, float, kMaxUnion, 16> out_coeffs;

    TASSIGN(in_ids, kInIdsUb);
    TASSIGN(in_gains, kInGainsUb);
    TASSIGN(out_ids, kOutIdsUb);
    TASSIGN(out_masks, kOutMasksUb);
    TASSIGN(slot_of, kSlotOfUb);
    TASSIGN(out_coeffs, kCoeffsUb);

    GlobalTensor<int32_t, TileShape2D<int32_t, 1, 64>, BaseShape2D<int32_t, 1, 64>> in_ids_gm(
        tensor_ptr<int32_t>(args, 0));
    GlobalTensor<float, TileShape2D<float, 1, 64>, BaseShape2D<float, 1, 64>> in_gains_gm(
        tensor_ptr<float>(args, 1));
    TLOAD(in_ids, in_ids_gm);
    TLOAD(in_gains, in_gains_gm);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    // Overlap UB zero/sentinel initialization on PIPE_V with the MTE2 TLOAD!
    TEXPANDS(out_ids, int32_t{-1});
    TEXPANDS(out_masks, int32_t{0});
    TEXPANDS(slot_of, int16_t{-1});
    TEXPANDS(out_coeffs, 0.0f);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

    auto* ids_in     = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(kInIdsUb));
    auto* gains_in   = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(kInGainsUb));
    auto* ids_out    = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(kOutIdsUb));
    auto* masks_out  = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(kOutMasksUb));
    auto* slot_map   = reinterpret_cast<__ubuf__ int16_t*>(static_cast<uintptr_t>(kSlotOfUb));
    auto* coeffs_out = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(kCoeffsUb));

    int32_t count = 0;
    for (int r = 0; r < kRows; ++r) {
        const int32_t bit = int32_t{1} << r;
        const int base = r * kPadW;
        for (int c = 0; c < kTopK; ++c) {
            const int32_t e = ids_in[base + c];
            int32_t s = static_cast<int32_t>(slot_map[e]);
            if (s < 0) {
                s = count++;
                slot_map[e] = static_cast<int16_t>(s);
                ids_out[s] = e;
                masks_out[s] = bit;
            } else {
                masks_out[s] |= bit;
            }
            coeffs_out[s * 16 + r] = gains_in[base + c];
        }
    }

    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);

    Tile<TileType::Vec, int32_t, 1, kMaxUnion> ids_slice, masks_slice;
    TASSIGN(ids_slice, kOutIdsUb);
    TASSIGN(masks_slice, kOutMasksUb);
    GlobalTensor<int32_t, TileShape2D<int32_t, 1, kMaxUnion>, BaseShape2D<int32_t, 1, kMaxUnion>> ids_gm(
        tensor_ptr<int32_t>(args, 2));
    GlobalTensor<int32_t, TileShape2D<int32_t, 1, kMaxUnion>, BaseShape2D<int32_t, 1, kMaxUnion>> masks_gm(
        tensor_ptr<int32_t>(args, 3));
    GlobalTensor<float, TileShape2D<float, kMaxUnion, 16>, BaseShape2D<float, kMaxUnion, 16>> coeffs_gm(
        tensor_ptr<float>(args, 4));
    TSTORE(ids_gm, ids_slice);
    TSTORE(masks_gm, masks_slice);
    TSTORE(coeffs_gm, out_coeffs);

    // Publish union_count via uncached device store (0 dcci(ENTIRE_DATA_CACHE)!)
    auto* count_gm = tensor_ptr<int32_t>(args, 5);
    __builtin_cce_st_dev(static_cast<uint32_t>(count), reinterpret_cast<__gm__ uint32_t*>(count_gm), 0);
}

}  // namespace dsv41_k7::moe::fast_router
#endif
