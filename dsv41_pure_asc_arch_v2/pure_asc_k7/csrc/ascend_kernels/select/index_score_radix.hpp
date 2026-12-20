// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include <cstdint>
#include <pto/pto-inst.hpp>
#include <dsv41_k7/config.hpp>

using namespace pto;
namespace track3::indexer::score_core {
using F4 = float4_e2m1x2_t;
using S = float8_e8m0_t;

template <typename T, int R, int C, int BR, int BC, Layout L = Layout::ND>
using GM = GlobalTensor<T, TileShape2D<T, R, C, L>, BaseShape2D<T, BR, BC, L>, L>;
template <typename T, int R, int C>
using Vec = Tile<TileType::Vec, T, R, C>;
using QueryScale = Tile<TileType::Mat, S, 192, 4, BLayout::RowMajor, DYNAMIC, 4, SLayout::RowMajor, 32>;
using KeyScale = Tile<TileType::Mat, S, 4, 128, BLayout::ColMajor, 4, 128, SLayout::ColMajor, 32>;

__aicore__ inline int read(__gm__ int32_t* ptr) {
    dcci((__gm__ void*)ptr, cache_line_t::SINGLE_CACHE_LINE);
    return *ptr;
}

__aicore__ inline int minimum(int a, int b) { return a < b ? a : b; }

#if defined(__DAV_VEC__)
template <int QueryRows = 6>
__aicore__ inline void prepare_weights(__gm__ bfloat16_t* weights, int count) {
    Tile<TileType::Vec, bfloat16_t, QueryRows, 32, BLayout::RowMajor, DYNAMIC, 32> weight(count);
    Vec<bfloat16_t, 1, QueryRows * 32> weight_raw;
    Vec<float, 1, QueryRows * 32> scaled;
    Vec<bfloat16_t, 1, QueryRows * 32> rounded;
    TASSIGN(weight, 249344);
    TASSIGN(weight_raw, 249344);
    TASSIGN(scaled, 249856);
    TASSIGN(rounded, 249856 + QueryRows * 32 * sizeof(float));
    GM<bfloat16_t, DYNAMIC, 32, DYNAMIC, 32> wg(weights,
        TileShape2D<bfloat16_t, DYNAMIC, 32>(count, 32), BaseShape2D<bfloat16_t, DYNAMIC, 32>(count, 32));
    // Preserve the previous fragment's vector reads before reusing weight storage.
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    TLOAD(weight, wg);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TCVT(scaled, weight_raw, RoundMode::CAST_RINT);
    TMULS(scaled, scaled, 0.015625f);
    TCVT(rounded, scaled, RoundMode::CAST_RINT);
}

#endif
}namespace track3::indexer::score {
    using namespace score_core;
        constexpr int Page8CacheColumns = 14336;
        constexpr int Page8DotBytes = 128 * 256 * sizeof(bfloat16_t);
        constexpr int Page8CacheBase = 2 * Page8DotBytes;
        constexpr int Page8HistBase = Page8CacheBase + 4 * Page8CacheColumns * sizeof(uint16_t);
        static_assert(Page8HistBase + 4 * 512 <= 253440);

#if defined(__DAV_VEC__)
        template <typename T>
        __aicore__ inline __ubuf__ T* ub(int offset) {
            Vec<T, 1, 32> tile;
            TASSIGN(tile, offset);
            return tile.data();
        }
        using CandidateKeys = Vec<uint16_t, 1, 512>;
        using CandidateIndices = Vec<uint32_t, 1, 512>;
        template <int HistogramTile = 128>
        __aicore__ inline void write_cached_row(RegTensor<bfloat16_t>& a, RegTensor<bfloat16_t>& b,
        __ubuf__ uint16_t* dst, __ubuf__ uint16_t* hist, int valid0, int valid1,
        int span0, int span1, bool reset, __ubuf__ uint16_t* pool_valid, bool gathered) {
            vector_u16 h0, h1, pos, negkey, sign, key, high, invalid, lane_valid;
            vector_u8 bytes, unused;
            vector_u16 first_key;
            vector_bool negative, pool_mask;
            auto full = pset_b16(PAT_ALL);
            mem_bar(VST_VLD);
            if (reset) {
                vbr(h0, uint16_t(0));
                vbr(h1, uint16_t(0));
            }
            else {
                vlds(h0, hist, 0, NORM);
                vlds(h1, hist, 128, NORM);
            }
            vbr(sign, uint16_t(0x8000));
            vbr(invalid, uint16_t(0x007f));
            vadds(a, a, bfloat16_t(0), full, MODE_ZEROING);
            vcmps_lt(negative, (vector_s16&)a, int16_t(0), full);
            vxor(pos, (vector_u16&)a, sign, full, MODE_ZEROING);
            vnot(negkey, (vector_u16&)a, full, MODE_ZEROING);
            vsel(key, negkey, pos, negative);
            uint32_t remaining = valid0;
            auto valid = CreatePredicate<uint16_t>(remaining);
            vsel(key, key, invalid, valid);
            if (gathered) {
                vlds(lane_valid, pool_valid, 0, NORM);
                vcmps_eq(pool_mask, lane_valid, uint16_t(1), full);
                vsel(key, key, invalid, pool_mask);
            }
            vsts(key, dst, 0, NORM_B16, full);
            first_key = key;
            if constexpr (HistogramTile == 128) {
                vshrs(high, key, 8, full, MODE_ZEROING);
                vpack(bytes, high, LOWER);
                remaining = span0;
                auto hist_mask = CreatePredicate<uint8_t>(remaining);
                chistv2(h0, bytes, hist_mask, Bin_N0);
                chistv2(h1, bytes, hist_mask, Bin_N1);
            }
            vadds(b, b, bfloat16_t(0), full, MODE_ZEROING);
            vcmps_lt(negative, (vector_s16&)b, int16_t(0), full);
            vxor(pos, (vector_u16&)b, sign, full, MODE_ZEROING);
            vnot(negkey, (vector_u16&)b, full, MODE_ZEROING);
            vsel(key, negkey, pos, negative);
            remaining = valid1;
            valid = CreatePredicate<uint16_t>(remaining);
            vsel(key, key, invalid, valid);
            if (gathered) {
                vlds(lane_valid, pool_valid, 128, NORM);
                vcmps_eq(pool_mask, lane_valid, uint16_t(1), full);
                vsel(key, key, invalid, pool_mask);
            }
            vsts(key, dst, 128, NORM_B16, full);
            if constexpr (HistogramTile == 256) {
                vdintlv(unused, bytes, (vector_u8&)first_key, (vector_u8&)key);
                remaining = span0 + span1;
                auto mask = CreatePredicate<uint8_t>(remaining);
                chistv2(h0, bytes, mask, Bin_N0);
                chistv2(h1, bytes, mask, Bin_N1);
            } else {
                vshrs(high, key, 8, full, MODE_ZEROING);
                vpack(bytes, high, LOWER);
                remaining = span1;
                auto hist_mask = CreatePredicate<uint8_t>(remaining);
                chistv2(h0, bytes, hist_mask, Bin_N0);
                chistv2(h1, bytes, hist_mask, Bin_N1);
            }
            vsts(h0, hist, 0, NORM_B16, full);
            vsts(h1, hist, 128, NORM_B16, full);
        }
        __tf__ __aicore__ void compact_validity(__ubuf__ uint32_t* out,
                                                int p0, int p1, int p2, int p3) {
            __VEC_SCOPE__ {
                vector_u32 value;
                auto full = pset_b32(PAT_ALL);
                for (uint16_t piece = 0; piece < 4; ++piece) {
                    int page = piece == 0 ? p0 : piece == 1 ? p1 : piece == 2 ? p2 : p3;
                    vbr(value, uint32_t(page >= 0));
                    vsts(value, out, piece * 64, NORM_B32, full);
                }
            }
        }
        template <int HistogramTile>
        __tf__ __aicore__ void score_cache(__ubuf__ bfloat16_t* src, __ubuf__ bfloat16_t* weights,
        __ubuf__ uint16_t* cache, __ubuf__ uint16_t* hist, int column, int span0, int span1,
        int v00, int v01, int v10, int v11, int v20, int v21, bool have_dot,
        __ubuf__ uint16_t* pool_valid, bool gathered) {
            __VEC_SCOPE__ {
                RegTensor<bfloat16_t> s00, s01, s10, s11, s20, s21, d00, d01, d10, d11, d20, d21, w0, w1, w2;
                auto full = pset_b16(PAT_ALL);
                vbr(s00, bfloat16_t(0));
                vbr(s01, bfloat16_t(0));
                vbr(s10, bfloat16_t(0));
                vbr(s11, bfloat16_t(0));
                vbr(s20, bfloat16_t(0));
                vbr(s21, bfloat16_t(0));
                if (have_dot) {
#pragma unroll 4
                    for (uint16_t h = 0; h < 32; ++h) {
                        vlds(w0, weights, h, BRC_B16);
                        vlds(w1, weights, h + 32, BRC_B16);
                        vlds(w2, weights, h + 64, BRC_B16);
                        vlds(d00, src, h * 256, NORM);
                        vlds(d01, src, h * 256 + 128, NORM);
                        vlds(d10, src, (h + 32) * 256, NORM);
                        vlds(d11, src, (h + 32) * 256 + 128, NORM);
                        vlds(d20, src, (h + 64) * 256, NORM);
                        vlds(d21, src, (h + 64) * 256 + 128, NORM);
                        vmaxs(d00, d00, bfloat16_t(0), full, MODE_ZEROING);
                        vmaxs(d01, d01, bfloat16_t(0), full, MODE_ZEROING);
                        vmaxs(d10, d10, bfloat16_t(0), full, MODE_ZEROING);
                        vmaxs(d11, d11, bfloat16_t(0), full, MODE_ZEROING);
                        vmaxs(d20, d20, bfloat16_t(0), full, MODE_ZEROING);
                        vmaxs(d21, d21, bfloat16_t(0), full, MODE_ZEROING);
                        vmadd(d00, w0, s00, full, MODE_ZEROING);
                        vmadd(d01, w0, s01, full, MODE_ZEROING);
                        vmadd(d10, w1, s10, full, MODE_ZEROING);
                        vmadd(d11, w1, s11, full, MODE_ZEROING);
                        vmadd(d20, w2, s20, full, MODE_ZEROING);
                        vmadd(d21, w2, s21, full, MODE_ZEROING);
                        s00 = d00;
                        s01 = d01;
                        s10 = d10;
                        s11 = d11;
                        s20 = d20;
                        s21 = d21;
                    }
                }
                write_cached_row<HistogramTile>(s00, s01, cache+column, hist, v00, v01, span0, span1, column == 0, pool_valid, gathered);
                write_cached_row<HistogramTile>(s10, s11, cache+25600+column, hist+256, v10, v11, span0, span1, column == 0, pool_valid, gathered);
                write_cached_row<HistogramTile>(s20, s21, cache+51200+column, hist+512, v20, v21, span0, span1, column == 0, pool_valid, gathered);
            }
        }
        __tf__ __aicore__ void score_cache_page8(
            __ubuf__ bfloat16_t* src, __ubuf__ bfloat16_t* weights,
            __ubuf__ uint16_t* cache, __ubuf__ uint16_t* hist,
            int column, int span0, int span1, int row, int valid0, int valid1,
            bool have_dot, __ubuf__ uint16_t* pool_valid, bool compact_pages) {
            __VEC_SCOPE__ {
                RegTensor<bfloat16_t> low, high, d0, d1, weight;
                auto full = pset_b16(PAT_ALL);
                vbr(low, bfloat16_t(0));
                vbr(high, bfloat16_t(0));
                if (have_dot) {
#pragma unroll 4
                    for (uint16_t h = 0; h < 32; ++h) {
                        int head = row * 32 + h;
                        vlds(weight, weights, head, BRC_B16);
                        vlds(d0, src, head * 256, NORM);
                        vlds(d1, src, head * 256 + 128, NORM);
                        vmaxs(d0, d0, bfloat16_t(0), full, MODE_ZEROING);
                        vmaxs(d1, d1, bfloat16_t(0), full, MODE_ZEROING);
                        vmadd(d0, weight, low, full, MODE_ZEROING);
                        vmadd(d1, weight, high, full, MODE_ZEROING);
                        low = d0;
                        high = d1;
                    }
                }
                write_cached_row<256>(low, high, cache + row * Page8CacheColumns + column,
                    hist + row * 256, valid0, valid1, span0, span1, column == 0, pool_valid, compact_pages);
            }
        }

        __aicore__ inline void threshold_bin(vector_u16 h0, vector_u16 h1, vector_u16& rank,
                                            vector_u16& bin, vector_u16& residual) {
            vector_u16 i0, i1, c0, c1, previous0, previous1, zero, missing;
            vector_bool ge0, ge1, before0, before1;
            auto full = pset_b16(PAT_ALL);
            vci((vector_s16&)i0, int16_t(0), INC_ORDER);
            vci((vector_s16&)i1, int16_t(128), INC_ORDER);
            vbr(zero, uint16_t(0));
            vbr(missing, uint16_t(65535));
            vcmp_ge(ge0, h0, rank, full);
            vcmp_ge(ge1, h1, rank, full);
            vsel(c0, i0, missing, ge0);
            vsel(c1, i1, missing, ge1);
            vmin(c0, c0, c1, full, MODE_ZEROING);
            vcmin(c1, c0, full, MODE_ZEROING);
            vdup(bin, c1, full, POS_LOWEST, MODE_ZEROING);
            vcmp_lt(before0, i0, bin, full);
            vcmp_lt(before1, i1, bin, full);
            vsel(previous0, h0, zero, before0);
            vsel(previous1, h1, zero, before1);
            vmax(previous0, previous0, previous1, full, MODE_ZEROING);
            vcmax(previous1, previous0, full, MODE_ZEROING);
            vdup(previous0, previous1, full, POS_LOWEST, MODE_ZEROING);
            vcmp_eq(ge0, i0, bin, full);
            vcmp_eq(ge1, i1, bin, full);
            vsel(c0, h0, zero, ge0);
            vsel(c1, h1, zero, ge1);
            vmax(c0, c0, c1, full, MODE_ZEROING);
            vcmax(c1, c0, full, MODE_ZEROING);
            vdup(c0, c1, full, POS_LOWEST, MODE_ZEROING);
            vsub(residual, c0, rank, full, MODE_ZEROING);
            vsub(rank, rank, previous0, full, MODE_ZEROING);
        }
        __aicore__ inline void find_threshold(__ubuf__ uint16_t* keys, int width,
                                              __ubuf__ uint16_t* scratch, bool cached,
                                              __ubuf__ uint16_t* cached_hist,
                                              vector_u16& key_cutoff, vector_u16& key_boundary) {
            vector_u16 h0, h1, h2, h3, rank, bin, residual, cutoff;
            vector_u8 lo, hi, prefix;
            vector_bool selected;
            auto full = pset_b16(PAT_ALL);
            if (cached) {
                vlds(h0, cached_hist, 0, NORM);
                vlds(h1, cached_hist, 128, NORM);
            } else {
                vbr(h0, uint16_t(0));
                vbr(h1, uint16_t(0));
                vbr(h2, uint16_t(0));
                vbr(h3, uint16_t(0));
                uint32_t remaining = width;
                for (uint16_t c = 0; c < (width + 255) / 256; c += 2) {
                    auto mask = CreatePredicate<uint8_t>(remaining);
                    vlds(lo, hi, (__ubuf__ uint8_t*)keys, c * 512, DINTLV_B8);
                    chistv2(h0, hi, mask, Bin_N0);
                    chistv2(h1, hi, mask, Bin_N1);
                    if (c + 1 < (width + 255) / 256) {
                        mask = CreatePredicate<uint8_t>(remaining);
                        vlds(lo, hi, (__ubuf__ uint8_t*)keys, (c + 1) * 512, DINTLV_B8);
                        chistv2(h2, hi, mask, Bin_N0);
                        chistv2(h3, hi, mask, Bin_N1);
                    }
                }
                vadd(h0, h0, h2, full, MODE_ZEROING);
                vadd(h1, h1, h3, full, MODE_ZEROING);
            }
            vbr(rank, uint16_t(width - 511));
            threshold_bin(h0, h1, rank, bin, residual);
            vpack(prefix, bin, LOWER);
            auto full8 = pset_b8(PAT_ALL);
            vdup(prefix, prefix, full8, POS_LOWEST, MODE_ZEROING);
            vshls(cutoff, bin, 8, full, MODE_ZEROING);
            vbr(h0, uint16_t(0));
            vbr(h1, uint16_t(0));
            vbr(h2, uint16_t(0));
            vbr(h3, uint16_t(0));
            uint32_t remaining = width;
            for (uint16_t c = 0; c < (width + 255) / 256; c += 2) {
                auto mask = CreatePredicate<uint8_t>(remaining);
                vlds(lo, hi, (__ubuf__ uint8_t*)keys, c * 512, DINTLV_B8);
                vcmp_eq(selected, hi, prefix, mask);
                chistv2(h0, lo, selected, Bin_N0);
                chistv2(h1, lo, selected, Bin_N1);
                if (c + 1 < (width + 255) / 256) {
                    mask = CreatePredicate<uint8_t>(remaining);
                    vlds(lo, hi, (__ubuf__ uint8_t*)keys, (c + 1) * 512, DINTLV_B8);
                    vcmp_eq(selected, hi, prefix, mask);
                    chistv2(h2, lo, selected, Bin_N0);
                    chistv2(h3, lo, selected, Bin_N1);
                }
            }
            vadd(h0, h0, h2, full, MODE_ZEROING);
            vadd(h1, h1, h3, full, MODE_ZEROING);
            threshold_bin(h0, h1, rank, bin, residual);
            vor(cutoff, cutoff, bin, full, MODE_ZEROING);
            vector_u16 key, lane, squeezed;
            vector_align align;
            auto out = scratch;
            sprclr(SPR_AR);
            remaining = width;
            for (uint16_t c = 0; c < (width + 127) / 128; ++c) {
                auto mask = CreatePredicate<uint16_t>(remaining);
                vlds(key, keys, c * 128, NORM);
                vci((vector_s16&)lane, int16_t(c * 128), INC_ORDER);
                vcmp_eq(selected, key, cutoff, mask);
                vsqz(squeezed, lane, selected, MODE_STORED);
                vstur(align, squeezed, out, POST_UPDATE);
            }
            vstar(align, out);
            mem_bar(VST_VLD);
            vector_u32 index, shift, packed;
            auto full32 = pset_b32(PAT_ALL);
            vcvt(index, residual, full, PART_EVEN);
            vbr(shift, 1u);
            vand(shift, shift, index, full32, MODE_ZEROING);
            vshls(shift, shift, 4, full32, MODE_ZEROING);
            vshrs(index, index, 1, full32, MODE_ZEROING);
            vgather2(packed, (__ubuf__ uint32_t*)scratch, index, full32);
            vshr(packed, packed, (vector_s32&)shift, full32, MODE_ZEROING);
            vpack(lane, packed, LOWER);
            key_cutoff = cutoff;
            vdup(key_boundary, lane, full, POS_LOWEST, MODE_ZEROING);
        }
        __tf__ __aicore__ void vector_threshold(__ubuf__ uint16_t* keys, int width,
                                               __ubuf__ uint16_t* scratch, __ubuf__ uint16_t* result) {
            __VEC_SCOPE__ {
                vector_u16 cutoff, boundary;
                find_threshold(keys, width, scratch, false, (__ubuf__ uint16_t*)0, cutoff, boundary);
                auto full = pset_b16(PAT_ALL);
                vsts(cutoff, result, 0, NORM_B16, full);
                vsts(boundary, result, 128, NORM_B16, full);
            }
        }
        __aicore__ inline void packed_threshold(__ubuf__ uint16_t* keys, int width, int scratch, int hist_base,
        uint32_t& cutoff, int& boundary) {
            cutoff = 0x007f;
            boundary = -1;
            if (width>512) {
                vector_threshold(keys, width, ub<uint16_t>(scratch), ub<uint16_t>(hist_base));
                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                cutoff = ub<uint16_t>(hist_base)[0];
                boundary = ub<uint16_t>(hist_base)[128];
                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            }
        }
        __tf__ __aicore__ void packed_select(__ubuf__ uint16_t* outk, __ubuf__ uint32_t* outi,
        __ubuf__ uint16_t* src, __ubuf__ uint32_t* ids, __ubuf__ uint32_t* table,
        int width, uint32_t cutoff, int boundary, bool gathered, bool map_output, int page_shift = 7) {
            auto result = outi;
            __VEC_SCOPE__ {
                vector_u32 key, lane, logical, tmp, page, squeezed, invalid, shift;
                vector_u16 key16, zero16;
                vector_bool eq, strict, early, keep, valid, packed_mask;
                vector_align align;
                auto full = pset_b32(PAT_ALL);
                auto full16 = pset_b16(PAT_ALL);
                vbr(invalid, 0xffffffffu);
                vbr(zero16, uint16_t(0));
                for (uint16_t c = 0;c<8;++c)vsts(invalid, outi, c*64, NORM_B32, full);
                for (uint16_t c = 0;c<4;++c)vsts(zero16, outk, c*128, NORM_B16, full16);
                mem_bar(VST_VST);
                sprclr(SPR_AR);
                uint32_t remaining = width;
                for (uint16_t c = 0;c<(width+63)/64;++c) {
                    auto mask = CreatePredicate<uint32_t>(remaining);
                    vlds((vector_u16&)key, src, c*64, UNPK_B16);
                    vci((vector_s32&)lane, int32_t(c*64), INC_ORDER);
                    vcmps_gt(strict, key, cutoff, mask);
                    vcmps_eq(eq, key, cutoff, mask);
                    vcmps_le(early, (vector_s32&)lane, boundary, mask);
                    pand(eq, eq, early, mask);
                    por(keep, strict, eq, mask);
                    vcmps_gt(valid, key, 0x007fu, mask);
                    pand(keep, keep, valid, mask);
                    {
                        vlds(logical, ids, c*64, NORM);
                    }
                    vsqz(squeezed, logical, keep, MODE_STORED);
                    vstur(align, squeezed, outi, POST_UPDATE);
                }
                vstar(align, outi);
                // Map only the selected rows, retaining their logical order.
                if (map_output) {
                    mem_bar(VST_VLD);
                    for (uint16_t c = 0; c < 8; ++c) {
                        vlds(logical, result, c * 64, NORM);
                        vcmps_ne(valid, logical, 0xffffffffu, full);
                        if (gathered) {
                            vgather2(page, table, logical, valid);
                            logical = page;
                        } else {
                            vshrs(tmp, logical, page_shift, full, MODE_ZEROING);
                            vgather2(page, table, tmp, valid);
                            vshls(page, page, page_shift, full, MODE_ZEROING);
                            vbr(tmp, uint32_t((1 << page_shift) - 1));
                            vand(tmp, logical, tmp, full, MODE_ZEROING);
                            vadd(logical, page, tmp, full, MODE_ZEROING);
                        }
                        vsel(logical, logical, invalid, valid);
                        vsts(logical, result, c * 64, NORM_B32, full);
                    }
                }
            }
        }
        __tf__ __aicore__ void merge_select(__ubuf__ uint16_t* outk, __ubuf__ uint32_t* outi,
        __ubuf__ uint16_t* src, __ubuf__ uint32_t* ids, __ubuf__ uint32_t* table,
        int width, bool gathered, bool map_output, __ubuf__ uint16_t* scratch, int page_shift = 7) {
            auto result = outi;
            __VEC_SCOPE__ {
                vector_u16 cutoff16, boundary16;
                vector_u32 cutoff, boundary;
                if (width > 512) {
                    find_threshold(src, width, scratch, false, (__ubuf__ uint16_t*)0, cutoff16, boundary16);
                    mem_bar(VLD_VST);
                } else {
                    vbr(cutoff16, uint16_t(0x007f));
                    vbr(boundary16, uint16_t(65535));
                }
                auto convert_mask = pset_b16(PAT_ALL);
                vcvt(cutoff, cutoff16, convert_mask, PART_EVEN);
                vcvt(boundary, boundary16, convert_mask, PART_EVEN);
                vector_u32 key, lane, logical, tmp, page, squeezed, invalid, shift;
                vector_u16 key16, zero16;
                vector_bool eq, strict, early, keep, valid, packed_mask;
                vector_align align;
                auto full = pset_b32(PAT_ALL);
                auto full16 = pset_b16(PAT_ALL);
                vbr(invalid, 0xffffffffu);
                vbr(zero16, uint16_t(0));
                for (uint16_t c = 0;c<8;++c)vsts(invalid, outi, c*64, NORM_B32, full);
                for (uint16_t c = 0;c<4;++c)vsts(zero16, outk, c*128, NORM_B16, full16);
                mem_bar(VST_VST);
                sprclr(SPR_AR);
                uint32_t remaining = width;
                for (uint16_t c = 0;c<(width+63)/64;++c) {
                    auto mask = CreatePredicate<uint32_t>(remaining);
                    vlds((vector_u16&)key, src, c*64, UNPK_B16);
                    vci((vector_s32&)lane, int32_t(c*64), INC_ORDER);
                    vcmp_gt(strict, key, cutoff, mask);
                    vcmp_eq(eq, key, cutoff, mask);
                    vcmp_le(early, lane, boundary, mask);
                    pand(eq, eq, early, mask);
                    por(keep, strict, eq, mask);
                    vcmps_gt(valid, key, 0x007fu, mask);
                    pand(keep, keep, valid, mask);
                    {
                        vlds(logical, ids, c*64, NORM);
                    }
                    vsqz(squeezed, logical, keep, MODE_STORED);
                    vstur(align, squeezed, outi, POST_UPDATE);
                }
                vstar(align, outi);
                // Map only the selected rows, retaining their logical order.
                if (map_output) {
                    mem_bar(VST_VLD);
                    for (uint16_t c = 0; c < 8; ++c) {
                        vlds(logical, result, c * 64, NORM);
                        vcmps_ne(valid, logical, 0xffffffffu, full);
                        if (gathered) {
                            vgather2(page, table, logical, valid);
                            logical = page;
                        } else {
                            vshrs(tmp, logical, page_shift, full, MODE_ZEROING);
                            vgather2(page, table, tmp, valid);
                            vshls(page, page, page_shift, full, MODE_ZEROING);
                            vbr(tmp, uint32_t((1 << page_shift) - 1));
                            vand(tmp, logical, tmp, full, MODE_ZEROING);
                            vadd(logical, page, tmp, full, MODE_ZEROING);
                        }
                        vsel(logical, logical, invalid, valid);
                        vsts(logical, result, c * 64, NORM_B32, full);
                    }
                }
            }
        }
        __aicore__ inline void select_local(__ubuf__ uint16_t* outk, __ubuf__ uint32_t* outi,
                                            __ubuf__ uint16_t* src, int width, vector_u16& cutoff,
                                            vector_u16& boundary, int logical_begin) {
            vector_u16 key, lane, squeezed, zero;
            vector_bool eq, strict, early, keep, valid;
            vector_align align;
            auto full = pset_b16(PAT_ALL);
            auto full32 = pset_b32(PAT_ALL);
            auto packed = (__ubuf__ uint16_t*)0;
            vbr(zero, uint16_t(65535));
            for (uint16_t c = 0; c < 4; ++c) vsts(zero, packed, c * 128, NORM_B16, full);
            mem_bar(VST_VST);
            sprclr(SPR_AR);
            uint32_t remaining = width;
            for (uint16_t c = 0; c < (width + 127) / 128; ++c) {
                auto mask = CreatePredicate<uint16_t>(remaining);
                vlds(key, src, c * 128, NORM);
                vci((vector_s16&)lane, int16_t(c * 128), INC_ORDER);
                vcmp_gt(strict, key, cutoff, mask);
                vcmp_eq(eq, key, cutoff, mask);
                vcmp_le(early, (vector_s16&)lane, (vector_s16&)boundary, mask);
                pand(eq, eq, early, mask);
                por(keep, strict, eq, mask);
                vcmps_gt(valid, key, uint16_t(0x007f), mask);
                pand(keep, keep, valid, mask);
                vsqz(squeezed, lane, keep, MODE_STORED);
                vstur(align, squeezed, packed, POST_UPDATE);
            }
            vstar(align, packed);
            mem_bar(VST_VLD);
            vector_u16 interleaved, unused;
            vector_u32 index, local, gathered, shift, invalid;
            vbr(invalid, 0xffffffffu);
            for (uint16_t c = 0; c < 8; ++c) {
                vlds(lane, (__ubuf__ uint16_t*)0, c * 64, NORM);
                vintlv(interleaved, unused, lane, lane);
                vcvt(local, interleaved, full, PART_EVEN);
                vcmps_ne(valid, local, 65535u, full32);
                vadds(index, local, uint32_t(logical_begin), full32, MODE_ZEROING);
                vsel(index, index, invalid, valid);
                vsts(index, outi, c * 64, NORM_B32, full32);
                vbr(shift, 1u);
                vand(shift, local, shift, full32, MODE_ZEROING);
                vshls(shift, shift, 4, full32, MODE_ZEROING);
                vshrs(local, local, 1, full32, MODE_ZEROING);
                vbr(gathered, 0u);
                vgather2(gathered, (__ubuf__ uint32_t*)src, local, valid);
                vshr(gathered, gathered, (vector_s32&)shift, full32, MODE_ZEROING);
                vpack(key, gathered, LOWER);
                vector_bool packed_mask;
                ppack(packed_mask, full32, LOWER);
                vsts(key, outk, c * 64, NORM_B16, packed_mask);
            }
        }
        __tf__ __aicore__ void local_select(__ubuf__ uint16_t* outk, __ubuf__ uint32_t* outi,
                                           __ubuf__ uint16_t* keys, int width, int logical_begin,
                                           __ubuf__ uint16_t* cached_hist) {
            __VEC_SCOPE__ {
                vector_u16 cutoff, boundary;
                if (width > 512) {
                    find_threshold(keys, width, (__ubuf__ uint16_t*)0, true, cached_hist, cutoff, boundary);
                    mem_bar(VLD_VST);
                } else {
                    vbr(cutoff, uint16_t(0x007f));
                    vbr(boundary, uint16_t(65535));
                }
                select_local(outk, outi, keys, width, cutoff, boundary, logical_begin);
            }
        }
        __aicore__ inline void local_topk(
            __gm__ uint16_t* out_keys, __gm__ uint32_t* out_indices,
            int lane, int logical, int width, int shard
        ) {
            constexpr int QueryRows = 4, CacheBase = Page8CacheBase;
            constexpr int CacheColumns = Page8CacheColumns;
            constexpr int HistBase = Page8HistBase;
            constexpr int shards = dsv41_k7::kNumClusters;
            for (int row = 0;row<QueryRows;++row) {
                auto keys = ub<uint16_t>(CacheBase+row*CacheColumns*2);
                CandidateKeys selected_keys;
                CandidateIndices selected_indices;
                TASSIGN(selected_keys, 51200 + row * 3072);
                TASSIGN(selected_indices, 52224 + row * 3072);
                local_select(selected_keys.data(), selected_indices.data(), keys, width, logical,
                             ub<uint16_t>(HistBase + row * 512));
            }
            // Publish all local query rows through one strided DMA per output.
            const int first = lane * QueryRows;
            constexpr int rows = QueryRows;
            Tile<TileType::Vec, uint16_t, QueryRows, 1536, BLayout::RowMajor, DYNAMIC, 512> keys(rows);
            Tile<TileType::Vec, uint32_t, QueryRows, 768, BLayout::RowMajor, DYNAMIC, 512> indices(rows);
            TASSIGN(keys, 51200);
            TASSIGN(indices, 52224);
            int index = (first * shards + shard) * 512;
            GM<uint16_t, DYNAMIC, 512, DYNAMIC, DYNAMIC> kg(out_keys + index,
                TileShape2D<uint16_t, DYNAMIC, 512>(rows, 512), BaseShape2D<uint16_t, DYNAMIC, DYNAMIC>(rows, shards * 512));
            GM<uint32_t, DYNAMIC, 512, DYNAMIC, DYNAMIC> ig(out_indices + index,
                TileShape2D<uint32_t, DYNAMIC, 512>(rows, 512), BaseShape2D<uint32_t, DYNAMIC, DYNAMIC>(rows, shards * 512));
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            TSTORE(kg, keys);
            TSTORE(ig, indices);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }
        __tf__ __aicore__ void compact_keys(__ubuf__ uint16_t* out, __ubuf__ uint16_t* keys,
                                            int width, uint32_t cutoff, int boundary) {
            __VEC_SCOPE__ {
                vector_u16 key, selected;
                vector_s16 lane;
                vector_bool strict, equal, early, keep, valid;
                vector_align align;
                sprclr(SPR_AR);
                uint32_t remaining = width;
                for (uint16_t c = 0; c < (width + 127) / 128; ++c) {
                    auto mask = CreatePredicate<uint16_t>(remaining);
                    vlds(key, keys, c * 128, NORM);
                    vci(lane, int16_t(c * 128), INC_ORDER);
                    vcmps_gt(strict, key, uint16_t(cutoff), mask);
                    vcmps_eq(equal, key, uint16_t(cutoff), mask);
                    vcmps_le(early, lane, int16_t(boundary), mask);
                    pand(equal, equal, early, mask);
                    por(keep, strict, equal, mask);
                    vcmps_gt(valid, key, uint16_t(0x007f), mask);
                    pand(keep, keep, valid, mask);
                    vsqz(selected, key, keep, MODE_STORED);
                    vstur(align, selected, out, POST_UPDATE);
                }
                vstar(align, out);
            }
        }
        __tf__ __aicore__ void unpack_scores(__ubuf__ bfloat16_t* dst, __ubuf__ uint16_t* src) {
            __VEC_SCOPE__ {
                vector_u16 key, positive, negative, bits, sign;
                vector_bool mask;
                auto full = pset_b16(PAT_ALL);
                vbr(sign, uint16_t(0x8000));
                for (uint16_t c = 0; c < 2; ++c) {
                    vlds(key, src, c * 128, NORM);
                    vcmps_ge(mask, key, uint16_t(0x8000), full);
                    vxor(positive, key, sign, full, MODE_ZEROING);
                    vnot(negative, key, full, MODE_ZEROING);
                    vsel(bits, positive, negative, mask);
                    vsts(bits, (__ubuf__ uint16_t*)dst, c * 128, NORM_B16, full);
                }
            }
        }
        __tf__ __aicore__ void block_max_keys(__ubuf__ uint32_t* dst, __ubuf__ uint16_t* src, int width) {
            __VEC_SCOPE__ {
                vector_u32 keys, maxima, lower, zero, negative_tail;
                vector_bool negative;
                auto full = pset_b32(PAT_ALL);
                uint32_t count = 8;
                auto reduced = CreatePredicate<uint32_t>(count);
                vbr(zero, 0u);
                vbr(negative_tail, 0xffffu);
                for (uint16_t c = 0; c < (width + 63) / 64; ++c) {
                    vlds((vector_u16&)keys, src, c * 64, UNPK_B16);
                    vcgmax(maxima, keys, full);
                    vcmps_lt(negative, maxima, 0x8000u, reduced);
                    vsel(lower, negative_tail, zero, negative);
                    vshls(maxima, maxima, 16, reduced, MODE_ZEROING);
                    vor(maxima, maxima, lower, reduced, MODE_ZEROING);
                    vsts(maxima, dst, c * 8, NORM_B32, reduced);
                }
            }
        }
        __tf__ __aicore__ void block_maxima(__ubuf__ float* dst, __ubuf__ uint16_t* src, int width) {
            __VEC_SCOPE__ {
                vector_u32 keys, maxima, positive, negative, bits, sign;
                vector_bool positive_mask;
                auto full = pset_b32(PAT_ALL);
                uint32_t count = 8;
                auto reduced = CreatePredicate<uint32_t>(count);
                vbr(sign, 0x8000u);
                for (uint16_t c = 0; c < (width + 63) / 64; ++c) {
                    vlds((vector_u16&)keys, src, c * 64, UNPK_B16);
                    vcgmax(maxima, keys, full);
                    vcmps_ge(positive_mask, maxima, 0x8000u, reduced);
                    vxor(positive, maxima, sign, reduced, MODE_ZEROING);
                    vnot(negative, maxima, reduced, MODE_ZEROING);
                    vsel(bits, positive, negative, positive_mask);
                    vshls(bits, bits, 16, reduced, MODE_ZEROING);
                    vsts((vector_f32&)bits, dst, c * 8, NORM_B32, reduced);
                }
            }
        }
        __aicore__ inline void merge_b1(__gm__ uint16_t* keys, __gm__ uint32_t* ids,
                                                 __gm__ uint32_t* output, int token, int owners) {
            constexpr int Shards = dsv41_k7::kNumClusters;
            const int entries = owners * 512;
            const int index = token * Shards * 512;
            using InKeys = Tile<TileType::Vec, uint16_t, 1, 16384, BLayout::RowMajor, 1, DYNAMIC>;
            using InIds = Tile<TileType::Vec, uint32_t, 1, 16384, BLayout::RowMajor, 1, DYNAMIC>;
            InKeys in_keys(entries);
            InIds in_ids(entries);
            TASSIGN(in_keys, 0);
            TASSIGN(in_ids, 65536);
            GM<uint16_t, 1, DYNAMIC, 1, DYNAMIC> kg(keys + index,
                TileShape2D<uint16_t, 1, DYNAMIC>(1, entries),
                BaseShape2D<uint16_t, 1, DYNAMIC>(1, entries));
            GM<uint32_t, 1, DYNAMIC, 1, DYNAMIC> ig(ids + index,
                TileShape2D<uint32_t, 1, DYNAMIC>(1, entries),
                BaseShape2D<uint32_t, 1, DYNAMIC>(1, entries));
            TLOAD(in_keys, kg);
            TLOAD(in_ids, ig);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            CandidateKeys selected_keys;
            CandidateIndices selected_ids;
            TASSIGN(selected_keys, 131584);
            TASSIGN(selected_ids, 132608);
            uint32_t cutoff;
            int boundary;
            packed_threshold(in_keys.data(), entries, 32768, 131072, cutoff, boundary);
            packed_select(selected_keys.data(), selected_ids.data(), in_keys.data(), in_ids.data(),
                          ub<uint32_t>(134656), entries, cutoff, boundary, false, false, 6);
            GM<uint32_t, 1, 512, 1, 512> out(output + token * 512);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            TSTORE(out, selected_ids);
            set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
            dsb(DSB_DDR);
        }
#endif
}  // namespace track3::indexer::score
