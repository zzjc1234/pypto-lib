// Copyright (c) PyPTO Contributors.
#pragma once

namespace track3::moe::draft_direct {

using dsv41_k7::draft::kDraftRouteEdges;

struct Job {
    int expert;
    int begin;
    int width;
};

__aicore__ inline Job panel(int owner, int count, int wave)
{
    if (count <= 11) {
        if (wave) return {-1, 0, 0};
        if (count == 5) {
            const int part = owner % 6;
            return owner < 30 ? Job{owner / 6, part < 3 ? 64 * part : 192 + 32 * (part - 3),
                                    part < 3 ? 64 : 32} : Job{-1, 0, 0};
        }
        if (count <= 8) {
            const int part = owner % 4;
            return owner < 4 * count ? Job{owner / 4, 64 * part, part < 3 ? 64 : 96} : Job{-1, 0, 0};
        }
        if (owner < 3 * (count - (count == 11))) return {owner / 3, (owner % 3) * 96, 96};
        return count == 11 ? Job{10, owner == 30 ? 0 : 128, owner == 30 ? 128 : 160} : Job{-1, 0, 0};
    }
    const bool narrow = count > 16;
    const int ticket = w13_job(owner, count, wave, narrow);
    if (ticket < 0) return {-1, 0, 0};
    if (narrow) return {ticket / 2, ticket & 1 ? 96 : 0, ticket & 1 ? 192 : 96};
    return {ticket / 2, ticket & 1 ? 128 : 0, ticket & 1 ? 160 : 128};
}

#if defined(__DAV_CUBE__)
template <int Width, int Step = 384>
__aicore__ inline void prime(__gm__ int64_t* args, int expert, int column)
{
    auto* weight = ptr_of<uint8_t>(args, grouped_w13::Weight)
        + expert * Hidden * 288 + column * 32;
    auto* scale = ptr_of<E8>(args, grouped_w13::WeightScale)
        + expert * 2 * (Hidden / 32) * 288 + column * (Hidden / 32);
    grouped_w13::k192::prime_weights<Width, 288, Step>(weight, scale, grouped_w13::k192::FirstPrimeTiles);
}

template <bool Prime>
__aicore__ __attribute__((noinline)) void project(__gm__ int64_t* args, Job job, int expert, bool reused, int count)
{
    switch (job.width) {
#define DRAFT_PANEL(width, step) \
        if constexpr (Prime) prime<width, step>(args, expert, job.begin); \
        else draft_window_panel<width, step>(args, job.expert, expert, job.begin, reused)
        case 32: DRAFT_PANEL(32, 384); break;
        case 64: DRAFT_PANEL(64, 384); break;
        case 96:
            if (count > 16) { DRAFT_PANEL(96, 512); }
            else { DRAFT_PANEL(96, 384); }
            break;
        case 128: DRAFT_PANEL(128, 384); break;
        case 160: DRAFT_PANEL(160, 384); break;
        default: DRAFT_PANEL(192, 320); break;
#undef DRAFT_PANEL
    }
}
#elif defined(__DAV_VEC__)
constexpr int DataStride = 128;
constexpr int ScalesUb = 8192, LutUb = 190464;
using Data = Tile<TileType::Vec, uint8_t, MaxRows, DataStride>;
using Scales = Tile<TileType::Vec, uint8_t, MaxRows, ScaleStride>;
using Lut = Tile<TileType::Vec, uint8_t, 1, 1536>;
using Exponents = Tile<TileType::Vec, uint8_t, 1, 96>;
static_assert(MaxRows * DataStride <= ScalesUb && ScalesUb + MaxRows * ScaleStride < grouped_w13::Epilogue);
static_assert(LutUb + 1536 <= 192 * 1024);

__tf__ __aicore__ inline void encode_nd(
    typename Data::TileDType __out__ data_arg,
    typename Scales::TileDType __out__ scales_arg,
    grouped_w13::FlatRows<int8_t>::TileDType __in__ input_arg,
    Exponents::TileDType __in__ exp_arg,
    Lut::TileDType __in__ lut_arg,
    uint16_t routes, uint16_t width)
{
    auto* data = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(data_arg));
    auto* scales = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(scales_arg));
    auto* input = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(input_arg));
    auto* exp = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(exp_arg));
    auto* lut = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(lut_arg));
    __VEC_SCOPE__ {
        const auto all = pset_b8(PAT_ALL);
        uint32_t scale_bytes = width / 32;
        const auto valid_scale = CreatePredicate<uint8_t>(scale_bytes);
        RegTensor<uint8_t> raw_exp, group_order, zero, neutral;
        vlds(raw_exp, exp, 0, NORM);
        vci((RegTensor<int8_t>&)group_order, static_cast<int8_t>(0), INC_ORDER);
        vdup(zero, static_cast<uint8_t>(0), all, MODE_ZEROING);
        vdup(neutral, static_cast<uint8_t>(127), all, MODE_ZEROING);
        RegTensor<uint8_t> tables[Components];
#pragma unroll 6
        for (uint16_t c = 0; c < Components; ++c) vlds(tables[c], lut, c * 256, NORM);
        for (uint16_t row = 0; row < routes; ++row) {
            RegTensor<uint8_t> idx, original, expanded;
            MaskReg zero_exp;
            vadds(idx, group_order, static_cast<uint8_t>(row * (width / 32)), all, MODE_ZEROING);
            vselr(original, raw_exp, idx);
            vcmps_eq(zero_exp, (RegTensor<int8_t>&)original, static_cast<int8_t>(0), all);
#pragma unroll 6
            for (uint16_t c = 0; c < Components; ++c) {
                vadds(expanded, original, static_cast<uint8_t>(3 * c - 8), all, MODE_ZEROING);
                vsel(expanded, neutral, expanded, zero_exp);
                vsts(expanded, scales, (row * Components + c) * ScaleStride, NORM_B8, valid_scale);
            }
            for (uint16_t col = 0; col < width; col += 64) {
                RegTensor<uint8_t> bytes, even, odd;
                vlds(bytes, input, row * width + col, NORM);
                vdintlv(even, odd, bytes, zero);
                uint32_t valid_bytes = (width - col) < 64 ? (width - col) / 2 : 32;
                const auto mask = CreatePredicate<uint8_t>(valid_bytes);
#pragma unroll 6
                for (uint16_t c = 0; c < Components; ++c) {
                    RegTensor<uint8_t> lo, hi, out;
                    vselr(lo, tables[c], even);
                    vselr(hi, tables[c], odd);
                    vshls(hi, hi, static_cast<uint8_t>(4), all, MODE_ZEROING);
                    vor(out, lo, hi, all);
                    vsts(out, data, (row * Components + c) * DataStride + col / 2, NORM_B8, mask);
                }
            }
        }
    }
}

struct Sink {
    int expert;
    int width;

    __aicore__ __attribute__((noinline)) void operator()(__gm__ int64_t* args, int col, uint16_t routes,
        grouped_w13::FlatRows<int8_t>& payload, Exponents& exp) const
    {
        Data data;
        Scales scales;
        Lut lut;
        TASSIGN(data, 0);
        TASSIGN(scales, ScalesUb);
        TASSIGN(lut, LutUb);
        TEXPANDS(data, uint8_t{0});
        TEXPANDS(scales, uint8_t{127});
        encode_nd(data.data(), scales.data(), payload.data(), exp.data(), lut.data(), routes, width);
        const auto* meta = reinterpret_cast<__gm__ uint32_t*>(ptr_of<int32_t>(args, CubeRows) + expert * 16);
        const int rows = static_cast<int>(__builtin_cce_ld_dev(const_cast<__gm__ uint32_t*>(meta), 0));
        const int first = static_cast<int>(__builtin_cce_ld_dev(const_cast<__gm__ uint32_t*>(meta + 1), 0));
        const int groups = width / 32;
        const int neutral = col + width == 288;
        auto* a = ptr_of<uint8_t>(args, Activation) + first * 160 + col / 2;
        auto* s = ptr_of<uint8_t>(args, ActivationScale) + first * ScaleStride + col / 32;
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        pto_copy_ubuf_to_gm_align_v2(a, reinterpret_cast<__ubuf__ uint8_t*>(data.data()),
            0, rows, width / 2 + neutral * 16, 0, 160, DataStride);
        pto_copy_ubuf_to_gm_align_v2(s, reinterpret_cast<__ubuf__ uint8_t*>(scales.data()),
            0, rows, groups + neutral, 0, ScaleStride, ScaleStride);
        PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
        dsb(DSB_DDR);
        set_intra_block(PIPE_S, grouped_w13::Free);
    }
};
#endif

struct NoDraftCoeff {
    __aicore__ inline void operator()(int, int) const {}
};

#if defined(__DAV_CUBE__)
__aicore__ __attribute__((noinline)) inline uint32_t run_w13_cube(__gm__ int64_t* args, int owner)
{
    auto* header = ptr_of<int32_t>(args, Experts);
    dcci(header, SINGLE_CACHE_LINE);
    const int count = header[0], rows = header[1], jobs = header[2];
    if (count <= 0 || count > kDraftRouteEdges || jobs != kDraftRouteEdges ||
        rows < 16 * count || rows > W2BatchRows || rows % 16) {
        write_fault(args, owner, 0, -103);
        return 0;
    }
    auto* metadata = ptr_of<uint32_t>(args, CubeRows);
    auto* last = metadata + (count - 1) * 16;
    dcci(metadata, SINGLE_CACHE_LINE);
    dcci(last, SINGLE_CACHE_LINE);
    if (count > DraftW2Split) dcci(metadata + DraftW2Split * 16, SINGLE_CACHE_LINE);
    const uint32_t first_rows = metadata[0], first_offset = metadata[1];
    const uint32_t last_rows = last[0], last_offset = last[1];
    const uint32_t first_cohort = count > DraftW2Split ?
        metadata[DraftW2Split * 16 + 1] : static_cast<uint32_t>(rows);
    if (first_offset != 0 || first_rows < 16 || first_rows > 48 || first_rows % 16 ||
        last_rows < 16 || last_rows > 48 || last_rows % 16 || last_offset % 16 ||
        last_offset > static_cast<uint32_t>(rows) || last_offset + last_rows != static_cast<uint32_t>(rows) ||
        first_cohort < static_cast<uint32_t>(16 * (count < DraftW2Split ? count : DraftW2Split)) ||
        first_cohort % 16 || first_cohort > static_cast<uint32_t>(rows) ||
        (count > DraftW2Split && first_cohort > last_offset)) {
        write_fault(args, owner, 0, -108);
        return 0;
    }
    auto* experts = ptr_of<int32_t>(args, ExpertIndex);
    dcci(experts, SINGLE_CACHE_LINE);
    if (count > 16) dcci(experts + 16, SINGLE_CACHE_LINE);
    const Job first = panel(owner, count, 0);
    if (first.expert >= 0) {
        const int e0 = experts[first.expert];
        project<true>(args, first, e0, false, count);
        project<false>(args, first, e0, false, count);
        for (int wave = 1; wave < 3; ++wave) {
            const Job next = panel(owner, count, wave);
            if (next.expert < 0) break;
            project<false>(args, next, experts[next.expert], true, count);
        }
        wait_intra_block(PIPE_FIX, grouped_w13::Free);
#if DSV41_PROFILE_MODE == 1
        if (count == 5 && args[dsv41_k7::draft::kPipelinePanelHitsArg]) {
            auto* hits = reinterpret_cast<__gm__ uint32_t*>(args[dsv41_k7::draft::kPipelinePanelHitsArg]);
            __builtin_cce_st_dev(1u, hits + owner * 16, 0);
        }
#endif
    }
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
    return static_cast<uint32_t>(count);
}

__aicore__ __attribute__((noinline)) inline void run_w2_cube(__gm__ int64_t* args, int owner, int count)
{
    if (count <= 0) return;
    auto* header = ptr_of<int32_t>(args, Experts);
    const int rows = header[1];
    down::stage_shared_and_weights(args, owner, count);
    // Shared W2 writes TotalUb [176..182 KiB], disjoint from w13_vector [0..127 KiB]
    // and LutUb [186..187.5 KiB] — run BEFORE DraftW2Intra to overlap 100% with W13 AIV!
    shared_down(args, owner);
    wait_intra_block(PIPE_S, DraftW2Intra);
    down::run(args, owner, count, rows);
    wait_intra_block(PIPE_FIX, Free);
    if (count > 1) wait_intra_block(PIPE_FIX, Free + 2);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
}
#endif

template <typename Coefficients = NoDraftCoeff>
__aicore__ __attribute__((noinline)) inline uint32_t run(__gm__ int64_t* args, int owner, int role,
                                                         const Coefficients& coeff = {})
{
    (void)coeff;
#if defined(__DAV_CUBE__)
    const uint32_t active = run_w13_cube(args, owner);
    if (!active) return 0;
    run_w2_cube(args, owner, static_cast<int>(active));
    return active;
#elif defined(__DAV_VEC__)
    auto* header = ptr_of<int32_t>(args, Experts);
    dcci(header, SINGLE_CACHE_LINE);
    const int count = header[0], rows = header[1], jobs = header[2];
    if (count <= 0 || count > kDraftRouteEdges || jobs != kDraftRouteEdges ||
        rows < 16 * count || rows > W2BatchRows || rows % 16) {
        write_fault(args, owner, role, -103);
        return 0;
    }
    auto* metadata = ptr_of<uint32_t>(args, CubeRows);
    auto* last = metadata + (count - 1) * 16;
    dcci(metadata, SINGLE_CACHE_LINE);
    dcci(last, SINGLE_CACHE_LINE);
    if (count > DraftW2Split) dcci(metadata + DraftW2Split * 16, SINGLE_CACHE_LINE);
    const uint32_t first_rows = metadata[0], first_offset = metadata[1];
    const uint32_t last_rows = last[0], last_offset = last[1];
    const uint32_t first_cohort = count > DraftW2Split ?
        metadata[DraftW2Split * 16 + 1] : static_cast<uint32_t>(rows);
    if (first_offset != 0 || first_rows < 16 || first_rows > 48 || first_rows % 16 ||
        last_rows < 16 || last_rows > 48 || last_rows % 16 || last_offset % 16 ||
        last_offset > static_cast<uint32_t>(rows) || last_offset + last_rows != static_cast<uint32_t>(rows) ||
        first_cohort < static_cast<uint32_t>(16 * (count < DraftW2Split ? count : DraftW2Split)) ||
        first_cohort % 16 || first_cohort > static_cast<uint32_t>(rows) ||
        (count > DraftW2Split && first_cohort > last_offset)) {
        write_fault(args, owner, role, -108);
        return 0;
    }
    const Job first = panel(owner, count, 0);
    set_mask_norm();
    set_vector_mask(-1, -1);
    int left[2]{};
    if (role == 1 && first.expert >= 0) {
        Lut lut;
        TASSIGN(lut, LutUb);
        using GM = GlobalTensor<uint8_t, TileShape2D<uint8_t, 1, 1536>, BaseShape2D<uint8_t, 1, 1536>>;
        GM src(ptr_of<uint8_t>(args, grouped_w13::Lut));
        TLOAD(lut, src);
        PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
        for (int wave = 0; wave < 3; ++wave) {
            const Job job = panel(owner, count, wave);
            if (job.expert < 0) break;
            ++left[job.expert >= DraftW2Split];
        }
    }
    for (int cohort = 0; cohort < 2; ++cohort)
        if (!left[cohort]) ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, DraftW2Flag + cohort));
    if (role == 1 && first.expert >= 0) {
        for (int wave = 0; wave < 3; ++wave) {
            const Job job = panel(owner, count, wave);
            if (job.expert < 0) break;
            grouped_w13::w13_vector(args, job.expert, job.begin, 0, job.width, Sink{job.expert, job.width});
            const int cohort = job.expert >= DraftW2Split;
            if (--left[cohort] == 0)
                ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, DraftW2Flag + cohort));
        }
    }
    wait_flag_dev(PIPE_S, DraftW2Flag);
    if (role == 1) set_intra_block(PIPE_S, DraftW2Intra);
    wait_flag_dev(PIPE_S, DraftW2Flag + 1);
    if (role == 1 && count > DraftW2Split) set_intra_block(PIPE_S, DraftW2Intra + 1);
    set_mask_norm();
    set_vector_mask(-1, -1);
    if (role == 1) {
        combine(args, owner, count);
        StripePublisher{args}(ptr_of<BF16>(args, Wire) + __builtin_cce_ld_dev(args + WireRow, 0) * Hidden,
                              owner, Tokens, N);
    } else {
        wait_intra_block(PIPE_S, SharedReady);
    }
    return static_cast<uint32_t>(count);
#endif
}

}  // namespace track3::moe::draft_direct
