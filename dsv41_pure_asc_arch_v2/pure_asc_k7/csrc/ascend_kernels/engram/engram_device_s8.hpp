#pragma once
#include <dsv41_k7/engram_if.hpp>
#include "resident_native_engram_lookup.hpp"

namespace dsv41_k7::engram {

template <int Workers>
__aicore__ void lookup_partition(const __gm__ LookupArgs &args, int cluster, int role, int worker)
{
#ifdef __DAV_VEC__
    using namespace pto;
    using namespace dsv41;
    using resident::engram_lookup::BfRow;
    using resident::engram_lookup::F8Row;
    using resident::engram_lookup::decode_scale;
    using resident::engram_lookup::restore_scaled;
    const int lane = 2 * cluster + role - 1;
    auto *active = reinterpret_cast<__gm__ uint32_t *>(args.active_rows);
    const uint32_t rows = static_cast<uint32_t>(__builtin_cce_ld_dev(active, 0));
    auto *faults = reinterpret_cast<__gm__ uint32_t *>(args.faults) + 16 * lane;
    if (rows == 0 || rows > kStepRows || args.bank >= kBanks || args.reserved != 0) {
        __builtin_cce_st_dev(1u, faults, 0);
        return;
    }

    const auto *bases = reinterpret_cast<__gm__ const ShardBases *>(args.shard_bases);
    auto *ids = reinterpret_cast<__gm__ int32_t *>(args.hashes);
    auto *payload = reinterpret_cast<__gm__ F *>(args.payload);
    auto *codes = reinterpret_cast<__gm__ uint8_t *>(args.scales);
    constexpr int Work = kWidth / KTile;
    constexpr int RawUb = 0, ExpandedUb = 1024, PayloadUb = 3072, CodesUb = 4096;
    constexpr int UnusedUb = 4160, ScalePagesUb = 4288;
    using Page = Tile<TileType::Vec, uint8_t, 1, 32>;
    uint32_t errors = 0;

    for (int panel = worker; panel < Work; panel += Workers) {
        const int col = panel * KTile;
        const int feature = col / kFeatureWidth;
        const int offset = col % kFeatureWidth;
        Vec64<bfloat16_t> expanded;
        Vec64<F> output;
        ScalePair output_codes;
        Tile<TileType::Vec, float, 1, M> unused;
        TASSIGN(expanded, ExpandedUb);
        TASSIGN(output, PayloadUb);
        TASSIGN(output_codes, CodesUb);
        TASSIGN(unused, UnusedUb);
        TEXPANDS(expanded, static_cast<bfloat16_t>(0));

        int scale_lanes[kStepRows];
        for (uint32_t row = 0; row < rows; ++row) {
            const int32_t id = static_cast<int32_t>(__builtin_cce_ld_dev(
                reinterpret_cast<__gm__ uint32_t *>(ids + row * kFeatures + feature), 0));
            const auto location = locate(args.bank, id);
            scale_lanes[row] = -1;
            if (location.owner < 0 || bases->base[location.owner] == 0) {
                errors |= 1u << (1 + row);
                continue;
            }
            const uint64_t base = bases->base[location.owner];
            scale_lanes[row] = location.scale_lane + offset / kGroupWidth;
            F8Row data_row;
            Page scale_page;
            TASSIGN(data_row, RawUb + row * KTile);
            TASSIGN(scale_page, ScalePagesUb + row * 32);
            ::dsv41::GM<F, 1, KTile> source(reinterpret_cast<__gm__ F *>(base + location.payload + offset));
            ::dsv41::GM<uint8_t, 1, 32> scales(reinterpret_cast<__gm__ uint8_t *>(base + location.scale_page));
            TLOAD<TLoadL2Hint::NotAllocKeep>(data_row, source);
            TLOAD<TLoadL2Hint::NotAllocKeep>(scale_page, scales);
        }
        pipe_barrier(PIPE_ALL);
        for (uint32_t row = 0; row < rows; ++row) {
            if (scale_lanes[row] < 0) continue;
            F8Row raw;
            BfRow widened;
            Page scale_page;
            TASSIGN(raw, RawUb + row * KTile);
            TASSIGN(widened, ExpandedUb + row * KTile * sizeof(bfloat16_t));
            TASSIGN(scale_page, ScalePagesUb + row * 32);
            const float a = decode_scale(scale_page.GetValue(scale_lanes[row]));
            const float b = decode_scale(scale_page.GetValue(scale_lanes[row] + 1));
            restore_scaled(raw.data(), widened.data(), a, b);
        }
        pipe_barrier(PIPE_ALL);
        quantize_panel<false, false>(
            output.data(), output_codes.data(), expanded.data(), expanded.data(), unused.data(), rows, KTile);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        ::dsv41::GM<F, M, KTile> dst(payload + col, {M, KTile}, {M, kWidth});
        ::dsv41::GM<uint8_t, 1, M * Groups> scale_dst(codes + panel * M * Groups);
        TSTORE(dst, output);
        TSTORE(scale_dst, output_codes);
        pipe_barrier(PIPE_ALL);
    }
    if (errors) __builtin_cce_st_dev(errors, faults, 0);
#else
    (void)args;
    (void)cluster;
    (void)role;
#endif
}

__aicore__ void run_lookup(const __gm__ LookupArgs &args, int cluster, int role)
{
    lookup_partition<kNumClusters * kAivPerCluster>(args, cluster, role, 2 * cluster + role - 1);
}

}  // namespace dsv41_k7::engram
