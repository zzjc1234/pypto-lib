#pragma once

#include <dsv41_k7/comm_if.hpp>
#include "comm/hccs_950.hpp"
#include "native_hc_mesh_k7.hpp"

#if defined(__DAV_VEC__)
namespace target_hc_coeff {
inline constexpr int FirstCoeffCluster = 16;
#define get_block_idx(args) (get_block_idx() - FirstCoeffCluster)
#define get_block_num(args) dsv41_k7::kStepRows
#define DSPARK_RESIDENT_HC_CACHED_PANELS 32
#define kernel_entry target_hc_coeff_entry
#include "kernels/hc_sinkhorn.cpp"
#undef kernel_entry
#undef DSPARK_RESIDENT_HC_CACHED_PANELS
#undef get_block_num
#undef get_block_idx
}
#endif

namespace dsv41_k7::runtime {
namespace {
using comm::kHcStreams;
#if defined(__DAV_VEC__)
using namespace pto;
namespace rms = dsv41::mesh_prenorm::resident;

template <int Width>
__aicore__ inline void copy_hc_fp32(__gm__ float *out, __gm__ float *in)
{
    rms::RmsRow<float, Width> tile;
    TASSIGN(tile, 0);
    rms::RowGM<float, Width> source(in), target(out);
    TLOAD(tile, source);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    TSTORE(target, tile);
    pipe_barrier(PIPE_ALL);
}

template <int Width>
__aicore__ __attribute__((noinline)) void hc_prenorm_emit(__gm__ int64_t *args, int column, int first, int rows)
{
    using namespace dsv41;
    constexpr int capacity = kStepRows;
    constexpr int z_off = Width * sizeof(bfloat16_t);
    constexpr int stats_off = z_off + capacity * Width * sizeof(float);
    constexpr int norm_off = stats_off + capacity * rms::ArrivalSlots * sizeof(float);
    constexpr int fp8_off = norm_off + capacity * Width * sizeof(bfloat16_t);
    constexpr int scale_off = fp8_off + capacity * Width;
    const rms::ResidentRms desc{
        data<float>(args, 1), data<bfloat16_t>(args, 2), data<bfloat16_t>(args, 4),
        data<F>(args, 5), data<uint8_t>(args, 6),
        static_cast<uint16_t>(__builtin_cce_ld_dev(data<uint32_t>(args, 3), 0)),
        *reinterpret_cast<__gm__ float *>(args + 9),
    };
    rms::RmsRow<bfloat16_t, Width> gain;
    rms::Rows<float, capacity, Width> z(rows);
    rms::Rows<float, capacity, rms::ArrivalSlots> stats(rows);
    rms::Rows<bfloat16_t, capacity, Width> norm(rows);
    rms::Rows<F, capacity, Width> payload(rows);
    rms::ScalePanel<Width> codes;
    TASSIGN(gain, 0);
    TASSIGN(z, z_off);
    TASSIGN(stats, stats_off);
    TASSIGN(norm, norm_off);
    TASSIGN(payload, fp8_off);
    TASSIGN(codes, scale_off);
    rms::RowGM<bfloat16_t, Width> gain_source(desc.gamma + column);
    const int offset = first * kHiddenSize + column;
    rms::RowsGM<float, Width> z_source(data<float>(args, 0) + offset, {rows, Width}, {rows, kHiddenSize});
    rms::RowsGM<float, rms::ArrivalSlots> stats_source(desc.squares + first * rms::ArrivalSlots,
                                                       {rows, rms::ArrivalSlots}, {rows, rms::ArrivalSlots});
    TLOAD(gain, gain_source);
    TLOAD(z, z_source);
    TLOAD(stats, stats_source);
    TEXPANDS(codes, static_cast<uint8_t>(ScaleOne));
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    rms::normalize_rows<Width, 1>(gain.data(), z.data(), stats.data(), norm.data(), payload.data(), codes.data(),
                                 desc.active, desc.epsilon, rows, first);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    rms::RowsGM<bfloat16_t, Width> norm_dst(desc.normalized + offset, {rows, Width}, {rows, kHiddenSize});
    rms::RowsGM<F, Width> payload_dst(desc.payload + offset, {rows, Width}, {rows, kHiddenSize});
    TSTORE(norm_dst, norm);
    TSTORE(payload_dst, payload);
    rms::store_resident_scales<Width>(desc, column, codes, rows, first, first + rows == capacity);
    pipe_barrier(PIPE_ALL);
}

template <int Width>
__aicore__ __attribute__((noinline)) void capture_hc_tap(uint64_t address, __gm__ float *data, int column)
{
    dsv41::comm::Residual<Width> residual;
    uint64_t ticks = 0;
    for (int row = 0; row < kStepRows; ++row) {
        TASSIGN(residual, 0);
        using Source = GlobalTensor<float, TileShape2D<float, kHcStreams, Width>, BaseShape2D<float, kHcStreams, kHiddenSize>>;
        Source source(data + row * kHcStreams * kHiddenSize + column);
        TLOAD(residual, source);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        resident::MeshTap{address, ticks}.template capture<Width>(column, 0, kHcStreams * Width * sizeof(float), 1, row);
    }
}

using AttentionCarry = rms::RmsRow<float, kHiddenSize>;
__aicore__ __attribute__((noinline)) bool await_consumer_tag(__gm__ comm::WireTag &tag,
                                                           __gm__ comm::WireTag &failure, uint32_t epoch);

__tf__ __aicore__ void carry_squares(AttentionCarry::TileDType __in__ collapsed,
                                     resident_prepare::LaneSums::TileDType __out__ partial)
{
    auto *input = (__ubuf__ float *)__cce_get_tile_ptr(collapsed);
    auto *output = (__ubuf__ float *)__cce_get_tile_ptr(partial);
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
        RegTensor<float> sum, value;
        vbr(sum, 0.0f);
        // Match resident_prepare's 64-lane accumulation across all four chunks.
        for (uint16_t col = 0; col < kHiddenSize; col += dsv41::KTile) {
            vlds(value, input, col, NORM);
            vmul(value, value, value, full, MODE_ZEROING);
            vadd(sum, sum, value, full, MODE_ZEROING);
        }
        vsts(sum, output, 0, NORM_B32, full);
        mem_bar(VST_VLD);
    }
}

__aicore__ __attribute__((noinline)) void prepare_attention_carry(const __gm__ TargetHcBoundary &desc, int row)
{
    AttentionCarry z;
    resident_prepare::LaneSums sums;
    resident_prepare::Reduced reduced;
    TASSIGN(z, 0);
    TASSIGN(sums, kHiddenSize * sizeof(float));
    TASSIGN(reduced, (kHiddenSize + dsv41::KTile) * sizeof(float));
    auto *source = reinterpret_cast<__gm__ float *>(desc.precision_input) + row * kHiddenSize;
    auto *stats = reinterpret_cast<__gm__ float *>(desc.precision_stats) + row * 32;
    rms::RowGM<float, kHiddenSize> from(source);
    rms::RowGM<float, 32> square_row(stats);
    TLOAD(z, from);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    carry_squares(z.data(), sums.data());
    resident_prepare::reduce_squares(sums.data(), reduced.data());
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(square_row, reduced);
    pipe_barrier(PIPE_ALL);
}
#endif
}  // namespace

__aicore__ void target_hc_direct_attention(uint64_t packet, int cluster, int role)
{
    const auto &desc = *reinterpret_cast<__gm__ const TargetHcAttention *>(packet);
    if (!desc.collapse) return;
#if defined(__DAV_VEC__)
    const int lane = cluster * kAivPerCluster + role - 1;
    if (desc.fresh_projection && lane < kStepRows * kHcStreams) {
        auto *full = reinterpret_cast<__gm__ float *>(desc.full_residual);
        auto *shard = reinterpret_cast<__gm__ float *>(desc.shard_residual);
        copy_hc_fp32<kShardedHcCols>(shard + lane * kShardedHcCols,
                                    full + lane * kHiddenSize + desc.rank * kShardedHcCols);
    }
    if (role == 1 && cluster < kStepRows)
        resident_prepare::run(reinterpret_cast<__gm__ const uint64_t *>(desc.collapse), cluster);
#endif
    resident::join();
    if (desc.fresh_projection)
        resident::hc_projection(*reinterpret_cast<__gm__ const resident::HcProjectionPacket *>(desc.fresh_projection), cluster, role);
}

namespace {
__aicore__ inline void fail_stream(__gm__ comm::HcSplitGmScratch &scratch, uint32_t epoch)
{
    comm::hccs::set_tag(scratch.stream_failure, epoch);
}

#if defined(__DAV_VEC__)
__aicore__ __attribute__((noinline)) bool await_consumer_tag(__gm__ comm::WireTag &tag,
                                                           __gm__ comm::WireTag &failure, uint32_t epoch)
{
    for (uint32_t i = 0; i < 8000000; ++i) {
        const auto seen = static_cast<uint32_t>(__builtin_cce_ld_dev(&tag.epoch, 0));
        if (seen == epoch) return true;
        if (seen > epoch || ((i & 127u) == 0 && __builtin_cce_ld_dev(&failure.epoch, 0) == epoch)) break;
    }
    return false;
}

#endif

__aicore__ __attribute__((noinline)) uint32_t consume_target_hc(const __gm__ TargetHcBoundary &desc,
                                                               __gm__ comm::HcSplitGmScratch &scratch,
                                                               uint32_t epoch, uint32_t fault, int cluster, int role,
                                                               uint16_t layer, bool ffn, TargetTrace &trace)
{
#if defined(__DAV_VEC__)
    const int lane = cluster * kAivPerCluster + role - 1;
    const int column = lane / 4 * 320 + lane % 4 * 64;
    const bool wide = lane % 4 == 3;
    constexpr uint32_t timeout = comm::hccs::kTimeout;
    if (!fault && desc.normalize) {
        auto *norm = reinterpret_cast<__gm__ int64_t *>(desc.normalize);
        for (int half = 0; half < 2; ++half) {
            auto start = trace.begin();
            if (!await_consumer_tag(scratch.consumer_ready[half], scratch.stream_failure, epoch)) {
                fault = timeout;
                break;
            }
            // Batched fast path when the second half is already present. The
            // early half still emits independently when the second is late.
            const bool both = half == 0 &&
                static_cast<uint32_t>(__builtin_cce_ld_dev(&scratch.consumer_ready[1].epoch, 0)) == epoch;
            dsb(DSB_DDR);
            trace.end(start, kStageHcInputWait, layer, half);
            start = trace.begin();
            const int first = half * (kStepRows / 2);
            const int rows = both ? kStepRows : kStepRows / 2;
            if (wide) hc_prenorm_emit<128>(norm, column, first, rows);
            else hc_prenorm_emit<64>(norm, column, first, rows);
            trace.end(start, kStageHcConsumerExec, layer, half);
            if (both) break;
        }
    } else if (!fault && desc.precision_stats) {
        if (role == 1 && cluster < kStepRows) {
            const int half = cluster / (kStepRows / 2);
            auto start = trace.begin();
            if (await_consumer_tag(scratch.consumer_ready[half], scratch.stream_failure, epoch)) {
                dsb(DSB_DDR);
                trace.end(start, kStageHcInputWait, layer, 2 + half);
                start = trace.begin();
                prepare_attention_carry(desc, cluster);
                trace.end(start, kStageHcConsumerExec, layer, 2 + half);
            } else fault = timeout;
        }
    } else if (!fault) {
        const int half = lane / kNumClusters;
        auto start = trace.begin();
        if (await_consumer_tag(scratch.consumer_ready[half], scratch.stream_failure, epoch)) {
            dsb(DSB_DDR);
            trace.end(start, kStageHcInputWait, layer, 2 + half);
            start = trace.begin();
            constexpr int slice = kStepRows * kHcStreams * kHiddenSize / (kNumClusters * kAivPerCluster);
            auto *input = reinterpret_cast<__gm__ float *>(desc.precision_input);
            auto *output = reinterpret_cast<__gm__ float *>(desc.precision_output);
            copy_hc_fp32<slice>(output + lane * slice, input + lane * slice);
            trace.end(start, kStageHcConsumerExec, layer, 2 + half);
        } else fault = timeout;
    }
#endif
    if (fault) fail_stream(scratch, epoch);
    if (desc.tap) resident::join();
#if defined(__DAV_VEC__)
    if (desc.tap && static_cast<uint32_t>(__builtin_cce_ld_dev(&scratch.stream_failure.epoch, 0)) != epoch) {
        auto *data = reinterpret_cast<__gm__ float *>(desc.precision_output);
        if (wide) capture_hc_tap<128>(desc.tap, data, column);
        else capture_hc_tap<64>(desc.tap, data, column);
    }
#endif
    return fault;
}
}  // namespace

__aicore__ __attribute__((noinline)) void record_hc_progress(
    const EngineProgress &progress, EnginePhasePoint point, uint32_t epoch)
{
    progress.mark(point, epoch);
}

// Sidecar exchange and Sinkhorn run at separate next-stage frontiers. The
// next post observes each row's epoch after its coefficient stores retire.
__aicore__ __attribute__((noinline)) void target_hc_next_coeff(
    uint64_t packet, int layer, bool ffn, int cluster, int role, TargetTrace &trace, bool transfer_sidecar)
{
#if defined(__DAV_VEC__)
    if (!packet) return;
    constexpr int first = target_hc_coeff::FirstCoeffCluster;
    const int lane = comm::hc_streaming_lane(cluster, role);
    if (transfer_sidecar ? lane < comm::kHcSidecarFirst
                         : role != 2 || cluster < first || cluster >= first + kStepRows)
        return;
    const auto &desc = *reinterpret_cast<__gm__ const TargetHcBoundary *>(packet);
    if (!desc.coeff) return;
    const auto target_epoch = static_cast<uint32_t>(__builtin_cce_ld_dev(
        reinterpret_cast<__gm__ uint32_t *>(desc.epoch_snapshot), 0));
    const auto epoch = target_hc_generation(target_epoch, layer, ffn);
    if (transfer_sidecar) {
        const auto start = trace.begin();
        comm::run_hc640_sidecar_lanes(desc.fused, epoch, epoch > 2 ? epoch - 2 : 0, cluster, role);
        trace.end(start, kStageHcDeferredSidecar, layer, ffn);
        return;
    }
    const auto &fused = *reinterpret_cast<__gm__ const comm::FusedHc640Packet *>(desc.fused);
    auto &scratch = *reinterpret_cast<__gm__ comm::HcSplitGmScratch *>(fused.scratch);
    auto start = trace.begin();
    if (!await_consumer_tag(scratch.sidecars_ready, scratch.stream_failure, epoch)) {
        fail_stream(scratch, epoch);
        return;
    }
    dsb(DSB_DDR);
    trace.end(start, kStageHcSidecarWait, layer, ffn);
    start = trace.begin();
    target_hc_coeff::target_hc_coeff_entry(reinterpret_cast<__gm__ int64_t *>(desc.coeff));
    dsb(DSB_DDR);
    comm::hccs::set_tag(scratch.coeff_ready[cluster - first], epoch);
    trace.end(start, kStageHcCoeff, layer, ffn);
#endif
}

__aicore__ uint32_t target_hc_direct(uint64_t packet, int layer, bool ffn, int cluster, int role, TargetTrace &trace,
                                    uint64_t next_attention, uint64_t prior_boundary)
{
    const auto &desc = *reinterpret_cast<__gm__ const TargetHcBoundary *>(packet);
    const auto target_epoch = static_cast<uint32_t>(__builtin_cce_ld_dev(
        reinterpret_cast<__gm__ uint32_t *>(desc.epoch_snapshot), 0));
    const auto epoch = target_hc_generation(target_epoch, layer, ffn);
    if (trace.progress.address) record_hc_progress(trace.progress, EnginePhasePoint::kHcTransport, epoch);
    uint32_t fault = 0;
    if (prior_boundary) {
        const auto &prior = *reinterpret_cast<__gm__ const TargetHcBoundary *>(prior_boundary);
        const auto &prior_fused = *reinterpret_cast<__gm__ const comm::FusedHc640Packet *>(prior.fused);
        auto &prior_scratch = *reinterpret_cast<__gm__ comm::HcSplitGmScratch *>(prior_fused.scratch);
        if (static_cast<uint32_t>(__builtin_cce_ld_dev(&prior_scratch.stream_failure.epoch, 0)) == epoch - 1)
            fault |= kBadPacket;
#if defined(__DAV_VEC__)
        if (prior.coeff || prior.precision_stats) {
            const auto what = prior.precision_stats ? comm::HcRetire::kBoth : comm::HcRetire::kSidecar;
            fault |= comm::retire_fused_hc640(prior.fused, epoch - 1, cluster, role, what);
        }
#endif
    }
    auto start = trace.begin();
    fault |= comm::run_hc640_producer_lanes(desc.fused, epoch, epoch > 2 ? epoch - 2 : 0, cluster, role);
    trace.end(start, kStageHcWire, layer, ffn);
    const auto &fused = *reinterpret_cast<__gm__ const comm::FusedHc640Packet *>(desc.fused);
    auto &scratch = *reinterpret_cast<__gm__ comm::HcSplitGmScratch *>(fused.scratch);
    if (fault) fail_stream(scratch, epoch);
#if defined(__DAV_CUBE__)
    if (!fault && desc.coeff && cluster >= comm::kHcProjectionAic) {
        const auto projection_start = trace.begin();
        comm::run_hc640_projection(desc.fused, epoch, cluster);
        trace.end(projection_start, kStageHcProjection, layer, ffn);
    }
#endif
#if defined(__DAV_VEC__) && DSV41_PROFILE_MODE == 1
    const int lane = comm::hc_streaming_lane(cluster, role);
    if (lane >= comm::kHcSidecarFirst) {
        trace.end(start, kStageHcAgReceive, layer, ffn);
    } else if (lane != comm::kPushLanes) {
        auto &detail = scratch.work_span[lane];
        const auto begin = static_cast<uint64_t>(__builtin_cce_ld_dev(&detail.ready_tick, 0));
        const auto end = static_cast<uint64_t>(__builtin_cce_ld_dev(&detail.sent_tick, 0));
        trace.span(begin, end, lane < comm::kPushLanes ? kStageHcAgPublish : kStageHcPostCompute, layer, ffn);
    }
    if (lane < comm::kPushLanes) {
        auto &rs = reinterpret_cast<__gm__ comm::HcSplitGmScratch *>(fused.scratch)->rs_span[lane];
        const auto first = static_cast<uint64_t>(__builtin_cce_ld_dev(&rs.ready_tick, 0));
        const auto last = static_cast<uint64_t>(__builtin_cce_ld_dev(&rs.sent_tick, 0));
        const int peer = lane == comm::kPushRemoteLanes ? fused.rank : fused.rank ^ (lane % 7 + 1);
        const int half = lane == comm::kPushRemoteLanes ? 0 : lane / 7;
        trace.span(first, last, kStageHcRsPublish, layer, (ffn ? 128 : 0) | (2 * peer + half));
    }
#endif
    if (trace.progress.address) record_hc_progress(trace.progress, EnginePhasePoint::kHcConsumer, epoch);
    start = trace.begin();
#ifdef __DAV_CUBE__
    if (!fault && next_attention && cluster < comm::kHcProjectionAic) {
        trace.progress.mark(EnginePhasePoint::kH1Prefetch, layer + 1);
        const auto &next = *reinterpret_cast<__gm__ const resident::TargetLayer *>(next_attention);
        resident::prime_attention_layout<true>(next.layer.base.mk1, cluster);
        pipe_barrier(PIPE_MTE2);
    }
#endif
    fault |= consume_target_hc(desc, scratch, epoch, fault, cluster, role, layer, ffn, trace);
    resident::join();
    trace.end(start, kStageHcConsumer, layer, ffn);
    if (static_cast<uint32_t>(__builtin_cce_ld_dev(&scratch.stream_failure.epoch, 0)) == epoch)
        return fault | kBadPacket | kHcFailedEpoch;
    start = trace.begin();
#if defined(__DAV_VEC__)
    if (trace.progress.address) record_hc_progress(trace.progress, EnginePhasePoint::kHcCredit, epoch);
    if (desc.coeff) {
        if (!desc.precision_stats)
            fault |= comm::retire_fused_hc640(desc.fused, epoch, cluster, role, comm::HcRetire::kActivation);
    } else {
        fault |= comm::retire_fused_hc640(desc.fused, epoch, cluster, role);
    }
#endif
    // The consumer join already closed the local readers. Next-stage roles
    // can proceed while wire lanes return credit; reuse waits on that credit.
    trace.end(start, kStageHcRetire, layer, ffn);
    return fault;
}
}  // namespace dsv41_k7::runtime
