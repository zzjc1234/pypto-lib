#include <pto/pto-inst.hpp>

#ifdef __CCE_AICORE__
#include "ascend_kernels/mla/mk1_mla_s8.hpp"
#include "target_dispatch.hpp"
#include "ascend_kernels/moe/mk2_tp8_s8.hpp"
#include "ascend_kernels/select/indexer_s8_b1.hpp"

#include "target_stage_bindings.hpp"
#include <dsv41_k7/engram_if.hpp>
#include "ascend_kernels/moe/target_router_s8.hpp"
#ifdef DSV41_TARGET_ROUTE_C
#include "target_route_c.hpp"
#endif

namespace dsv41_k7::runtime {
namespace {
__aicore__ __attribute__((noinline)) uint32_t onehop_select_and_compact(
    const __gm__ moe::TargetRouterS8 &router, uint64_t boundary, uint32_t epoch,
    int layer, int cluster, int role, TargetTrace &trace)
{
    using namespace moe::detail;
#if defined(__DAV_CUBE__)
    // Gate and shared projection have retired at the route entrance. No
    // W13 weight is live in these L1 slots until the final route join.
    target_onehop_project(boundary, layer, true, trace);
    pto::SYNCALL<pto::SyncCoreType::AICOnly>();
    target_onehop_projection_ready(boundary, epoch, cluster);
#elif defined(__DAV_VEC__)
    if (role == 1 && cluster < kStepRows) {
        const auto start = trace.begin();
        target_route_select::dsv41_target_select_s8(words(router.select));
        trace.end(start, kStageMk2Gate, layer, 0x60);
    }
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
    if (role == 1 && cluster == 0) {
        const auto start = trace.begin();
        target_route_compact::dsv41_target_compact_s8(words(router.compact));
        trace.end(start, kStageMk2Gate, layer, 0x61);
    }
    if (role == 2) target_onehop_coeff(boundary, epoch, layer, true, cluster, role, trace);
#endif
    route_join();
    return static_cast<uint32_t>(__builtin_cce_ld_dev(reinterpret_cast<__gm__ uint32_t *>(router.union_count), 0));
}

struct HcW2Publisher {
    uint64_t address;
    uint32_t epoch;

    template <typename T>
    __aicore__ inline void operator()(__gm__ T *, int owner, int, int columns) const
    {
        if (columns == kHiddenSize / kNumClusters) publish_target_tile(address, owner, epoch);
    }
};

#ifdef DSV41_TARGET_HC_ASYNC
struct DeferredFfnCoefficients {
    uint64_t boundary;
    int layer;
    TargetTrace& trace;

    __aicore__ void operator()(int cluster, int role) const {
        if (role == 2 && cluster < route_c::Top6Rows) {
            // The delayed leaf takes over the W13 vector workspace and
            // enters in the same mask mode as the original Route C path.
            pipe_barrier(PIPE_ALL);
            set_mask_norm();
            set_vector_mask(-1, -1);
            target_route_c_coeff(boundary, layer, trace);
        }
    }
};
#endif

#ifdef DSV41_TARGET_ROUTE_C
__aicore__ __attribute__((noinline)) uint32_t run_route_c(
    const __gm__ TargetMoeBinding& binding, int cluster, int role, TargetTrace& trace,
    uint64_t producer_ready, uint32_t epoch, int layer, uint64_t onehop, uint64_t next_engram)
{
    using namespace route_c;
    using moe::detail::words;
    const auto& router = *reinterpret_cast<__gm__ const moe::TargetRouterS8*>(binding.router);
    auto* args = words(binding.leaf);
    const auto plan_start = trace.begin();
#ifdef DSV41_T8_WAVE2
    t8::HotText::remember(trace.hot.route);
#ifdef __DAV_CUBE__
    t8::fetch_text<4>();
#else
    t8::fetch_text<2>();
#endif
#endif

#ifdef __DAV_CUBE__
#ifndef DSV41_T8_WAVE2
    const bool gate = gate_owner(cluster);
    const bool shared = shared_owner(cluster);
#if !defined(DSV41_TARGET_H0_PROJECT_AHEAD) && !defined(DSV41_TARGET_HC_ASYNC)
    target_onehop_project(onehop, layer, true, trace);
#endif
#ifndef DSV41_TARGET_HC_ASYNC
    const auto projected = trace.begin();
#ifndef DSV41_TARGET_H0_PROJECT_AHEAD
    pto::SYNCALL<pto::SyncCoreType::AICOnly>();
#endif
    // Early projection has already retired on every Cube in the H0 Mix.
    if (cluster < Top6Rows) set_intra_block(PIPE_S, CoeffLocal + LaneOffset);
    trace.end(projected, kStageRouteCProjectionReady, layer);
#endif

    if (!gate) arrive_cube(GateFfts);
    if (!shared) arrive_cube(SharedFfts);
    if (cluster < Top6Rows) {
        // FIX waits while the independent MTE2/MTE1/M pipes run Shared.
        wait_flag_dev(PIPE_FIX, GateFfts);
        set_intra_block(PIPE_FIX, GateLocal);
    }

    const auto projection_start = trace.begin();
    if (shared) {
        target_route_c_shared(binding.shared, cluster);
        dsb(DSB_DDR);
        arrive_cube(SharedFfts);
    } else if (gate) {
        target_route_c_gate(router.gate, cluster);
        dsb(DSB_DDR);
        arrive_cube(GateFfts);
        trace.end(projection_start, kStageRouteCGateReady, layer);
    }
#endif
#ifdef DSV41_T8_MOE_V6
    // All local Gate/Shared reads have retired. FFN uses L1 below
    // 236 KiB. Shared Down can own slab 2 until packet two is needed.
    const auto weights_start = trace.begin();
    track3::moe::hybrid_kernel::shared_pipeline::load<false,true>(args+1,cluster*160);
    trace.end(weights_start,kStageT8DownWeights,layer);
#endif
    if (cluster >= Top6Rows) wait_flag_dev(PIPE_FIX, GateFfts);

    // Each Cube consumes the projection event once. Only the five
    // activation owners receive a local notification.
    wait_flag_dev(PIPE_FIX, SharedFfts);
    if (activation_owner(cluster)) set_intra_block(PIPE_FIX, SharedLocal + LaneOffset);
#ifdef DSV41_TARGET_HC_ASYNC
    // Gate and Shared have consumed the normalized input. Run this Cube's
    // original FFN projection while the AIVs execute Top6 and compact.
    target_onehop_project(onehop, layer, true, trace);
    const auto projected = trace.begin();
    arrive_cube(pto::SYNC_AIC_FLAG);
#ifdef DSV41_T8_MOE_V6
    // The only dependent readers are the eight deferred coefficient
    // vectors. Queue their dependency on FIX and let MTE2 run ahead.
    wait_flag_dev(PIPE_FIX, pto::SYNC_AIC_FLAG);
    if (cluster < Top6Rows) set_intra_block(PIPE_FIX,CoeffLocal + LaneOffset);
#else
    wait_flag_dev(PIPE_S, pto::SYNC_AIC_FLAG);
    if (cluster < Top6Rows) set_intra_block(PIPE_S, CoeffLocal + LaneOffset);
#endif
    trace.end(projected, kStageRouteCProjectionReady, layer);
#ifdef DSV41_T8_MOE_V6
    const auto x_start = trace.begin();
    // Local FFN has finished the last reader of the dictionary range.
    wait_intra_block(PIPE_MTE2,t8::DictionaryLocal);
    grouped_w13::load_x4<48,true>(args);
    trace.end(x_start,kStageT8X4Issue,layer);
#endif
#endif
#elif defined(__DAV_VEC__)
    const bool select = role == 1 && cluster < Top6Rows;
    const bool coeff = role == 2 && cluster < Top6Rows;
    const bool activate = role == 2 && activation_owner(cluster);
    // C0 owns the wire offset and epoch. Publish them while the
    // projections run; the plan frontier still gates every P5 reader.
#ifdef DSV41_TARGET_HC80
    if (cluster == 0 && role == 1) {
#ifdef DSV41_T8_WAVE2
        const auto base = trace.hc_base;
#else
        const auto& desc = *reinterpret_cast<__gm__ const TargetOneHop*>(onehop);
        const auto base = static_cast<uint32_t>(__builtin_cce_ld_dev(
            reinterpret_cast<__gm__ uint32_t*>(desc.epoch_snapshot), 0));
#endif
        // Wire's base descriptor is the first ring tile on this rank.
        const auto slot = (target_hc80_step(base) & 1u) * kHc80Hops + 2 * layer + 1;
        __builtin_cce_st_dev(uint64_t{slot} * kStepRows,
                             reinterpret_cast<__gm__ uint64_t*>(args + 26), 0);
    }
#else
    if (binding.wire_post) target_route_c_bind_wire(binding.leaf, binding.wire_post, cluster, role);
#endif
#ifndef TRACK3_TARGET_MOE_HYBRID
    if (role == 1 && cluster == 0 && args[moe::p5::ControlArg]) {
        track3::moe::ReadyWords ready(args);
        ready.publish(moe::p5::Epoch, ready.read(moe::p5::Epoch) + 1);
    }
#endif
#ifdef TRACK3_MOE_V7
#ifdef DSV41_T8_WAVE2
    // Free all Top6 owners and all Shared activation owners. The last
    // sixteen vectors have no front rows in the contiguous assignment.
    // Logical row still selects exactly the same token, LUT and store.
    constexpr int rows = grouped_w13::Rows;
    static_assert(rows == 48 && Top6Rows == 8);
    const int lane = 2 * cluster + role - 1;
    const bool give = select || (role == 2 && cluster >= 8 && cluster < 16);
    const int front_row = give ? rows : lane < rows ? lane :
        lane < 56 ? 2 * (lane - rows) : 17 + 2 * (lane - 56);
#else
    const int front_row = 2 * cluster + role - 1;
#endif
    if (front_row < grouped_w13::Rows) {
        set_mask_norm();
        set_vector_mask(-1, -1);
#ifdef DSV41_T8_WAVE2
        const auto begin = trace.begin();
#endif
        track3::moe::hybrid_kernel::hybrid_front::prepare(args, front_row);
#ifdef DSV41_T8_WAVE2
        trace.end(begin, kStageT8FrontRow, layer, front_row);
#endif
    }
#else
    if (coeff) {
        set_mask_norm();
        set_vector_mask(-1, -1);
        grouped_w13::prepare_front(args, cluster);
        pipe_barrier(PIPE_MTE3);
        dsb(DSB_DDR);
    }
#endif
    if (next_engram && comm::hc_streaming_lane(cluster, role) < comm::kHcSidecarFirst) {
        const auto start = trace.begin();
        engram::prepare_layer_lookup(*reinterpret_cast<__gm__ const engram::LayerPacket*>(next_engram), cluster, role);
        trace.end(start, kStageEngramLookupAhead, layer + 1);
    }
    if (select) {
        wait_intra_block(PIPE_S, GateLocal);
        dsb(DSB_DDR);
        const auto start = trace.begin();
        target_route_select::dsv41_target_select_s8(words(router.select));
        pipe_barrier(PIPE_MTE3);
        dsb(DSB_DDR);
        trace.end(start, kStageMk2Gate, layer, 0x60);
    }

    // Let Shared activation overlap compact while all eight Top6 stores
    // and all prepared W13 inputs are retired before C0 compacts.
    arrive_vector(pto::SYNC_AIV_ONLY_ALL);
#ifdef DSV41_T8_MOE_V6
    if (role==1) {
        const auto release = trace.begin();
        drain_vector(pto::SYNC_AIV_ONLY_ALL);
        dsb(DSB_DDR);
        trace.end(release,kStageT8X4Release,layer);
        set_intra_block(PIPE_S,t8::DictionaryLocal);
    }
#endif
    if (role == 1 && cluster == 0) {
#ifndef DSV41_T8_MOE_V6
        drain_vector(pto::SYNC_AIV_ONLY_ALL);
        dsb(DSB_DDR);
#endif
        const auto start = trace.begin();
        target_route_compact::dsv41_target_compact_s8(words(router.compact));
        pipe_barrier(PIPE_ALL);
        dsb(DSB_DDR);
#if defined(TRACK3_TARGET_MOE_HYBRID) && !defined(TRACK3_MOE_V7)
        const auto count = __builtin_cce_ld_dev(reinterpret_cast<__gm__ uint32_t*>(router.union_count), 0);
        if (count > 0 && count <= kStepRows * kTargetTopK)
            track3::moe::hybrid_kernel::publish_plan(args, count);
#endif
        trace.end(start, kStageMk2Gate, layer, 0x61);
    }

#ifndef DSV41_TARGET_HC_ASYNC
    if (coeff) target_route_c_coeff(onehop, layer, trace);
#endif
    if (activate) {
        const auto start = trace.begin();
        wait_intra_block(PIPE_S, SharedLocal);
        dsb(DSB_DDR);
        run_target_shared_activation(binding.shared, cluster);
        pipe_barrier(PIPE_MTE3);
        dsb(DSB_DDR);
        trace.end(start, kStageRouteCSharedActivation, layer);
    }
#ifdef DSV41_T8_MOE_V6
    if (role==2) drain_vector(pto::SYNC_AIV_ONLY_ALL);
#else
    if (role != 1 || cluster != 0) drain_vector(pto::SYNC_AIV_ONLY_ALL);
#endif
#endif

    // All 96 lanes retire the same generation before any W13 FIX writes.
    // C0 has published the immutable plan/epoch and all five activation
    // lanes have retired. The asynchronous HC path consumes coefficients at H1.
#ifdef DSV41_T8_WAVE2
    // All plan writers are vectors. Only their consumers wait. The HC
    // projection cohort separately provides CoeffLocal to vector 1.
    const auto wait = trace.begin();
#if !defined(DSV41_T8_MOE_V6) || defined(__DAV_VEC__)
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
#endif
    t8::release_to_cube<t8::Plan, t8::PlanLocal>(role);
    trace.end(wait, kStageT8Handoff, layer, 2);
#else
    moe::detail::route_join();
#endif
    trace.end(plan_start, kStageRouteCPlanReady, layer);
    const uint32_t count = static_cast<uint32_t>(__builtin_cce_ld_dev(
        reinterpret_cast<__gm__ uint32_t*>(router.union_count), 0));
    uint32_t executed = 0;
    const auto start = trace.begin();
    if (!target_onehop_failed(onehop, epoch) && count > 0 && count <= kStepRows * kTargetTopK
        && track3::stripe_configured(args) && args[moe::kW2BurstLayoutArg] == moe::kW2BurstLayout) {
        trace.progress.mark(EnginePhasePoint::kMoeLeaf, count);
        trace.end(start, kStageRouteCW13Entry, layer);
#ifdef TRACK3_TARGET_MOE_HYBRID
        dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
        track3::moe::hybrid_kernel::HybridTrace timing{
            trace, static_cast<uint16_t>(layer), static_cast<uint16_t>(count), trace.begin()};
#ifdef __DAV_CUBE__
        track3::moe::hybrid_kernel::stage_front(args, cluster, count);
#endif
        executed = track3::moe::hybrid_kernel::execute(
            args, cluster, role, count, HcW2Publisher{producer_ready, epoch}, timing
#ifdef DSV41_TARGET_HC_ASYNC
            , DeferredFfnCoefficients{onehop, layer, trace}
#endif
        );
#else
        executed = track3::moe::run<true, false>(args, cluster, role,
            HcW2Publisher{producer_ready, epoch}, trace.progress);
#endif
    }
#ifdef DSV41_TARGET_HC_ASYNC
    if (!executed || executed != count) target_onehop_fail(onehop, epoch);
#endif
    return executed == count ? executed : 0;
}
#endif
}

__aicore__ uint32_t run_target_moe_bound(uint64_t packet, int cluster, int role, TargetTrace &trace,
                                       uint64_t producer_ready, uint32_t producer_epoch, uint64_t hc_boundary, int layer,
                                       uint64_t onehop, uint64_t next_engram)
{
    const auto &binding = *reinterpret_cast<__gm__ const TargetMoeBinding *>(packet);
    auto *active = reinterpret_cast<__gm__ uint32_t *>(binding.active_rows);
    if (__builtin_cce_ld_dev(active, 0) != kStepRows) return 0;
#ifdef DSV41_TARGET_ROUTE_C
    if (onehop)
        return run_route_c(binding, cluster, role, trace, producer_ready, producer_epoch, layer, onehop, next_engram);
#endif
#ifdef TRACK3_MOE_V7
    // The packed Target carrier requires direct Route C dispatch.
    return 0;
#endif
    if (binding.wire_post) bind_target_moe_wire(binding.leaf, binding.wire_post, cluster, role);
    const auto &router = *reinterpret_cast<__gm__ const moe::TargetRouterS8 *>(binding.router);
#ifdef __DAV_CUBE__
    if (onehop) target_onehop_reserve(onehop, producer_epoch, layer, true, cluster, trace);
#endif
#ifdef TRACK3_MOE_P5_PIPELINE_FRONT
#ifdef __DAV_CUBE__
    if (cluster < moe::kSharedProjectionOwners) run_target_shared_projection(binding.shared, cluster);
    else moe::detail::route_gate(router, cluster);
#elif defined(__DAV_VEC__)
    if (role == 2 && cluster < kStepRows) {
        set_mask_norm();
        set_vector_mask(-1, -1);
        grouped_w13::prepare_front(reinterpret_cast<__gm__ int64_t *>(binding.leaf), cluster);
    }
    if (hc_boundary) target_hc_next_coeff(hc_boundary, layer, false, cluster, role, trace, true);
    if (next_engram && comm::hc_streaming_lane(cluster, role) < comm::kHcSidecarFirst) {
        const auto start = trace.begin();
        engram::prepare_layer_lookup(*reinterpret_cast<__gm__ const engram::LayerPacket*>(next_engram), cluster, role);
        trace.end(start, kStageEngramLookupAhead, layer + 1);
    }
#endif
    moe::detail::route_join();
#ifdef __DAV_VEC__
    if (hc_boundary) target_hc_next_coeff(hc_boundary, layer, false, cluster, role, trace, false);
#endif
    trace.progress.mark(EnginePhasePoint::kMoeRouter);
#ifdef __DAV_VEC__
    if (role == 2) run_target_shared_activation(binding.shared, cluster);
#ifdef TRACK3_MOE_P5_GROUP_PIPE
    if (role == 1 && cluster == 0) {
        auto *args = reinterpret_cast<__gm__ int64_t *>(binding.leaf);
        if (args[moe::p5::ControlArg]) {
            track3::moe::ReadyWords ready(args);
            ready.publish(moe::p5::Epoch, ready.read(moe::p5::Epoch) + 1);
        }
    }
#endif
#endif
#else
    run_target_shared(binding.shared, cluster, role);
    trace.progress.mark(EnginePhasePoint::kMoeRouter);
    moe::detail::route_gate(router, cluster);
    moe::detail::route_join();
#endif
    const uint32_t active_union = onehop ?
        onehop_select_and_compact(router, onehop, producer_epoch, layer, cluster, role, trace) :
        moe::detail::select_and_compact(router, cluster, role);
    if (target_onehop_failed(onehop, producer_epoch)) return 0;
    if (active_union == 0 || active_union > kStepRows * kTargetTopK) return 0;
    trace.progress.mark(EnginePhasePoint::kMoeLeaf, active_union);
    auto *args = reinterpret_cast<__gm__ int64_t *>(binding.leaf);
    if (!track3::stripe_configured(args) || args[moe::kW2BurstLayoutArg] != moe::kW2BurstLayout) return 0;
#ifdef TRACK3_MOE_P5_PIPELINE_FRONT
    constexpr bool front_prepared = true;
#else
    constexpr bool front_prepared = false;
#endif
    const uint32_t executed = producer_ready ?
        track3::moe::run<front_prepared, false>(args, cluster, role,
                                      HcW2Publisher{producer_ready, producer_epoch}, trace.progress) :
        moe::run_mk2_tp8_s8(binding.leaf, cluster, role, trace.progress);
    return executed == active_union ? executed : 0;
}
}
#endif
