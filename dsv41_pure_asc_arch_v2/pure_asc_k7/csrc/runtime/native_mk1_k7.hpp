#pragma once

#include <pto/pto-inst.hpp>
#include <dsv41_k7/comm_if.hpp>

#ifdef __CCE_AICORE__
#include "resident_native_target.hpp"
#include "target_stage_bindings.hpp"
#include "target_dispatch.hpp"

namespace dsv41_k7::runtime {
namespace {
static_assert(resident::TargetRows == kStepRows);
static_assert(kStepRows * mk1_stage_attend::GroupsPerToken == 40);
static_assert(mk1::Clusters == kNumClusters);

struct SourcePhaseTrace {
    TargetTrace& trace;
    uint64_t start;
    uint16_t layer;

    __aicore__ inline uint64_t begin_peer() const { return trace.begin(); }

    __aicore__ inline void end_peer(uint64_t tick, bool refine) const {
        trace.end(tick, refine ? kStageSourceGlobalTop : kStageSourcePeerPrefix, layer);
    }

    __aicore__ inline void end_direct_peer(uint64_t tick, bool merged) const {
        trace.end(tick, merged ? kStageSourceGlobalTop : kStageSourcePeerOffers, layer, 1);
    }

    __aicore__ inline void record_source_tail(unsigned peers) const {
        trace.end(trace.begin(), kStageSourcePrefixTail, layer, peers);
    }

    __aicore__ inline void prepare_progress(unsigned state) const {
        trace.progress.mark(EnginePhasePoint::kSourcePrepare, state);
    }

    __aicore__ inline void record_source_coarse(uint64_t begin, bool compact) const {
        trace.end(begin, kStageSourceCoarse, layer, compact ? 1 : 2);
    }

    __aicore__ inline void record_source_panels(unsigned panels) const {
        trace.end(trace.begin(), kStageSourceScanPanels, layer, panels & 255u);
        trace.end(trace.begin(), kStageSourceRollingPanels, layer, panels >> 8);
    }

    __aicore__ inline void next(dsv41::aux::SourcePhase phase, bool long_scan = false) {
        using Phase = dsv41::aux::SourcePhase;
        const auto next = phase == Phase::Projection ? EnginePhasePoint::kSourcePrepare :
                          phase == Phase::Prepare ? EnginePhasePoint::kSourceScores :
                          phase == Phase::PeerMerge ? EnginePhasePoint::kSourcePublish :
                          phase == Phase::Remap ? EnginePhasePoint::kAttention :
                          EnginePhasePoint::kSourceExchange;
        trace.progress.mark(next, long_scan);
#if DSV41_PROFILE_MODE == 1
        const auto stage = phase == dsv41::aux::SourcePhase::LocalTop ? kStageSourceLocalTop :
                           phase == dsv41::aux::SourcePhase::Remap ? kStageSourceRemap :
                           static_cast<ProfStageId>(kStageSourceProjection + static_cast<uint16_t>(phase));
        trace.end(start, stage, layer, long_scan ? 1 : 0);
        start = trace.begin();
#endif
    }
};

struct HcOverlap {
    uint64_t boundary;
    int layer;
    int cluster;
    int role;
    TargetTrace &trace;
    uint64_t onehop;
    uint32_t epoch;
    bool fresh;

    __aicore__ void projection() const {
#ifdef __DAV_CUBE__
        if (onehop) target_onehop_reserve(onehop, epoch, layer + 1, false, cluster, trace);
#endif
    }

    __aicore__ uint64_t deferred_projection() const {
        return fresh ? 0 : onehop;
    }

    __aicore__ bool producer_failed() const {
        return target_onehop_failed(onehop, epoch);
    }

    __aicore__ void sidecar() const {
#ifndef DSV41_T8_WAVE2
        if (boundary) target_hc_next_coeff(boundary, layer, true, cluster, role, trace, true);
#endif
    }
    __aicore__ void coefficients() const {
#ifndef DSV41_T8_WAVE2
        if (boundary) target_hc_next_coeff(boundary, layer, true, cluster, role, trace, false);
#endif
    }
};

struct TimedSource : resident::SourceBridge {
    TargetTrace &trace;
    int layer_id;
    uint64_t producer_ready;
    uint32_t producer_epoch;
    HcOverlap hc_overlap;

    __aicore__ bool operator()(resident::WindowDuringSource window) const {
        if (!layer.source) return false;
#ifdef DSV41_T8_LAYOUT
        return run_index(window);
    }

    // Eight Source layers reuse the same out-of-line body. Do not carry
    // the long/short scan dispatch into the ordinary layer's I-cache.
    __aicore__ __attribute__((noinline, section(".text.unlikely.t8_source")))
    bool run_index(resident::WindowDuringSource window) const {
#endif
        trace.progress.mark(EnginePhasePoint::kSourceProjection);
        const auto start = trace.begin();
        SourcePhaseTrace phase{trace, start, static_cast<uint16_t>(layer_id)};
#if defined(DSV41_K7_SOURCE_WINDOW_PLAN) && DSV41_PROFILE_MODE == 1
        window.trace = &trace;
        window.layer = static_cast<uint16_t>(layer_id);
#endif
        const bool sparse_only = resident::SourceBridge::run(window, phase);
        trace.end(start, kStageSourceIdx, static_cast<uint16_t>(layer_id));
        return sparse_only;
    }
};
}

__aicore__ uint64_t run_target_mla_front(uint64_t packet, int layer, int cluster, int role)
{
    const auto &binding = *reinterpret_cast<__gm__ const TargetMlaBinding *>(packet);
    auto *input = reinterpret_cast<__gm__ const int64_t *>(binding.front);
    int64_t front[mk1_abi::FrontDescriptorCount];
    for (int i = 0; i < mk1_abi::FrontDescriptorCount; ++i) front[i] = input[i];
    mk1::front(front, cluster, true);
#ifdef __DAV_VEC__
    if (cluster == 0 && role == 1) {
        auto *back = reinterpret_cast<__gm__ uint64_t *>(binding.back);
        auto *active = reinterpret_cast<__gm__ uint32_t *>(binding.active_rows);
        auto *epoch = reinterpret_cast<__gm__ uint32_t *>(binding.epoch_base);
        const auto rows = static_cast<uint64_t>(__builtin_cce_ld_dev(active, 0));
        const auto generation = static_cast<uint64_t>(__builtin_cce_ld_dev(epoch, 0)) + layer;
        // Track 3's public slot-48 prefix, with individual stripe epochs.
        __builtin_cce_st_dev(rows, back + 24, 0);
        __builtin_cce_st_dev(generation, back + 27, 0);
        __builtin_cce_st_dev(generation, back + 43, 0);
    }
#endif
    join_dispatch();
    return binding.back;
}

__aicore__ void target_attention(uint64_t packet, const __gm__ TargetInputs &input, int layer_id,
                                int cluster, int role, TargetTrace &trace, uint64_t producer_ready, bool qkv_weights_ready, uint64_t prior_hc,
                                uint64_t onehop, bool fresh)
{
    const auto &layer = *reinterpret_cast<__gm__ const resident::TargetLayer *>(packet);
    const auto &base = layer.layer.base;
#ifdef DSV41_T8_LAYOUT
    // HC80 binds HC exclusively through its one-hop descriptors.
    // Earlier transports supply base.attention_hc instead.
    constexpr bool prenorm = false;
    const resident::HcMergeHook hc{};
    const auto base_epoch = trace.hc_base;
#ifdef DSV41_T8_WAVE2
    t8::HotText::remember(trace.hot.attention);
    t8::HotText::issue<2>(trace.hot.front);
#else
    t8::fetch_text<2>();
#endif
#else
    const bool prenorm = !producer_ready && base.prepare_input == 0;
    auto *epoch = reinterpret_cast<__gm__ uint32_t *>(input.hc_epoch);
    const auto hc_epoch = static_cast<uint32_t>(__builtin_cce_ld_dev(epoch, 0)) + 2 * layer_id;
    const resident::HcMergeHook hc{base.attention_hc, input.hc_notice, hc_epoch, prenorm};
    const auto base_epoch = producer_ready ? static_cast<uint32_t>(__builtin_cce_ld_dev(
        reinterpret_cast<__gm__ uint32_t *>(input.epoch_snapshot), 0)) : 1u;
#endif
    uint64_t source_ticks = 0;
    const auto producer_epoch = target_hc_generation(base_epoch, layer_id, false);
    const TimedSource source{resident::SourceBridge{layer, source_ticks, false}, trace, layer_id,
                             producer_ready, producer_epoch,
                             {prior_hc, layer_id - 1, cluster, role, trace, onehop, producer_epoch, fresh}};
    __gm__ bfloat16_t *wire = nullptr;
#ifdef __DAV_CUBE__
#ifdef DSV41_T8_LAYOUT
    const auto& desc = *reinterpret_cast<__gm__ const TargetOneHop*>(onehop);
    wire = reinterpret_cast<__gm__ bfloat16_t*>(target_hc80_wire(desc.ring[desc.rank], base_epoch, layer_id, false));
#else
    wire = base.attention_post ? resident::mesh_wire<kStepRows>(base.attention_post)
                               : reinterpret_cast<__gm__ bfloat16_t *>(base.attention_send);
#ifdef DSV41_TARGET_HC80
    if (onehop) {
        const auto& desc = *reinterpret_cast<__gm__ const TargetOneHop*>(onehop);
        wire = reinterpret_cast<__gm__ bfloat16_t*>(target_hc80_wire(desc.ring[desc.rank], base_epoch, layer_id, false));
    }
#endif
#endif
#endif
    resident::resident_attention<true>(base.mk1, cluster, kStepRows, prenorm, layer_id < 2 ? 0 : layer_id < 20 ? 2 : 1,
                                 hc, source, false, wire, qkv_weights_ready);
#ifndef DSV41_T8_LAYOUT
    if (!producer_ready) resident::release_wire();
#endif
}
}
#endif
