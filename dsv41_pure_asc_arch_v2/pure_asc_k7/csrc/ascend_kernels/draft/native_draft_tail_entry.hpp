// Copyright (c) PyPTO Contributors.
#pragma once

#include "native_draft_bindings.hpp"

namespace dsv41_k7::draft {
__aicore__ void run_draft_tail_k7(uint64_t packet, int cluster, int role) {
    const auto& bound = bind<DraftTailPacket>(packet);
    run_tail(bound, cluster, role, EngineStages{bound.fault});
}
}

namespace dsv41_k7::runtime {
namespace {
struct DraftTailTrace {
    TargetTrace& trace;
    uint64_t start;
    uint64_t substage_start = 0;

    __aicore__ inline TargetTrace* hc_trace() {
#if DSV41_PROFILE_MODE == 1
        return &trace;
#else
        return nullptr;
#endif
    }

    __aicore__ inline void begin_substages() {
#if DSV41_PROFILE_MODE == 1
        substage_start = trace.begin();
#endif
    }

    __aicore__ inline void next_substage(ProfStageId phase, uint16_t layer = kTraceNoLayer,
                                        uint16_t aux = 0) {
#if DSV41_PROFILE_MODE == 1
        trace.end(substage_start, phase, layer, aux);
        substage_start = trace.begin();
#endif
    }

    __aicore__ inline void attention_frontiers(const uint64_t* ticks, uint16_t layer) {
#if defined(DSV41_K7_DRAFT_FRONTIERS) && DSV41_PROFILE_MODE == 1
        trace.span(substage_start, ticks[0], kStageDraftQkv, layer);
        trace.span(ticks[0], ticks[1], kStageDraftWindow, layer);
        trace.span(ticks[1], trace.begin(), kStageDraftAttentionOut, layer);
#endif
    }

    __aicore__ inline void next(ProfStageId phase) {
#if DSV41_PROFILE_MODE == 1
        trace.end(start, phase, kTraceNoLayer);
        start = trace.begin();
#endif
    }
};
}  // namespace

__aicore__ bool draft_hc80_overlap(uint64_t address)
{
#ifdef DSV41_K7_DRAFT_CONTEXT_LOOKAHEAD
    if (!address) return false;
    using namespace dsv41_k7::draft;
    const auto& packet = bind<DraftTailPacket>(address);
    if (packet.version != kDraftTailAbi || !packet.draft_layers || !packet.draft_context || !packet.target_head)
        return false;
    const auto& layer = bind<DraftLayerPacket>(packet.draft_layers);
    return layer.attention && bind<DraftAttentionBinding>(layer.attention).mla_v9;
#else
    return false;
#endif
}

__aicore__ void draft_target_norm_ahead(uint64_t address, int cluster, int role, TargetTrace& trace)
{
#if defined(__DAV_VEC__) && defined(DSV41_K7_DRAFT_CONTEXT_LOOKAHEAD)
    using namespace dsv41_k7::draft;
    using namespace dsv41::aux;
    if (role != 1 || cluster >= kPaddedRows) return;
    const auto& packet = bind<DraftTailPacket>(address);
    const auto start = trace.begin();
    EngineStages{packet.fault}.target_norm(packet.target_head, cluster, role);
    if (cluster == 0 && packet.commit) {
        // Publish next-step tail epochs ahead of t8::release_done() so target_tail
        // enters Target LM Head immediately with zero join_dispatch() overhead!
        const auto& commit = bind<CommitArgs>(packet.commit);
        const auto pos = static_cast<uint32_t>(__builtin_cce_ld_dev(pointer<uint32_t>(commit.state) + 2, 0));
        const auto generation = pos + 1;
        const auto& select = bind<DraftSelectBinding>(packet.target_select);
        auto* head = pointer<LmHeadArgs>(select.native_head);
        __builtin_cce_st_dev(generation, &head->mesh.epoch, 0);
        auto* markov = pointer<MarkovPacket<kSpecDraftTokens>>(packet.markov);
        __builtin_cce_st_dev(generation, &markov->mesh.epoch, 0);
        const auto& context = bind<DraftContextBinding>(packet.draft_context);
        __builtin_cce_st_dev(generation, &pointer<Mesh>(context.main_mesh)->epoch, 0);
        const auto& first = *pointer<DraftLayerPacket>(packet.draft_layers);
        const auto& attention = bind<DraftAttentionBinding>(first.attention);
        const auto notice = static_cast<uint32_t>(__builtin_cce_ld_dev(pointer<uint32_t>(attention.hc_notice), 0));
        __builtin_cce_st_dev(notice / resident::hc_overlap::CreditsPerEpoch + 1, pointer<uint32_t>(attention.hc_epoch), 0);
    }
    dsv41::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
    trace.end(start, kStageDraftTargetNormAhead, kTargetLayers - 1);
#endif
}

__aicore__ void target_tail(uint64_t draft, uint64_t lm_head, __gm__ StepReceipt& receipt,
    uint32_t, int cluster, int role, TargetTrace& trace, bool hc80_overlap) {
    using namespace dsv41::aux;
    const auto& packet = dsv41_k7::draft::bind<dsv41_k7::draft::DraftTailPacket>(draft);
    if (packet.target_head != lm_head || packet.commit == 0) {
        if (cluster == 0 && role == 1) {
            __builtin_cce_st_dev(kBadPacket, &receipt.comm_fault_mask, 0);
            __builtin_cce_st_dev(0u, reinterpret_cast<__gm__ uint32_t*>(&receipt.live), 0);
        }
        return;
    }
    const auto& commit = dsv41_k7::draft::bind<CommitArgs>(packet.commit);
    const bool target_norm_ready = hc80_overlap && draft_hc80_overlap(draft);
    if (!target_norm_ready) {
#if defined(__DAV_VEC__)
        if (cluster == 0 && role == 1) {
            const auto pos = static_cast<uint32_t>(__builtin_cce_ld_dev(pointer<uint32_t>(commit.state) + 2, 0));
            const auto generation = pos + 1;
            const auto& select = dsv41_k7::draft::bind<dsv41_k7::draft::DraftSelectBinding>(packet.target_select);
            auto* head = pointer<LmHeadArgs>(select.native_head);
            __builtin_cce_st_dev(generation, &head->mesh.epoch, 0);
            auto* markov = pointer<MarkovPacket<kSpecDraftTokens>>(packet.markov);
            __builtin_cce_st_dev(generation, &markov->mesh.epoch, 0);
            const auto& context = dsv41_k7::draft::bind<dsv41_k7::draft::DraftContextBinding>(packet.draft_context);
            __builtin_cce_st_dev(generation, &pointer<Mesh>(context.main_mesh)->epoch, 0);
            const auto& first = *pointer<dsv41_k7::draft::DraftLayerPacket>(packet.draft_layers);
            const auto& attention = dsv41_k7::draft::bind<dsv41_k7::draft::DraftAttentionBinding>(first.attention);
            const auto notice = static_cast<uint32_t>(__builtin_cce_ld_dev(pointer<uint32_t>(attention.hc_notice), 0));
            __builtin_cce_st_dev(notice / resident::hc_overlap::CreditsPerEpoch + 1, pointer<uint32_t>(attention.hc_epoch), 0);
        }
#endif
        join_dispatch();
    } else {
        // Lightweight AIV->AIC handoff retires draft_target_norm_ahead + epoch writes
        // without paying a full MIX join_dispatch() + join() (~7.5 us saved).
#if defined(__DAV_VEC__)
        pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
        if (role == 1) set_intra_block(PIPE_S, 14);
#else
        wait_intra_block(PIPE_S, 14);
        dsb(DSB_DDR);
#endif
    }
    dsv41_k7::draft::run_tail(packet, cluster, role, dsv41_k7::draft::EngineStages{packet.fault, target_norm_ready},
                              DraftTailTrace{trace, trace.begin()}, target_norm_ready);
    if (cluster != 0 || role != 1) return;
    auto* state = pointer<uint32_t>(commit.state);
    auto* acceptance = pointer<uint32_t>(commit.acceptance);
    auto* pending = pointer<uint32_t>(commit.pending);
    const auto fault = packet.fault ? __builtin_cce_ld_dev(pointer<uint32_t>(packet.fault), 0) : kBadPacket;
    const auto state_live = __builtin_cce_ld_dev(state, 0);
    const auto live = fault ? 0u : static_cast<uint32_t>(state_live);
    const auto position = __builtin_cce_ld_dev(state + 2, 0);
    __builtin_cce_st_dev(live, reinterpret_cast<__gm__ uint32_t*>(&receipt.live), 0);
    __builtin_cce_st_dev(position, reinterpret_cast<__gm__ uint32_t*>(&receipt.position), 0);
    __builtin_cce_st_dev(__builtin_cce_ld_dev(acceptance, 0),
                         reinterpret_cast<__gm__ uint32_t*>(&receipt.accepted), 0);
    __builtin_cce_st_dev(__builtin_cce_ld_dev(acceptance + 1, 0),
                         reinterpret_cast<__gm__ uint32_t*>(&receipt.can_draft), 0);
    auto* output = reinterpret_cast<__gm__ uint32_t*>(&receipt.draft_tokens[0]);
    __builtin_cce_st_dev(__builtin_cce_ld_dev(state + 5, 0), output, 0);
    for (int row = 0; row < kSpecDraftTokens; ++row)
        __builtin_cce_st_dev(__builtin_cce_ld_dev(pending + row * 16, 0), output + 1 + row, 0);
    __builtin_cce_st_dev(static_cast<uint32_t>(fault), &receipt.comm_fault_mask, 0);
}
}
