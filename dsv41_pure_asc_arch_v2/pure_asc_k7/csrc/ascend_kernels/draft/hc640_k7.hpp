// Copyright (c) PyPTO Contributors.
// Hardware-native rewritten Draft 6-hop HC640:
//   - 7-poller parallel peer gate + single SYNC_AIV_ONLY_ALL (zero 2-round single-core polling)
//   - Single 8-rank burst PULL fused with coefficient load & prime_codes in one MTE2->V fence
//   - Unified in-UB RMSNorm + post-release deferred 1.28 MB residual on all H0 & carried H1 hops
//   - Immediate post-gate AIC release on carried H1 + direct in-H1 mk1::InputRmsReady
//   - Post-release H0 residual + prepare_draft_moe_token overlapped with AIC Gate/Shared
#pragma once

#include <dsv41_k7/draft_if.hpp>
#include <dsv41_k7/moe_if.hpp>
#include "target_stage_bindings.hpp"
#include "kernels/mk1_front_syncall.hpp"

namespace dsv41_k7::draft::hc640 {

inline constexpr int ConsumerReady = 14;
inline constexpr int H0NormReadyAiv = 6;
inline constexpr int H0ResidualReadyAiv = 7;
inline constexpr int H1ResidualReadyAiv = 12;
inline constexpr int H0ResidualReadyLocal = 11;
inline constexpr int AttnWireReady = 10;
inline constexpr int MoeWireReady = 11;

__aicore__ inline void publish_attn_wire(int cluster)
{
#if defined(__DAV_CUBE__)
    // Producer-driven minimal wire release: zero PIPE_ALL, only C0..7 signal AIV0 notice writers!
    pto::PtoSetWaitFlag<PIPE_FIX, PIPE_S>();
    dsb(DSB_DDR);
    pto::SYNCALL<pto::SyncCoreType::AICOnly>();
    if (cluster < kTpWorldSize) set_intra_block(PIPE_S, AttnWireReady);
#else
    (void)cluster;
#endif
}

__aicore__ inline void publish_moe_wire()
{
#if defined(__DAV_VEC__)
    // Only the eight rank-notice producers need to acquire the complete wire.
    pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, MoeWireReady));
#endif
}

__aicore__ inline __gm__ bfloat16_t* wire(uint64_t packet, uint32_t epoch)
{
    auto* post = dsv41::aux::pointer<int64_t>(packet);
    const auto bank = post[16] == 1 ? 0 : draft_hc_bank(epoch);
    return resident::mesh_data<bfloat16_t>(post, 1) + bank * kStepRows * kHiddenSize;
}

struct Trace {
    runtime::TargetTrace* trace;
    int phase;

    __aicore__ inline uint64_t begin() const {
#if DSV41_PROFILE_MODE == 1
        if (trace) return trace->begin();
#endif
        return 0;
    }
    __aicore__ inline void end(uint64_t start, ProfStageId stage) const {
#if DSV41_PROFILE_MODE == 1
        if (trace) trace->end(start, stage, phase / 2, phase & 1);
#endif
    }
};

#if defined(__DAV_VEC__)
using namespace pto;
constexpr uint32_t Failed = 1u << 31;
constexpr unsigned AllRanks = (1u << kTpWorldSize) - 1;

struct PeerMemory {
    const __gm__ uint64_t* base;
    int rank;

    template <typename T>
    __aicore__ inline __gm__ T* at(__gm__ T* local, int peer) const
    {
        return reinterpret_cast<__gm__ T*>(reinterpret_cast<uint64_t>(local) + base[peer] - base[rank]);
    }
};

__aicore__ __attribute__((noinline)) bool wait_one_tag(
    __gm__ DraftHc640Tag* tag, __gm__ uint32_t* fault, uint32_t epoch)
{
    auto* flag = reinterpret_cast<__gm__ uint32_t*>(&tag->generation_fault);
    const auto deadline = get_sys_cnt() + dsv41::aux::MeshTimeoutTicks;
    for (unsigned polls = 64;;) {
        const auto observed = static_cast<uint32_t>(__builtin_cce_ld_dev(flag, 0));
        if (observed == epoch) return true;
        if ((observed & ~Failed) > epoch || observed == (epoch | Failed)) return false;
        if (--polls == 0) {
            if (get_sys_cnt() >= deadline || __builtin_cce_ld_dev(fault, 0)) return false;
            polls = 64;
        }
    }
}

__aicore__ __attribute__((noinline)) bool wait_coeff_notice(
    uint64_t notice, __gm__ uint32_t* fault, uint32_t expected)
{
    auto* coeff = reinterpret_cast<__gm__ uint32_t*>(notice);
    const auto deadline = get_sys_cnt() + dsv41::aux::MeshTimeoutTicks;
    for (unsigned polls = 64;;) {
        if (static_cast<uint32_t>(__builtin_cce_ld_dev(coeff, 0)) >= expected) return true;
        if (--polls == 0) {
            if (get_sys_cnt() >= deadline || __builtin_cce_ld_dev(fault, 0)) return false;
            polls = 64;
        }
    }
}

using RowPairWork = dsv41::mesh_ub::FusedPanelWork<320, 2, true, true, 0, 0, true>;
static_assert(RowPairWork::End <= 50 * 1024);
static_assert(RowPairWork::RemoteRowBytes * 2 == 10240);

__aicore__ __attribute__((noinline)) void consume_fast(
    const RowPairWork& work, __gm__ bfloat16_t* local, const PeerMemory& peers,
    __gm__ DraftHc640Tag* flags, __gm__ uint32_t* fault, uint32_t epoch, int worker,
    uint64_t notice, Trace trace, uint64_t next_moe, bool next_attention, int cluster, int role)
{
    const bool rms = work.panel.rms.payload != nullptr;
    const int pair = work.first / 2;

    // 7-poller parallel peer gate + 1 coeff observer (lane 7) + single SYNC_AIV_ONLY_ALL.
    const auto gate_start = trace.begin();
    if (worker < kTpWorldSize - 1) {
        const int peer = peers.rank ^ (worker + 1);
        if (!wait_one_tag(&flags[peer], fault, epoch))
            __builtin_cce_st_dev(0x40u, fault, 0);
    } else if (worker == kTpWorldSize - 1) {
        const auto cstart = trace.begin();
        const uint32_t expected = epoch * resident::hc_overlap::CreditsPerEpoch;
        if (!wait_coeff_notice(notice, fault, expected))
            __builtin_cce_st_dev(0x40u, fault, 0);
        trace.end(cstart, kStageDraftHcCoefficients);
    }
    ffts_cross_core_sync(PIPE_V, pto::getFFTSMsg(0x0, pto::SYNC_AIV_ONLY_ALL));
    wait_flag_dev(PIPE_S, pto::SYNC_AIV_ONLY_ALL);
    dsb(DSB_DDR);
    trace.end(gate_start, kStageDraftPipelineGate);

    const bool ready = __builtin_cce_ld_dev(fault, 0) == 0;
    if (worker == 0) {
        // Canonical 1-burst all-8-rank arrival receipt for check_draft_hc_arrival / Wave 3 gate.
        constexpr uint32_t All8Order = (0u << 0) | (1u << 3) | (2u << 6) | (3u << 9) |
                                       (4u << 12) | (5u << 15) | (6u << 18) | (7u << 21);
        const uint32_t word = ready ? ((1u << 30) | (uint32_t{kTpWorldSize} << 24) | All8Order) : Failed;
        __builtin_cce_st_dev((uint64_t{epoch} << 32) | word, &flags[0].arrival_release, 0);
        __builtin_cce_st_dev(uint64_t{0}, &flags[1].arrival_release, 0);
    }

    // Carried H1 (L0->L1, L1->L2): release AICs immediately after peer gate so they
    // enter next-layer draft_mla_v9 while AIVs burst-pull, post, and normalize in UB!
    if (next_attention && role == 1) {
        set_intra_block(PIPE_S, ConsumerReady);
    }

    if (rms && ready) runtime::pre_arrive_rms(pair);

    const auto pull_start = trace.begin();
    if (ready) {
        work.load_coefficients();
        constexpr auto hint = static_cast<uint8_t>(TLoadL2Hint::NotAllocKeep);
        constexpr int bytes = 320 * sizeof(uint16_t);
#pragma unroll
        for (int step = 0; step < kTpWorldSize; ++step) {
            const int peer = peers.rank ^ step;
            auto* source = reinterpret_cast<__gm__ uint16_t*>(
                peers.at(local + work.first * kHiddenSize + work.column, peer));
            auto* target = reinterpret_cast<__ubuf__ uint16_t*>(
                static_cast<uintptr_t>(RowPairWork::RemoteOff + peer * bytes));
            pto_copy_gm_to_ubuf_align_v2(target, source, 0, 2, bytes, 0, 0, false, hint,
                                       kHiddenSize * sizeof(uint16_t), RowPairWork::RemoteRowBytes);
        }
        if (rms) work.prime_codes();
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }
    trace.end(pull_start, kStageDraftOneHopPull);

    if (!ready) {
        if (next_moe) {
            // Wake AICs waiting on ConsumerReady so run_tail exits cleanly on fault.
            if (role == 1) set_intra_block(PIPE_S, ConsumerReady);
        } else if (!next_attention) {
            if (role == 1) set_intra_block(PIPE_S, ConsumerReady);
        }
        return;
    }

    // Canonical rank 0..7 FP32 post. When rms is set, panel.publish_before_residual=true
    // defers the 1.28 MB FP32 residual store and writes only 64 B/AIV partials!
    work.post();

    if (!rms) {
        // L2 H1 (phase 5, feeds Draft LM Head): synchronous residual already stored.
        PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
        dsb(DSB_DDR);
        SYNCALL<SyncCoreType::AIVOnly>();
        if (role == 1) set_intra_block(PIPE_S, ConsumerReady);
        return;
    }

    // Unified zero-Z in-UB RMSNorm for all 3 H0 hops and 2 carried H1 hops.
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
    dsb(DSB_DDR);
    runtime::arrive_rms(pair);
    runtime::wait_rms(pair);
    dsb(DSB_DDR);
    work.load_statistics();
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    work.normalize();
    PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);

    if (next_moe) {
        // H0: release AICs immediately for Gate & Shared before storing 1.28 MB residual!
        ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, H0NormReadyAiv));
        wait_flag_dev(PIPE_S, H0NormReadyAiv);
        if (role == 1) set_intra_block(PIPE_S, ConsumerReady);

        // Post-release deferred H0 work (100% overlapped with AIC Gate & Shared!):
        work.store_residual();
        if (role == 2 && cluster < kStepRows) {
            moe::prepare_draft_moe_token(next_moe, cluster);
        }
        runtime::retire_other_rms(pair);
        PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
        dsb(DSB_DDR);
        ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, H0ResidualReadyAiv));
        if (role == 2) {
            wait_flag_dev(PIPE_S, H0ResidualReadyAiv);
            set_intra_block(PIPE_S, H0ResidualReadyLocal);
        }
        return;
    }

    // Carried H1 (L0->L1, L1->L2): release next-layer Q-A directly via InputRmsReady!
    set_intra_block(PIPE_S, mk1::InputRmsReady);

    // Post-release deferred H1 residual (100% overlapped with next-layer Q-A & QNorm!).
    // Emit H1ResidualReadyAiv (#12, disjoint from mk1::front 8..11 & attend 0..7) on PIPE_MTE3
    // and only drain local UB reads (MTE3->V) so C0..7 AIVs enter L1/L2 QNorm/KV publish
    // ~3.8 us earlier without waiting for dsb(DSB_DDR) or the other 63 AIVs!
    work.store_residual();
    runtime::retire_other_rms(pair);
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, H1ResidualReadyAiv));
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
}

__aicore__ inline void consume(const __gm__ runtime::DraftCollectiveBinding& binding,
    int cluster, int role, uint32_t epoch, uint64_t fault, Trace trace)
{
    using dsv41::data;
    using dsv41::aux::pointer;
    const auto& mesh = binding.layout;
    auto* post = pointer<int64_t>(mesh.post);
    auto* send = pointer<int64_t>(mesh.send);
    const int rank = post[11];
    const PeerMemory peers{pointer<uint64_t>(send[10]) + 2, rank};
    auto* local = wire(mesh.post, epoch);
    const bool pipeline = post[16] == 1;
    auto* flags = pointer<DraftHc640Tag>(binding.streamed) +
        (pipeline ? 0 : draft_hc_bank(epoch) * kTpWorldSize);
    auto* fault_word = pointer<uint32_t>(fault);

    dsv41::mesh_prenorm::resident::ResidentRms rms{};
    if (mesh.normalize) {
        auto* norm = pointer<int64_t>(mesh.normalize);
        rms = {resident::mesh_data<float>(post, 10), data<bfloat16_t>(norm, 2), data<bfloat16_t>(norm, 4),
            data<dsv41::F>(norm, 5), data<uint8_t>(norm, 6),
            static_cast<uint16_t>(__builtin_cce_ld_dev(data<uint32_t>(norm, 3), 0)),
            *reinterpret_cast<__gm__ float*>(norm + 9)};
    }
    const int worker = 2 * cluster + role - 1;
    const int first = (worker % 4) * 2;
    const bool defer_residual = mesh.normalize != 0;
    const dsv41::mesh_ub::MeshPanel panel{nullptr, nullptr, resident::mesh_data<float>(post, 3),
        resident::mesh_data<float>(post, 8), resident::mesh_data<float>(post, 4),
        resident::mesh_data<float>(post, 5), resident::mesh_data<float>(post, 7),
        pointer<float>(mesh.squares), rms, rank, kTpWorldSize, 0, defer_residual};
    const RowPairWork pair{panel, worker / 4 * 320, worker / 4 * 4, 2, first, kStepRows,
                           first + 2 == kStepRows};
    // Issue local gain + residual MTE2 loads immediately (overlapped with OB/MoE wire release!).
    pair.preload_gain();
    pair.load_residual();

    const bool routed = pipeline && (trace.phase & 1);
    const bool posts_notice = role == 1 && cluster < kTpWorldSize;
    if (routed) {
        wait_flag_dev(PIPE_S, MoeWireReady);
    } else if (pipeline && posts_notice) {
        wait_intra_block(PIPE_S, AttnWireReady);
        dsb(DSB_DDR);
    }
    if (posts_notice) {
        auto* destination = peers.at(&flags[rank], cluster);
        const auto status = __builtin_cce_ld_dev(fault_word, 0) ? epoch | Failed : epoch;
        __builtin_cce_st_dev(status, reinterpret_cast<__gm__ uint32_t*>(&destination->generation_fault), 0);
        dsb(DSB_DDR);
    }

    const auto next_moe = binding.next_moe ?
        reinterpret_cast<__gm__ const DraftMoeBinding*>(binding.next_moe)->grouped_tp8 : uint64_t{0};
    const bool next_attn = binding.next_attention != 0;
    consume_fast(pair, local, peers, flags, fault_word, epoch, worker, mesh.notice,
                 trace, next_moe, next_attn, cluster, role);
}
#endif

__aicore__ inline void retire(int)
{
#if defined(__DAV_CUBE__)
    wait_intra_block(PIPE_S, ConsumerReady);
    dsb(DSB_DDR);
#endif
}

}  // namespace dsv41_k7::draft::hc640
