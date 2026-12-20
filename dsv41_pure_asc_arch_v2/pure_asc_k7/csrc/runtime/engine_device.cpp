#include <pto/pto-inst.hpp>

#define DSV41_ACL_BATCH_TIMING
#include "target_dispatch.hpp"
#include "target_stage_bindings.hpp"

#include <dsv41_k7/attn_if.hpp>
#include <dsv41_k7/comm_if.hpp>
#include <dsv41_k7/engram_if.hpp>
#include <dsv41_k7/moe_if.hpp>
#include <dsv41_k7/target_diag.hpp>
#include "comm/comm_device.hpp"

#ifdef __CCE_AICORE__
namespace resident {
__aicore__ void prepare_k7(uint64_t prepare, uint64_t embed, uint64_t identity, int cluster, int role);
}

namespace dsv41_k7::runtime {
__aicore__ void run_source_k7(uint64_t source, int layer, int cluster, int role, TargetTrace& trace);

// Warmup capture uses a disjoint output ring and only the AIV roles. Its
// rendezvous are skipped for the measured Mode B dispatch.
#if DSV41_PROFILE_MODE == 1
__aicore__ __attribute__((noinline)) void snapshot_target(
    uint64_t address, int layer, int first, int limit, int cluster, int role, uint64_t ring_wire = 0)
{
    join_dispatch();
#ifdef __DAV_VEC__
    constexpr uint32_t words = 1024;
    constexpr uint32_t bytes = words * sizeof(uint32_t);
    static_assert(kTargetDiagWireBytes % bytes == 0 && kTargetDiagResidualBytes % bytes == 0);
    const auto &packet = *reinterpret_cast<__gm__ const TargetDiagPacket *>(address);
    const uint32_t lane = cluster * kAivPerCluster + role - 1;
    if (lane == 0 && layer == 0 && first == kDiagAttentionResidual) {
        auto *query = reinterpret_cast<__gm__ uint32_t *>(packet.raw_query);
        auto *kv = reinterpret_cast<__gm__ uint32_t *>(packet.raw_kv);
        auto *values = reinterpret_cast<__gm__ uint32_t *>(packet.output + kTargetDiagTensorBytes);
        static_assert(kTargetDiagQueryColumn % 2 == 0 && kTargetDiagKvColumn % 2 == 1);
        __builtin_cce_st_dev(__builtin_cce_ld_dev(query + kTargetDiagQueryColumn / 2, 0) & 0xffffu, values, 0);
        __builtin_cce_st_dev(__builtin_cce_ld_dev(kv + kTargetDiagKvColumn / 2, 0) >> 16, values + 1, 0);
    }
    uint64_t offset = uint64_t{static_cast<uint32_t>(layer)} * kTargetDiagLayerBytes;
    for (int field = 0; field < limit; ++field) {
        // These byte widths also appear in the host's parsed layout.
        const auto size = (field == kDiagAttentionResidual || field == kDiagH0Residual || field == kDiagH1Residual)
            ? kTargetDiagResidualBytes : kTargetDiagWireBytes;
        if (field >= first && packet.layers[layer].address[field]) {
            using namespace pto;
            using Shape = pto::Shape<1, 1, 1, 1, words>;
            using Stride = pto::Stride<words, words, words, words, 1>;
            using Gm = GlobalTensor<uint32_t, Shape, Stride>;
            Tile<TileType::Vec, uint32_t, 1, words> tile;
            TASSIGN(tile, 0);
            const auto field_address = ring_wire && (field == kDiagH0Wire || field == kDiagH1Wire)
                ? ring_wire : packet.layers[layer].address[field];
            auto *source = reinterpret_cast<__gm__ uint32_t *>(field_address);
            auto *output = reinterpret_cast<__gm__ uint32_t *>(packet.output + offset);
            for (uint32_t part = lane; part < size / bytes; part += kNumClusters * kAivPerCluster) {
                Gm src(source + part * words), dst(output + part * words);
                TLOAD(tile, src);
                set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
                TSTORE(dst, tile);
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            }
        }
        offset += size;
    }
#endif
    join_dispatch();
}
#endif

struct DeviceStages {
    const __gm__ EnginePacket& engine;
    const __gm__ TargetInputs& inputs;

    __aicore__ void capture(uint64_t address, int layer, int edge, int cluster, int role) const
    {
#if DSV41_PROFILE_MODE == 1
        uint64_t ring_wire = 0;
#ifdef DSV41_TARGET_HC80
        if (hc_onehop() && (edge == 0 || edge == 2)) {
            const auto* layers = reinterpret_cast<__gm__ const LayerDesc*>(engine.layers_addr);
            const auto boundary = edge == 0 ? layers[layer].h0_comm_pkt : layers[layer].h1_comm_pkt;
            const auto& packet = *reinterpret_cast<__gm__ const TargetOneHop*>(boundary);
            const auto base = static_cast<uint32_t>(
                __builtin_cce_ld_dev(reinterpret_cast<__gm__ uint32_t*>(packet.epoch_snapshot), 0));
            ring_wire = target_hc80_wire(packet.ring[packet.rank], base, layer, edge == 2);
        }
#endif
        if (edge == 0) snapshot_target(address, layer, kDiagAttentionResidual, kDiagH0Residual, cluster, role, ring_wire);
        if (edge == 1) snapshot_target(address, layer, kDiagH0Residual, kDiagH1Wire, cluster, role);
        if (edge == 2) snapshot_target(address, layer, kDiagH1Wire, kDiagH1Residual, cluster, role, ring_wire);
        if (edge == 3) snapshot_target(address, layer, kDiagH1Residual, kTargetDiagFields, cluster, role);
#endif
    }

    __aicore__ bool hc_onehop() const
    {
#ifdef DSV41_T8_LAYOUT
        return true; // validate_engine checks the carrier once at entry.
#else
        return engine.comm_transport == static_cast<uint32_t>(CommTransport::kHccsOneHop);
#endif
    }

    __aicore__ bool hc_direct() const
    {
        return engine.comm_transport == static_cast<uint32_t>(CommTransport::kHccsHc640Direct);
    }

    __aicore__ uint32_t prepare(uint32_t, int cluster, int role) const
    {
        const auto *layers = reinterpret_cast<__gm__ const LayerDesc *>(engine.layers_addr);
        return target_prepare(inputs, layers, cluster, role);
    }

#ifdef DSV41_T8_LAYOUT
    __attribute__((noinline, section(".text.unlikely.t8_engram")))
#endif
    __aicore__ void engram(const __gm__ LayerDesc& layer, int, uint32_t, int cluster, int role) const
    {
        const auto& packet = *reinterpret_cast<__gm__ const dsv41_k7::engram::LayerPacket*>(layer.engram_pkt);
        if (hc_onehop() || hc_direct()) dsv41_k7::engram::finish_layer(packet);
        else dsv41_k7::engram::run_layer(packet, cluster, role);
    }

    __aicore__ void attention_hc(const __gm__ LayerDesc& layer, int lid, int cluster, int role, TargetTrace &trace) const
    {
        if (hc_onehop()) {
#ifdef DSV41_T8_WAVE2
            if (h1_primes_target_layer(lid)) return;
#endif
            target_onehop_attention(layer.attn_hc_pkt, layer.h0_comm_pkt, lid, cluster, role, trace);
            return;
        }
        if (hc_direct()) {
            target_hc_direct_attention(layer.attn_hc_pkt, cluster, role);
            return;
        }
        if (engine.comm_transport == static_cast<uint32_t>(CommTransport::kHccsRingPull)) {
            target_hc_attention(layer.attn_hc_pkt, 0, cluster, role);
            return;
        }
        comm::run_hc_stage(layer.attn_hc_pkt, cluster, role);
    }

    __aicore__ void attention(const __gm__ LayerDesc& layer, int lid, int cluster, int role, TargetTrace& trace,
                              bool preceding_h1_ok) const
    {
        if (hc_onehop()) {
            const auto& h0 = *reinterpret_cast<__gm__ const TargetOneHop *>(layer.h0_comm_pkt);
            const auto& hc = *reinterpret_cast<__gm__ const TargetOneHopAttention *>(layer.attn_hc_pkt);
#ifdef DSV41_T8_SLOTS
            constexpr bool prime_owner = true;
#else
            const bool prime_owner = cluster >= kTpWorldSize;
#endif
            target_attention(layer.attn_pkt, inputs, lid, cluster, role, trace, h0.producer_ready,
                             preceding_h1_ok && h1_primes_target_layer(lid) && prime_owner,
                             0, layer.h0_comm_pkt, hc.fresh);
            return;
        }
        if (hc_direct()) {
            const auto &h0 = *reinterpret_cast<__gm__ const TargetHcBoundary *>(layer.h0_comm_pkt);
            const auto &packet = *reinterpret_cast<__gm__ const comm::FusedHc640Packet *>(h0.fused);
            const auto* layers = reinterpret_cast<__gm__ const LayerDesc *>(engine.layers_addr);
            const uint64_t prior = lid ? layers[lid - 1].h1_comm_pkt : 0;
            target_attention(layer.attn_pkt, inputs, lid, cluster, role, trace, packet.producer_ready,
                             preceding_h1_ok && h1_primes_target_layer(lid) && cluster < comm::kHcProjectionAic,
                             prior);
            return;
        }
        if (engine.comm_transport == static_cast<uint32_t>(CommTransport::kHccsRingPull)) {
            target_attention(layer.attn_pkt, inputs, lid, cluster, role, trace);
            return;
        }
        const auto back = run_target_mla_front(layer.attn_pkt, lid, cluster, role);
        if (layer.source_pkt) run_source_k7(layer.source_pkt, lid, cluster, role, trace);
        attn::run_mk1_mla_s8(back, cluster, role);
    }

    __aicore__ uint32_t mesh0(const __gm__ LayerDesc& layer, int lid, int cluster, int role, TargetTrace& trace) const
    {
        if (hc_onehop()) {
#ifdef DSV41_TARGET_ROUTE_C
            return target_onehop(layer.h0_comm_pkt, lid, false, cluster, role, trace, 0,
                                 layer.moe_pkt, layer.h1_comm_pkt);
#else
            return target_onehop(layer.h0_comm_pkt, lid, false, cluster, role, trace);
#endif
        }
        if (hc_direct()) {
            const auto* layers = reinterpret_cast<__gm__ const LayerDesc *>(engine.layers_addr);
            const uint64_t prior = lid ? layers[lid - 1].h1_comm_pkt : 0;
            return target_hc_direct(layer.h0_comm_pkt, lid, false, cluster, role, trace, 0, prior);
        }
        if (engine.comm_transport == static_cast<uint32_t>(CommTransport::kHccsRingPull))
            return target_mesh0(layer.h0_comm_pkt, engine.comm_transport, lid, cluster, role);
        return comm::run_mesh_stage(layer.h0_comm_pkt, cluster, role, engine.comm_transport);
    }

    __aicore__ void ffn_hc(const __gm__ LayerDesc& layer, int lid, int cluster, int role, TargetTrace &trace) const
    {
        if (hc_onehop() || hc_direct()) return;
        if (engine.comm_transport == static_cast<uint32_t>(CommTransport::kHccsRingPull)) {
            target_hc_ffn(layer.ffn_hc_pkt, lid, cluster, role);
            return;
        }
        comm::run_hc_stage(layer.ffn_hc_pkt, cluster, role);
    }

    __aicore__ uint32_t moe(const __gm__ LayerDesc& layer, int lid, int cluster, int role, TargetTrace &trace) const
    {
        const auto* layers = reinterpret_cast<__gm__ const LayerDesc *>(engine.layers_addr);
        const uint64_t next_engram = lid + 1 < kTargetLayers ? layers[lid + 1].engram_pkt : 0;
        if (hc_onehop()) {
            const auto& h1 = *reinterpret_cast<__gm__ const TargetOneHop *>(layer.h1_comm_pkt);
#ifdef DSV41_T8_LAYOUT
            const auto epoch = trace.hc_base;
#ifdef __DAV_CUBE__
            trace.prime_mla = h1_primes_target_layer(lid+1) ? layers[lid+1].attn_pkt : 0;
#endif
#else
            const auto epoch = static_cast<uint32_t>(__builtin_cce_ld_dev(
                reinterpret_cast<__gm__ uint32_t *>(h1.epoch_snapshot), 0));
#endif
            return run_target_moe_bound(layer.moe_pkt, cluster, role, trace, h1.producer_ready,
                                         target_hc_generation(epoch, lid, true), 0, lid, layer.h1_comm_pkt, next_engram);
        }
        if (hc_direct()) {
            const auto &h1 = *reinterpret_cast<__gm__ const TargetHcBoundary *>(layer.h1_comm_pkt);
            const auto &packet = *reinterpret_cast<__gm__ const comm::FusedHc640Packet *>(h1.fused);
            const auto base_epoch = static_cast<uint32_t>(__builtin_cce_ld_dev(
                reinterpret_cast<__gm__ uint32_t *>(h1.epoch_snapshot), 0));
            return run_target_moe_bound(layer.moe_pkt, cluster, role, trace, packet.producer_ready,
                                         target_hc_generation(base_epoch, lid, true), layer.h0_comm_pkt, lid, 0, next_engram);
        }
        return run_target_moe_bound(layer.moe_pkt, cluster, role, trace);
    }

    __aicore__ uint32_t mesh1(const __gm__ LayerDesc& layer, int lid, int cluster, int role, TargetTrace& trace) const
    {
        const auto* layers = reinterpret_cast<__gm__ const LayerDesc *>(engine.layers_addr);
        const int next = lid + 1;
#if defined(__DAV_CUBE__)
        if ((hc_onehop() || hc_direct()) && next < kTargetLayers && layers[next].engram_pkt) {
            // MoE has retired, and Engram layers never prime Q-A/KV here.
            const auto start = trace.begin();
            engram::prepare_layer_projection(*reinterpret_cast<__gm__ const engram::LayerPacket *>(layers[next].engram_pkt));
            trace.end(start, kStageEngramProjectAhead, next);
        }
#endif
        if (hc_onehop()) {
#ifdef DSV41_T8_WAVE2
            const uint64_t prime = 0; // issued from W2 on the same MTE2 queue
#else
            const uint64_t prime = h1_primes_target_layer(next) ? layers[next].attn_pkt : 0;
#endif
            const uint64_t tail = next == kTargetLayers ? engine.draft_addr : 0;
            return target_onehop(layer.h1_comm_pkt, lid, true, cluster, role, trace, prime, 0, 0, tail);
        }
        if (hc_direct()) {
            const uint64_t next_attention = h1_primes_target_layer(next) ? layers[next].attn_pkt : 0;
            return target_hc_direct(layer.h1_comm_pkt, lid, true, cluster, role, trace, next_attention, layer.h0_comm_pkt);
        }
        if (engine.comm_transport == static_cast<uint32_t>(CommTransport::kHccsRingPull))
            return target_mesh1(layer.h1_comm_pkt, engine.comm_transport, lid, cluster, role);
        return comm::run_mesh_stage(layer.h1_comm_pkt, cluster, role, engine.comm_transport);
    }

    __aicore__ void tail(__gm__ StepReceipt& receipt, uint32_t step, int cluster, int role, TargetTrace& trace) const
    {
#ifdef DSV41_TARGET_HC80
        target_tail(engine.draft_addr, engine.lm_head_addr, receipt, step, cluster, role, trace, hc_onehop());
#else
        target_tail(engine.draft_addr, engine.lm_head_addr, receipt, step, cluster, role, trace);
#endif
    }
};
}  // namespace dsv41_k7::runtime
#endif

extern "C" __global__ AICORE void DsparkK7Persistent(const __gm__ dsv41_k7::EnginePacket* engine,
                                                     const __gm__ dsv41_k7::EngineRun* run,
                                                     const __gm__ dsv41_k7::runtime::TargetInputs* inputs)
{
#ifdef __CCE_AICORE__
#ifdef __DAV_VEC__
    const int role = 1 + get_subblockid();
#else
    const int role = 0;
#endif
#ifdef DSV41_T8_LAYOUT
    // CANN's instruction preload TLV (type, payload bytes, enabled, reserved).
    static const uint16_t preload_meta[4] __attribute__((used, section(".ascend.meta"))) = {7, 4, 1, 0};
#endif
    const dsv41_k7::runtime::DeviceStages stages{*engine, *inputs};
    dsv41_k7::runtime::run_target_dispatch(*engine, *run, get_block_idx(), role, stages);
#endif
}

extern "C" int DSV41_LAUNCH(const dsv41_k7::EnginePacket* packet, const dsv41_k7::EngineRun* run,
                            const dsv41_k7::runtime::TargetInputs* input, void* stream)
{
    if (!packet || !run || !input || !stream) return -1;
    DsparkK7Persistent<<<dsv41_k7::kNumClusters, nullptr, stream>>>(packet, run, input);
    return 0;
}
