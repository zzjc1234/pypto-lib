#include <pto/pto-inst.hpp>

#include <dsv41_k7/engram_if.hpp>
#include <dsv41_k7/moe_if.hpp>
#include "target_stage_bindings.hpp"
#include "target_dispatch.hpp"

#ifndef DSPARK_DISPATCH_SYMBOL
#error "Supply a distinct native dispatch symbol for each profile mode"
#endif
#ifndef DSPARK_LAUNCH_SYMBOL
#error "Supply a distinct host launcher symbol for each profile mode"
#endif

#ifdef __CCE_AICORE__
namespace dsv41_k7::runtime {
namespace {
struct NativeStages {
    const __gm__ EnginePacket &engine;
    const __gm__ TargetInputs &input;

    __aicore__ uint32_t prepare(uint32_t, int cluster, int role) const {
        const auto *layers = reinterpret_cast<__gm__ const LayerDesc *>(engine.layers_addr);
        return target_prepare(input, layers, cluster, role);
    }

    __aicore__ void engram(const __gm__ LayerDesc &desc, int, uint32_t, int cluster, int role) const {
        dsv41_k7::engram::run_layer(*reinterpret_cast<__gm__ const dsv41_k7::engram::LayerPacket *>(desc.engram_pkt),
                                    cluster, role);
    }

    __aicore__ void attention_hc(const __gm__ LayerDesc &desc, int layer, int cluster, int role, TargetTrace &) const {
        target_hc_attention(desc.attn_hc_pkt, layer, cluster, role);
    }

    __aicore__ void attention(const __gm__ LayerDesc &desc, int layer, int cluster, int role,
                              TargetTrace &trace, bool) const {
        target_attention(desc.attn_pkt, input, layer, cluster, role, trace);
    }

    __aicore__ uint32_t mesh0(const __gm__ LayerDesc &desc, int layer, int cluster, int role, TargetTrace &) const {
        return target_mesh0(desc.h0_comm_pkt, engine.comm_transport, layer, cluster, role);
    }

    __aicore__ void ffn_hc(const __gm__ LayerDesc &desc, int layer, int cluster, int role, TargetTrace &) const {
        target_hc_ffn(desc.ffn_hc_pkt, layer, cluster, role);
    }

    __aicore__ uint32_t moe(const __gm__ LayerDesc &desc, int, int cluster, int role, TargetTrace &) const {
        return dsv41_k7::moe::run_mk2_tp8_s8(desc.moe_pkt, cluster, role);
    }

    __aicore__ uint32_t mesh1(const __gm__ LayerDesc &desc, int layer, int cluster, int role, TargetTrace &) const {
        return target_mesh1(desc.h1_comm_pkt, engine.comm_transport, layer, cluster, role);
    }

    __aicore__ void tail(__gm__ StepReceipt &receipt, uint32_t step, int cluster, int role,
                         TargetTrace &trace) const {
        target_tail(engine.draft_addr, engine.lm_head_addr, receipt, step, cluster, role, trace);
    }
};
}
}
#endif

extern "C" __global__ AICORE void DSPARK_DISPATCH_SYMBOL(__gm__ const dsv41_k7::EnginePacket *engine,
                                                        __gm__ const dsv41_k7::EngineRun *run,
                                                        __gm__ const dsv41_k7::runtime::TargetInputs *input)
{
#ifdef __CCE_AICORE__
#ifdef __DAV_VEC__
    const int role = 1 + get_subblockid();
#else
    const int role = 0;
#endif
    const dsv41_k7::runtime::NativeStages stages{*engine, *input};
    dsv41_k7::runtime::run_target_dispatch(*engine, *run, get_block_idx(), role, stages);
#endif
}

extern "C" void DSPARK_LAUNCH_SYMBOL(const dsv41_k7::EnginePacket *engine, const dsv41_k7::EngineRun *run,
                                      const dsv41_k7::runtime::TargetInputs *input, void *stream)
{
    DSPARK_DISPATCH_SYMBOL<<<dsv41_k7::kNumClusters, nullptr, stream>>>(engine, run, input);
}
