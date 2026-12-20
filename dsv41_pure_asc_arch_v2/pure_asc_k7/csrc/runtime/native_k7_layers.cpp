#include <pto/pto-inst.hpp>

#ifdef __CCE_AICORE__
#include <dsv41_k7/config.hpp>
#include <dsv41_k7/moe_if.hpp>
#include <dsv41_k7/select_if.hpp>
#include "native_mk1_k7.hpp"
#include "native_hc_mesh_k7.hpp"
#include "target_hc_direct_device.hpp"
#include "target_onehop_device.hpp"
#include "engram_layer_s8.hpp"

#ifdef DSV41_TARGET_ROUTE_C
#include "target_route_c_projection.hpp"
#endif

namespace resident {

using MarkovK7 = dsv41::aux::MarkovPacket<dsv41_k7::kSpecDraftTokens>;
static_assert(sizeof(MarkovK7) == 536);
#ifdef __DAV_VEC__
static_assert(resident_state::dsv41::Spec == dsv41_k7::kSpecDraftTokens);
static_assert(resident_state::dsv41::Verify == dsv41_k7::kStepRows);
#endif

__aicore__ void prepare_k7(uint64_t prepare, uint64_t embed, uint64_t identity, int cluster, int role)
{
    dsv41::aux::cycle_prepare(prepare, embed, identity, cluster, role);
}

__aicore__ void accept_k7(const __gm__ dsv41::aux::AcceptArgs &args, int cluster, int role)
{
    dsv41::aux::run_accept(args, cluster, role);
}

__aicore__ void commit_k7(const __gm__ dsv41::aux::CommitArgs &args, int cluster, int role)
{
    dsv41::aux::commit_cycle(args, cluster, role);
}

__aicore__ void run_markov_k7(const __gm__ MarkovK7 &packet, bool first_ready)
{
#ifdef DSV41_K7_DRAFT_MARKOV_PIPE
    if (first_ready) {
        dsv41::aux::run_markov_pipelined(packet);
        return;
    }
#endif
    dsv41::aux::run_markov(packet, first_ready);
}

}  // namespace resident

namespace dsv41_k7::runtime {

#if defined(DSV41_T8_WAVE2) && defined(__DAV_CUBE__)
__aicore__ __attribute__((noinline)) void prime_after_w2(TargetTrace& trace, int layer, int cluster)
{
    const auto start = trace.begin();
    const auto& next = *reinterpret_cast<__gm__ const resident::TargetLayer*>(trace.prime_mla);
    // W2 MTE1 -> MTE2 has already ordered the final readers. QA/KV
    // activations are queued on the same MTE2 and publish their own
    // MTE2 -> MTE1 flags. No PIPE_ALL on the way out of W2.
    resident::prime_attention_layout<true, true>(next.layer.base.mk1, cluster);
    trace.end(start, kStageT8L1, layer, 1);
    trace.end(start, kStageMlaFrontV7, layer + 1, 0x98);
}
#endif

namespace {
__aicore__ void bind_target_moe_wire_owner(uint64_t leaf, uint64_t post, int cluster, int role)
{
#ifdef __DAV_VEC__
    if (cluster == 0 && role == 1) {
        auto *args = reinterpret_cast<__gm__ int64_t *>(leaf);
        auto *base = dsv41::data<bfloat16_t>(args, 15);
        auto *wire = resident::mesh_wire<kStepRows>(post);
        auto *row = reinterpret_cast<__gm__ uint64_t *>(args + 26);
        __builtin_cce_st_dev(static_cast<uint64_t>((wire - base) / kHiddenSize), row, 0);
    }
#endif
}
}

__aicore__ void bind_target_moe_wire(uint64_t leaf, uint64_t post, int cluster, int role)
{
    bind_target_moe_wire_owner(leaf, post, cluster, role);
    join_dispatch();
}

#ifdef DSV41_TARGET_ROUTE_C
__aicore__ void target_route_c_bind_wire(uint64_t leaf, uint64_t post, int cluster, int role)
{
    bind_target_moe_wire_owner(leaf, post, cluster, role);
}

__aicore__ void target_route_c_preload(uint64_t packet, int layer, int cluster, TargetTrace& trace)
{
#ifdef __DAV_CUBE__
    if (!route_c::shared_owner(cluster) && !route_c::gate_owner(cluster)) return;
    // Back has retired the local OB operands. In H0 the leased owners
    // arrive here only after the final credit for their group has gone out.
    pipe_barrier(PIPE_ALL);
    const auto start = trace.begin();
    const auto& binding = *reinterpret_cast<__gm__ const TargetMoeBinding*>(packet);
    const bool gate = route_c::gate_owner(cluster);
    if (gate) {
        const auto& router = *reinterpret_cast<__gm__ const moe::TargetRouterS8*>(binding.router);
        const int col = (cluster - moe::kSharedProjectionOwners) * route_c::GateColumns;
        route_c::preload_gate(dsv41::data<bfloat16_t>(reinterpret_cast<__gm__ int64_t*>(router.gate), 1), col);
    } else {
        using namespace dsv41;
        const auto& shared = *reinterpret_cast<__gm__ const TargetSharedMoe*>(binding.shared);
        constexpr int groups = moe::kSharedProjectionOwners / 2;
        const bool w1 = cluster < groups;
        const int col = (cluster % groups) * route_c::GateColumns;
        route_c::preload_shared(aux::pointer<F>(w1 ? shared.gate_weight : shared.up_weight),
                                aux::pointer<S>(w1 ? shared.gate_scales : shared.up_scales), col);
    }
    pipe_barrier(PIPE_MTE2);
    trace.end(start, kStageRouteCPreload, layer, gate);
#endif
}

__aicore__ void target_route_c_gate(uint64_t gate, int cluster)
{
#ifdef __DAV_CUBE__
    auto* args = reinterpret_cast<__gm__ int64_t*>(gate);
    route_c::gate(dsv41::data<bfloat16_t>(args, 0), dsv41::data<float>(args, 2),
                  (cluster - moe::kSharedProjectionOwners) * route_c::GateColumns);
#endif
}

__aicore__ void target_route_c_shared(uint64_t packet, int cluster)
{
#ifdef __DAV_CUBE__
    using namespace dsv41;
    const auto& shared = *reinterpret_cast<__gm__ const TargetSharedMoe*>(packet);
    constexpr int groups = moe::kSharedProjectionOwners / 2;
    const int col = (cluster % groups) * route_c::GateColumns;
    const bool w1 = cluster < groups;
    route_c::shared(aux::pointer<F>(shared.input), aux::pointer<S>(shared.input_scales),
                    aux::pointer<bfloat16_t>(w1 ? shared.gate : shared.up) + col);
#endif
}

#endif

__aicore__ void run_target_shared_projection(uint64_t packet, int cluster)
{
#ifdef __DAV_CUBE__
    if (cluster < moe::kSharedProjectionOwners) {
        const auto &p = *reinterpret_cast<__gm__ const TargetSharedMoe *>(packet);
        constexpr int tile = moe::kSharedProjectionTile;
        constexpr int groups = moe::kSharedProjectionOwners / 2;
        using namespace dsv41;
        const bool gate = cluster < groups;
        const int col = (cluster % groups) * tile;
        auto *a = aux::pointer<F>(p.input);
        auto *sa = aux::pointer<S>(p.input_scales);
        auto *b = aux::pointer<F>(gate ? p.gate_weight : p.up_weight);
        auto *sb = aux::pointer<S>(gate ? p.gate_scales : p.up_scales);
        auto *output = aux::pointer<bfloat16_t>(gate ? p.gate : p.up);
        project_fp8<tile>(a, sa, b, sb, output + col, kHiddenSize, kTp8ExpertInter, col, 320, 0, kHiddenSize);
    }
#endif
}

__aicore__ void run_target_shared_activation(uint64_t packet, int cluster)
{
#ifdef __DAV_VEC__
#ifdef DSV41_TARGET_HC_ASYNC
    static_assert(!route_c::activation_owner(7) && route_c::activation_owner(8) &&
                  route_c::activation_owner(12) && !route_c::activation_owner(13));
    if (route_c::activation_owner(cluster)) {
        const auto &p = *reinterpret_cast<__gm__ const TargetSharedMoe *>(packet);
        mk2_target_shared_activation::mk2_target_shared_activate_entry(dsv41::aux::pointer<int64_t>(p.activate));
    }
#else
    if (cluster >= 6 && cluster < 11) {
        const auto &p = *reinterpret_cast<__gm__ const TargetSharedMoe *>(packet);
        mk2_shared_activation::mk2_shared_activate_entry(dsv41::aux::pointer<int64_t>(p.activate));
    }
#endif
#endif
}

__aicore__ void run_target_shared(uint64_t packet, int cluster, int role)
{
    run_target_shared_projection(packet, cluster);
    join_dispatch();
    if (role == 1) run_target_shared_activation(packet, cluster);
    join_dispatch();
}

__aicore__ uint32_t target_prepare(const __gm__ TargetInputs &input, const __gm__ LayerDesc *layers,
                                   int cluster, int role)
{
#ifdef __DAV_VEC__
    auto *epochs = reinterpret_cast<__gm__ uint32_t *>(input.epoch_source);
    auto *snap = reinterpret_cast<__gm__ uint32_t *>(input.epoch_snapshot);
    if (cluster == 0 && role == 1) {
        const auto notice = static_cast<uint32_t>(__builtin_cce_ld_dev(
            reinterpret_cast<__gm__ uint32_t *>(input.hc_notice), 0));
        const auto epoch = notice / resident::hc_overlap::CreditsPerEpoch + 1;
        __builtin_cce_st_dev(epoch, reinterpret_cast<__gm__ uint32_t *>(input.hc_epoch), 0);
    }
    if (role == 2 && cluster < 7) {
        const int offset = cluster * 16;
        const auto value = static_cast<uint32_t>(__builtin_cce_ld_dev(epochs + offset, 0));
        __builtin_cce_st_dev(value, snap + offset, 0);
    }
    if (role == 2 && cluster < 8) {
#ifdef DSPARK_RESIDENT_TP8_EMBED
        auto *stage = reinterpret_cast<__gm__ select::SourceStage *>(layers[kSourceLayers[cluster]].source_pkt);
        auto *layer = reinterpret_cast<__gm__ resident::TargetLayer *>(stage->publication);
        auto *source = reinterpret_cast<__gm__ dsv41::aux::SourceArgs *>(layer->source);
#else
        auto *source = reinterpret_cast<__gm__ dsv41::aux::SourceArgs *>(layers[kSourceLayers[cluster]].source_pkt);
#endif
        if (source) {
            const auto next = static_cast<uint32_t>(__builtin_cce_ld_dev(epochs + 16, 0)) + cluster;
            source->fine.epoch = source->coarse.epoch = next;
            dcci(&source->fine, SINGLE_CACHE_LINE);
            dcci(&source->coarse.epoch, SINGLE_CACHE_LINE);
        }
    }
#endif
    // Device preparation is a real K7 path that writes active rows, RoPE,
    // cache slots and global Engram IDs before entering the 40-layer loop.
    resident::prepare_k7(input.prepare, input.embedding, input.identity, cluster, role);
    join_dispatch();
#ifdef DSPARK_RESIDENT_TP8_EMBED
#ifdef __DAV_VEC__
    if (role == 2 && cluster < 8) {
        auto *stage = reinterpret_cast<__gm__ select::SourceStage *>(layers[kSourceLayers[cluster]].source_pkt);
        if (stage->lightning) {
            auto *index = reinterpret_cast<__gm__ indexer::Packet *>(stage->lightning);
            auto *prepare = reinterpret_cast<__gm__ int64_t *>(input.prepare);
            auto *request = dsv41::phase2_data<uint32_t>(prepare, 8);
            const auto position = static_cast<uint32_t>(__builtin_cce_ld_dev(request, 0));
            __builtin_cce_st_dev(position, &index->anchor, 0);
        }
    }
#endif
    join_dispatch();
#endif
    return static_cast<uint32_t>(__builtin_cce_ld_dev(
        reinterpret_cast<__gm__ uint32_t *>(input.active_rows), 0));
}

}  // namespace dsv41_k7::runtime
#endif
