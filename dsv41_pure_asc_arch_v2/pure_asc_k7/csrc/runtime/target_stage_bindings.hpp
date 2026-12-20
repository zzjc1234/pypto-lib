#pragma once
#include <cstddef>
#include <dsv41_k7/engine_run.hpp>
#include <dsv41_k7/comm_if.hpp>

namespace dsv41_k7::runtime {

#ifdef __CCE_AICORE__
__aicore__
#endif
inline constexpr uint32_t target_hc_generation(uint32_t target_epoch, uint32_t layer, bool ffn)
{
    return 2 * (target_epoch - 1 + layer) + 1 + static_cast<uint32_t>(ffn);
}

#ifdef __CCE_AICORE__
__aicore__
#endif
inline bool h1_primes_target_layer(int layer)
{
    return layer > 0 && layer < kTargetLayers && layer != kEngramLayers[0] && layer != kEngramLayers[1];
}

struct alignas(64) TargetInputs {
    uint64_t prepare;
    uint64_t embedding;
    uint64_t identity;
    uint64_t active_rows;
    uint64_t hc_notice;
    uint64_t hc_epoch;
    uint64_t epoch_source;
    uint64_t epoch_snapshot;
};
static_assert(sizeof(TargetInputs) == 64);

struct TargetHcPrep {
    uint64_t collapse;
    uint64_t attention_hc;
};

struct TargetFfnHc {
    uint64_t projection;
    uint64_t notice;
    uint64_t hc_epoch;
};

struct alignas(64) TargetMesh {
    uint64_t send;
    uint64_t post;
    uint64_t normalize;
    uint64_t notice;
    uint64_t hc_epoch;
    uint64_t squares;
    uint64_t tap;
};
static_assert(sizeof(TargetMesh) == 64);

struct alignas(64) TargetHcBoundary {
    uint64_t fused;
    uint64_t epoch_snapshot;
    uint64_t coeff;
    uint64_t precision_input;
    uint64_t precision_output;
    uint64_t normalize;
    uint64_t tap;
    uint64_t precision_stats;
};

inline constexpr int kOneHopBanks = 4;
inline constexpr int kOneHopRowPairs = kStepRows / 2;
inline constexpr int kOneHopConsumersPerGroup = kNumClusters * kAivPerCluster / kTpWorldSize;
static_assert(2 * kTargetLayers % kOneHopBanks == 0);

#ifdef __CCE_AICORE__
__aicore__
#endif
inline constexpr int target_onehop_bank(uint32_t epoch)
{
    return epoch % kOneHopBanks;
}

// Each bank owns an 80 KiB producer tile. Only ready and last-reader
// receipts are pushed; the 64 AIV consumers pull directly into their UB.
struct alignas(128) TargetOneHopWindow {
    uint16_t wire[kStepRows][kHiddenSize];
    comm::WireTag ready[kTpWorldSize][kTpWorldSize];
    comm::WireTag credits[kTpWorldSize][kTpWorldSize];
    comm::WireTag group_ready[kTpWorldSize];
    comm::WireTag read_done[kNumClusters * kAivPerCluster];
    comm::WireTag projection_ready;
    comm::WireTag coeff_ready[kStepRows];
    comm::WireTag failure;
};

#ifdef DSV41_TARGET_HC80
inline constexpr uint32_t kHc80Hops = 2 * kTargetLayers;
inline constexpr std::size_t kHc80WireBytes = std::size_t{kStepRows} * kHiddenSize * sizeof(uint16_t);
struct alignas(128) TargetHc80Tag { uint64_t seq; };
struct alignas(128) TargetHc80Ring {
    TargetHc80Tag ready, done, fault;
    uint16_t wire[2][kHc80Hops][kStepRows][kHiddenSize];
};

#ifdef __CCE_AICORE__
#define DSV41_HC80_INLINE __aicore__ inline
#else
#define DSV41_HC80_INLINE inline
#endif
DSV41_HC80_INLINE constexpr uint32_t target_hc80_step(uint32_t base)
{
    // The Target epoch starts at one and commit advances it by 40.
    return (base - 1) / kTargetLayers;
}
DSV41_HC80_INLINE constexpr uint64_t target_hc80_seq(uint32_t base, uint32_t layer, bool ffn)
{
    return ((uint64_t{target_hc80_step(base)} + 1) << 8) | (2 * layer + uint32_t{ffn});
}
DSV41_HC80_INLINE constexpr uint64_t target_hc80_wire(uint64_t ring, uint32_t base, uint32_t layer, bool ffn)
{
    const auto slot = (target_hc80_step(base) & 1u) * kHc80Hops + 2 * layer + uint32_t{ffn};
    return ring + offsetof(TargetHc80Ring, wire) + slot * kHc80WireBytes;
}
#undef DSV41_HC80_INLINE
#endif

#ifdef DSV41_T8_WAVE2
// Bound once using the same storage as the Tensor descriptors. Active
// rows are the only mutable field. Both normalizers use eps=1e-20.
struct PackedRms {
    uint64_t squares, gain, active, norm, payload, scales;
};
#endif

struct alignas(64) TargetOneHop {
    uint64_t peers[kTpWorldSize];
#ifdef DSV41_TARGET_HC80
    uint64_t ring[kTpWorldSize];
#endif
    uint64_t producer_ready;
    uint64_t epoch_snapshot;
    uint64_t residual;
    uint64_t output;
    uint64_t pre;
    uint64_t post;
    uint64_t mix;
    uint64_t normalize;
    uint64_t tap;
    uint64_t coeff;
    uint64_t next_squares;
#ifdef DSV41_TARGET_HC_ASYNC
    uint64_t carry_z;
#ifdef DSV41_T8_WAVE2
    PackedRms rms;
#endif
#endif
    uint32_t rank;
};

struct alignas(64) TargetOneHopAttention {
    uint64_t collapse;
    uint64_t coeff;
    bool fresh;
#ifdef DSV41_TARGET_HC_ASYNC
    uint64_t carry_front;
#endif
};

struct alignas(64) TargetHcAttention {
    uint64_t collapse;
    uint64_t fresh_projection;
    uint64_t full_residual;
    uint64_t shard_residual;
    uint32_t rank;
};


struct alignas(64) DraftCollectiveBinding {
    TargetMesh layout;
    uint64_t streamed;
    uint64_t next_attention;
    uint64_t next_moe{};
    uint32_t next_attention_packed{};
};

// The resident Front produces Q and publishes provisional KV before the
// Track 3 MLA gather/attend/out-projection stages consume those tensors.
struct TargetMlaBinding {
    uint64_t front;
    uint64_t back;
    uint64_t active_rows;
    uint64_t epoch_base;
};
static_assert(sizeof(TargetMlaBinding) == 32);

struct TargetMoeBinding {
    uint64_t router;
    uint64_t leaf;
    uint64_t active_rows;
    uint64_t shared;
    uint64_t wire_post;
};
static_assert(sizeof(TargetMoeBinding) == 40);

struct TargetSharedMoe {
    uint64_t input;
    uint64_t input_scales;
    uint64_t gate_weight;
    uint64_t gate_scales;
    uint64_t up_weight;
    uint64_t up_scales;
    uint64_t gate;
    uint64_t up;
    uint64_t activate;
};


#ifdef __CCE_AICORE__
class TargetTrace;
__aicore__ inline void publish_target_tile(uint64_t address, int stripe, uint32_t epoch)
{
#ifdef DSV41_TARGET_HC80
    (void)address; (void)stripe; (void)epoch;
#else
    auto& tile = reinterpret_cast<__gm__ comm::HcProducerStripe *>(address)[stripe];
#if DSV41_PROFILE_MODE == 1
    __builtin_cce_st_dev(get_sys_cnt(), &tile.ready_tick, 0);
    dsb(DSB_DDR);
#endif
    __builtin_cce_st_dev(epoch, &tile.ready.epoch, 0);
    dsb(DSB_DDR);
#endif
}

__aicore__ uint64_t run_target_mla_front(uint64_t packet, int layer, int cluster, int role);
__aicore__ uint32_t run_target_moe_bound(uint64_t packet, int cluster, int role, TargetTrace &trace,
                                       uint64_t producer_ready = 0, uint32_t producer_epoch = 0,
                                       uint64_t hc_boundary = 0, int layer = 0, uint64_t onehop = 0,
                                       uint64_t next_engram = 0);
#ifdef DSV41_TARGET_ROUTE_C
__aicore__ void target_route_c_preload(uint64_t packet, int layer, int cluster, TargetTrace& trace);
__aicore__ void target_route_c_gate(uint64_t gate, int cluster);
__aicore__ void target_route_c_shared(uint64_t shared, int cluster);
__aicore__ void target_route_c_coeff(uint64_t boundary, int layer, TargetTrace& trace);
__aicore__ void target_route_c_bind_wire(uint64_t leaf, uint64_t post, int cluster, int role);
#endif
__aicore__ void run_target_shared(uint64_t packet, int cluster, int role);
__aicore__ void run_target_shared_projection(uint64_t packet, int cluster);
__aicore__ void run_target_shared_activation(uint64_t packet, int cluster);
__aicore__ void bind_target_moe_wire(uint64_t leaf, uint64_t post, int cluster, int role);
__aicore__ uint32_t target_prepare(const __gm__ TargetInputs &input, const __gm__ LayerDesc *layers,
                                   int cluster, int role);

// Target stage adapter interface at the persistent runtime boundary.
__aicore__ void target_hc_attention(uint64_t packet, int layer, int cluster, int role);
__aicore__ void target_attention(uint64_t packet, const __gm__ TargetInputs &input, int layer,
                                int cluster, int role, TargetTrace &trace, uint64_t producer_ready = 0,
                                bool qkv_weights_ready = false, uint64_t prior_hc = 0, uint64_t onehop = 0, bool fresh = false);
__aicore__ uint32_t target_mesh0(uint64_t packet, uint32_t transport, int layer, int cluster, int role);
__aicore__ void target_hc_ffn(uint64_t packet, int layer, int cluster, int role);
__aicore__ uint32_t target_mesh1(uint64_t packet, uint32_t transport, int layer, int cluster, int role);
__aicore__ void target_onehop_attention(uint64_t packet, uint64_t boundary, int layer,
                                        int cluster, int role, TargetTrace& trace);
__aicore__ void target_onehop_reserve(uint64_t boundary, uint32_t epoch, int layer, bool ffn,
                                      int cluster, TargetTrace& trace);
__aicore__ void target_onehop_project(uint64_t boundary, int layer, bool ffn, TargetTrace& trace);
__aicore__ void target_onehop_projection_ready(uint64_t boundary, uint32_t epoch, int cluster);
__aicore__ void target_onehop_coeff(uint64_t boundary, uint32_t epoch, int layer, bool ffn,
                                    int cluster, int role, TargetTrace& trace, bool hardware_ready = false);
__aicore__ bool target_onehop_failed(uint64_t boundary, uint32_t epoch);
#ifdef DSV41_TARGET_HC_ASYNC
__aicore__ void target_onehop_fail(uint64_t boundary, uint32_t epoch);
#endif
__aicore__ uint32_t target_onehop(uint64_t packet, int layer, bool ffn, int cluster, int role,
                                  TargetTrace &trace, uint64_t next_attention = 0, uint64_t h0_moe = 0,
                                  uint64_t reserve_h1 = 0, uint64_t draft_tail = 0);
__aicore__ void target_hc_direct_attention(uint64_t packet, int cluster, int role);
__aicore__ void target_hc_next_coeff(uint64_t boundary, int layer, bool ffn, int cluster, int role, TargetTrace &trace,
                                     bool transfer_sidecar);
__aicore__ uint32_t target_hc_direct(uint64_t packet, int layer, bool ffn, int cluster, int role, TargetTrace &trace,
                                    uint64_t next_attention = 0, uint64_t prior_boundary = 0);

// Track 3 owns the tail and publishes the committed acceptance state.
__aicore__ void target_tail(uint64_t draft, uint64_t lm_head, __gm__ StepReceipt &receipt,
                           uint32_t step, int cluster, int role, TargetTrace &trace,
                           bool hc80_overlap = false);
__aicore__ bool draft_hc80_overlap(uint64_t draft);
__aicore__ void draft_target_norm_ahead(uint64_t draft, int cluster, int role, TargetTrace& trace);
#endif

}  // namespace dsv41_k7::runtime
