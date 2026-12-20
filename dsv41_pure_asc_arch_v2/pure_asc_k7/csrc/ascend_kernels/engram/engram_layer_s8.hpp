#pragma once

#include "engram_device_s8.hpp"
#include "kernels/mk_aux_engram_resident.hpp"
#include <dsv41_k7/comm_if.hpp>

namespace dsv41_k7::engram {

__aicore__ void prepare_layer_lookup(const __gm__ LayerPacket &packet, int cluster, int role)
{
#ifdef __DAV_VEC__
    const auto &lookup = *reinterpret_cast<__gm__ const LookupArgs *>(packet.lookup);
    constexpr int Workers = comm::kHcSidecarFirst;
    static_assert(Workers == kWidth / dsv41::KTile / 2);
    const int worker = comm::hc_streaming_lane(cluster, role);
    if (worker < Workers) lookup_partition<Workers>(lookup, cluster, role, worker);
#endif
}

__aicore__ void prepare_layer_projection(const __gm__ LayerPacket &packet)
{
#ifdef __DAV_CUBE__
    const auto &exchange = *reinterpret_cast<__gm__ const dsv41::aux::EngramArgs *>(packet.exchange);
    dsv41::aux::engram_project::project_with_value_slot(
        reinterpret_cast<__gm__ int64_t *>(exchange.project),
        reinterpret_cast<__gm__ bfloat16_t *>(exchange.owned_value_slot));
#endif
}

__aicore__ void finish_layer(const __gm__ LayerPacket &packet)
{
    const auto &lookup = *reinterpret_cast<__gm__ const LookupArgs *>(packet.lookup);
    const auto &exchange = *reinterpret_cast<__gm__ const dsv41::aux::EngramArgs *>(packet.exchange);
    auto *epoch = reinterpret_cast<__gm__ uint32_t *>(packet.epoch_base);
    const auto generation = static_cast<uint32_t>(__builtin_cce_ld_dev(epoch, 0));
#ifdef DSV41_T8_WAVE2
    // All interior sends, stats, gate and apply are vector operations.
    // The fresh HC projection is the next Cube reader of the residual.
    dsv41::aux::run_engram<true, true>(exchange, generation + lookup.bank);
#ifdef __DAV_VEC__
    if (get_subblockid() == 0) set_intra_block(PIPE_S, 12);
#else
    wait_intra_block(PIPE_S, 12);
    dsb(DSB_DDR);
#endif
#else
    dsv41::aux::run_engram(exchange, generation + lookup.bank);
#endif
}

__aicore__ void run_layer(const __gm__ LayerPacket &packet, int cluster, int role)
{
    run_lookup(*reinterpret_cast<__gm__ const LookupArgs *>(packet.lookup), cluster, role);
    dsv41::aux::join();
    prepare_layer_projection(packet);
    dsv41::aux::join();
    finish_layer(packet);
}

}  // namespace dsv41_k7::engram
