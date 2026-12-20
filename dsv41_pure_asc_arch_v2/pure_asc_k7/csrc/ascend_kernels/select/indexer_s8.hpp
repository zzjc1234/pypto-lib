#pragma once

#include <dsv41_k7/select_if.hpp>
#include "runtime/target_dispatch.hpp"

namespace dsv41_k7::runtime {
__aicore__ void run_source_k7(uint64_t packet, int layer, int cluster, int role, TargetTrace& trace)
{
    const auto& stage = *reinterpret_cast<__gm__ const select::SourceStage*>(packet);
    uint64_t ignored_ticks = 0;
    const auto start = trace.begin();
    if (stage.publication) {
        const auto& source = *reinterpret_cast<__gm__ const resident::TargetLayer*>(stage.publication);
        resident::SourceBridge{source, ignored_ticks, false}(resident::WindowDuringSource{});
    }
    if (stage.lightning) {
        const auto& index = *reinterpret_cast<__gm__ const indexer::Packet*>(stage.lightning);
        indexer::run_indexer_s8_b1(index, cluster, role);
    }
    trace.end(start, kStageSourceIdx, static_cast<uint16_t>(layer));
}
}  // namespace dsv41_k7::runtime
