// Copyright (c) PyPTO Contributors.
#include <pto/pto-inst.hpp>
#include "draft_lm_k7.hpp"

namespace dsv41_k7::draft {

__aicore__ void run_draft_tail_k7(uint64_t packet, int cluster, int role) {
    const auto& bound = bind<DraftTailPacket>(packet);
    run_tail(bound, cluster, role, EngineStages{bound.fault});
}

}  // namespace dsv41_k7::draft
