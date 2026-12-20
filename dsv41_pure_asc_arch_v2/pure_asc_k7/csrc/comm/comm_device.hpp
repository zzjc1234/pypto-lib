#pragma once

#include <dsv41_k7/comm_if.hpp>

namespace dsv41_k7::comm {
#ifdef __CCE_AICORE__
__aicore__ void run_hc_stage(uint64_t packet, int cluster, int role);
__aicore__ uint32_t run_mesh_stage(uint64_t packet, int cluster, int role, uint32_t transport);
#endif
}
