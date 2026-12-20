#pragma once
#include <stdint.h>
#include "config.hpp"

namespace dsv41_k7::attn {

// Track 3 -> Track 1 unified device-side interface for S=8 FlashMLA + O_A->O_B->H0 streaming.
// Implementation lives under csrc/ascend_kernels/mla/mk1_mla_s8.hpp.
// Hard constraints:
//   - gather+attend: pre-planned contiguous KV page runs + coalesced UB loads (latency-bound)
//   - O_A + O_B: K-slice streaming overlapped with merge + H0 stripe publish (MTE2 BW-bound)

#ifdef __CCE_AICORE__
__aicore__ void run_mk1_mla_s8(uint64_t attn_pkt, int cluster, int role);
#endif

}  // namespace dsv41_k7::attn
