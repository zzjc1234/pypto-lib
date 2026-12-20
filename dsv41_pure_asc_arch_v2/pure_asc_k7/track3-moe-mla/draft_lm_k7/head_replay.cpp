// Copyright (c) PyPTO Contributors.
#include <pto/pto-inst.hpp>
#include <dsv41_k7/draft_if.hpp>

#ifdef __CCE_AICORE__
#include "../../csrc/ascend_kernels/draft/lm_head_k7.hpp"
#endif

extern "C" __global__ AICORE void TRACK3_HEAD_KERNEL(__gm__ const dsv41_k7::draft::HeadPacket* packet) {
#ifdef __CCE_AICORE__
#if defined(__DAV_CUBE__)
    constexpr int role = 0;
#else
    const int role = 1 + get_subblockid();
#endif
    dsv41_k7::draft::run_head_k7(*packet, get_block_idx(), role);
#endif
}

extern "C" void TRACK3_HEAD_LAUNCH(void* packet, void* stream) {
    TRACK3_HEAD_KERNEL<<<dsv41_k7::kNumClusters, nullptr, stream>>>(
        static_cast<const dsv41_k7::draft::HeadPacket*>(packet));
}
