// Copyright (c) PyPTO Contributors.
#include <pto/pto-inst.hpp>
#include <dsv41_k7/draft_if.hpp>

#ifdef __CCE_AICORE__
#include "control.cpp"
#endif

extern "C" __global__ AICORE void Track3ControlK7(__gm__ void* packet, int operation) {
#ifdef __CCE_AICORE__
    using namespace dsv41_k7::draft;
    const int cluster = get_block_idx();
#if defined(__DAV_VEC__)
    const int role = 1 + get_subblockid();
#else
    constexpr int role = 0;
#endif
    const auto address = reinterpret_cast<uint64_t>(packet);
    if (operation == 0) launch_bound_accept_k7(address, cluster, role);
    else if (operation == 1) launch_bound_markov_k7(address);
    else if (operation == 2) launch_bound_commit_k7(address, cluster, role);
#endif
}

extern "C" int launch_track3_control_k7(void* packet, int operation, void* stream) {
    if (packet == nullptr || operation < 0 || operation > 2) return -1;
    Track3ControlK7<<<dsv41_k7::kNumClusters, nullptr, stream>>>(packet, operation);
    return 0;
}
