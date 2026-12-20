// Copyright (c) PyPTO Contributors.
#include "mk2_tp8_s8.hpp"

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    const int cluster = get_block_idx(args);
#if defined(__DAV_CUBE__)
    constexpr int role = 0;
#else
    const int role = 1 + get_sub_block_id(args);
#endif
    track3::moe::run(args, cluster, role, track3::NoStripeConsumer{});
}
