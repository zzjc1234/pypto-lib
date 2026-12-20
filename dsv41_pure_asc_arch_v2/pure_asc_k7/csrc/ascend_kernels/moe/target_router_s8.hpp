#pragma once

#include <dsv41_k7/config.hpp>
#include <dsv41_k7/moe_if.hpp>
#include "intrinsic.h"
#include "tensor.h"

namespace dsv41_k7::moe {

static_assert(kTargetExperts % 32 == 0);
static_assert(kTargetTopK == 6 && kRouterPadWidth == 8);
}
#ifdef __DAV_CUBE__
#ifdef TRACK3_MOE_P5_PIPELINE_FRONT
#define get_block_idx(args) (get_block_idx() - dsv41_k7::moe::kSharedProjectionOwners)
#else
#define get_block_idx(args) get_block_idx()
#endif
#define get_block_num(args) (dsv41_k7::moe::kRouterProjectionOwners)
namespace target_route_gate {
#define kernel_entry dsv41_target_gate_s8
#include "aic/track_b_gate_n32.cpp"
#undef kernel_entry
}
#undef get_block_num
#undef get_block_idx
#endif
#ifdef __DAV_VEC__
#define get_block_idx(args) get_block_idx()
#define get_block_num(args) (dsv41_k7::kStepRows)
namespace target_route_select {
#define kernel_entry dsv41_target_select_s8
#include "aiv/track_b_top6_s8.cpp"
#undef kernel_entry
}
#undef get_block_num
#undef get_block_idx
namespace target_route_compact {
#define kernel_entry dsv41_target_compact_s8
#include "aiv/track_b_compact_s8.cpp"
#undef kernel_entry
}
#endif

namespace dsv41_k7::moe {
namespace detail {
__aicore__ inline __gm__ int64_t *words(uint64_t addr)
{
    return reinterpret_cast<__gm__ int64_t *>(addr);
}

__aicore__ inline void route_join()
{
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    pto::SYNCALL<pto::SyncCoreType::Mix>();
}
__aicore__ inline void route_gate(const __gm__ TargetRouterS8 &p, int cluster)
{
#ifdef __DAV_CUBE__
#ifdef TRACK3_MOE_P5_PIPELINE_FRONT
    constexpr int first = kSharedProjectionOwners;
#else
    constexpr int first = 0;
#endif
    if (cluster >= first && cluster < first + kRouterProjectionOwners)
        target_route_gate::dsv41_target_gate_s8(words(p.gate));
#endif
}

__aicore__ inline uint32_t select_and_compact(const __gm__ TargetRouterS8 &p, int cluster, int role)
{
#ifdef __DAV_VEC__
    if (role == 1 && cluster < kStepRows) target_route_select::dsv41_target_select_s8(words(p.select));
#endif
    route_join();
#ifdef __DAV_VEC__
    if (role == 1 && cluster == 0) target_route_compact::dsv41_target_compact_s8(words(p.compact));
#endif
    route_join();
    return static_cast<uint32_t>(__builtin_cce_ld_dev(reinterpret_cast<__gm__ uint32_t *>(p.union_count), 0));
}
}  // namespace detail

#ifndef TRACK3_MOE_P5_PIPELINE_FRONT
__aicore__ uint32_t run_target_router_s8(const __gm__ TargetRouterS8 &p, int cluster, int role)
{
    detail::route_gate(p, cluster);
    detail::route_join();
    return detail::select_and_compact(p, cluster, role);
}
#endif

}  // namespace dsv41_k7::moe
