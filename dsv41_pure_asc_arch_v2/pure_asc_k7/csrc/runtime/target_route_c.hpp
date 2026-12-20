// Copyright (c) PyPTO Contributors.
#pragma once

#include <dsv41_k7/moe_if.hpp>

namespace dsv41_k7::runtime::route_c {

inline constexpr int GateColumns = 32;
inline constexpr int WeightK = 1024;
inline constexpr int WeightPanels = kHiddenSize / WeightK;
inline constexpr int GateWeightStep = GateColumns * WeightK * sizeof(uint16_t);
inline constexpr int SharedWeightBytes = GateColumns * WeightK;
inline constexpr int SharedScaleBytes = SharedWeightBytes / 32;
inline constexpr int SharedPanelBytes = SharedWeightBytes + SharedScaleBytes;
inline constexpr int SharedL1 = 240 * 1024;
inline constexpr int Top6Rows = kStepRows;

static_assert(WeightPanels == 5);
static_assert(GateWeightStep * WeightPanels == 327680);
static_assert(SharedPanelBytes * WeightPanels == 168960);
static_assert(SharedL1 + SharedPanelBytes * WeightPanels <= 512 * 1024);
static_assert(moe::kSharedProjectionOwners == 18 && moe::kRouterProjectionOwners == 12);

#ifdef __CCE_AICORE__
#define DSV41_ROUTE_C_INLINE __aicore__ inline
#else
#define DSV41_ROUTE_C_INLINE inline
#endif
DSV41_ROUTE_C_INLINE constexpr int gate_l1(int panel)
{
    // Both HC projection slots stay owned by HC through its final FIX drain.
    return panel == 0 ? 108 * 1024 : 236 * 1024 + (panel - 1) * GateWeightStep;
}

DSV41_ROUTE_C_INLINE constexpr bool shared_owner(int cluster)
{
    return cluster < moe::kSharedProjectionOwners;
}

DSV41_ROUTE_C_INLINE constexpr bool gate_owner(int cluster)
{
    return cluster >= moe::kSharedProjectionOwners
        && cluster < moe::kSharedProjectionOwners + moe::kRouterProjectionOwners;
}

DSV41_ROUTE_C_INLINE constexpr bool activation_owner(int cluster)
{
#ifdef DSV41_TARGET_HC_ASYNC
    return cluster >= 8 && cluster < 13;
#else
    return cluster >= 6 && cluster < 11;
#endif
}

#undef DSV41_ROUTE_C_INLINE

static_assert(gate_l1(0) + GateWeightStep <= 176 * 1024);
static_assert(gate_l1(4) + GateWeightStep <= 512 * 1024);

// FFTS IDs are per core type. All 32 Cubes arrive and retire Gate/Shared
// #8/#9; all 64 vectors retire Top6 #14. FFN coefficients retire in the plan Mix.
// Local flags use the paired partner's +16 index where appropriate.
inline constexpr int GateFfts = 8;
inline constexpr int SharedFfts = 9;

inline constexpr int GateLocal = 8;
inline constexpr int SharedLocal = 9;
inline constexpr int CoeffLocal = 8;
inline constexpr int LaneOffset = 16;

#ifdef __CCE_AICORE__
__aicore__ inline void arrive_cube(int event)
{
#ifdef __DAV_CUBE__
    ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, event));
#endif
}

__aicore__ inline void arrive_vector(int event)
{
#ifdef __DAV_VEC__
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, event));
#endif
}

__aicore__ inline void drain_vector(int event)
{
#ifdef __DAV_VEC__
    wait_flag_dev(PIPE_S, event);
#endif
}
#endif

}  // namespace dsv41_k7::runtime::route_c
