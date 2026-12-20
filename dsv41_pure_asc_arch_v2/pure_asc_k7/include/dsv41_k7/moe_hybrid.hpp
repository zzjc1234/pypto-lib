#pragma once

#include <dsv41_k7/moe_p5.hpp>
#include <dsv41_k7/moe_route_a.hpp>

namespace dsv41_k7::moe::hybrid {
inline constexpr int Owners = 32, Slots = 48, MaxJobs = 2;
inline constexpr int W13SecondReady = 2, W13SecondFree = 3, W2Ready = 6, W2Free = 7, W2BankOffset = 2;
static_assert(W2Free + W2BankOffset < 11 && W13SecondFree < W2Ready);
inline constexpr int PlanWords = 104;
struct Job { int slot, col, width; };

#ifdef __CCE_AICORE__
#define DSV41_HYBRID_INLINE __aicore__ inline
#else
#define DSV41_HYBRID_INLINE constexpr
#endif

DSV41_HYBRID_INLINE Job job(int count, int owner, int wave)
{
    int slot = -1, part = 0;
    if (count >= 26) {
        const int whole_jobs = count < Owners ? count : Owners;
        const int tail_panels = count <= 42 ? 3 : 2;
        if (wave == 0 && owner < whole_jobs) slot = owner;
        else if (wave == 1 && owner < tail_panels * (count - whole_jobs)) {
            slot = Owners + owner / tail_panels;
            part = owner % tail_panels;
        }
    } else {
        const int index = p5::w13_job(owner, count, wave, count > 16 && count <= 21);
        if (index >= 0) {
            slot = index / 2;
            part = index % 2;
        }
    }
    if (slot < 0) return {-1, 0, 0};
    const auto panel = route_a::w13_shape(count, slot, part);
    return {slot, panel.col, panel.width};
}

DSV41_HYBRID_INLINE unsigned w13_stock_offset(int col, int k, int side)
{
    return ((side * 5120 + k) * 288 / 2) + col * 32;
}

#undef DSV41_HYBRID_INLINE
}  // namespace dsv41_k7::moe::hybrid
