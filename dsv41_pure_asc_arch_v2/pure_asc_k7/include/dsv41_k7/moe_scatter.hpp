// Copyright (c) PyPTO Contributors.
#pragma once
#include <dsv41_k7/moe_p5.hpp>
#include <cstdint>
#ifndef __CCE_AICORE__
#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#endif

namespace dsv41_k7::moe::hybrid {
inline constexpr int Owners=32, Slots=48, Rows=768, K=320, N=160;
inline constexpr int PlanArg=31, ScheduleArg=36;
inline constexpr int MaxJobs=6, MaxPackets=56, MaxFragments=12;
inline constexpr int PrivateResultCap=176128;
inline constexpr int W13SecondReady=2, W13SecondFree=3, W2Ready=6, W2Free=7;
inline constexpr int WeightL1=130560, WeightSlab=96*1024, WeightDepth=3;
inline constexpr int ScaleL1=WeightL1+WeightDepth*WeightSlab, ScaleSlab=2*160*128;
inline constexpr int W2Packet=27648, W2PreloadFlag=10;
static_assert(ScaleL1+2*ScaleSlab<=512*1024);
struct Job { int slot, col, width, step, first_row, m, packet_begin, result_base; };
struct Plan {
    alignas(64) int row[Slots];
    alignas(64) int routes[Slots];
    alignas(64) int padded_rows[8];
    alignas(64) float restore[Slots][16];
};

struct Packet {
    uint32_t offset;
    uint16_t bytes32;
    uint16_t slot;
};
static_assert(sizeof(Packet)==8);
struct alignas(64) OwnerSchedule {
    Job jobs[MaxJobs];
    Packet packets[MaxPackets];
    int count, packet_count;
};
static_assert(sizeof(OwnerSchedule)%64==0);
struct RankSchedule {
    OwnerSchedule shape[Slots][Owners];
};

#ifdef __CCE_AICORE__
#define HYBRID_FN __aicore__ constexpr
#else
#define HYBRID_FN constexpr
#endif
inline constexpr int Panels=3;
HYBRID_FN int panel_width(int part) { return part==0 ? 96 : part==1 ? 128 : 64; }
HYBRID_FN int panel_col(int part) { return part==0 ? 0 : part==1 ? 96 : 224; }
HYBRID_FN int packet_k(int width,int step) { return WeightSlab/width/step*step; }
// Each projection bank occupies half the L0B. The combined form keeps
// two banks only when both projections together fit in one bank.
HYBRID_FN bool joint_mmad(int width,int step) {
#ifdef TRACK3_MOE_W13_FORCE_SPLIT
    return false;
#else
    return width*step<=32768;
#endif
}
HYBRID_FN int original_step(int count,int slot,int part) {
    if (count>=26 && slot<32) return 192;
    if (count>32 && count<=42 && slot>=32) return 512;
    if (count>=17 && count<=21) return part ? 320 : 512;
    return 384;
}

#ifndef __CCE_AICORE__
inline RankSchedule make_rank_schedule()
{
    RankSchedule schedule{};
    for (int count = 1; count <= Slots; ++count) {
        std::array<int, Owners> widths{}, packets{};
        auto& work = schedule.shape[count - 1];
        // Allocate widest panels first. Break ties by packet issue count to
        // balance the cold traffic before filling runtime row metadata.
        for (int part : {1, 0, 2}) {
            const int width = panel_width(part);
            for (int slot = 0; slot < count; ++slot) {
                const int step = original_step(count, slot, part);
                const int span = packet_k(width, step);
                const int fragments = (5120 + span - 1) / span;
                int owner = -1;
                for (int c = 0; c < Owners; ++c) {
                    if (work[c].count == MaxJobs || packets[c] + fragments > MaxPackets) continue;
                    if (owner < 0 || widths[c] < widths[owner] ||
                        (widths[c] == widths[owner] && packets[c] < packets[owner])) owner = c;
                }
                if (owner < 0 || fragments > MaxFragments)
                    throw std::runtime_error("Scatter W13 capacity for U=" + std::to_string(count));
                work[owner].jobs[work[owner].count++] =
                    {slot, panel_col(part), width, step, 0, 0, packets[owner], 0};
                auto& layout = work[owner];
                for (int k = 0; k < 5120; k += span) {
                    const int offset = panel_col(part) * 5120 + k * width;
                    const int bytes = std::min(5120 - k, span) * width;
                    layout.packets[packets[owner]++] = {static_cast<uint32_t>(offset),
                        static_cast<uint16_t>(bytes / 32), static_cast<uint16_t>(slot)};
                }
                layout.packet_count = packets[owner];
                widths[owner] += width;
            }
        }
        for (const auto& owner : work) {
            std::array<int, Slots> expert_widths{};
            int bytes = 0;
            for (int j = 0; j < owner.count; ++j) {
                const auto& job = owner.jobs[j];
                expert_widths[job.slot] += job.width;
                bytes += 2 * 32 * job.width * sizeof(float);
            }
            // One route can span at most two M16 blocks. Upgrading a slot
            // to M48 spends at least one of the remaining 48-count routes.
            std::sort(expert_widths.rbegin(), expert_widths.rend());
            for (int extra = 0; extra < Slots - count; ++extra)
                bytes += 2 * 16 * expert_widths[extra] * sizeof(float);
            if (bytes > PrivateResultCap)
                throw std::runtime_error("Scatter W13 private results exceed capacity for U=" + std::to_string(count));
        }
    }
    return schedule;
}
#endif
#undef HYBRID_FN
} // namespace dsv41_k7::moe::hybrid
