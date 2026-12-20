// Copyright (c) PyPTO Contributors.
#pragma once

#include <cstddef>

namespace dsv41_k7::moe::route_a {

inline constexpr int Experts=48, Owners=32, Rows=48, Columns=5120, K=320, N=160;
inline constexpr int ActivationBytes=Rows*K/2, ScaleBytes=Rows*K/32;
inline constexpr int BankBytes=8192, Bank0=512*1024-2*BankBytes;
inline constexpr int RoutedPartialsArg=30, ScheduleArg=31, ColdW13Arg=32;
inline constexpr int MaxSegments=12;

struct PrimaryWork { int slot, col, cols, share; };
struct TokenOrder { unsigned low, high; };
struct Schedule {
    PrimaryWork cube[Owners];
    PrimaryWork segment[Owners][MaxSegments];
    int segments[Owners];
    TokenOrder tokens[8];
    float gains[48];
};

inline constexpr std::size_t RoutedPartialsBytes=Rows*Columns*sizeof(float);
static_assert(ActivationBytes+ScaleBytes==8160 && BankBytes>=ActivationBytes+ScaleBytes);

#ifdef __CCE_AICORE__
#define ROUTE_A_INLINE __aicore__ inline
#else
#define ROUTE_A_INLINE constexpr
#endif

ROUTE_A_INLINE int primary_count(int count) { return count<Owners ? count : Owners; }
ROUTE_A_INLINE int tail_owner(int slot) { return 2*Owners-1-slot; }
// After the primary W2 sweep retires, bank 0 is scratch for remote
// tails. Bank 1 may still hold a later locally produced tail.
ROUTE_A_INLINE int tail_bank(int slot,int owner) { return tail_owner(slot)==owner ? 1 : 0; }
struct TailColumns { int slot, col, count; };
ROUTE_A_INLINE TailColumns tail_columns(int first,int end) {
    const int col=first%Owners;
    const int available=Owners-col;
    const int remaining=end-first;
    return {Owners+first/Owners,col,remaining<available ? remaining : available};
}
ROUTE_A_INLINE int tail_slot(int owner,int count) {
    const int slot=2*Owners-1-owner;
    return slot<count ? slot : -1;
}
struct W13Shape { int col,width,step; };
ROUTE_A_INLINE int w13_pieces(int count,int slot) {
    if (count>=26 && slot<32) return 1;
    return count>32 && count<=42 && slot>=32 ? 3 : 2;
}
ROUTE_A_INLINE W13Shape w13_shape(int count,int slot,int part) {
    if (count>=26 && slot<32) return {0,288,192};
    if (count>32 && count<=42 && slot>=32) return {96*part,96,512};
    if (count>16 && count<=21) return part ? W13Shape{96,192,320} : W13Shape{0,96,512};
    return part ? W13Shape{128,160,384} : W13Shape{0,128,384};
}
ROUTE_A_INLINE int data_index(int row,int col_byte) {
    return ((col_byte/32)*Rows+row)*32+col_byte%32;
}
ROUTE_A_INLINE int scale_index(int row,int group) {
    return (row/16)*160+(group/2)*32+(row%16)*2+group%2;
}
#ifndef __CCE_AICORE__
inline Schedule make_schedule(int count,const unsigned* masks,const float* gains) {
    Schedule schedule{};
    int width[Owners]{}, cost[Owners]{}, load[Owners]{};
    const int primary=primary_count(count);
    int total=0;
    for (int slot=0;slot<primary;++slot) {
        const int rows=(6*__builtin_popcount(masks[slot]&255)+15)/16;
        cost[slot]=8+3*rows;
        total+=32*cost[slot];
    }
    constexpr int Granularity=4;
    const int target=(total+Owners-1)/Owners;
    const auto assign=[&](int owner,int slot,int col,int cols) {
        const int n=schedule.segments[owner];
        if (n && schedule.segment[owner][n-1].slot==slot &&
            schedule.segment[owner][n-1].col+schedule.segment[owner][n-1].cols==col) {
            schedule.segment[owner][n-1].cols+=cols;
        } else if (n>=0 && n<MaxSegments) {
            schedule.segment[owner][n]={slot,col,cols,0};
            ++schedule.segments[owner];
        } else {
            // Bounds are verified in the host preflight.
            schedule.segments[owner]=-1;
        }
        load[owner]+=cols*cost[slot];
    };
    for (int owner=0;owner<Owners;++owner) schedule.cube[owner]={-1,0,0,0};
    for (int slot=0;slot<primary;++slot) {
        int cols=32;
        if (count<32) {
            const int rounded=(target/(Granularity*cost[slot]))*Granularity;
            cols=rounded<Granularity ? Granularity : rounded>32 ? 32 : rounded;
        }
        width[slot]=cols;
        schedule.cube[slot]={slot,0,cols,0};
        assign(slot,slot,0,cols);
    }
    bool queued[Owners]{};
    for (int order=0;order<primary;++order) {
        int slot=-1;
        for (int i=0;i<primary;++i)
            if (!queued[i] && (slot<0 || cost[i]>cost[slot])) slot=i;
        queued[slot]=true;
        for (int col=width[slot];col<32;col+=Granularity) {
            int target=0;
            for (int i=1;i<Owners;++i) {
                const int n=schedule.segments[i], old=schedule.segments[target];
                const bool joins=n>0 && schedule.segment[i][n-1].slot==slot &&
                    schedule.segment[i][n-1].col+schedule.segment[i][n-1].cols==col;
                const bool target_joins=old>0 && schedule.segment[target][old-1].slot==slot &&
                    schedule.segment[target][old-1].col+schedule.segment[target][old-1].cols==col;
                if (load[i]<load[target] || (load[i]==load[target] && joins && !target_joins)) target=i;
            }
            assign(target,slot,col,Granularity);
            if (target!=slot) schedule.cube[slot].share=1;
        }
    }
    int seen[8]{}, row=0;
    for (int slot=0;slot<count;++slot)
        for (int token=0;token<8;++token)
            if ((masks[slot]>>token)&1) {
                const int i=seen[token]++;
                auto& order=schedule.tokens[token];
                if (i<3) order.low|=static_cast<unsigned>(row)<<(6*i);
                else order.high|=static_cast<unsigned>(row)<<(6*(i-3));
                schedule.gains[6*token+i]=gains[slot*16+token];
                ++row;
            }
    return schedule;
}
#endif
#undef ROUTE_A_INLINE

}  // namespace dsv41_k7::moe::route_a
