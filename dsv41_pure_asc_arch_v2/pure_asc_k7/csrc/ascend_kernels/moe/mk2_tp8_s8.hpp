// Copyright (c) PyPTO Contributors.
// Pure TP8 S8 mixed-core leaf derived from the Track B N288/N96 release.
#pragma once
#include <dsv41_k7/moe_if.hpp>
#include <dsv41_k7/moe_p5.hpp>
#include <dsv41_k7/draft_if.hpp>
#include "kernel_support/routed_mx4_epilogue.hpp"
#include "../track3/phase_trace.hpp"
#ifdef TRACK3_TARGET_MOE_HYBRID
#ifdef TRACK3_MOE_V7
#include <dsv41_k7/moe_scatter.hpp>
#else
#include <dsv41_k7/moe_hybrid.hpp>
#endif
#define TRACK3_MOE_HYBRID
#endif
#include "kernel_support/grouped_w13_adaptive.hpp"

#if defined(TRACK3_MOE_P5_ROUTE_M) != defined(TRACK3_MOE_P5_COHORTS) || \
    (defined(TRACK3_MOE_P5_COHORTS) && defined(TRACK3_MOE_W13_FLAT)) || \
    (defined(TRACK3_MOE_P5_SMALL_UNION) && !defined(TRACK3_MOE_P5_COHORTS))
#error "P5 compact rows and cohorts use the same routed workspace and require adaptive panel scheduling"
#endif
#if defined(TRACK3_MOE_P5_TOKEN_WINDOWS) && !defined(TRACK3_MOE_P5_SMALL_UNION)
#error "P5 token windows require the small-union schedule"
#endif
#if defined(TRACK3_MOE_P5_PIPELINE_FRONT) && !defined(TRACK3_MOE_P5_TOKEN_WINDOWS)
#error "Overlapping the Target front requires the token-major activation dictionary"
#endif
#if defined(TRACK3_MOE_P5_GROUP_PIPE) && !defined(TRACK3_MOE_P5_TOKEN_WINDOWS)
#error "Rolling W2 groups require token windows and the paired weight ring"
#endif
#if defined(TRACK3_MOE_P5_W13_PAIR_PREFETCH) && !defined(TRACK3_MOE_P5_GROUP_PIPE)
#error "The N160 to N128 handoff requires asynchronous W13 activation loads"
#endif

namespace track3::moe {
using F4 = float4_e2m1x2_t;
using mk2_fused::BF16;
using mk2_fused::E8;
using mk2_fused::ptr_of;

constexpr int N = 160, Hidden = 5120;
constexpr int SmallK = 320, SmallGroups = 9, LargeK = 576;
constexpr int Components = 6, Tokens = 8, MaxRows = 48, ScaleStride = 32;
static_assert(Components == dsv41_k7::kTopKExperts && Tokens == dsv41_k7::kStepRows);
static_assert(N * dsv41_k7::kNumClusters == dsv41_k7::kHiddenSize);
// Local flags are disjoint from the MIX arrival and release IDs.
constexpr int Ready = grouped_w13::Ready, Free = grouped_w13::Free;
constexpr int SharedReady = 4, LaneOffset = 16;
#if defined(TRACK3_MOE_W2_PAIR_RING) && !defined(TRACK3_MOE_W2_BATCH_ACTIVATION)
#error "The paired W2 ring requires resident batch activation"
#endif
#ifdef TRACK3_MOE_W2_PAIR_RING
constexpr int W2Stages = 12;
#else
constexpr int W2Stages = 6;
#endif
#ifdef TRACK3_MOE_W2_BATCH_ACTIVATION
#if !defined(TRACK3_MOE_W2_BURST) || defined(TRACK3_MOE_W2_ISOLATED)
#error "Batched W2 requires the burst weight carrier and dense activation metadata"
#endif
// A logical route contributes six rows and can cost at most one M16 block
// after per-expert rounding. There are at most eight tokens times six routes.
#ifdef TRACK3_DRAFT_W2_HARDWARE_COHORTS
constexpr int W2BatchRows = dsv41_k7::draft::kDraftW2Rows;
#else
constexpr int W2BatchRows = Tokens * Components * 16;
#endif
#ifdef TRACK3_DRAFT_W2_HARDWARE_COHORTS
constexpr int DraftW13Flag = 7;
constexpr int DraftW2Split = 8;
constexpr int DraftW2Flag = 9;
constexpr int DraftW2Intra = 8;
#endif
#endif
#ifdef TRACK3_MOE_P5_COHORTS
#if !defined(TRACK3_MOE_P5_ROUTE_M) || !defined(TRACK3_MOE_W13_LIVE_ROWS) || !defined(TRACK3_MOE_W2_PAIR_RING)
#error "P5 cohorts require routed W13 rows, live epilogues and the paired W2 ring"
#endif
// W13 epilogues end by 113920 B. Compact A/SA only uses the lower six
// pages; the compact plan begins at 192 KiB. W2 can retire concurrently.
constexpr uint64_t RawUb = 114688, RawOther = 147456, TotalUb = 180224, OutUb = 186368;
static_assert(RawUb + MaxRows*N*4 <= RawOther && RawOther + MaxRows*N*4 <= TotalUb);
static_assert(TotalUb + Tokens*N*4 <= OutUb && OutUb + Tokens*N*2 <= 192*1024);
#else
constexpr uint64_t RawOther = 49152;
static_assert(RawOther + MaxRows*N*4 <= 98304);
constexpr uint64_t RawUb = 0, TotalUb = 32768, OutUb = 38912;
#endif
constexpr uint64_t BMat = 32768, BScale = 81920;
constexpr uint64_t AccL0 = 0;
static_assert(MaxRows*N*sizeof(float) <= TotalUb);
static_assert(BMat + LargeK*N/2 <= BScale);
static_assert(SmallK*N/2 < 32768);

enum Argument {
    Weight, WeightScale, ExpertIndex, Experts = 8, RouteMask,
    RouteWeights = 14, Wire, Restore, CubeRows, Activation, ActivationScale,
    ShardTp = 24, RunW13, WireRow,
};

#ifdef TRACK3_MOE_P5_COHORTS
namespace p5 = dsv41_k7::moe::p5;

__aicore__ __attribute__((noinline)) inline void mark_moe_ticket(
    const dsv41_k7::EngineProgress &progress, uint32_t epoch, uint32_t flag)
{
    progress.mark(dsv41_k7::EnginePhasePoint::kMoeTicket, (epoch << 12) | flag);
}

struct ReadyWords {
    __gm__ uint32_t* words;
    uint32_t epoch;
    dsv41_k7::EngineProgress progress{};

    __aicore__ explicit ReadyWords(__gm__ int64_t* args)
        : words(reinterpret_cast<__gm__ uint32_t*>(args[p5::ControlArg])), epoch(0) {}

    __aicore__ inline uint32_t read(int flag) const {
        return __builtin_cce_ld_dev(words + flag*p5::SignalWords, 0);
    }

    __aicore__ __attribute__((noinline)) inline void publish(int flag, uint32_t value) const {
        __builtin_cce_st_dev(value, words + flag*p5::SignalWords, 0);
        dsb(DSB_DDR);
    }

    __aicore__ inline void wait(int flag) const {
        if (progress.address) mark_moe_ticket(progress, epoch, flag);
        while (read(flag) != epoch) {}
    }
};
#endif

#if defined(TRACK3_MOE_P5_COHORTS) && DSV41_PROFILE_MODE == 1
__aicore__ __attribute__((noinline)) inline void mark_phase(PhaseTrace& trace, dsv41_k7::ProfStageId stage) {
    trace.mark(stage);
}
#else
__aicore__ inline void mark_phase(PhaseTrace& trace, dsv41_k7::ProfStageId stage) {
    trace.mark(stage);
}
#endif

#if defined(__DAV_CUBE__)
#ifdef TRACK3_MOE_P5_ROUTE_M
__aicore__ inline uint32_t front_window(__gm__ int64_t* args, int slot) {
#ifdef TRACK3_MOE_P5_GROUP_PIPE
    return p5::front_window(ptr_of<int32_t>(args, RouteMask)[slot]);
#else
    const auto* meta = ptr_of<int32_t>(args, CubeRows) + slot*16;
#ifdef TRACK3_MOE_P5_TOKEN_WINDOWS
    return meta[3];
#else
    return (meta[1] << 8) | meta[0];
#endif
#endif
}

template <int Width>
__aicore__ __attribute__((noinline)) inline void cube_panel_p5(
    __gm__ int64_t* args, int slot, int expert, int col, bool reused, bool scale_tail, bool chain
) {
    const auto window = front_window(args, slot);
    const int row = window >> 8;
    switch (window & 255) {
        case 16: grouped_w13::w13_cube<Width,288,false,16>(args, expert, col, reused, row, scale_tail, chain); break;
        case 32: grouped_w13::w13_cube<Width,288,false,32>(args, expert, col, reused, row, scale_tail, chain); break;
        default: grouped_w13::w13_cube<Width,288,false,48>(args, expert, col, reused, row, scale_tail, chain); break;
    }
}
#endif

#ifdef TRACK3_DRAFT_TOKEN_WINDOWS
template <int Rows, int Width, int Step>
__aicore__ __attribute__((noinline)) inline void draft_window_mad(
    __gm__ int64_t* args, int expert, int column, bool reused, int first)
{
    if (reused) {
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
    }
    grouped_w13::load_x4<Rows>(args, first);
    grouped_w13::w13_cube<Width, 288, false, Rows, Step>(args, expert, column, reused);
}

template <int Width, int Step = grouped_w13::k192::BlockK<Width>>
__aicore__ __attribute__((noinline)) inline void draft_window_panel(
    __gm__ int64_t* args, int slot, int expert, int column, bool reused)
{
    const auto window = dsv41_k7::moe::p5::front_window(
        static_cast<int>(__builtin_cce_ld_dev(reinterpret_cast<__gm__ uint32_t*>(ptr_of<int32_t>(args, RouteMask) + slot), 0)));
    const int first = window >> 8;
    switch (window & 255) {
        case 16: draft_window_mad<16, Width, Step>(args, expert, column, reused, first); break;
        case 32: draft_window_mad<32, Width, Step>(args, expert, column, reused, first); break;
        default: draft_window_mad<48, Width, Step>(args, expert, column, reused, first); break;
    }
}
#endif

template <int Width, bool SeparateScales = false>
__aicore__ inline void cube_panel(__gm__ int64_t* args, int slot, int expert, int col, bool reused, bool chain = false) {
#ifdef TRACK3_MOE_P5_ROUTE_M
    cube_panel_p5<Width>(args, slot, expert, col, reused, SeparateScales, chain);
#elif defined(TRACK3_DRAFT_TOKEN_WINDOWS)
    draft_window_panel<Width>(args, slot, expert, col, reused);
#else
    grouped_w13::w13_cube<Width,288,SeparateScales>(args, expert, col, reused);
#endif
}

template <bool NextN96 = false>
__aicore__
#ifdef TRACK3_MOE_P5_ROUTE_M
__attribute__((noinline))
#endif
inline void cube_full(__gm__ int64_t* args, int slot, int expert, int next_expert = -1, int next_col = 0) {
#ifdef TRACK3_MOE_P5_ROUTE_M
    const auto window = front_window(args, slot);
    const int row = window >> 8;
    switch (window & 255) {
        case 16: grouped_w13::w13_full_cube<NextN96,16>(args, expert, next_expert, next_col, row); break;
        case 32: grouped_w13::w13_full_cube<NextN96,32>(args, expert, next_expert, next_col, row); break;
        default: grouped_w13::w13_full_cube<NextN96,48>(args, expert, next_expert, next_col, row); break;
    }
#else
    grouped_w13::w13_full_cube<NextN96>(args, expert, next_expert, next_col);
#endif
}
#else
__aicore__
#ifdef TRACK3_MOE_P5_COHORTS
__attribute__((noinline))
#endif
inline void vector_panel(__gm__ int64_t* args, int slot, int col, int panel, uint16_t width
#ifdef TRACK3_MOE_P5_COHORTS
    , const ReadyWords& ready
#endif
) {
    grouped_w13::w13_vector(args, slot, col, panel, width);
#ifdef TRACK3_MOE_P5_COHORTS
    ready.publish(p5::panel(slot,panel), ready.epoch);
#endif
}
#endif

using dsv41_k7::moe::p5::w13_job;

template <int M>
using Raw = Tile<TileType::Vec, float, M, N, BLayout::RowMajor, M, N, SLayout::NoneBox, 512>;
using Total = Raw<Tokens>;

#if !defined(TRACK3_PADDED_W2_CONTROL) && !defined(TRACK3_MOE_W2_BURST)
namespace tail {
constexpr int Stages = W2Stages, SlotStride = 36864, RingL1 = 65536;
constexpr int BOffset = 8704, SOffset = 34304;
constexpr int WeightPrefix = 20480, WeightTail = 2560;
constexpr int ScaleRows = 10, ScalePrefixCols = 128, ScaleCols = 160;
constexpr int ScalePrefix = ScaleRows*ScalePrefixCols, ScaleTail = N;
constexpr int WeightBytes = WeightPrefix+WeightTail, ScaleBytes = ScalePrefix+ScaleTail;
static_assert(WeightBytes == N*288/2 && ScaleBytes == N*9);
static_assert(RingL1+Stages*SlotStride <= 512*1024);
static_assert(SOffset+ScaleRows*ScaleCols <= SlotStride);

enum class Credit { SendReady, WaitReady, SendFree, WaitFree };

template <Credit Kind, int Id>
__aicore__ inline void act() {
    if constexpr (Kind == Credit::SendReady) set_intra_block(PIPE_MTE3, Id);
    if constexpr (Kind == Credit::WaitReady) wait_intra_block(PIPE_MTE1, Id+LaneOffset);
    if constexpr (Kind == Credit::SendFree) set_intra_block(PIPE_MTE1, Id+LaneOffset);
    if constexpr (Kind == Credit::WaitFree) wait_intra_block(PIPE_MTE3, Id);
}

template <Credit Kind>
__aicore__ inline void stage_credit(int idx) {
    switch (idx) {
        case 0: act<Kind,0>(); break;
        case 1: act<Kind,1>(); break;
        case 2: act<Kind,2>(); break;
        case 3: act<Kind,3>(); break;
        case 4: act<Kind,5>(); break;
        default: act<Kind,15>(); break;
    }
}

#if defined(__DAV_VEC__)
constexpr int RawScaleUb = 32768, PaddedScaleUb = 49152, RawStride = 256, PaddedStride = 320;
using RawScale = Tile<TileType::Vec, uint8_t, 1, RawStride, BLayout::RowMajor,
                      1, ScaleTail, SLayout::NoneBox, 512>;
using PaddedScale = Tile<TileType::Vec, uint8_t, 1, PaddedStride, BLayout::RowMajor,
                         1, PaddedStride, SLayout::NoneBox, 512>;
static_assert(RawScaleUb+MaxRows*RawStride <= PaddedScaleUb);
static_assert(PaddedScaleUb+MaxRows*PaddedStride <= PTO_UBUF_SIZE_BYTES);

__tf__ __aicore__ inline void expand_scale_tails(
    PaddedScale::TileDType __out__ dst_arg, RawScale::TileDType __in__ src_arg, uint16_t count
) {
    auto* dst = (__ubuf__ uint8_t*)__cce_get_tile_ptr(dst_arg);
    auto* src = (__ubuf__ uint8_t*)__cce_get_tile_ptr(src_arg);
    __VEC_SCOPE__ {
        const MaskReg full = pset_b8(PAT_ALL);
        const MaskReg last = pset_b8(PAT_VL64);
        RegTensor<uint8_t> neutral;
        vdup(neutral, static_cast<uint8_t>(127), full, MODE_ZEROING);
        for (uint16_t slot = 0; slot < count; ++slot) {
            RegTensor<uint8_t> real, first, second;
            vlds(real, src, slot*RawStride, NORM);
            vintlv(first, second, real, neutral);
            vsts(first, dst, slot*PaddedStride, NORM_B8, full);
            vsts(second, dst, slot*PaddedStride+256, NORM_B8, last);
        }
    }
}

__aicore__ __attribute__((noinline)) void prepare_scales(__gm__ int64_t* args, int owner, int count) {
    using GM = GlobalTensor<uint8_t, Shape<1,1,1,1,ScaleTail>,
                            pto::Stride<ScaleTail,ScaleTail,ScaleTail,ScaleTail,1>, Layout::ND>;
    const auto* index = ptr_of<int32_t>(args, ExpertIndex);
    auto* scales = ptr_of<uint8_t>(args, WeightScale);
    for (int slot = 0; slot < count; ++slot) {
        RawScale raw; TASSIGN(raw, RawScaleUb+slot*RawStride);
        GM src(scales+(index[slot]*32+owner)*ScaleBytes+ScalePrefix);
        TLOAD(raw, src);
    }
    set_flag(PIPE_MTE2,PIPE_V,EVENT_ID6);
    wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID6);
    RawScale raw; TASSIGN(raw, RawScaleUb);
    PaddedScale padded; TASSIGN(padded, PaddedScaleUb);
    expand_scale_tails(padded.data(), raw.data(), static_cast<uint16_t>(count));
    set_flag(PIPE_V,PIPE_MTE3,EVENT_ID6);
}

__aicore__ __attribute__((noinline)) void publish_scales(int count) {
    using UB = Tile<TileType::Vec,int8_t,ScaleRows,32,BLayout::RowMajor,ScaleRows,32,SLayout::NoneBox,512>;
    using L1 = Tile<TileType::Mat,int8_t,ScaleRows,ScaleCols,BLayout::RowMajor,ScaleRows,ScaleCols,SLayout::NoneBox,512>;
    wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID6);
    for (int slot = 0; slot < count; ++slot) {
        const int idx = slot%Stages;
        if (slot >= Stages) stage_credit<Credit::WaitFree>(idx);
        UB from; TASSIGN(from, PaddedScaleUb+slot*PaddedStride);
        L1 to; TASSIGN(to, RingL1+idx*SlotStride+SOffset);
        TINSERT(to, from, 0, ScalePrefixCols);
        stage_credit<Credit::SendReady>(idx);
    }
}
#endif
}  // namespace tail

#endif

#if defined(TRACK3_MOE_V7)
namespace scattered_w2 {
constexpr int Payload=dsv41_k7::moe::kW2BurstPanelBytes;
constexpr int ExpertBytes=32*Payload;
constexpr int Pitch=dsv41_k7::moe::hybrid::W2Packet;
constexpr int SlotBytes=512;
static_assert(Payload%32==0 && Pitch>=Payload && Pitch%SlotBytes==0);

struct Source {
    __gm__ uint8_t* weights;
    const __gm__ int32_t* ids;
    const int count;
    __aicore__ explicit inline Source(__gm__ int64_t* args)
        : weights(ptr_of<uint8_t>(args, Weight)), ids(ptr_of<int32_t>(args, ExpertIndex)),
          count(*ptr_of<int32_t>(args, Experts)) {}

    template<TileType Location,int Rows>
    __aicore__ inline void load(int expert,int owner,int address) const {
        using TileT=Tile<Location,uint8_t,Rows,Pitch,BLayout::RowMajor,Rows,Payload,SLayout::NoneBox,512>;
        using GM=GlobalTensor<uint8_t,Shape<1,1,1,Rows,Payload>,
                             pto::Stride<Rows*ExpertBytes,Rows*ExpertBytes,Rows*ExpertBytes,ExpertBytes,1>,Layout::ND>;
        TileT dst; TASSIGN(dst,address);
        GM src(weights+expert*ExpertBytes+owner*Payload);
        TLOAD<TLoadL2Hint::NotAllocDrop>(dst,src);
    }

    template<TileType Location,int Count>
    __aicore__ inline void fetch(int slot,int owner,int address) const {
        for (int i=0;i<Count;i+=2) {
            const int expert=ids[slot+i < count ? slot+i : 0];
            if constexpr (Count>1) {
                const int next=ids[slot+i+1 < count ? slot+i+1 : 0];
#ifndef DSV41_T8_MOE_V6
                if (next==expert+1) load<Location,2>(expert,owner,address+i*Pitch);
                else
#endif
                {
                    load<Location,1>(expert,owner,address+i*Pitch);
                    load<Location,1>(next,owner,address+(i+1)*Pitch);
                }
            } else {
                load<Location,1>(expert,owner,address);
            }
        }
    }
};
}
#endif

#if defined(__DAV_CUBE__)
__aicore__ inline void shared_down(__gm__ int64_t* args, int owner) {
    // The shared tensors immediately follow the nine routed metadata inputs
    // and the LUT. Shift the argument view by one for the V10 helper.
    // Full TP8 computes this while AIV compacts W13. W2-only callers still need it.
    if(!args[RunW13]) mk2_fused::aic_compute_shared_w2_preloaded(args+1, owner*N);
    using SharedAcc = TileAcc<float, 16, N>;
    SharedAcc shared; TASSIGN(shared, mk2_fused::SW2_L0C_ACC);
    Total total; TASSIGN(total, TotalUb);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID4);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID4);
    TMOV<Total, SharedAcc, AccToVecMode::DualModeSplitM, ReluPreMode::NoRelu>(total, shared);
    set_intra_block(PIPE_FIX, SharedReady);
    set_intra_block(PIPE_FIX, SharedReady+LaneOffset);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
}

// Direct K320 TP8. The L1 weight ring feeds two L0A/B and L0C banks.
// The five K64 blocks include the same final +0/127 neutral group as AIV1.
namespace down {
constexpr int K = 320, Stages = W2Stages;
#ifdef TRACK3_MOE_W2_PAIR_RING
// A/SA are resident beyond the ring, so the weight packets need no A/SA gap.
#ifdef TRACK3_MOE_V7
constexpr int Stride=dsv41_k7::moe::hybrid::W2Packet;
#else
constexpr int Stride=dsv41_k7::moe::kW2BurstPanelBytes;
#endif
constexpr int B=0,SB=K*N/2;
static_assert(Stages == 12 && Stages/2 == 6);
#else
constexpr int Stride = 36864, A = 0, SA = 7680, B = 8704, SB = 34304;
#endif
constexpr int RingL1 = 65536;
#ifdef TRACK3_MOE_P5_TOKEN_WINDOWS
// W13 has no N96 tail for U <= 32. Its N128/N160 schedule also
// leaves room for the second W2 panel without touching the Up scales.
constexpr int FirstPanelL1 = 496640, SecondPanelL1 = 468992, RingSlots = Stages - 2;
static_assert(FirstPanelL1 % 512 == 0 && FirstPanelL1 >= grouped_w13::k192::EndL1);
static_assert(SecondPanelL1 % 512 == 0 && SecondPanelL1 >= grouped_w13::k192::UpScaleL1 + 160*(Hidden/32));
static_assert(SecondPanelL1 + Stride <= FirstPanelL1);
static_assert(FirstPanelL1 + Stride <= 512*1024);

__aicore__ inline int early_panels(int count) {
    if (!p5::small_union(count)) return 0;
    return count >= 22 && count <= 25 ? 2 : 1;
}
#else
constexpr int RingSlots = Stages;
#endif

__aicore__ inline int weight_l1(int idx) {
#ifdef TRACK3_MOE_V7
    return idx*Stride;
#elif defined(TRACK3_MOE_P5_TOKEN_WINDOWS)
    if (idx < 2) return idx == 0 ? FirstPanelL1 : SecondPanelL1;
    return RingL1+(idx-2)*Stride;
#else
    return RingL1+idx*Stride;
#endif
}
#ifdef TRACK3_MOE_W2_BURST
constexpr int Lookahead = Stages;
#else
constexpr int Lookahead = 2;
#endif
static_assert(Lookahead > 0 && Lookahead <= Stages);
static_assert(mk2_fused::SW2_L1_SW + K*N/32 <= RingL1);
static_assert(SB+K*N/32<=Stride && RingL1+Stages*Stride<=512*1024);
static_assert(K*N/2<=32768 && K*N/32<=2048 && MaxRows*N*4<=32768);
template<int M>
using MA=Tile<TileType::Mat,F4,M,K,BLayout::ColMajor,M,K,SLayout::RowMajor,512>;
template<int M>
using MSA=Tile<TileType::Mat,E8,M,K/32,BLayout::RowMajor,M,K/32,SLayout::RowMajor,32>;
using MB=Tile<TileType::Mat,F4,K,N,BLayout::RowMajor,K,N,SLayout::ColMajor,512>;
using MSB=Tile<TileType::Mat,E8,K/32,N,BLayout::ColMajor,K/32,N,SLayout::ColMajor,32>;

#ifdef TRACK3_MOE_W2_BURST
struct BurstWeights {
#ifdef TRACK3_MOE_V7
    scattered_w2::Source source;
    __aicore__ explicit inline BurstWeights(__gm__ int64_t* args)
        : source(args) {}
    template<int Pack>
    __aicore__ inline void fetch_group(int owner,int slot,int idx) const {
        source.fetch<TileType::Mat,Pack>(slot,owner,weight_l1(idx));
    }
    __aicore__ inline void fetch(int owner,int slot,int idx) const { fetch_group<1>(owner,slot,idx); }
#else
    __gm__ uint8_t* payload;
    const __gm__ int32_t* experts;

    __aicore__ explicit inline BurstWeights(__gm__ int64_t* args)
        : payload(ptr_of<uint8_t>(args, Weight)), experts(ptr_of<int32_t>(args, ExpertIndex)) {}

    __aicore__ inline void fetch(int owner, int slot, int idx) const {
    // A byte-preserving packet puts the padded NZ payload and E8M0 beside
    // each other. MTE2 fills both planes with one burst; MTE1 still sees
    // the original NZ and scale addresses. No AIV tail producer is needed.
        constexpr int PanelBytes = dsv41_k7::moe::kW2BurstPanelBytes;
        static_assert(B + K*N/2 == SB && B + PanelBytes <= Stride);
        using Bytes = Tile<TileType::Mat,uint8_t,1,PanelBytes,BLayout::RowMajor,1,PanelBytes,SLayout::NoneBox,512>;
        using GM = GlobalTensor<uint8_t,Shape<1,1,1,1,PanelBytes>,
                                pto::Stride<PanelBytes,PanelBytes,PanelBytes,PanelBytes,1>,Layout::ND>;
        const int panel = static_cast<int>(__builtin_cce_ld_dev(
            reinterpret_cast<__gm__ uint32_t*>(const_cast<__gm__ int32_t*>(experts + slot)), 0)) * 32 + owner;
        Bytes packet; TASSIGN(packet, weight_l1(idx)+B);
        GM src(payload+panel*PanelBytes);
        TLOAD<TLoadL2Hint::NotAllocDrop>(packet, src);
    }
#endif
};
#endif

__aicore__ inline void fetch_weight(__gm__ int64_t* args, int owner, int slot, int idx) {
#ifdef TRACK3_MOE_W2_BURST
    BurstWeights(args).fetch(owner, slot, idx);
#else
    const int panel = ptr_of<int32_t>(args, ExpertIndex)[slot] * 32 + owner;
#ifdef TRACK3_PADDED_W2_CONTROL
    const int base = RingL1+idx*Stride;
    using Bytes = Tile<TileType::Mat, uint8_t, 1, K*N/2, BLayout::RowMajor, 1, K*N/2, SLayout::NoneBox, 512>;
    using GMB = GlobalTensor<uint8_t, Shape<1,1,1,1,K*N/2>,
                             pto::Stride<K*N/2,K*N/2,K*N/2,K*N/2,1>, Layout::ND>;
    using GMSB = GlobalTensor<E8, TileShape2D<E8,K/32,N,Layout::MX_B_NN>,
                              BaseShape2D<E8,K/32,N,Layout::MX_B_NN>, Layout::MX_B_NN>;
    Bytes b; TASSIGN(b, base+B);
    MSB sb; TASSIGN(sb, base+SB);
    GMB src(ptr_of<uint8_t>(args, Weight) + panel*(K*N/2));
    GMSB scale(ptr_of<E8>(args, WeightScale) + panel*(K*N/32));
    TLOAD<TLoadL2Hint::NotAllocDrop>(b, src);
    TLOAD<TLoadL2Hint::NotAllocDrop>(sb, scale);
#else
    using namespace tail;
    const int base = down::RingL1+idx*Stride;
    static_assert(down::RingL1 == tail::RingL1 && Stride == SlotStride && B == BOffset && SB == SOffset);
    using Prefix = Tile<TileType::Mat,uint8_t,1,WeightPrefix,BLayout::RowMajor,
                        1,WeightPrefix,SLayout::NoneBox,512>;
    using PrefixGM = GlobalTensor<uint8_t,Shape<1,1,1,1,WeightPrefix>,
                                  pto::Stride<WeightPrefix,WeightPrefix,WeightPrefix,WeightPrefix,1>,Layout::ND>;
    // A single native ND-to-NZ transfer converts densely stored [160,16]
    // into one 32-byte NZ block per output column, with a zero right half.
    using Tail = Tile<TileType::Mat,uint8_t,N,32,BLayout::ColMajor,N,16,SLayout::RowMajor,512,PadValue::Zero>;
    using TailGM = GlobalTensor<uint8_t,Shape<1,1,1,N,16>,
                                pto::Stride<WeightTail,WeightTail,WeightTail,16,1>,Layout::ND>;
    using S2 = Tile<TileType::Mat,uint8_t,ScaleRows,ScaleCols,BLayout::RowMajor,
                    ScaleRows,ScalePrefixCols,SLayout::NoneBox,512>;
    using S2GM = GlobalTensor<uint8_t,Shape<1,1,1,ScaleRows,ScalePrefixCols>,
                              pto::Stride<ScalePrefix,ScalePrefix,ScalePrefix,ScalePrefixCols,1>,Layout::ND>;
    Prefix pref; TASSIGN(pref,base+B);
    Tail tail_weight; TASSIGN(tail_weight,base+B+WeightPrefix);
    S2 sb; TASSIGN(sb,base+SB);
    auto* weight = ptr_of<uint8_t>(args,Weight)+panel*WeightBytes;
    PrefixGM wg(weight);
    TailGM tg(weight+WeightPrefix);
    S2GM sg(ptr_of<uint8_t>(args,WeightScale)+panel*ScaleBytes);
    TLOAD<TLoadL2Hint::NotAllocDrop>(pref,wg);
    TLOAD<TLoadL2Hint::NotAllocDrop>(tail_weight,tg);
    TLOAD<TLoadL2Hint::NotAllocDrop>(sb,sg);
#endif
#endif
}

#ifdef TRACK3_MOE_W2_BATCH_ACTIVATION
constexpr int BatchA = RingL1 + RingSlots*Stride;
constexpr int BatchScale = BatchA + W2BatchRows*K/2;
static_assert(BatchScale + W2BatchRows*K/32 <= 512*1024);
#ifdef TRACK3_MOE_V7
static_assert(Stages * Stride <= BatchA);
#elif defined(TRACK3_MOE_P5_TOKEN_WINDOWS)
static_assert(BatchScale + W2BatchRows*K/32 <= SecondPanelL1);
#endif
using BA = Tile<TileType::Mat,F4,W2BatchRows,K,BLayout::ColMajor,DYNAMIC,K,SLayout::RowMajor,512>;
using BSA = Tile<TileType::Mat,E8,W2BatchRows,K/32,BLayout::RowMajor,DYNAMIC,K/32,SLayout::RowMajor,32>;

__aicore__ __attribute__((noinline)) inline void load_batch_activation(__gm__ int64_t* args, int rows
#if defined(TRACK3_MOE_P5_COHORTS) || defined(TRACK3_DRAFT_W2_HARDWARE_COHORTS)
    , int first
#endif
) {
    using GMA = GlobalTensor<F4,Shape<1,1,1,DYNAMIC,K>,
                             pto::Stride<W2BatchRows*K,W2BatchRows*K,W2BatchRows*K,K,1>,Layout::ND>;
    using GMSA = GlobalTensor<E8,Shape<1,1,DYNAMIC,K/64,2>,
                              pto::Stride<W2BatchRows*ScaleStride,W2BatchRows*ScaleStride,ScaleStride,2,1>,Layout::MX_A_ND>;
#if !defined(TRACK3_MOE_P5_COHORTS) && !defined(TRACK3_DRAFT_W2_HARDWARE_COHORTS)
    constexpr int first = 0;
#endif
    // A is NZ with a constant stride between K64 planes. A cohort starts
    // at its row in every plane; SA uses consecutive M16 scale blocks.
    BA a(rows); TASSIGN(a, BatchA + first*32);
    BSA sa(rows); TASSIGN(sa, BatchScale + first*(K/32));
    GMA x(ptr_of<F4>(args, Activation) + first*(K/2), GMA::Shape(rows));
    GMSA sx(ptr_of<E8>(args, ActivationScale) + first*ScaleStride, GMSA::Shape(rows));
    TLOAD(a, x);
    TLOAD(sa, sx);
}
#endif

#ifndef TRACK3_MOE_W2_PAIR_RING
template<int M>
__aicore__ inline void fetch_activation(__gm__ int64_t* args, int slot, int idx) {
    const int base = RingL1+idx*Stride;
    using GMA = GlobalTensor<F4, Shape<1,1,1,M,K>, pto::Stride<MaxRows*K,MaxRows*K,MaxRows*K,K,1>, Layout::ND>;
    using GMSA = GlobalTensor<E8, Shape<1,1,M,K/64,2>,
                              pto::Stride<MaxRows*ScaleStride,MaxRows*ScaleStride,ScaleStride,2,1>, Layout::MX_A_ND>;
    MA<M> a; TASSIGN(a, base+A);
    MSA<M> sa; TASSIGN(sa, base+SA);
    GMA x(ptr_of<F4>(args, Activation) + slot*(MaxRows*K/2));
    GMSA sx(ptr_of<E8>(args, ActivationScale) + slot*(MaxRows*ScaleStride));
    TLOAD(a, x);
    TLOAD(sa, sx);
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(idx));
}

__aicore__ inline void issue_activation(__gm__ int64_t* args, int slot, int idx) {
    switch (ptr_of<int32_t>(args, CubeRows)[slot*16]) {
        case 16: fetch_activation<16>(args, slot, idx); break;
        case 32: fetch_activation<32>(args, slot, idx); break;
        default: fetch_activation<48>(args, slot, idx); break;
    }
}
#endif
template<int M, bool HybridCredits = false>
__aicore__ inline void project(__gm__ int64_t* args,int slot,int count,int idx,bool sink
#ifdef TRACK3_MOE_W2_BATCH_ACTIVATION
    , int owner, int start_row, const BurstWeights& weights
#endif
) {
    const int base=weight_l1(idx), bank=slot&1;
    const event_t ev=static_cast<event_t>(bank);
#ifdef TRACK3_MOE_W2_BATCH_ACTIVATION
    BA ma(W2BatchRows); TASSIGN(ma, BatchA);
    BSA msa(W2BatchRows); TASSIGN(msa, BatchScale);
#else
    constexpr int start_row = 0;
    MA<M> ma; TASSIGN(ma,base+A);
    MSA<M> msa; TASSIGN(msa,base+SA);
#endif
    MB mb; TASSIGN(mb,base+B);
    MSB msb; TASSIGN(msb,base+SB);
    TileLeft<F4,M,K> a; TASSIGN(a,bank*32768);
    TileRight<F4,K,N> b; TASSIGN(b,bank*32768);
    TileLeftScale<E8,M,K/32> sa; TASSIGN(sa,GetScaleAddr(a.data()));
    TileRightScale<E8,K/32,N> sb; TASSIGN(sb,GetScaleAddr(b.data()));
    using Acc=TileAcc<float,M,N>;
    Acc acc; TASSIGN(acc,bank*32768);
#ifdef TRACK3_MOE_W2_PAIR_RING
    const event_t credit = static_cast<event_t>(idx/2);
    // The first twelve packets are covered by the batch-ready flag. Each
    // later pair has one producer and one consumer of its readiness flag.
    if (slot >= Stages && (slot & 1) == 0) wait_flag(PIPE_MTE2, PIPE_MTE1, credit);
#else
    wait_flag(PIPE_MTE2,PIPE_MTE1,static_cast<event_t>(idx));
#endif
#if !defined(TRACK3_PADDED_W2_CONTROL) && !defined(TRACK3_MOE_W2_BURST)
    tail::stage_credit<tail::Credit::WaitReady>(idx);
#endif
    if(slot>=2)wait_flag(PIPE_M,PIPE_MTE1,ev);
    TEXTRACT(a,ma,start_row,0);
    TEXTRACT(sa,msa,start_row,0);
    TEXTRACT(b,mb,0,0);
    TEXTRACT(sb,msb,0,0);
#ifdef TRACK3_MOE_W2_PAIR_RING
    const int next_pair = slot + Stages - 1;
    if ((slot & 1) && next_pair < count) {
        // Both old panels have now been extracted by MTE1. Reuse their
        // slots together and publish only after both incoming DMAs.
        set_flag(PIPE_MTE1, PIPE_MTE2, credit);
        wait_flag(PIPE_MTE1, PIPE_MTE2, credit);
#ifdef TRACK3_MOE_V7
        if (next_pair+1<count) weights.fetch_group<2>(owner,next_pair,idx-1);
        else weights.fetch(owner,next_pair,idx-1);
#else
        weights.fetch(owner, next_pair, idx-1);
        if (next_pair+1 < count) weights.fetch(owner, next_pair+1, idx);
#endif
        set_flag(PIPE_MTE2, PIPE_MTE1, credit);
    }
#else
    if (slot + Stages < count) {
#if !defined(TRACK3_PADDED_W2_CONTROL) && !defined(TRACK3_MOE_W2_BURST)
        tail::stage_credit<tail::Credit::SendFree>(idx);
#endif
        set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(idx));
#ifdef TRACK3_MOE_W2_BATCH_ACTIVATION
        // Refill B immediately after the old L1 operands retire. The L0
        // operands no longer share this slot with MMAD or result writeback.
        wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(idx));
        weights.fetch(owner, slot+Stages, idx);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(idx));
#endif
    }
#endif
    set_flag(PIPE_MTE1,PIPE_M,ev);
    wait_flag(PIPE_MTE1,PIPE_M,ev);
    if(slot>=2)wait_flag(PIPE_FIX,PIPE_M,ev);
    TMATMUL_MX(acc,a,sa,b,sb);
    if(slot+2<count)set_flag(PIPE_M,PIPE_MTE1,ev);
    set_flag(PIPE_M,PIPE_FIX,ev);
    wait_flag(PIPE_M,PIPE_FIX,ev);
    // Retire the older matching UB bank. Hybrid has independent W13
    // and W2 generations with the same FIX bank lifetime.
#ifdef TRACK3_TARGET_MOE_HYBRID
    constexpr int credit_free = HybridCredits ? dsv41_k7::moe::hybrid::W2Free : Free;
    constexpr int credit_ready = HybridCredits ? dsv41_k7::moe::hybrid::W2Ready : Ready;
#else
    constexpr int credit_free = Free, credit_ready = Ready;
#endif
    if (!sink && slot >= 2) {
        if (bank) wait_intra_block(PIPE_FIX, credit_free + 2);
        else wait_intra_block(PIPE_FIX, credit_free);
    }
    Raw<M> tile; TASSIGN(tile,bank ? RawOther : RawUb);
    TMOV<Raw<M>,Acc,AccToVecMode::SingleModeVec0,ReluPreMode::NoRelu>(tile,acc);
    if (!sink) {
        if (bank) set_intra_block(PIPE_FIX, credit_ready + 2);
        else set_intra_block(PIPE_FIX, credit_ready);
    }
    if(slot+2<count)set_flag(PIPE_FIX,PIPE_M,ev);
}

#ifdef TRACK3_MOE_P5_GROUP_PIPE
__aicore__ inline int group_row_end(__gm__ int64_t* args, int end) {
    const auto* rows = reinterpret_cast<__gm__ uint64_t*>(ptr_of<int32_t>(args, CubeRows));
    const uint64_t tile = rows[(end-1)*8];
    return static_cast<int>(tile >> 32) + static_cast<int>(tile & 0xffffffff);
}

__aicore__ inline void run(__gm__ int64_t* args, int owner, int count,
                           const ReadyWords& ready, bool loaded) {
    const BurstWeights weights(args);
    const auto* rows = reinterpret_cast<__gm__ uint64_t*>(ptr_of<int32_t>(args, CubeRows));
    int earlier_rows = 0;
    for (int first = 0, group = 0; first < count; ++group) {
        const int end = p5::group_end(first, count);
        if (!loaded) ready.wait(p5::GroupBase + group);
        const int end_rows = group_row_end(args, end);
        if (!loaded) load_batch_activation(args, end_rows-earlier_rows, earlier_rows);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);

        loaded = false;
        for (int slot = first; slot < end; ++slot) {
            if (slot == end-1 && end < count && ready.read(p5::GroupBase + group + 1) == ready.epoch) {
                const int next_rows = group_row_end(args, p5::group_end(end, count));
                load_batch_activation(args, next_rows-end_rows, end_rows);
                loaded = true;
            }
            const uint64_t tile = rows[slot*8];
            const int idx = slot % Stages;
            const int start = static_cast<int>(tile >> 32);
            switch (static_cast<int>(tile & 0xffffffff)) {
                case 16: project<16>(args,slot,count,idx,false,owner,start,weights); break;
                case 32: project<32>(args,slot,count,idx,false,owner,start,weights); break;
                default: project<48>(args,slot,count,idx,false,owner,start,weights); break;
            }
        }
        earlier_rows = end_rows;
        first = end;
    }
}
#elif defined(TRACK3_MOE_W2_BATCH_ACTIVATION)
__aicore__ inline void run(__gm__ int64_t* args,int owner,int count,int batch_rows
#ifdef TRACK3_MOE_P5_COHORTS
    , int first_count, int first_rows, const ReadyWords& ready
#ifdef TRACK3_MOE_P5_TOKEN_WINDOWS
    , bool first_loaded
#endif
#endif
) {
    if (count == 0) return;
    const BurstWeights weights(args);
    const bool primed = args[RunW13] != 0;
#ifdef TRACK3_MOE_P5_COHORTS
#ifdef TRACK3_MOE_P5_TOKEN_WINDOWS
    if (!first_loaded) {
#endif
    ready.wait(p5::HeadReady);
    load_batch_activation(args, first_rows, 0);
#ifdef TRACK3_MOE_P5_TOKEN_WINDOWS
    }
#endif
#elif defined(TRACK3_DRAFT_W2_HARDWARE_COHORTS)
    auto* draft_rows = reinterpret_cast<__gm__ uint32_t*>(ptr_of<int32_t>(args, CubeRows));
    const int first_rows = count > DraftW2Split ? static_cast<int>(__builtin_cce_ld_dev(draft_rows + DraftW2Split * 16 + 1, 0)) : batch_rows;
    load_batch_activation(args, first_rows, 0);
#else
    load_batch_activation(args, batch_rows);
#endif
    for (int i = 0; i < Stages && i < count; ++i) {
        if (!primed) weights.fetch(owner, i, i);
#ifndef TRACK3_MOE_W2_PAIR_RING
        // Same MTE2 stream as both batch loads and the initial weights.
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(i));
#endif
    }
#ifdef TRACK3_MOE_W2_PAIR_RING
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
#endif
    const auto* rows = reinterpret_cast<__gm__ uint64_t*>(ptr_of<int32_t>(args, CubeRows));
    for (int slot = 0; slot < count; ++slot) {
#ifdef TRACK3_MOE_P5_COHORTS
        if (slot == first_count) {
            ready.wait(p5::TailReady);
            load_batch_activation(args, batch_rows-first_rows, first_rows);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        }
#endif
#ifdef TRACK3_DRAFT_W2_HARDWARE_COHORTS
        if (slot == DraftW2Split) {
            wait_intra_block(PIPE_MTE2, DraftW2Intra + 1);
            load_batch_activation(args, batch_rows - first_rows, first_rows);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        }
#endif
        const uint64_t tile = __builtin_cce_ld_dev(const_cast<__gm__ uint64_t*>(rows + slot * 8), 0);
        const int idx = slot % Stages;
        const int start = static_cast<int>(tile >> 32);
        switch (static_cast<int>(tile & 0xffffffff)) {
            case 16: project<16>(args,slot,count,idx,false,owner,start,weights); break;
            case 32: project<32>(args,slot,count,idx,false,owner,start,weights); break;
            default: project<48>(args,slot,count,idx,false,owner,start,weights); break;
        }
    }
}
#else
__aicore__ inline void run(__gm__ int64_t* args,int owner,int count,bool sink = false){
    for (int i = 0; i < Stages && i < count; ++i) {
        // Only the leading weights were submitted in the Shared window.
        if (i >= Lookahead || !args[RunW13]) fetch_weight(args, owner, i, i);
        issue_activation(args, i, i);
    }
    auto* rows=ptr_of<int32_t>(args,CubeRows);
    for(int slot=0;slot<count;++slot){
        const int idx=slot%Stages;
        switch(rows[slot*16]){
            case 16: project<16>(args,slot,count,idx,sink);break;
            case 32: project<32>(args,slot,count,idx,sink);break;
            default: project<48>(args,slot,count,idx,sink);break;
        }
        if(slot+Stages<count){
#if defined(TRACK3_MOE_W2_ISOLATED) && DSV41_PROFILE_MODE == 1
            if (slot+Stages == count-1 && args[48]) {
                auto* stamp = reinterpret_cast<__gm__ uint64_t*>(args[49]);
                stamp[owner * (64 / sizeof(uint64_t))] = get_sys_cnt();
            }
#endif
            wait_flag(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(idx));
            fetch_weight(args, owner, slot+Stages, idx);
            issue_activation(args, slot+Stages, idx);
        }
    }
}
#endif
#ifdef TRACK3_MOE_P5_TOKEN_WINDOWS
__aicore__ inline bool stage_shared_and_weights(
    __gm__ int64_t* args, int owner, int count, const ReadyWords& ready
#ifndef TRACK3_MOE_P5_GROUP_PIPE
    , int first_rows
#endif
) {
    bool first_loaded = false;
    mk2_fused::aic_compute_shared_w2_with_prefetch(args+1, owner*N, [&]() __aicore__ {
        const BurstWeights weights(args);
        // If the prefix is visible, queue its two activation DMAs while
        // Cube computes Shared Down. A late producer never blocks Shared.
#ifdef TRACK3_MOE_P5_GROUP_PIPE
        if (count && ready.read(p5::GroupBase) == ready.epoch) {
            load_batch_activation(args, group_row_end(args, p5::group_end(0, count)), 0);
            first_loaded = true;
        }
#else
        if (count && ready.read(p5::HeadReady) == ready.epoch) {
            load_batch_activation(args, first_rows, 0);
            first_loaded = true;
        }
#endif
        const int first = early_panels(count);
        for (int i = first; i < Lookahead && i < count; ++i) weights.fetch(owner, i, i);
    });
    return first_loaded;
}
#else
__aicore__ inline void stage_shared_and_weights(__gm__ int64_t* args, int owner, int count) {
    mk2_fused::aic_compute_shared_w2_with_prefetch(args+1, owner*N, [&]() __aicore__ {
#ifdef TRACK3_MOE_W2_BATCH_ACTIVATION
        const BurstWeights weights(args);
        for (int i = 0; i < Lookahead && i < count; ++i) weights.fetch(owner, i, i);
#else
        for (int i = 0; i < Lookahead && i < count; ++i) fetch_weight(args, owner, i, i);
#endif
    });
}
#endif
}  // namespace down

#endif

#if defined(__DAV_VEC__)
#ifdef TRACK3_MOE_V7
using FinalWireTile=Tile<TileType::Vec,BF16,Tokens,N,BLayout::RowMajor,Tokens,N,SLayout::NoneBox,512>;
template<bool Finish=false>
#endif
__tf__ __aicore__ inline void restore_row(
    Total::TileDType __out__ out_arg, Total::TileDType __in__ total_arg,
    Raw<MaxRows>::TileDType __in__ raw_arg, uint16_t packed_row, uint16_t token, float coefficient
#ifdef TRACK3_MOE_V7
    , FinalWireTile::TileDType __out__ final_arg={}
#endif
) {
    auto* out = (__ubuf__ float*)__cce_get_tile_ptr(out_arg);
    auto* total = (__ubuf__ float*)__cce_get_tile_ptr(total_arg);
    auto* raw = (__ubuf__ float*)__cce_get_tile_ptr(raw_arg);
#ifdef TRACK3_MOE_V7
    auto* wire = (__ubuf__ BF16*)__cce_get_tile_ptr(final_arg);
#endif
    __VEC_SCOPE__ {
        const MaskReg full=pset_b32(PAT_ALL), half=pset_b32(PAT_VL32);
        RegTensor<float> a,b,c,x,y,z,pa,pb,pc;
        vdup(a,0.0f,full,MODE_ZEROING);
        vdup(b,0.0f,full,MODE_ZEROING);
        vdup(c,0.0f,full,MODE_ZEROING);
        vlds(pa,total,token*N,NORM);
        vlds(pb,total,token*N+64,NORM);
        vlds(pc,total,token*N+128,NORM);
        #pragma unroll
        for(uint16_t i=0;i<6;++i){
            const uint16_t offset=(packed_row*6+i)*N;
            vlds(x,raw,offset,NORM);
            vlds(y,raw,offset+64,NORM);
            vlds(z,raw,offset+128,NORM);
            vadd(a,a,x,full);
            vadd(b,b,y,full);
            vadd(c,c,z,half);
        }
        vmuls(x,a,coefficient,full);
        vmuls(y,b,coefficient,full);
        vmuls(z,c,coefficient,half);
        vadd(a,pa,x,full);
        vadd(b,pb,y,full);
        vadd(c,pc,z,half);
        vsts(a,out,token*N,NORM_B32,full);
        vsts(b,out,token*N+64,NORM_B32,full);
        vsts(c,out,token*N+128,NORM_B32,half);
#ifdef TRACK3_MOE_V7
        if constexpr (Finish) {
            RegTensor<BF16> x16,y16,z16;
            vcvt(x16,a,full,ROUND_R,RS_DISABLE,PART_EVEN);
            vcvt(y16,b,full,ROUND_R,RS_DISABLE,PART_EVEN);
            vcvt(z16,c,half,ROUND_R,RS_DISABLE,PART_EVEN);
            vsts(x16,wire,token*N,PK_B32,full);
            vsts(y16,wire,token*N+64,PK_B32,full);
            vsts(z16,wire,token*N+128,PK_B32,half);
        }
#endif
    }
}

constexpr int RouteSlots = 48, CompactWorkers = 64;
constexpr uint64_t CompactMasksUb = 192*1024, CompactPlanUb = CompactMasksUb+256;
using CompactPlan = Tile<TileType::Vec, int32_t, 1, 16, BLayout::RowMajor, 1, 16>;
static_assert(CompactPlanUb+64 <= PTO_UBUF_SIZE_BYTES);
static_assert(RouteSlots*Tokens/CompactWorkers == 6);

__aicore__ inline void plan_live_rows(__gm__ int64_t* args, int owner, int worker, int count, CompactPlan& plan) {
    using Masks = Tile<TileType::Vec,int32_t,1,RouteSlots,BLayout::RowMajor,1,RouteSlots>;
    using GM = GlobalTensor<int32_t,Shape<1,1,1,1,RouteSlots>,
                            pto::Stride<RouteSlots,RouteSlots,RouteSlots,RouteSlots,1>,Layout::ND>;
    Masks masks; TASSIGN(masks, CompactMasksUb);
    GM source(ptr_of<int32_t>(args, RouteMask));
    TLOAD(masks, source);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    int saved = 0;
    int ordinal = worker;
#ifdef TRACK3_MOE_W2_BATCH_ACTIVATION
    int batch_rows = 0;
#endif
    for (int slot = 0; slot < count; ++slot) {
        unsigned bits = unsigned(masks.GetValue(slot)) & 255;
        bits -= (bits >> 1) & 0x55;
        bits = (bits & 0x33) + ((bits >> 2) & 0x33);
        const int active = (bits + (bits >> 4)) & 15;
#ifdef TRACK3_MOE_W2_BATCH_ACTIVATION
        if (slot % 32 == owner) plan.SetValue(14 + slot/32, batch_rows);
#endif
        if (ordinal < active) {
            plan.SetValue(1+saved, slot*Tokens+ordinal);
#ifdef TRACK3_MOE_W2_BATCH_ACTIVATION
            plan.SetValue(8+saved, batch_rows + ordinal*Components);
#endif
            ++saved;
            ordinal += CompactWorkers;
        }
        ordinal -= active;
#ifdef TRACK3_MOE_W2_BATCH_ACTIVATION
        batch_rows += ((active*Components+15)/16)*16;
#endif
    }
    plan.SetValue(0, saved);
#ifdef TRACK3_MOE_W2_BATCH_ACTIVATION
    plan.SetValue(7, batch_rows);
#endif
}

// A compact route plan gives each slot its own two cache lines. The first
// mixed join already follows this producer and the existing input split.
__aicore__ __attribute__((noinline)) inline void make_restore_rows(__gm__ int64_t* args, int slot
#ifdef TRACK3_MOE_W2_BATCH_ACTIVATION
    , CompactPlan& plan
#endif
) {
    using Meta = Tile<TileType::Vec, int32_t, 1, 16, BLayout::RowMajor, 1, 16>;
    using MetaGM = GlobalTensor<int32_t, Shape<1,1,1,1,16>,
                                     pto::Stride<16,16,16,16,1>, Layout::ND>;
    constexpr auto MetaUb = CompactPlanUb + 64;
    static_assert(MetaUb + 128 <= PTO_UBUF_SIZE_BYTES);
    Meta restore, rows;
    TASSIGN(restore, MetaUb);
    TASSIGN(rows, MetaUb + 64);
    TEXPANDS(restore, 0);
    TEXPANDS(rows, 0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID4);
    const int mask = ptr_of<int32_t>(args, RouteMask)[slot];
    auto* gains = ptr_of<int32_t>(args, RouteWeights) + slot*16;
    int packed = 0;
    for (int token = 0; token < Tokens; ++token) {
        if (mask & (1 << token)) {
            restore.SetValue(packed*2, token);
            restore.SetValue(packed*2+1, gains[token]);
            ++packed;
        }
    }
    for(int i=packed;i<Tokens;++i) restore.SetValue(2*i,-1);
    rows.SetValue(0, ((packed*Components+15)/16)*16);
#if defined(TRACK3_MOE_P5_TOKEN_WINDOWS) && !defined(TRACK3_MOE_P5_GROUP_PIPE)
    rows.SetValue(3, p5::front_window(mask));
#endif
#ifdef TRACK3_MOE_W2_BATCH_ACTIVATION
    rows.SetValue(1, plan.GetValue(14 + slot/32));
    rows.SetValue(2, plan.GetValue(7));
#endif
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID4);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID4);
    MetaGM dst_restore(ptr_of<int32_t>(args, Restore) + slot*16);
    MetaGM dst_rows(ptr_of<int32_t>(args, CubeRows) + slot*16);
    TSTORE(dst_restore, restore);
    TSTORE(dst_rows, rows);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID4);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID4);
    dsb(DSB_DDR);
}

#ifndef TRACK3_MOE_W2_BATCH_ACTIVATION
__aicore__ inline void make_restore_rows(__gm__ int64_t* args, int slot, CompactPlan&) {
    make_restore_rows(args, slot);
}
#endif

__aicore__ inline void combine(__gm__ int64_t* args, int owner, int count) {
    using Out = Tile<TileType::Vec, BF16, Tokens, N, BLayout::RowMajor, Tokens, N, SLayout::NoneBox, 512>;
    using GM = GlobalTensor<BF16, Shape<1,1,1,Tokens,N>,
                                  pto::Stride<Tokens*Hidden,Tokens*Hidden,Tokens*Hidden,Hidden,1>, Layout::ND>;
    constexpr uint64_t RestoreUb = 192 * 1024;
    auto* restore_gm = reinterpret_cast<__gm__ uint8_t*>(ptr_of<int32_t>(args, Restore));
    auto* restore_ub = reinterpret_cast<__ubuf__ int32_t*>(RestoreUb);
    auto* gain_ub = reinterpret_cast<__ubuf__ float*>(RestoreUb);
    // One overlapped MTE2 DMA brings the entire Restore table into UB while
    // waiting on SharedReady (eliminates ~52 sequential uncached LD.IO loads!).
    pto_copy_gm_to_ubuf_align_v2(reinterpret_cast<__ubuf__ uint8_t*>(RestoreUb),
        restore_gm, 0, 1, count * (2 * Tokens * sizeof(int32_t)), 0, 0, false,
        static_cast<uint8_t>(TLoadL2Hint::NotAllocKeep), 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
    Total total; TASSIGN(total, TotalUb);

    wait_intra_block(PIPE_V, SharedReady);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID5);
    for (int slot = 0; slot < count; ++slot) {
        Raw<MaxRows> raw; TASSIGN(raw,(slot&1) ? RawOther : RawUb);
        if(slot&1)wait_intra_block(PIPE_V,Ready+2);
        else wait_intra_block(PIPE_V, Ready);
        for (int packed = 0; packed < Tokens; ++packed) {
            const int index = 2*(slot*Tokens + packed);
            const int token = restore_ub[index];
            if (token < 0) break;
            restore_row(total.data(), total.data(), raw.data(), packed, token, gain_ub[index + 1]);
        }
        if(slot&1)set_intra_block(PIPE_V,Free+2);
        else set_intra_block(PIPE_V, Free);
    }
    Out out; TASSIGN(out, OutUb);
    TCVT(out, total, RoundMode::CAST_RINT);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    auto* destination = ptr_of<BF16>(args, Wire) + __builtin_cce_ld_dev(args + WireRow, 0) * Hidden + owner * N;
#if defined(DSV41_ONEHOP_W2_WIRE)
    // The receiving AIVs pull this tile directly after the producer receipt.
    pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint8_t*>(destination),
        reinterpret_cast<__ubuf__ uint8_t*>(out.data()), 0, Tokens, N * sizeof(BF16), 12,
        Hidden * sizeof(BF16), N * sizeof(BF16));
#else
    GM wire(destination);
    TSTORE(wire, out);
#endif
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    dsb(DSB_DDR);
}
#endif
}  // namespace track3::moe

#ifdef TRACK3_TARGET_MOE_HYBRID
#include "kernel_support/route_a.hpp"
#ifdef TRACK3_MOE_V7
#include "kernel_support/hybrid_scatter.hpp"
#else
#include "kernel_support/hybrid.hpp"
#endif
#endif

namespace track3::moe {

#ifdef TRACK3_MOE_W2_ISOLATED
// Only built by the single-card fixture. Both arms reuse the GM activations
// from a preceding complete MoE. Sink has no UB reader; the FIX pipe still
// produces and retires every tile into its original alternating UB banks.
__aicore__ inline void run_w2_isolated(__gm__ int64_t* args, int owner, int role, bool sink) {
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    const int count = ptr_of<int32_t>(args, Experts)[0];
    if (!stripe_configured(args) || args[RunW13] || count <= W2Stages || count > MaxRows) {
        write_fault(args, owner, role, -102);
        return;
    }
    PhaseTrace trace(args, owner, role, count);
#if defined(__DAV_CUBE__)
    shared_down(args, owner);
    set_flag(PIPE_FIX, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_FIX, PIPE_S, EVENT_ID7);
#endif
    mark_phase(trace, dsv41_k7::kStageMk2Shared);
    SYNCALL<SyncCoreType::Mix>();
    mark_phase(trace, dsv41_k7::kStageMk2Shared);
#if defined(__DAV_CUBE__)
    down::run(args, owner, count, sink);
    if (!sink) {
        wait_intra_block(PIPE_FIX, Free);
        wait_intra_block(PIPE_FIX, Free+2);
    }
    set_flag(PIPE_FIX, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_FIX, PIPE_S, EVENT_ID7);
    if (sink) StripePublisher{args}(ptr_of<BF16>(args, Wire), owner, Tokens, N);
#elif defined(__DAV_VEC__)
    set_mask_norm();
    set_vector_mask(-1, -1);
    if (role == 1 && !sink) {
        combine(args, owner, count);
        StripePublisher{args}(ptr_of<BF16>(args, Wire), owner, Tokens, N);
    } else {
        wait_intra_block(PIPE_S, SharedReady);
    }
#endif
    mark_phase(trace, dsv41_k7::kStageMk2Routed);
    SYNCALL<SyncCoreType::Mix>();
    mark_phase(trace, dsv41_k7::kStageMk2Routed);
}
#endif

// args[0..26] use the Track B production leaf ABI. The default build expects
// compact W2 payload/scales (23,040/1,440 B per owner). The padded control
// expects 25,600/1,600 B per owner. Both compute with a K320 Cube operand.
// All 32 Cube + 64 Vector lanes must call the leaf with the same tensor packet.
template <bool FrontPrepared = false, bool JoinTail = true, typename PublishStripe>
__aicore__ inline uint32_t run(__gm__ int64_t* args, int owner, int role, const PublishStripe& publish, dsv41_k7::EngineProgress progress = {}) {
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
#ifdef TRACK3_DRAFT_W2_HARDWARE_COHORTS
    const bool planned = args[dsv41_k7::draft::kPipelineLayoutArg] != 0;
    auto* header = ptr_of<int32_t>(args, Experts);
    const int count = __builtin_cce_ld_dev(header, 0);
    const int batch_rows = planned ? __builtin_cce_ld_dev(header + 1, 0) : 0;
    const int jobs = planned ? __builtin_cce_ld_dev(header + 2, 0) : 0;
    if (planned && (count <= 0 || count > dsv41_k7::draft::kDraftRouteEdges ||
                    jobs < count || jobs > dsv41_k7::draft::kDraftRouteEdges ||
                    batch_rows < count * 16 || batch_rows > W2BatchRows || batch_rows % 16)) {
        write_fault(args, owner, role, -103);
        return 0;
    }
#else
    const int count = ptr_of<int32_t>(args, Experts)[0];
#endif
    if (count < 0 || count > MaxRows) {
        write_fault(args, owner, role, count < 0 ? count : -count);
        return 0;
    }
    PhaseTrace trace(args, owner, role, count);
    progress.mark(dsv41_k7::EnginePhasePoint::kMoeW13, static_cast<uint32_t>(count));
#ifdef TRACK3_MOE_P5_COHORTS
    if (!args[RunW13] || !args[p5::ControlArg]) {
        write_fault(args, owner, role, -105);
        return 0;
    }
    ReadyWords ready(args);
    ready.progress = progress;
#ifdef TRACK3_MOE_P5_GROUP_PIPE
    if constexpr (FrontPrepared) ready.epoch = ready.read(p5::Epoch);
    else
#endif
        if (owner == 0 && role == 1) ready.publish(p5::Epoch, ready.read(p5::Epoch) + 1);
#ifdef TRACK3_MOE_P5_SMALL_UNION
    const int first_count = p5::head_count(count);
#else
    const int first_count = count < p5::HeadSlots ? count : p5::HeadSlots;
#endif
#endif
#if defined(__DAV_CUBE__) && defined(TRACK3_MOE_P5_TOKEN_WINDOWS)
    bool first_loaded = false;
#ifndef TRACK3_MOE_P5_GROUP_PIPE
    int first_rows = 0;
#endif
#elif defined(__DAV_CUBE__) && defined(TRACK3_MOE_EARLY_W2_STAGE)
    bool staged_w2 = false;
#endif
    if (args[RunW13]) {
#ifdef TRACK3_DRAFT_SINGLE_WAVE_W13
        // The measured small unions can cover each expert in three
        // N96 panels without a second Cube wave.
        const bool single_wave = 3 * count <= 32;
        const bool six_panels = args[dsv41_k7::draft::kPipelineLayoutArg] && count == 5;
        const int micro_slot = owner / 6, micro_panel = owner % 6;
        const int micro_col = micro_panel < 3 ? micro_panel * 64 : 192 + (micro_panel - 3) * 32;

#endif
#ifndef TRACK3_MOE_W13_FLAT
        const bool narrow = count > 16 && count <= 21;
        const bool whole = count >= 26;
        const int whole_jobs = count < 32 ? count : 32;
        const bool split_tail = count > 32 && count <= 42;
        const int panels = split_tail ? 3 : 2;
        const int tail_job = owner < panels*(count - whole_jobs) ? owner : -1;
        const int first = w13_job(owner, count, 0, narrow);
#endif
#if defined(__DAV_CUBE__)
        auto* experts = ptr_of<int32_t>(args, ExpertIndex);
#ifdef TRACK3_MOE_W13_FLAT
        if (owner < 3*count) {
            const int expert = experts[owner/3];
            switch (owner%3) {
                case 0: grouped_w13::prime_first_w13<96,0>(args, expert); break;
                case 1: grouped_w13::prime_first_w13<96,96>(args, expert); break;
                default: grouped_w13::prime_first_w13<96,192>(args, expert); break;
            }
        }
#else
#ifdef TRACK3_DRAFT_SINGLE_WAVE_W13
        if (six_panels) {
            if (owner < 30) {
                const int expert = experts[micro_slot];
                switch (micro_panel) {
                    case 0: grouped_w13::prime_first_w13<64,0,384>(args, expert); break;
                    case 1: grouped_w13::prime_first_w13<64,64,384>(args, expert); break;
                    case 2: grouped_w13::prime_first_w13<64,128,384>(args, expert); break;
                    case 3: grouped_w13::prime_first_w13<32,192,384>(args, expert); break;
                    case 4: grouped_w13::prime_first_w13<32,224,384>(args, expert); break;
                    case 5: grouped_w13::prime_first_w13<32,256,384>(args, expert); break;
                }
            }
            // The first tile must use the same N slice as the later tiles.
        } else if (single_wave) {
            if (owner < 3 * count) {
                const int expert = experts[owner / 3];
                switch (owner % 3) {
                    case 0: grouped_w13::prime_first_w13<96, 0, 384>(args, expert); break;
                    case 1: grouped_w13::prime_first_w13<96, 96, 384>(args, expert); break;
                    default: grouped_w13::prime_first_w13<96, 192, 384>(args, expert); break;
                }
            }
        } else
#endif
        if (whole) {
            if (owner < whole_jobs) grouped_w13::prime_first_w13<288,0>(args, experts[owner]);
        } else if (first >= 0) {
            const int expert = experts[first/2];
            if (narrow) {
                if (first & 1) grouped_w13::prime_first_w13<192,96>(args, expert);
                else grouped_w13::prime_first_w13<96,0>(args, expert);
            } else {
                if (first & 1) grouped_w13::prime_first_w13<160,128>(args, expert);
                else grouped_w13::prime_first_w13<128,0>(args, expert);
            }
        }
#endif
#ifdef TRACK3_MOE_P5_TOKEN_WINDOWS
        const down::BurstWeights early_weights(args);
        const int early = down::early_panels(count);
        for (int slot = 0; slot < early; ++slot) early_weights.fetch(owner, slot, slot);
#endif
#elif defined(__DAV_VEC__)
        set_mask_norm();
        set_vector_mask(-1, -1);
        CompactPlan plan; TASSIGN(plan, CompactPlanUb);
#ifdef TRACK3_DRAFT_W2_HARDWARE_COHORTS
        if (!planned) {
            plan_live_rows(args, owner, owner * 2 + role - 1, count, plan);
            if (role == 2 && owner < count) make_restore_rows(args, owner, plan);
        }
        int panels_left[2] = {};
        if (planned && role == 1) {
            if (six_panels) {
                if (owner < 30) ++panels_left[micro_slot >= DraftW2Split];
            } else if (single_wave) {
                if (owner < 3 * count) ++panels_left[owner / 3 >= DraftW2Split];
            } else {
                for (int wave = 0; wave < 3; ++wave) {
                    const int job = w13_job(owner, count, wave, narrow);
                    if (job < 0) break;
                    ++panels_left[job / 2 >= DraftW2Split];
                }
            }
        }
        if (planned) {
            for (int cohort = 0; cohort < 2; ++cohort)
                if (!panels_left[cohort])
                    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, DraftW13Flag + cohort));
        }
#endif
#ifdef TRACK3_MOE_P5_COHORTS
        const int tail_owners = panels*(count-whole_jobs) < 32 ? panels*(count-whole_jobs) : 32;
        int worker = role == 2 ? owner : (owner >= tail_owners ? 32+owner-tail_owners : 64-tail_owners+owner);
#ifdef TRACK3_MOE_P5_TOKEN_WINDOWS
        if (p5::small_union(count)) worker = p5::compact_worker_small(count, first_count, owner, role);
#endif
        plan_live_rows(args, owner, worker, count, plan);
        if (role == 2)
            for (int slot = owner; slot < count; slot += 32) {
                make_restore_rows(args, slot, plan);
#ifdef TRACK3_MOE_P5_GROUP_PIPE
                if constexpr (FrontPrepared) ready.publish(p5::MetaBase + slot, ready.epoch);
#endif
            }
#ifdef TRACK3_MOE_P5_TOKEN_WINDOWS
        if constexpr (!FrontPrepared) {
            const int token = owner*2 + role - 1;
            if (token < Tokens) grouped_w13::prepare_front(args, token);
        }
#else
        if (plan.GetValue(7) <= p5::FrontRows) {
            auto* masks = ptr_of<int32_t>(args, RouteMask);
            const int work = plan.GetValue(0);
            for (int i = 0; i < work; ++i) {
                const int job = plan.GetValue(1+i);
                const unsigned mask = masks[job/Tokens] & 255;
                const int routes = p5::route_count(mask);
                const int packed = job%Tokens;
                int ordinal = packed;
                int token = 0;
                for (; token < Tokens; ++token)
                    if ((mask & (1 << token)) && ordinal-- == 0) break;
                const int padding = packed+1 == routes ? p5::physical_rows(routes) - routes*Components : 0;
                grouped_w13::prepare_front(args, token, plan.GetValue(8+i), padding);
            }
        }
#endif
#else
        const int worker = owner*2 + (role - 1);
#ifndef TRACK3_DRAFT_TOKEN_WINDOWS
        if (worker < Tokens) grouped_w13::prepare_front(args, worker);
#endif
#endif
#endif
#if defined(TRACK3_MOE_PHASE_FRONTIERS) && DSV41_PROFILE_MODE == 1
        mark_phase(trace, dsv41_k7::kStageMk2Routed);
#endif
#ifdef TRACK3_MOE_P5_GROUP_PIPE
        if constexpr (!FrontPrepared) SYNCALL<SyncCoreType::Mix>();
#elif !defined(TRACK3_DRAFT_TOKEN_WINDOWS)
        SYNCALL<SyncCoreType::Mix>();
#endif
        mark_phase(trace, dsv41_k7::kStageMk2Routed);
#ifdef TRACK3_MOE_P5_COHORTS
#ifdef TRACK3_MOE_P5_GROUP_PIPE
        if constexpr (!FrontPrepared) ready.epoch = ready.read(p5::Epoch);
#else
        ready.epoch = ready.read(p5::Epoch);
#endif
#ifndef TRACK3_MOE_P5_GROUP_PIPE
        const int rows = count ? ptr_of<int32_t>(args, CubeRows)[2] : 0;
        if (!ready.epoch || rows < count*16 || rows > p5::FrontRows || rows % 16) {
            write_fault(args, owner, role, -106);
            return 0;
        }
#endif
#endif
#if defined(__DAV_CUBE__)
#ifdef TRACK3_MOE_W13_FLAT
        // A cluster gets at most one more N96 panel than any peer. K
        // reductions stay entirely on that AIC and the result stays local.
        if (owner < 3*count) {
            grouped_w13::load_x4(args);
            for (int tile = owner; tile < 3*count; tile += 32)
                cube_panel<96>(args, tile/3, experts[tile/3], (tile%3)*96, tile != owner);
            wait_intra_block(PIPE_FIX, grouped_w13::Free);
        }
#else
#ifdef TRACK3_DRAFT_SINGLE_WAVE_W13
        if (six_panels) {
            if (owner < 30) {
                if (micro_panel < 3)
                    draft_window_panel<64,384>(args, micro_slot, experts[micro_slot], micro_col, false);
                else
                    draft_window_panel<32,384>(args, micro_slot, experts[micro_slot], micro_col, false);
                wait_intra_block(PIPE_FIX, grouped_w13::Free);
#if DSV41_PROFILE_MODE == 1
                if (args[dsv41_k7::draft::kPipelinePanelHitsArg]) {
                    auto* hits = reinterpret_cast<__gm__ uint32_t*>(args[dsv41_k7::draft::kPipelinePanelHitsArg]);
                    __builtin_cce_st_dev(1u, hits + owner * 16, 0);
                }
#endif
            }
        } else if (single_wave) {
            if (owner < 3 * count) {
                // Keep the original N128/N160 path's K384 MADs and K128 tail.
#ifdef TRACK3_DRAFT_TOKEN_WINDOWS
                draft_window_panel<96, 384>(args, owner / 3, experts[owner / 3], (owner % 3) * 96, false);
#else
                grouped_w13::load_x4(args);
                grouped_w13::w13_cube<96, 288, false, grouped_w13::Rows, 384>(
                    args, experts[owner / 3], (owner % 3) * 96, false);
#endif
                wait_intra_block(PIPE_FIX, grouped_w13::Free);
            }
        } else
#endif
        if (whole) {
            if (owner < whole_jobs) {
#ifndef TRACK3_MOE_P5_ROUTE_M
                grouped_w13::load_x4(args);
#endif
#ifdef TRACK3_MOE_W13_TAIL_PIPE
#ifdef TRACK3_MOE_P5_ROUTE_M
                const int next_expert = split_tail && tail_job >= 0 ? experts[32 + tail_job/3] : -1;
                cube_full<true>(args, owner, experts[owner], next_expert, next_expert >= 0 ? 96*(tail_job%3) : 0);
#else
                if (split_tail && tail_job >= 0)
                    cube_full<true>(args, owner, experts[owner], experts[32 + tail_job/3], 96*(tail_job%3));
                else
                cube_full(args, owner, experts[owner]);
#endif
#else
                cube_full(args, owner, experts[owner]);
#endif
                wait_intra_block(PIPE_FIX, grouped_w13::Free + LaneOffset);
                if (tail_job >= 0) {
                    const int slot = 32 + tail_job / panels;
                    const int expert = experts[slot];
                    if (split_tail) {
#ifdef TRACK3_MOE_W13_TAIL_PIPE
                        cube_panel<96,true>(args, slot, expert, 96*(tail_job%3), true);
#else
                        cube_panel<96>(args, slot, expert, 96*(tail_job%3), true);
#endif
                    }
                    else if (tail_job & 1) cube_panel<160>(args, slot, expert, 128, true);
                    else cube_panel<128>(args, slot, expert, 0, true);
                }
                wait_intra_block(PIPE_FIX, grouped_w13::Free);
            }
        } else if (first >= 0) {
#if !defined(TRACK3_MOE_P5_ROUTE_M) && !defined(TRACK3_DRAFT_TOKEN_WINDOWS)
            grouped_w13::load_x4(args);
#endif
#ifdef TRACK3_MOE_P5_W13_PAIR_PREFETCH
            const bool chain = p5::paired_panels(count, owner);
#else
            constexpr bool chain = false;
#endif
            for (int wave = 0; wave < 3; ++wave) {
                const int job = w13_job(owner, count, wave, narrow);
                if (job < 0) break;
                const int expert = experts[job/2];
                if (narrow) {
                    if (job & 1) cube_panel<192>(args, job/2, expert, 96, wave != 0);
                    else cube_panel<96>(args, job/2, expert, 0, wave != 0);
                } else {
                    if (job & 1) cube_panel<160>(args, job/2, expert, 128, wave != 0, chain);
                    else cube_panel<128>(args, job/2, expert, 0, wave != 0, chain);
                }
            }
            wait_intra_block(PIPE_FIX, grouped_w13::Free);
        }
#endif
#elif defined(__DAV_VEC__)
#if !defined(TRACK3_MOE_P5_COHORTS) && !defined(TRACK3_DRAFT_W2_HARDWARE_COHORTS)
        // Build the per-lane work list in private UB while the first W13
        // tiles run. No host plan or cross-core publication is required.
        const int compact_worker = count > 21 && count <= 28 ?
                                   owner + 32*(role - 1) : worker;
        plan_live_rows(args, owner, compact_worker, count, plan);
#endif
        const auto execute_panel = [&](int slot, int col, int panel, uint16_t width) __aicore__ {
            vector_panel(args, slot, col, panel, width
#ifdef TRACK3_MOE_P5_COHORTS
                         , ready
#endif
            );
#ifdef TRACK3_DRAFT_W2_HARDWARE_COHORTS
            const int cohort = slot >= DraftW2Split;
            if (planned && --panels_left[cohort] == 0) {
                PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
                dsb(DSB_DDR);
                ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, DraftW13Flag + cohort));
            }
#endif
        };
#ifdef TRACK3_MOE_W13_FLAT
        if (role == 1) {
            for (int tile = owner; tile < 3*count; tile += 32)
                execute_panel(tile/3, (tile%3)*96, tile%3, 96);
        } else {
            for (int slot = owner; slot < count; slot += 32) make_restore_rows(args, slot, plan);
        }
#else
#ifdef TRACK3_DRAFT_SINGLE_WAVE_W13
        if (six_panels) {
            if (role == 1 && owner < 30)
                execute_panel(micro_slot, micro_col, micro_panel, micro_panel < 3 ? 64 : 32);
        } else if (single_wave) {
            if (role == 1) {
                if (owner < 3 * count) execute_panel(owner / 3, (owner % 3) * 96, owner % 3, 96);
            }
#ifndef TRACK3_DRAFT_W2_HARDWARE_COHORTS
            else if (owner < count) {
                make_restore_rows(args, owner, plan);
            }
#endif
        } else
#endif
        if (whole) {
            if ((role - 1) == 0) {
                if (owner < whole_jobs) execute_panel(owner, 0, 0, 128);
                if (tail_job >= 0) {
                    const int slot = 32 + tail_job/panels;
                    if (split_tail) execute_panel(slot, 96*(tail_job%3), tail_job%3, 96);
                    else if (tail_job & 1) execute_panel(slot, 128, 1, 160);
                    else execute_panel(slot, 0, 0, 128);
                }
            } else {
#if !defined(TRACK3_MOE_P5_COHORTS) && !defined(TRACK3_DRAFT_W2_HARDWARE_COHORTS)
                for (int slot = owner; slot < count; slot += 32) make_restore_rows(args, slot, plan);
#endif
                if (owner < whole_jobs) execute_panel(owner, 128, 1, 160);
            }
        } else if ((role - 1) == 0) {
            for (int wave = 0; wave < 3; ++wave) {
                const int job = w13_job(owner, count, wave, narrow);
                if (job < 0) break;
                const int slot = job/2;
                if (narrow) {
                    if (job & 1) execute_panel(slot, 96, 1, 192);
                    else execute_panel(slot, 0, 0, 96);
                } else {
                    if (job & 1) execute_panel(slot, 128, 1, 160);
                    else execute_panel(slot, 0, 0, 128);
                }
            }
        } else {
#if !defined(TRACK3_MOE_P5_COHORTS) && !defined(TRACK3_DRAFT_W2_HARDWARE_COHORTS)
            for (int slot = owner; slot < count; slot += 32) make_restore_rows(args, slot, plan);
#endif
        }
#endif
#endif
#if defined(TRACK3_MOE_PHASE_FRONTIERS) && DSV41_PROFILE_MODE == 1
        mark_phase(trace, dsv41_k7::kStageMk2Routed);
#endif
#if defined(__DAV_CUBE__) && defined(TRACK3_DRAFT_TOKEN_WINDOWS)
        // The local W13 credits have retired. Stage private W2 weights
        // while the remaining workers retire their W13 outputs.
        pipe_barrier(PIPE_ALL);
        down::stage_shared_and_weights(args, owner, count);
#endif
#if defined(__DAV_CUBE__) && defined(TRACK3_MOE_EARLY_W2_STAGE) && !defined(TRACK3_MOE_W13_FLAT) && !defined(TRACK3_MOE_P5_TOKEN_WINDOWS)
        // An idle or whole-only AIC can start while the other clusters
        // retire their W13 tails. The shared/W2 buffers reuse local L1 and
        // L0, so fence local pipes before reusing them, without a chip join.
        if (whole && (owner >= whole_jobs || (count > 32 && tail_job < 0))) {
            pipe_barrier(PIPE_ALL);
            down::stage_shared_and_weights(args, owner, count);
            staged_w2 = true;
        }
#endif
#if defined(TRACK3_DRAFT_TOKEN_WINDOWS)
#if defined(__DAV_VEC__)
        if (!planned) SYNCALL<SyncCoreType::AIVOnly>();
#endif
#elif !defined(TRACK3_MOE_P5_COHORTS)
        SYNCALL<SyncCoreType::Mix>();
#endif
        mark_phase(trace, dsv41_k7::kStageMk2Routed);
#if defined(__DAV_CUBE__)
#if defined(TRACK3_DRAFT_TOKEN_WINDOWS)
        // W2 weights are already in the private slots.
#elif defined(TRACK3_MOE_P5_TOKEN_WINDOWS)
        pipe_barrier(PIPE_ALL);
#ifdef TRACK3_MOE_P5_GROUP_PIPE
        first_loaded = down::stage_shared_and_weights(args, owner, count, ready);
#else
        const auto* row_metadata = ptr_of<int32_t>(args, CubeRows);
        first_rows = first_count == count ? (count ? row_metadata[2] : 0) : row_metadata[first_count*16+1];
        first_loaded = down::stage_shared_and_weights(args, owner, count, ready, first_rows);
#endif
#else
#ifdef TRACK3_MOE_EARLY_W2_STAGE
        if (!staged_w2) {
#endif
#ifdef TRACK3_MOE_P5_COHORTS
            pipe_barrier(PIPE_ALL);
#endif
            down::stage_shared_and_weights(args, owner, count);
#ifdef TRACK3_MOE_EARLY_W2_STAGE
        }
#endif
#endif
#elif defined(__DAV_VEC__)
        auto* map = ptr_of<int32_t>(args, Restore);
#ifdef TRACK3_DRAFT_W2_HARDWARE_COHORTS
        int own_cohort = -1;
        if (planned) {
            auto* rows = ptr_of<int32_t>(args, CubeRows);
            const bool compact = count && role == 2 && owner < rows[3];
            const int job = compact ? rows[owner / 8 * 16 + 4 + owner % 8] : 0;
            const int slot = job / Tokens;
            if (compact) own_cohort = slot >= DraftW2Split;
            for (int cohort = 0; cohort < 2; ++cohort) {
                if (cohort != own_cohort)
                    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, DraftW2Flag + cohort));
            }
            if (compact) {
                wait_flag_dev(PIPE_S, DraftW13Flag + own_cohort);
                grouped_w13::compact_token<288,320>(args, slot, job % Tokens, map[2 * job],
                    narrow ? 3 : 4, single_wave, rows[slot * 16 + 1] + (job % Tokens) * Components);
                PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
                dsb(DSB_DDR);
                ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, DraftW2Flag + own_cohort));
            }
        } else {
#endif
#ifdef TRACK3_MOE_W2_BATCH_ACTIVATION
        const int work = plan.GetValue(7) <= W2BatchRows ? plan.GetValue(0) : 0;
#else
        const int work = plan.GetValue(0);
#endif
#ifdef TRACK3_DRAFT_W2_HARDWARE_COHORTS
        int final_job[2] = {-1, -1};
        for (int i = 0; i < work; ++i) {
            const int cohort = plan.GetValue(1+i) / Tokens >= DraftW2Split;
            final_job[cohort] = i;
        }
        for (int cohort = 0; cohort < 2; ++cohort) {
            if (final_job[cohort] < 0)
                ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, DraftW2Flag + cohort));
        }
#endif
        for (int i = 0; i < work; ++i) {
            const int job = plan.GetValue(1+i);
            const int slot = job / Tokens;
#ifdef TRACK3_MOE_P5_GROUP_PIPE
            if constexpr (FrontPrepared) ready.wait(p5::MetaBase + slot);
#endif
            const int token = map[2*job];
#ifdef TRACK3_MOE_W2_BATCH_ACTIVATION
            const int output_row = plan.GetValue(8+i);
#else
            constexpr int output_row = 0;
#endif
#ifdef TRACK3_MOE_W13_FLAT
            grouped_w13::compact_token<288,320>(args, slot, job % Tokens, token, 3, true, output_row);
#else
#ifdef TRACK3_DRAFT_SINGLE_WAVE_W13
            const bool three_panels = single_wave || (split_tail && slot >= 32);
#else
            const bool three_panels = split_tail && slot >= 32;
#endif
#ifdef TRACK3_MOE_P5_COHORTS
            for (int panel = 0; panel < (three_panels ? 3 : 2); ++panel) ready.wait(p5::panel(slot,panel));
#endif
            grouped_w13::compact_token<288,320>(
                args, slot, job % Tokens, token, narrow ? 3 : 4, three_panels, output_row);
#endif
#ifdef TRACK3_MOE_P5_COHORTS
            set_flag(PIPE_MTE3, PIPE_S, EVENT_ID6);
            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID6);
            dsb(DSB_DDR);
            ready.publish(p5::route(slot,job%Tokens), ready.epoch);
#endif
#ifdef TRACK3_DRAFT_W2_HARDWARE_COHORTS
            const int cohort = slot >= DraftW2Split;
            if (i == final_job[cohort]) {
                PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
                dsb(DSB_DDR);
                ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, DraftW2Flag + cohort));
            }
#endif
        }
#ifdef TRACK3_DRAFT_W2_HARDWARE_COHORTS
        }
        wait_flag_dev(PIPE_S, DraftW2Flag);
        if (role == 1) set_intra_block(PIPE_S, DraftW2Intra);
        wait_flag_dev(PIPE_S, DraftW2Flag + 1);
        if (role == 1 && count > DraftW2Split) set_intra_block(PIPE_S, DraftW2Intra + 1);
        if (planned) {
            for (int cohort = 0; cohort < 2; ++cohort)
                if (cohort != own_cohort) wait_flag_dev(PIPE_S, DraftW13Flag + cohort);
        }
#endif
#ifdef TRACK3_MOE_P5_COHORTS
#ifdef TRACK3_MOE_P5_GROUP_PIPE
        constexpr int coordinator = 0;
#elif defined(TRACK3_MOE_P5_SMALL_UNION)
        // AIV1 worker 0 compacts the first route. The head publisher
        // must not do a tail route or its own tail panel before publishing.
        const int coordinator = p5::coordinator(count);
#else
        constexpr int coordinator = p5::HeadSlots - 1;
#endif
        if (owner == coordinator && role == 2) {
            auto* masks = ptr_of<int32_t>(args, RouteMask);
#ifdef TRACK3_MOE_P5_GROUP_PIPE
            for (int first = 0, group = 0; first < count; ++group) {
                const int end = p5::group_end(first, count);
                for (int slot = first; slot < end; ++slot) {
                    const int routes = p5::route_count(masks[slot]);
                    for (int row = 0; row < routes; ++row) ready.wait(p5::route(slot,row));
                }
                ready.publish(p5::GroupBase + group, ready.epoch);
                first = end;
            }
#else
            for (int cohort = 0; cohort < 2; ++cohort) {
                const int start = cohort ? first_count : 0;
                const int end = cohort ? count : first_count;
                for (int slot = start; slot < end; ++slot) {
                    const int routes = p5::route_count(masks[slot]);
                    for (int row = 0; row < routes; ++row) ready.wait(p5::route(slot,row));
                }
                ready.publish(cohort ? p5::TailReady : p5::HeadReady, ready.epoch);
            }
#endif
        }
#else
        // All six possible pages retire together before publishing compact outputs.
        set_flag(PIPE_MTE3,PIPE_S,EVENT_ID6);
        wait_flag(PIPE_MTE3,PIPE_S,EVENT_ID6);
        dsb(DSB_DDR);
#endif
#endif
#if defined(TRACK3_MOE_PHASE_FRONTIERS) && DSV41_PROFILE_MODE == 1
        mark_phase(trace, dsv41_k7::kStageMk2Shared);
#endif
#if defined(__DAV_CUBE__) && defined(TRACK3_DRAFT_W2_HARDWARE_COHORTS)
        wait_intra_block(PIPE_S, DraftW2Intra);
#elif !defined(TRACK3_MOE_P5_COHORTS) && !defined(TRACK3_DRAFT_W2_HARDWARE_COHORTS)
        SYNCALL<SyncCoreType::Mix>();
#endif
        mark_phase(trace, dsv41_k7::kStageMk2Shared);
    }
    progress.mark(dsv41_k7::EnginePhasePoint::kMoeW2, static_cast<uint32_t>(count));
#if defined(TRACK3_MOE_W2_BATCH_ACTIVATION) && !defined(TRACK3_MOE_P5_GROUP_PIPE)
#ifdef TRACK3_DRAFT_W2_HARDWARE_COHORTS
    const int retired_rows = planned ? batch_rows : (count ? ptr_of<int32_t>(args, CubeRows)[2] : 0);
    // The native v4 path validated before any W13/W2 tickets. Retain the
    // legacy row lookup for standalone callers of the older ABI.
    if (!planned && (retired_rows < count*16 || retired_rows > W2BatchRows || retired_rows % 16)) {
#else
    const int retired_rows = count ? ptr_of<int32_t>(args, CubeRows)[2] : 0;
    if (retired_rows < count*16 || retired_rows > W2BatchRows || retired_rows % 16) {
#endif
        write_fault(args, owner, role, -103);
        return 0;
    }
#endif
#if defined(__DAV_CUBE__)
    shared_down(args, owner);
#if defined(TRACK3_MOE_P5_GROUP_PIPE)
    down::run(args, owner, count, ready, first_loaded);
#elif defined(TRACK3_MOE_P5_COHORTS)
#ifdef TRACK3_MOE_P5_TOKEN_WINDOWS
    down::run(args, owner, count, retired_rows, first_count, first_rows, ready, first_loaded);
#else
    const int first_rows = first_count == count ? retired_rows : ptr_of<int32_t>(args, CubeRows)[first_count*16+1];
    down::run(args, owner, count, retired_rows, first_count, first_rows, ready);
#endif
#elif defined(TRACK3_MOE_W2_BATCH_ACTIVATION)
    down::run(args, owner, count, retired_rows);
#else
    down::run(args, owner, count);
#endif
    progress.mark(dsv41_k7::EnginePhasePoint::kMoeWire, count > 0 ? Free : 0);
    // The last even and odd slots have no subsequent writer to consume their tickets.
    if (count > 0) wait_intra_block(PIPE_FIX, Free);
    if (count > 1) wait_intra_block(PIPE_FIX, Free+2);
#elif defined(__DAV_VEC__)
    set_mask_norm();
    set_vector_mask(-1, -1);
    if ((role - 1) == 0) {
        combine(args, owner, count);
        publish(ptr_of<BF16>(args, Wire) + args[WireRow] * Hidden, owner, Tokens, N);
    } else {
        wait_intra_block(PIPE_S, SharedReady);
#if !defined(TRACK3_PADDED_W2_CONTROL) && !defined(TRACK3_MOE_W2_BURST)
        tail::prepare_scales(args, owner, count);
        tail::publish_scales(count);
#endif
    }
#endif
#if defined(TRACK3_MOE_PHASE_FRONTIERS) && DSV41_PROFILE_MODE == 1
    mark_phase(trace, dsv41_k7::kStageMk2Routed);
#endif
    if constexpr (JoinTail) {
#ifdef TRACK3_DRAFT_W2_HARDWARE_COHORTS
        // The H1 notice producers acquire this wire on their own credit.
        if (!args[dsv41_k7::draft::kPipelineLayoutArg])
#endif
            SYNCALL<SyncCoreType::Mix>();
    }
    mark_phase(trace, dsv41_k7::kStageMk2Routed);
    return static_cast<uint32_t>(count);
}

}  // namespace track3::moe

#ifdef TRACK3_DRAFT_W2_HARDWARE_COHORTS
#include "kernel_support/draft_direct.hpp"
#endif

namespace dsv41_k7::moe {
#ifdef TRACK3_DRAFT_COMPACT_LEAF
__aicore__ void prepare_draft_moe_token(uint64_t moe_pkt, int token)
{
#ifdef __DAV_VEC__
    grouped_w13::prepare_front(reinterpret_cast<__gm__ int64_t*>(moe_pkt), token);
#endif
}

__aicore__ uint32_t run_draft_w13_cube(uint64_t moe_pkt, int cluster)
{
#if defined(__DAV_CUBE__)
    auto* args = reinterpret_cast<__gm__ int64_t*>(moe_pkt);
    if (!track3::stripe_configured(args)) {
        track3::write_fault(args, cluster, 0, -101);
        return 0;
    }
#ifdef TRACK3_MOE_E2E_BURST
    if (args[kW2BurstLayoutArg] != kW2BurstLayout) {
        track3::write_fault(args, cluster, 0, -104);
        return 0;
    }
#endif
    return track3::moe::draft_direct::run_w13_cube(args, cluster);
#else
    (void)moe_pkt; (void)cluster;
    return 0;
#endif
}

__aicore__ void run_draft_w2_cube(uint64_t moe_pkt, int cluster, uint32_t count)
{
#if defined(__DAV_CUBE__)
    track3::moe::draft_direct::run_w2_cube(reinterpret_cast<__gm__ int64_t*>(moe_pkt),
                                           cluster, static_cast<int>(count));
#else
    (void)moe_pkt; (void)cluster; (void)count;
#endif
}

__aicore__ uint32_t run_draft_mk2_tp8_s8(uint64_t moe_pkt, int cluster, int role) {
#else
__aicore__ uint32_t run_mk2_tp8_s8(uint64_t moe_pkt, int cluster, int role, EngineProgress progress) {
#endif
    auto* args = reinterpret_cast<__gm__ int64_t*>(moe_pkt);
    if (!track3::stripe_configured(args)) {
        track3::write_fault(args, cluster, role, -101);
        return 0;
    }
#ifdef TRACK3_MOE_E2E_BURST
    if (args[kW2BurstLayoutArg] != kW2BurstLayout) {
        track3::write_fault(args, cluster, role, -104);
        return 0;
    }
#endif
#ifdef TRACK3_MOE_P5_PIPELINE_FRONT
    return track3::moe::run<true>(args, cluster, role, track3::StripePublisher{args}, progress);
#else
#ifdef TRACK3_DRAFT_COMPACT_LEAF
    if (args[dsv41_k7::draft::kPipelineLayoutArg] == 2)
        return track3::moe::draft_direct::run(args, cluster, role);
    return track3::moe::run(args, cluster, role, track3::StripePublisher{args});
#else
    return track3::moe::run(args, cluster, role, track3::StripePublisher{args}, progress);
#endif
#endif
}
}  // namespace dsv41_k7::moe
