// Copyright (c) PyPTO Contributors.
#pragma once
#include <dsv41_k7/moe_scatter.hpp>

namespace track3::moe::hybrid_kernel {
namespace shape=dsv41_k7::moe::hybrid;
namespace ra=route_a_kernel;
constexpr int DownReady=shape::W2Ready, DownFree=shape::W2Free;

struct HybridTrace {
    dsv41_k7::runtime::TargetTrace& trace;
    uint16_t layer, routes;
    uint64_t start;
    __aicore__ inline void mark(dsv41_k7::ProfStageId stage) {
        trace.end(start, stage, layer, routes);
        start=trace.begin();
    }
};

__aicore__ inline const __gm__ shape::Plan& plan_of(__gm__ int64_t* args) {
    return *reinterpret_cast<__gm__ const shape::Plan*>(args[shape::PlanArg]);
}

__aicore__ inline const __gm__ shape::OwnerSchedule& schedule_of(
    __gm__ int64_t* args, int count, int owner)
{
    return reinterpret_cast<__gm__ const shape::RankSchedule*>(args[shape::ScheduleArg])->shape[count-1][owner];
}

#include "hybrid_front.hpp"
#include "hybrid_scatter_plan.hpp"
#if defined(__DAV_VEC__)
constexpr int DataStride=64;
#ifdef TRACK3_MOE_W13_PRIVATE_RESULTS
constexpr int DataUb=224*1024, ScalesUb=228*1024;
static_assert(shape::PrivateResultCap<=TotalUb);
#else
constexpr int DataUb=144*1024, ScalesUb=152*1024;
#endif
static_assert(grouped_w13::Epilogue+16*1024<=DataUb);
static_assert(DataUb+MaxRows*DataStride<=ScalesUb);
using NdData=Tile<TileType::Vec,uint8_t,MaxRows,DataStride,BLayout::RowMajor,DYNAMIC,DataStride>;
using NdScales=Tile<TileType::Vec,uint8_t,MaxRows,32,BLayout::RowMajor,DYNAMIC,32>;
__tf__ __aicore__ inline void encode_nd(
    NdData::TileDType __out__ data_arg,NdScales::TileDType __out__ scales_arg,
    grouped_w13::FlatRows<int8_t>::TileDType __in__ input_arg,ra::Exponents::TileDType __in__ exp_arg,
    ra::Lut::TileDType __in__ lut_arg,uint16_t routes,uint16_t width) {
    auto* data=reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(data_arg));
    auto* scales=reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(scales_arg));
    auto* input=reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(input_arg));
    auto* exp=reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(exp_arg));
    auto* lut=reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(lut_arg));
    __VEC_SCOPE__ {
        const auto all=pset_b8(PAT_ALL);
        const auto all_pairs=pset_b16(PAT_ALL);
        // PLT consumes its scalar count with post-update. Keep the store
        // and gather predicates independent even though their lengths match.
        uint32_t scale_bytes=width/32;
        uint32_t gather_indices=width/32;
        const auto valid_scale=CreatePredicate<uint8_t>(scale_bytes);
        const auto valid_groups=CreatePredicate<uint16_t>(gather_indices);
        RegTensor<int16_t> group_order;
        vci(group_order,static_cast<int16_t>(0),INC_ORDER);
        RegTensor<uint8_t> zero,neutral;
        vdup(zero,static_cast<uint8_t>(0),all,MODE_ZEROING);
        vdup(neutral,static_cast<uint8_t>(127),all,MODE_ZEROING);
        RegTensor<uint8_t> tables[Components];
#pragma unroll 6
        for (uint16_t c=0;c<Components;++c) vlds(tables[c],lut,c*256,NORM);
        for (uint16_t row=0;row<routes;++row) {
            RegTensor<uint8_t> original,expanded;
            RegTensor<uint16_t> offsets,words;
            MaskReg zero_exp;
            vadds(offsets,(RegTensor<uint16_t>&)group_order,
                  static_cast<uint16_t>(row*(width/32)),all_pairs,MODE_ZEROING);
            vgather2(words,exp,(vector_u16&)offsets,valid_groups);
            vpack(original,words,LOWER);
            vcmps_eq(zero_exp,(RegTensor<int8_t>&)original,static_cast<int8_t>(0),all);
#pragma unroll 6
            for (uint16_t c=0;c<Components;++c) {
                vadds(expanded,original,static_cast<uint8_t>(3*c-8),all,MODE_ZEROING);
                vsel(expanded,neutral,expanded,zero_exp);
                vsts(expanded,scales,(row*Components+c)*32,NORM_B8,valid_scale);
            }
            for (uint16_t col=0;col<width;col+=64) {
                RegTensor<uint8_t> bytes,even,odd;
                vlds(bytes,input,row*width+col,NORM);
                vdintlv(even,odd,bytes,zero);
                uint32_t valid_bytes=(width-col)<64 ? (width-col)/2 : 32;
                const auto mask=CreatePredicate<uint8_t>(valid_bytes);
#pragma unroll 6
                for (uint16_t c=0;c<Components;++c) {
                    RegTensor<uint8_t> lo,hi,out;
                    vselr(lo,tables[c],even);
                    vselr(hi,tables[c],odd);
                    vshls(hi,hi,static_cast<uint8_t>(4),all,MODE_ZEROING);
                    vor(out,lo,hi,all);
                    vsts(out,data,(row*Components+c)*DataStride+col/2,NORM_B8,mask);
                }
            }
        }
    }
}

__aicore__ __attribute__((noinline)) inline void store_nd(
    __gm__ int64_t* args,int first,int col,uint16_t routes,grouped_w13::FlatRows<int8_t>& fp8,
    ra::Exponents& exp,uint16_t width,bool second,bool more) {
    const int rows=p5::physical_rows(routes);
#ifdef DSV41_T8_MOE_V6
    constexpr int stride=12*1024;
    static_assert(ScalesUb+MaxRows*32<=JobRowsUb);
    static_assert(JobRowsUb+PrefixWidth*4<=DataUb+stride);
    static_assert(ScalesUb+stride+MaxRows*32<=PTO_UBUF_SIZE_BYTES);
    const int bank=second ? stride : 0;
#else
    constexpr int bank=0;
#endif
    NdData data(rows); TASSIGN(data,DataUb+bank);
    NdScales scales(rows); TASSIGN(scales,ScalesUb+bank);
    ra::Lut lut; TASSIGN(lut,ra::LUTUb);
    TEXPANDS(data,static_cast<uint8_t>(0));
    TEXPANDS(scales,static_cast<uint8_t>(127));
    encode_nd(data.data(),scales.data(),fp8.data(),exp.data(),lut.data(),routes,width);
    const int neutral=(col+width==288);
    auto* a=ptr_of<uint8_t>(args,Activation)+first*160+col/2;
    auto* s=ptr_of<uint8_t>(args,ActivationScale)+first*32+col/32;
#ifdef TRACK3_MOE_W13_PRIVATE_RESULTS
    set_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);
    wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID5);
#else
    set_flag(PIPE_V,PIPE_S,EVENT_ID5);
    wait_flag(PIPE_V,PIPE_S,EVENT_ID5);
    set_flag(PIPE_S,PIPE_MTE3,EVENT_ID5);
    wait_flag(PIPE_S,PIPE_MTE3,EVENT_ID5);
#endif
    pto_copy_ubuf_to_gm_align_v2(a,reinterpret_cast<__ubuf__ uint8_t*>(data.data()),
        0,rows,width/2+neutral*16,0,160,DataStride);
    pto_copy_ubuf_to_gm_align_v2(s,reinterpret_cast<__ubuf__ uint8_t*>(scales.data()),
        0,rows,width/32+neutral,0,32,32);
#ifdef DSV41_T8_MOE_V6
    if (more) set_flag(PIPE_MTE3,PIPE_V,static_cast<event_t>(6+second));
#else
    set_flag(PIPE_MTE3,PIPE_S,EVENT_ID5);
    wait_flag(PIPE_MTE3,PIPE_S,EVENT_ID5);
#endif
#ifndef TRACK3_MOE_W13_PRIVATE_RESULTS
    dsb(DSB_DDR);
    // Only a local bank reuse consumes Free. The final publication is
    // observed once per cluster after the whole vector work list.
    if (more) {
        if (second) set_intra_block(PIPE_S,shape::W13SecondFree);
        else set_intra_block(PIPE_S,grouped_w13::Free);
    }
#endif
}
struct Sink {
    int first, width;
    bool second, more;
    __aicore__ void operator()(__gm__ int64_t* args,int col,uint16_t rows,
        grouped_w13::FlatRows<int8_t>& fp8,ra::Exponents& exp) const {
        store_nd(args,first,col,rows,fp8,exp,width,second,more);
    }
};

constexpr int RestoreUb=192*1024;
using RestoreTile=Tile<TileType::Vec,float,shape::Slots,16>;
static_assert(RestoreUb+shape::Slots*16*sizeof(float)<=PTO_UBUF_SIZE_BYTES);

__aicore__ inline void stage_restore(__gm__ int64_t* args) {
    constexpr int Words=shape::Slots*16;
    using GM=GlobalTensor<float,Shape<1,1,1,shape::Slots,16>,
                         pto::Stride<Words,Words,Words,16,1>,Layout::ND>;
    RestoreTile tile; TASSIGN(tile,RestoreUb);
#ifdef DSV41_T8_MOE_V6
    static_assert(RestoreUb+Words*sizeof(float)<=DirectMasksUb);
    GM src(ptr_of<float>(args,RouteWeights));
#else
    GM src(const_cast<__gm__ float*>(&plan_of(args).restore[0][0]));
#endif
    TLOAD(tile,src);
    set_flag(PIPE_MTE2,PIPE_S,EVENT_ID7);
#ifndef DSV41_T8_MOE_V6
    wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID7);
#endif
}

__aicore__ inline void restore_local(__gm__ int64_t* args,int owner,int count,HybridTrace& timing) {
    RestoreTile rows; TASSIGN(rows,RestoreUb);
#ifdef DSV41_T8_MOE_V6
    Masks direct; TASSIGN(direct,DirectMasksUb);
#endif
    Total total; TASSIGN(total,TotalUb);
    FinalWireTile out; TASSIGN(out,OutUb);
    static_assert(Tokens==8 && dsv41_k7::kTargetTopK==6);
    // Compact contains each of the six top routes exactly once per token.
    uint32_t remaining=0x66666666u;
    timing.mark(dsv41_k7::kStageMoeScatterRestoreStart);
    // One FIX stream issues in slot order. Queue the ready dependency
    // directly on V instead of polling the two tickets on the scalar pipe.
    for (int slot=0;slot<count;++slot) {
#ifdef DSV41_T8_WAVE2
        const auto tick = timing.trace.begin();
#endif
        const int base=slot*16;
        Raw<MaxRows> raw; TASSIGN(raw,(slot&1)?RawOther:RawUb);
        if (slot&1) wait_intra_block(PIPE_V,DownReady+2);
        else wait_intra_block(PIPE_V,DownReady);
#ifdef DSV41_T8_WAVE2
#ifdef DSV41_T8_MOE_V6
        uint32_t mask = static_cast<uint32_t>(direct.GetValue(slot)) & 255u;
#else
        uint32_t mask = static_cast<uint32_t>(rows.GetValue(base));
#endif
        if (!mask || mask > 255u) trap();
        for (int r=0; mask; ++r) {
            const int token = __builtin_ctz(mask);
            mask &= mask-1;
            const unsigned shift = token * 4;
            if (((remaining >> shift) & 15u) == 0) trap();
            remaining -= 1u << shift;
#ifdef DSV41_T8_MOE_V6
            const float weight = rows.GetValue(base+token);
#else
            const float weight = rows.GetValue(base+8+token);
#endif
#else
        for (int r=0;r<Tokens;++r) {
            const int token=static_cast<int>(rows.GetValue(base+r));
            if (token<0) break;
            const unsigned shift=token*4;
            remaining-=1u<<shift;
            const float weight=rows.GetValue(base+8+r);
#endif
            if (((remaining>>shift)&15)==0)
                restore_row<true>(total.data(),total.data(),raw.data(),r,token,weight,out.data());
            else
                restore_row(total.data(),total.data(),raw.data(),r,token,weight);
        }
        if (slot&1) set_intra_block(PIPE_V,DownFree+2);
        else set_intra_block(PIPE_V,DownFree);
#ifdef DSV41_T8_WAVE2
        timing.trace.end(tick, dsv41_k7::kStageT8Restore, timing.layer, slot);
#endif
    }
#ifdef DSV41_T8_WAVE2
    if (remaining) trap();
#endif
#if DSV41_PROFILE_MODE == 1
    set_flag(PIPE_V,PIPE_S,EVENT_ID6);
    wait_flag(PIPE_V,PIPE_S,EVENT_ID6);
#endif
    timing.mark(dsv41_k7::kStageMoeScatterRestoreDone);
#ifdef TRACK3_ROUTE_A_CAPTURE
    if (args[49]) {
        set_flag(PIPE_V,PIPE_MTE3,EVENT_ID3);
        wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID3);
        pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint8_t*>(args[49])+owner*N*4,
            reinterpret_cast<__ubuf__ uint8_t*>(total.data()),0,Tokens,N*4,0,Hidden*4,N*4);
    }
#endif
    set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
    wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
    auto* wire=ptr_of<BF16>(args,Wire)+args[WireRow]*Hidden+owner*N;
    pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint8_t*>(wire),
        reinterpret_cast<__ubuf__ uint8_t*>(out.data()),0,Tokens,N*2,12,Hidden*2,N*2);
    set_flag(PIPE_MTE3,PIPE_S,EVENT_ID0);
    wait_flag(PIPE_MTE3,PIPE_S,EVENT_ID0);
    dsb(DSB_DDR);
}
#endif

#if defined(__DAV_VEC__)
constexpr int VectorW2Packets=6;
using PrefetchUb=Tile<TileType::Vec,int8_t,VectorW2Packets,shape::W2Packet,BLayout::RowMajor,VectorW2Packets,shape::W2Packet,SLayout::NoneBox,512>;
using PrefetchL1=Tile<TileType::Mat,int8_t,VectorW2Packets,shape::W2Packet,BLayout::RowMajor,VectorW2Packets,shape::W2Packet,SLayout::NoneBox,512>;
static_assert(VectorW2Packets*shape::W2Packet<TotalUb);

__aicore__ inline void preload_w2_in_ub(__gm__ int64_t* args,int owner) {
    constexpr int Bytes=shape::W2Packet;
    scattered_w2::Source weights(args);
    PrefetchUb from; TASSIGN(from,0);
    weights.fetch<TileType::Vec,VectorW2Packets>(2,owner,0);
    set_flag(PIPE_MTE2,PIPE_S,EVENT_ID7);
    wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID7);
    wait_intra_block(PIPE_S,shape::W2PreloadFlag);
    PrefetchL1 to; TASSIGN(to,2*Bytes);
    TINSERT(to,from,0,0);
}
#endif

#if defined(__DAV_CUBE__)
#include "hybrid_shared.hpp"
#include "hybrid_scatter_weights.hpp"

constexpr int AccPlaneBytes=65536;
constexpr int AccBankBytes=2*AccPlaneBytes;
static_assert(48*256*sizeof(float)<=AccPlaneBytes && 2*AccBankBytes<=256*1024);

template<int Width,int Step,int M>
__aicore__ inline void finish_panel(TileAcc<float,M,weight_pipeline::AccWidth<Width,Step>>& gate,
    TileAcc<float,M,Width>& up,int j,int result_base) {
    using Acc=TileAcc<float,M,weight_pipeline::AccWidth<Width,Step>>;
    set_flag(PIPE_M,PIPE_MTE1,EVENT_ID7);
    wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID7);
    set_flag(PIPE_M,PIPE_FIX,EVENT_ID2);
    wait_flag(PIPE_M,PIPE_FIX,EVENT_ID2);
#ifdef TRACK3_MOE_W13_PRIVATE_RESULTS
    using RawTile=Tile<TileType::Vec,float,M,Width,BLayout::RowMajor,M,Width,SLayout::NoneBox,512>;
    RawTile dst;
    TASSIGN(dst,result_base);
    TEXTRACT<RawTile,Acc,AccToVecMode::SingleModeVec0>(dst,gate,0,0);
    TASSIGN(dst,result_base+M*Width*sizeof(float));
    if constexpr (shape::joint_mmad(Width,Step))
        TEXTRACT<RawTile,Acc,AccToVecMode::SingleModeVec0>(dst,gate,0,Width);
    else
        TEXTRACT<RawTile,TileAcc<float,M,Width>,AccToVecMode::SingleModeVec0>(dst,up,0,0);
    grouped_w13::private_ready(j);
#else
    const bool second=j%2;
    const auto retired=static_cast<event_t>(2+second);
    if (j>=2) {
        if (second) wait_intra_block(PIPE_FIX,shape::W13SecondFree);
        else wait_intra_block(PIPE_FIX,grouped_w13::Free);
    }
    const int fix_bank=second ? grouped_w13::FixBankBytes : 0;
    if constexpr (shape::joint_mmad(Width,Step)) {
        using RawTile=Tile<TileType::Vec,float,M,Width,BLayout::RowMajor,M,Width,SLayout::NoneBox,512>;
        RawTile dst;
        TASSIGN(dst,grouped_w13::GateRaw+fix_bank);
        TEXTRACT<RawTile,Acc,AccToVecMode::SingleModeVec0>(dst,gate,0,0);
        TASSIGN(dst,grouped_w13::UpRaw+fix_bank);
        TEXTRACT<RawTile,Acc,AccToVecMode::SingleModeVec0>(dst,gate,0,Width);
    } else {
        ra::fix_piece<Width,Width,0>(gate,up,0,fix_bank/sizeof(float));
    }
    if (second) set_intra_block(PIPE_FIX,shape::W13SecondReady);
    else set_intra_block(PIPE_FIX,grouped_w13::Ready);
    set_flag(PIPE_FIX,PIPE_M,retired);
#endif
}

template<int Width,int Step,int M>
__aicore__ __attribute__((noinline)) inline void cube_panel(
    __gm__ int64_t* args,const shape::Job& job,int j,const weight_pipeline::PacketSource& packets) {
#ifdef TRACK3_MOE_W13_PRIVATE_RESULTS
    const int base=job.result_base, plane=M*Width*sizeof(float);
#else
    const int bank=j%2, base=bank*AccBankBytes, plane=AccPlaneBytes;
    if (j>=2) wait_flag(PIPE_FIX,PIPE_M,static_cast<event_t>(2+bank));
#endif
    TileAcc<float,M,weight_pipeline::AccWidth<Width,Step>> gate; TASSIGN(gate,base);
    TileAcc<float,M,Width> up; TASSIGN(up,base+plane);
    weight_pipeline::multiply<Width,M,Step>(args,job,j,packets,gate,up);
    finish_panel<Width,Step,M>(gate,up,j,job.result_base);
}

template<int Width,int Step>
__aicore__ inline void dispatch(__gm__ int64_t* args,const shape::Job& job,int j,const weight_pipeline::PacketSource& packets) {
    switch (job.m) {
        case 16: cube_panel<Width,Step,16>(args,job,j,packets); break;
        case 32: cube_panel<Width,Step,32>(args,job,j,packets); break;
        default: cube_panel<Width,Step,48>(args,job,j,packets); break;
    }
}

template<int Width>
__aicore__ inline void run_panel(__gm__ int64_t* args,const shape::Job& job,int j,const weight_pipeline::PacketSource& packets) {
    switch (job.step) {
        case 192: dispatch<Width,192>(args,job,j,packets); break;
        case 320: dispatch<Width,320>(args,job,j,packets); break;
        case 384: dispatch<Width,384>(args,job,j,packets); break;
        default: dispatch<Width,512>(args,job,j,packets); break;
    }
}

__aicore__ inline void stage_front(__gm__ int64_t* args,int owner,int count) {
    const weight_pipeline::PacketSource packets(args,schedule_of(args,count,owner));
    if (packets.schedule.packet_count) packets.fetch(0,0);
#ifdef DSV41_T8_MOE_V6
    shared_pipeline::load<true,false>(args+1,owner*N);
#else
    shared_pipeline::load(args+1,owner*N);
#endif
}

#endif

struct NoDeferredCoefficient {
    __aicore__ void operator()(int, int) const {}
};

template <typename Publish, typename Coefficients = NoDeferredCoefficient>
__aicore__ inline uint32_t execute(__gm__ int64_t* args,int owner,int role,int count,
                                  const Publish& publish,HybridTrace& timing, const Coefficients& coeff = {}) {
    const auto& schedule=schedule_of(args,count,owner);
    const int jobs=schedule.count;
    auto* masks=reinterpret_cast<__gm__ uint32_t*>(ptr_of<int32_t>(args,RouteMask));
#if defined(__DAV_CUBE__)
    timing.mark(dsv41_k7::kStageHybridShared);
#ifndef DSV41_T8_MOE_V6
    grouped_w13::load_x4<48,false>(args);
#endif
    const weight_pipeline::PacketSource packets(args,schedule);
    if (jobs) weight_pipeline::preload_scale(args,schedule.jobs[0].slot,schedule.jobs[0].col,schedule.jobs[0].width,0);
    if (schedule.packet_count>1) packets.fetch(1,1);
    if (jobs>1) weight_pipeline::preload_scale(args,schedule.jobs[1].slot,schedule.jobs[1].col,schedule.jobs[1].width,1);
    // The dictionary and first routed slabs are in flight on MTE2.
    shared_pipeline::compute();
    shared_down(args,owner);
    if (schedule.packet_count>2) {
        set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID7);
        wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID7);
        packets.fetch(2,2);
    }
#ifndef DSV41_T8_MOE_V6
    wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID6);
#else
    timing.trace.end(timing.start,dsv41_k7::kStageT8JobsStart,timing.layer,count);
#endif
    int result_base=0;
    for (int j=0;j<jobs;++j) {
        const auto job=live_job(masks,schedule.jobs[j],result_base);
        if (job.width==96) run_panel<96>(args,job,j,packets);
        else if (job.width==128) run_panel<128>(args,job,j,packets);
        else run_panel<64>(args,job,j,packets);
#if defined(DSV41_T8_MOE_V6) && DSV41_PROFILE_MODE == 1
        if (!j) timing.trace.end(timing.start,dsv41_k7::kStageT8FirstJob,timing.layer,count);
#endif
    }
#ifdef TRACK3_MOE_W13_PRIVATE_RESULTS
    // Shared reuses L0C after the final FIX has consumed every private result.
    set_flag(PIPE_FIX,PIPE_M,EVENT_ID2);
    wait_flag(PIPE_FIX,PIPE_M,EVENT_ID2);
#else
    if (jobs) wait_flag(PIPE_FIX,PIPE_M,EVENT_ID2);
    if (jobs>1) wait_flag(PIPE_FIX,PIPE_M,EVENT_ID3);
#endif
    timing.mark(dsv41_k7::kStageHybridCubeW13);
    // L1 dictionary and W13 slabs are now dead. AIV1 inserts W2 packets
    // 2..7 while the AIC fetches packets 0..1 and overlaps 8..11 with Shared.
    set_flag(PIPE_MTE1,PIPE_S,EVENT_ID6);
    wait_flag(PIPE_MTE1,PIPE_S,EVENT_ID6);
    set_intra_block(PIPE_S,shape::W2PreloadFlag+16);
    const down::BurstWeights weights(args);
    weights.fetch_group<2>(owner,0,0);
    weights.fetch_group<4>(owner,8,8);
    timing.mark(dsv41_k7::kStageHybridSharedDone);
    timing.mark(dsv41_k7::kStageHybridW13);
#ifdef DSV41_T8_WAVE2
    namespace flow = dsv41_k7::runtime::t8;
    const auto wait = timing.trace.begin();
    wait_intra_block(PIPE_S, flow::ActivationLocal);
    wait_intra_block(PIPE_S, flow::InsertLocal + 16);
    dsb(DSB_DDR);
    timing.trace.end(wait, dsv41_k7::kStageT8Handoff, timing.layer, 3);
#else
    SYNCALL<SyncCoreType::Mix>();
#endif
    timing.mark(dsv41_k7::kStageHybridReady);
    const auto& plan=plan_of(args);
    const int first_rows=count>6 ? plan.row[6] : plan.padded_rows[0];
    down::load_batch_activation(args,first_rows,0);
    set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID6);
    if (count>6) {
        down::load_batch_activation(args,plan.padded_rows[0]-first_rows,first_rows);
        set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID7);
    }
    wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID6);
    timing.mark(dsv41_k7::kStageHybridW2Inputs);
    for (int j=0;j<count;++j) {
        if (j==6) wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID7);
        const int row=plan.row[j], idx=j%down::Stages;
        switch (p5::physical_rows(plan.routes[j])) {
            case 16: down::project<16,true>(args,j,count,idx,false,owner,row,weights); break;
            case 32: down::project<32,true>(args,j,count,idx,false,owner,row,weights); break;
            default: down::project<48,true>(args,j,count,idx,false,owner,row,weights); break;
        }
    }
#ifdef DSV41_T8_WAVE2
    // All W2 extractions are queued. The only writer below is MTE2.
    // Run it behind the last extraction, in parallel with M/FIX and
    // both vector restore banks. No L0 reuse until the edges below.
    set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID6);
    wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID6);
    if (timing.trace.prime_mla)
        dsv41_k7::runtime::prime_after_w2(timing.trace, timing.layer, owner);
#endif
    wait_intra_block(PIPE_FIX,DownFree);
    if (count>1) wait_intra_block(PIPE_FIX,DownFree+2);
    // Order subsequent H1 L1/L0 preloads (prime_attention_layout, QA/QB
    // weights, Engram projection) behind the last W2 MTE1/M/FIX reads
    // without stalling PIPE_S in Mode A.
#ifndef DSV41_T8_WAVE2
    set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID6);
    wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID6);
#endif
    set_flag(PIPE_M,PIPE_MTE1,EVENT_ID6);
    wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID6);
    set_flag(PIPE_FIX,PIPE_M,EVENT_ID6);
    wait_flag(PIPE_FIX,PIPE_M,EVENT_ID6);
#if DSV41_PROFILE_MODE == 1
    set_flag(PIPE_FIX,PIPE_S,EVENT_ID6);
    wait_flag(PIPE_FIX,PIPE_S,EVENT_ID6);
#endif
    timing.mark(dsv41_k7::kStageHybridW2);
#elif defined(__DAV_VEC__)
    set_mask_norm();
    set_vector_mask(-1,-1);
    if (role==1) {
        const auto plan_start=timing.trace.begin();
#ifdef DSV41_T8_MOE_V6
        // Even an owner with no W13 job restores every compact slot.
        prepare_job_rows(args,count,schedule);
#else
        if (jobs) prepare_job_rows(args,count,schedule);
#endif
        timing.trace.end(plan_start,dsv41_k7::kStageMoeScatterOwnerPlan,timing.layer);
        ra::prepare_lut(args);
#ifdef DSV41_T8_MOE_V6
        const auto direct_start=timing.trace.begin();
        stage_restore(args);
        timing.trace.end(direct_start,dsv41_k7::kStageT8DirectRestore,timing.layer,count);
#endif
        PrefixTile job_rows; TASSIGN(job_rows,JobRowsUb);
        int result_base=0;
        for (int j=0;j<jobs;++j) {
            const auto job=live_job(masks,schedule.jobs[j],result_base);
            const int slot=job.slot,col=job.col,width=job.width;
            const bool second=j%2!=0;
            const bool more=j+2<jobs;
#ifdef DSV41_T8_MOE_V6
            if (j>=2) wait_flag(PIPE_MTE3,PIPE_V,static_cast<event_t>(6+second));
#endif
            grouped_w13::w13_vector(args,slot,col,0,width,Sink{job_rows.GetValue(j),width,second,more},second,job.first_row
#ifdef TRACK3_MOE_W13_PRIVATE_RESULTS
                ,job.result_base,job.m*width*sizeof(float),j
#endif
            );
        }
#ifdef TRACK3_MOE_W13_PRIVATE_RESULTS
#ifdef DSV41_T8_MOE_V6
        PtoSetWaitFlag<PIPE_MTE3,PIPE_S>();
#endif
        dsb(DSB_DDR);
#endif
    } else {
        const int shard=owner-FirstPrefixCluster;
        if (shard>=0 && shard<=PrefixShards) {
            const auto start=timing.trace.begin();
            publish_row_shard(args,count,shard);
            publish_words();
            timing.trace.end(start,dsv41_k7::kStageMoeScatterRowPlan,timing.layer,shard);
        }
#ifndef DSV41_T8_MOE_V6
        for (int slot=owner;slot<count;slot+=shape::Owners) {
            const auto start=timing.trace.begin();
            publish_restore_row(args,slot);
            timing.trace.end(start,dsv41_k7::kStageMoeScatterRestorePlan,timing.layer,slot);
        }
        if (owner<count) publish_words();
#endif
#ifdef DSV41_T8_WAVE2
        // The prefix plan is global, the six weight inserts are local.
        ffts_cross_core_sync(PIPE_MTE3, getFFTSMsg(0, dsv41_k7::runtime::t8::Activation));
#endif
        preload_w2_in_ub(args,owner);
    }
    timing.mark(dsv41_k7::kStageHybridW13);
#ifdef DSV41_T8_WAVE2
    namespace flow = dsv41_k7::runtime::t8;
    const auto wait = timing.trace.begin();
    pipe_barrier(PIPE_ALL);
    if (role == 1) {
        ffts_cross_core_sync(PIPE_MTE3, getFFTSMsg(0, flow::Activation));
    } else {
        set_intra_block(PIPE_S, flow::InsertLocal);
        // Consume the deferred coefficient while W13 stores retire.
        coeff(owner, role);
    }
    wait_flag_dev(PIPE_S, flow::Activation);
    if (role == 1) set_intra_block(PIPE_S, flow::ActivationLocal);
    dsb(DSB_DDR);
    timing.trace.end(wait, dsv41_k7::kStageT8Handoff, timing.layer, 3);
#else
    SYNCALL<SyncCoreType::Mix>();
    coeff(owner, role);
#endif
    wait_intra_block(PIPE_V,SharedReady);
    if (role==1) {
#ifdef DSV41_T8_MOE_V6
        wait_flag(PIPE_MTE2,PIPE_S,EVENT_ID7);
#else
        stage_restore(args);
#endif
        restore_local(args,owner,count,timing);
        publish(ptr_of<BF16>(args,Wire)+args[WireRow]*Hidden,owner,Tokens,N);
        timing.mark(dsv41_k7::kStageHybridWire);
    }
#endif
    return static_cast<uint32_t>(count);
}
} // namespace track3::moe::hybrid_kernel
