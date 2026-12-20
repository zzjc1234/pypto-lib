// Copyright (c) PyPTO Contributors.
#pragma once
#include <dsv41_k7/moe_hybrid.hpp>

namespace track3::moe::hybrid_kernel {
namespace shape=dsv41_k7::moe::hybrid;
namespace ra=route_a_kernel;

// CubeRows is unused by the Hybrid W2 loop. The compact owner fills
// this scratch before the existing Route C plan Mix publishes the layer.
__aicore__ inline __gm__ int32_t* plan_of(__gm__ int64_t* args)
{
    return ptr_of<int32_t>(args, CubeRows);
}

struct HybridTrace {
    dsv41_k7::runtime::TargetTrace& trace;
    uint16_t layer;
    uint16_t routes;
    uint64_t start;
    __aicore__ inline void mark(dsv41_k7::ProfStageId stage)
    {
        trace.end(start, stage, layer, routes);
        start = trace.begin();
    }
};

#if defined(__DAV_VEC__)
__aicore__ inline void publish_plan(__gm__ int64_t* args, int count)
{
    using Mask = Tile<TileType::Vec, int32_t, 1, shape::Slots>;
    using Plan = Tile<TileType::Vec, int32_t, 1, shape::PlanWords>;
    using MaskGM = GlobalTensor<int32_t, TileShape2D<int32_t, 1, shape::Slots>, BaseShape2D<int32_t, 1, shape::Slots>>;
    using PlanGM = GlobalTensor<int32_t, TileShape2D<int32_t, 1, shape::PlanWords>, BaseShape2D<int32_t, 1, shape::PlanWords>>;
    Mask masks;
    Plan plan;
    TASSIGN(masks, 0);
    TASSIGN(plan, 512);
    MaskGM source(ptr_of<int32_t>(args, RouteMask));
    TLOAD(masks, source);
    TEXPANDS(plan, 0);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_S>();
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
    int rows = 0;
    for (int slot = 0; slot < count; ++slot) {
        const int routes = p5::route_count(masks.GetValue(slot));
        plan.SetValue(slot, rows);
        plan.SetValue(shape::Slots + slot, routes);
        rows += p5::physical_rows(routes);
    }
    plan.SetValue(2 * shape::Slots, rows);
    PlanGM output(plan_of(args));
    PtoSetWaitFlag<PIPE_S, PIPE_MTE3>();
    TSTORE(output, plan);
    PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
}

template <int Width>
constexpr int DataStride=((Width/2+16+31)/32)*32;
template <int Width>
using NdData=Tile<TileType::Vec,uint8_t,MaxRows,DataStride<Width>>;
using NdScales=Tile<TileType::Vec,uint8_t,MaxRows,32>;

template <int Width>
__tf__ __aicore__ inline void encode_nd(typename NdData<Width>::TileDType __out__ data_arg,
    grouped_w13::FlatRows<int8_t>::TileDType __in__ input_arg,ra::Lut::TileDType __in__ lut_arg,
    uint16_t routes) {
    auto* data=reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(data_arg));
    auto* input=reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(input_arg));
    auto* lut=reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(lut_arg));
    __VEC_SCOPE__ {
        const auto all=pset_b8(PAT_ALL);
        uint32_t full=32, half=16;
        const auto block=CreatePredicate<uint8_t>(full), tail=CreatePredicate<uint8_t>(half);
        RegTensor<uint8_t> zero;
        vdup(zero,static_cast<uint8_t>(0),all,MODE_ZEROING);
        for (uint16_t c=0;c<static_cast<uint16_t>(Components);++c) {
            RegTensor<uint8_t> table;
            vlds(table,lut,c*256,NORM);
            for (uint16_t row=0;row<routes;++row) {
                for (uint16_t col=0;col<static_cast<uint16_t>(Width);col+=64) {
                    RegTensor<uint8_t> bytes,even,odd,lo,hi,out;
                    vlds(bytes,input,row*Width+col,NORM);
                    vdintlv(even,odd,bytes,zero);
                    vselr(lo,table,even);
                    vselr(hi,table,odd);
                    vshls(hi,hi,static_cast<uint8_t>(4),all,MODE_ZEROING);
                    vor(out,lo,hi,all);
                    const auto mask=Width%64 && col+64>Width ? tail : block;
                    vsts(out,data,(row*Components+c)*DataStride<Width>+col/2,NORM_B8,mask);
                }
            }
        }
    }
}

template <int Width>
__aicore__ __attribute__((noinline)) inline void store_nd(
    __gm__ int64_t* args,int slot,int col,uint16_t routes,grouped_w13::FlatRows<int8_t>& fp8,ra::Exponents& exp,bool second) {
    NdData<Width> data; TASSIGN(data,ra::EncodedUb);
    NdScales scales; TASSIGN(scales,ra::EncodedScaleUb);
    ra::Lut lut; TASSIGN(lut,ra::LUTUb);
    TEXPANDS(data,static_cast<uint8_t>(0));
    TEXPANDS(scales,static_cast<uint8_t>(127));
    encode_nd<Width>(data.data(),fp8.data(),lut.data(),routes);
    set_flag(PIPE_V,PIPE_S,EVENT_ID5);
    wait_flag(PIPE_V,PIPE_S,EVENT_ID5);
    for (int row=0;row<routes;++row) {
        for (int group=0;group<Width/32;++group) {
            const auto source=exp.GetValue(row*(Width/32)+group);
            for (int c=0;c<Components;++c)
                scales.SetValue((row*Components+c)*32+group,source ? (source+3*c-8)&255 : 127);
        }
    }
    const auto& plan=plan_of(args);
    const int first=plan[slot], rows=p5::physical_rows(routes);
    const int neutral=(col+Width==288);
    auto* a=ptr_of<uint8_t>(args,Activation)+first*160+col/2;
    auto* s=ptr_of<uint8_t>(args,ActivationScale)+first*32+col/32;
    set_flag(PIPE_S,PIPE_MTE3,EVENT_ID5);
    wait_flag(PIPE_S,PIPE_MTE3,EVENT_ID5);
    pto_copy_ubuf_to_gm_align_v2(a,reinterpret_cast<__ubuf__ uint8_t*>(data.data()),
        0,rows,Width/2+neutral*16,0,160,DataStride<Width>);
    pto_copy_ubuf_to_gm_align_v2(s,reinterpret_cast<__ubuf__ uint8_t*>(scales.data()),
        0,rows,Width/32+neutral,0,32,32);
    set_flag(PIPE_MTE3,PIPE_S,EVENT_ID5);
    wait_flag(PIPE_MTE3,PIPE_S,EVENT_ID5);
    dsb(DSB_DDR);
    if (second) set_intra_block(PIPE_S,shape::W13SecondFree);
    else set_intra_block(PIPE_S,grouped_w13::Free);
}
struct Sink {
    int slot, width;
    bool second=false;
    __aicore__ void operator()(__gm__ int64_t* args,int col,uint16_t rows,
        grouped_w13::FlatRows<int8_t>& fp8,ra::Exponents& exp) const {
        switch (width) {
            case 96: store_nd<96>(args,slot,col,rows,fp8,exp,second); break;
            case 128: store_nd<128>(args,slot,col,rows,fp8,exp,second); break;
            case 160: store_nd<160>(args,slot,col,rows,fp8,exp,second); break;
            default: store_nd<192>(args,slot,col,rows,fp8,exp,second); break;
        }
    }
};

__aicore__ inline void restore_local(__gm__ int64_t* args,int owner,int count) {
    const auto* masks=ptr_of<int32_t>(args,RouteMask);
    const auto* coeff=ptr_of<float>(args,RouteWeights);
    Total total; TASSIGN(total,TotalUb);
    for (int slot=0;slot<count;++slot) {
        const int mask=masks[slot];
        Raw<MaxRows> raw; TASSIGN(raw,(slot&1)?RawOther:RawUb);
        if (slot&1) wait_intra_block(PIPE_V,shape::W2Ready+2);
        else wait_intra_block(PIPE_V,shape::W2Ready);
        int r=0;
        for (int token=0;token<Tokens;++token)
            if (mask&(1<<token)) restore_row(total.data(),total.data(),raw.data(),r++,token,coeff[slot*16+token]);
        if (slot&1) set_intra_block(PIPE_V,shape::W2Free+2);
        else set_intra_block(PIPE_V,shape::W2Free);
    }
#ifdef TRACK3_ROUTE_A_CAPTURE
    if (args[49]) {
        set_flag(PIPE_V,PIPE_MTE3,EVENT_ID3);
        wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID3);
        pto_copy_ubuf_to_gm_align_v2(reinterpret_cast<__gm__ uint8_t*>(args[49])+owner*N*4,
            reinterpret_cast<__ubuf__ uint8_t*>(total.data()),0,Tokens,N*4,0,Hidden*4,N*4);
    }
#endif
    using Out=Tile<TileType::Vec,BF16,Tokens,N,BLayout::RowMajor,Tokens,N,SLayout::NoneBox,512>;
    Out out; TASSIGN(out,OutUb);
    TCVT(out,total,RoundMode::CAST_RINT);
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

#if defined(__DAV_CUBE__)
#include "hybrid_w13_weights.hpp"

__aicore__ inline weight_pipeline::WeightView packed(__gm__ int64_t* args, int slot, int col)
{
    const auto index = ptr_of<int32_t>(args, ExpertIndex)[slot];
    return {ptr_of<uint8_t>(args, grouped_w13::Weight) + int64_t{index} * Hidden * dsv41_k7::kTp8ExpertInter, col};
}

template<int Width>
__aicore__ inline void prime(weight_pipeline::WeightView weight) {
    weight_pipeline::fetch<Width,grouped_w13::k192::BlockK<Width>>(weight,0,0);
}

template<int Width,int Next,int M>
__aicore__ __attribute__((noinline)) inline void cube_panel(
    __gm__ int64_t* args,int slot,int col,int first,bool primed,bool chained,bool reuse,
    weight_pipeline::WeightView next) {
    using Acc=TileAcc<float,M,Width>;
    const auto expert = ptr_of<int32_t>(args, ExpertIndex)[slot];
    auto* scales = ptr_of<E8>(args, grouped_w13::WeightScale)
        + int64_t{expert} * 2 * 160 * dsv41_k7::kTp8ExpertInter + col * 160;
    Acc gate,up; TASSIGN(gate,0); TASSIGN(up,65536);
    weight_pipeline::multiply<Width,M,Next>(args,first,primed,chained,packed(args,slot,col),next,scales,gate,up);
    set_flag(PIPE_M,PIPE_FIX,EVENT_ID2);
    wait_flag(PIPE_M,PIPE_FIX,EVENT_ID2);
    if (reuse) wait_intra_block(PIPE_FIX,grouped_w13::Free);
    if constexpr(Width==288) {
        ra::fix_piece<128,128,0>(gate,up,0,0);
        ra::fix_piece<160,160,1>(gate,up,128,0);
        set_intra_block(PIPE_FIX,grouped_w13::Ready+16);
    } else {
        ra::fix_piece<Width,Width,0>(gate,up,0,0);
    }
    if (reuse) set_intra_block(PIPE_FIX,shape::W13SecondReady);
    else set_intra_block(PIPE_FIX,grouped_w13::Ready);
    set_flag(PIPE_FIX,PIPE_M,EVENT_ID2);
    wait_flag(PIPE_FIX,PIPE_M,EVENT_ID2);
}

template<int Width,int Next=0>
__aicore__ inline void run_panel(__gm__ int64_t* args,int slot,int col,bool primed,bool chained,bool reuse,
                               weight_pipeline::WeightView after = {}) {
    const auto window=front_window(args,slot);
    const int row=window>>8;
    switch (window&255) {
        case 16: cube_panel<Width,Next,16>(args,slot,col,row,primed,chained,reuse,after); break;
        case 32: cube_panel<Width,Next,32>(args,slot,col,row,primed,chained,reuse,after); break;
        default: cube_panel<Width,Next,48>(args,slot,col,row,primed,chained,reuse,after); break;
    }
}

__aicore__ inline void stage_front(__gm__ int64_t* args,int owner,int count) {
    const auto job = shape::job(count, owner, 0);
    if (job.slot >= 0) {
        const auto weight = packed(args, job.slot, job.col);
        switch (job.width) {
            case 96: prime<96>(weight); break;
            case 128: prime<128>(weight); break;
            case 160: prime<160>(weight); break;
            case 192: prime<192>(weight); break;
            default: prime<288>(weight); break;
        }
    }
    const down::BurstWeights weights(args);
    const int early=down::early_panels(count);
    for (int slot=0;slot<early;++slot) weights.fetch(owner,slot,slot);
}
#endif

struct NoDeferredCoefficient {
    __aicore__ void operator()(int, int) const {}
};

template <typename Publish, typename Coefficients = NoDeferredCoefficient>
__aicore__ inline uint32_t execute(__gm__ int64_t* args,int owner,int role,int count,
                                  const Publish& publish, HybridTrace& timing, const Coefficients& coeff = {}) {
    const auto first_job = shape::job(count, owner, 0);
    const auto second_job = shape::job(count, owner, 1);
    const int jobs = second_job.slot >= 0 ? 2 : first_job.slot >= 0 ? 1 : 0;
#if defined(__DAV_CUBE__)
    timing.mark(dsv41_k7::kStageHybridShared);
    bool chained=false, second_lane=false;
    for (int j=0;j<jobs;++j) {
        const auto& job = j == 0 ? first_job : second_job;
        const int slot=job.slot, col=job.col, width=job.width;
        const int next_width = j == 0 ? second_job.width : 0;
        weight_pipeline::WeightView next{};
        if (next_width) next = packed(args, second_job.slot, second_job.col);
        const bool primed=j==0 || chained;
        bool next_chained=false;
        switch (width) {
            case 96: run_panel<96>(args,slot,col,primed,chained,j>0); break;
            case 128: run_panel<128>(args,slot,col,primed,chained,j>0); break;
            case 160:
                if (next_width==128) {
                    run_panel<160,128>(args,slot,col,primed,chained,j>0,next);
                    next_chained=true;
                } else run_panel<160>(args,slot,col,primed,chained,j>0);
                break;
            case 192: run_panel<192>(args,slot,col,primed,chained,j>0); break;
            default:
                if (next_width==96) {
                    run_panel<288,96>(args,slot,col,primed,chained,j>0,next);
                    next_chained=true;
                } else run_panel<288>(args,slot,col,primed,chained,j>0);
                second_lane=true;
                break;
        }
        chained=next_chained;
    }
    timing.mark(dsv41_k7::kStageHybridCubeW13);
    // Preserve the stock twelve-slot ring and stage its first resident weights
    // under Shared Down and the last W13 epilogues.
    const down::BurstWeights weights(args);
    mk2_fused::aic_compute_shared_w2_with_prefetch(args+1,owner*N,[&]() __aicore__ {
        const int early=down::early_panels(count);
        for (int slot=early;slot<down::Stages && slot<count;++slot) weights.fetch(owner,slot,slot);
    });
    shared_down(args,owner);
    timing.mark(dsv41_k7::kStageHybridSharedDone);
    if (jobs==2) wait_intra_block(PIPE_S,shape::W13SecondFree);
    else if (jobs==1) wait_intra_block(PIPE_S,grouped_w13::Free);
    if (second_lane) wait_intra_block(PIPE_S,grouped_w13::Free+16);
    timing.mark(dsv41_k7::kStageHybridW13);
    ffts_cross_core_sync(PIPE_FIX,pto::getFFTSMsg(0,pto::SYNC_AIC_FLAG));
    wait_flag_dev(PIPE_S,pto::SYNC_AIC_FLAG);
    timing.mark(dsv41_k7::kStageHybridReady);
    const auto* plan = plan_of(args);
    down::load_batch_activation(args, plan[2 * shape::Slots], 0);
    set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID6);
    wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID6);
    timing.mark(dsv41_k7::kStageHybridW2Inputs);
    for (int j=0;j<count;++j) {
        const int row=plan[j], idx=j%down::Stages;
        switch (p5::physical_rows(plan[shape::Slots + j])) {
            case 16: down::project<16, true>(args,j,count,idx,false,owner,row,weights); break;
            case 32: down::project<32, true>(args,j,count,idx,false,owner,row,weights); break;
            default: down::project<48, true>(args,j,count,idx,false,owner,row,weights); break;
        }
    }
    wait_intra_block(PIPE_FIX,shape::W2Free);
    if (count>1) wait_intra_block(PIPE_FIX,shape::W2Free+2);
    set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID6);
    wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID6);
    set_flag(PIPE_M,PIPE_MTE1,EVENT_ID6);
    wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID6);
    set_flag(PIPE_FIX,PIPE_M,EVENT_ID6);
    wait_flag(PIPE_FIX,PIPE_M,EVENT_ID6);
    timing.mark(dsv41_k7::kStageHybridW2);
#elif defined(__DAV_VEC__)
    set_mask_norm();
    set_vector_mask(-1,-1);
    if (jobs && (role==1 || first_job.width==288)) ra::prepare_lut(args);
    for (int j=0;j<jobs;++j) {
        const auto& job = j == 0 ? first_job : second_job;
        const int slot=job.slot, col=job.col, width=job.width;
        if (width==288) {
            if (role==1) grouped_w13::w13_vector(args,slot,0,0,128,Sink{slot,128});
            else grouped_w13::w13_vector(args,slot,128,1,160,Sink{slot,160});
        } else if (role==1) {
            const bool second=j==1;
            grouped_w13::w13_vector(args,slot,col,0,width,Sink{slot,width,second},second);
        }
    }
    timing.mark(dsv41_k7::kStageHybridW13);
    // W13's own high panel has returned its local credit. H1 publishes
    // after this role has written its coefficients and retired SharedReady.
    coeff(owner, role);
    wait_intra_block(PIPE_V,SharedReady);
    if (role==1) {
        restore_local(args,owner,count);
        publish(ptr_of<BF16>(args,Wire)+args[WireRow]*Hidden,owner,Tokens,N);
        timing.mark(dsv41_k7::kStageHybridWire);
    }
#endif
    return static_cast<uint32_t>(count);
}
} // namespace track3::moe::hybrid_kernel
