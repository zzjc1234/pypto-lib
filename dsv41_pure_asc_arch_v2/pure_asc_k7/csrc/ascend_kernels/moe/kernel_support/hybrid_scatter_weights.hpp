// Copyright (c) PyPTO Contributors.
// Static K64 blocks contain adjacent Gate and Up columns. DMA grouping is
// independent of the original accumulation step selected by the plan.
#pragma once
namespace weight_pipeline {
template<int Bytes>
__aicore__ inline void fetch_bytes(__gm__ uint8_t* source,int bytes,int index) {
    using Mat=Tile<TileType::Mat,uint8_t,1,Bytes,BLayout::RowMajor,1,DYNAMIC,SLayout::NoneBox,512>;
    using GM=GlobalTensor<uint8_t,Shape<1,1,1,1,DYNAMIC>,pto::Stride<1,1,1,1,1>,Layout::ND>;
    Mat buffer(bytes); TASSIGN(buffer,shape::WeightL1+index*shape::WeightSlab);
    GM gm(source,GM::Shape(bytes));
    TLOAD<TLoadL2Hint::NotAllocDrop>(buffer,gm);
    set_flag(PIPE_MTE2,PIPE_MTE1,static_cast<event_t>(index));
}

struct PacketSource {
    __gm__ uint8_t* weights;
    const __gm__ int32_t* ids;
    const __gm__ shape::OwnerSchedule& schedule;

    __aicore__ PacketSource(__gm__ int64_t* args,const __gm__ shape::OwnerSchedule& source)
        : weights(ptr_of<uint8_t>(args,grouped_w13::Weight)),
          ids(ptr_of<int32_t>(args,ExpertIndex)), schedule(source) {}

    __aicore__ inline void fetch(int ordinal,int index) const {
        const auto& packet=schedule.packets[ordinal];
        const uint32_t offset=static_cast<uint32_t>(ids[packet.slot])*288*Hidden+packet.offset;
        fetch_bytes<shape::WeightSlab>(weights+offset,packet.bytes32*32,index);
    }
};

template<int Width>
__aicore__ inline void fetch_scales(__gm__ int64_t* args,int slot,int col,int bank) {
    constexpr int G=Hidden/32;
    constexpr int Bytes=2*G*Width;
    using Mat=Tile<TileType::Mat,uint8_t,1,Bytes,BLayout::RowMajor,1,Bytes,SLayout::NoneBox,512>;
    using GM=GlobalTensor<uint8_t,Shape<1,1,1,1,Bytes>,pto::Stride<Bytes,Bytes,Bytes,Bytes,1>,Layout::ND>;
    auto* scales=ptr_of<uint8_t>(args, grouped_w13::WeightScale);
    Mat scale;
    TASSIGN(scale,shape::ScaleL1+bank*shape::ScaleSlab);
    GM g(scales+2*G*(ptr_of<int32_t>(args,ExpertIndex)[slot]*288+col));
    TLOAD<TLoadL2Hint::NotAllocDrop>(scale,g);
    set_flag(PIPE_MTE2,PIPE_MTE1,static_cast<event_t>(4+bank));
}

template<int Width,int Step>
constexpr int AccWidth=shape::joint_mmad(Width,Step) ? 2*Width : Width;

__aicore__ inline void refill(int packet,const PacketSource& packets,int index) {
    const int next=packet+shape::WeightDepth;
    if (next>=packets.schedule.packet_count) return;
    const auto credit=static_cast<event_t>(index);
    set_flag(PIPE_MTE1,PIPE_MTE2,credit);
    wait_flag(PIPE_MTE1,PIPE_MTE2,credit);
    packets.fetch(next,index);
}

template<int Width,int M,int Step,int Part>
__aicore__ inline void step(int i,
    int first,int packet_begin,const PacketSource& packets,
    int scale_bank,TileAcc<float,M,AccWidth<Width,Step>>& gate,TileAcc<float,M,Width>& up) {
    constexpr int Steps=(Hidden+Step-1)/Step;
    constexpr int PayloadK=shape::packet_k(Width,Step), Group=PayloadK/Step;
    constexpr int G=Hidden/32;
    const int packet=packet_begin+i/Group, phase=i%Group, k=i*Step;
    const int bank=i%2, index=packet%shape::WeightDepth;
    const auto slab_ready=static_cast<event_t>(index);
    const auto a_free=static_cast<event_t>(2+bank);
    if (!phase) wait_flag(PIPE_MTE2,PIPE_MTE1,slab_ready);
    if (i>=2) wait_flag(PIPE_M,PIPE_MTE1,a_free);
    using MatA=Tile<TileType::Mat,F4,48,Hidden,BLayout::ColMajor,48,Hidden,SLayout::RowMajor,512>;
    using MatAS=Tile<TileType::Mat,E8,48,G,BLayout::RowMajor,48,G,SLayout::RowMajor,32>;
    using MatB=Tile<TileType::Mat,F4,PayloadK,2*Width,BLayout::RowMajor,PayloadK,2*Width,SLayout::ColMajor,512>;
    MatA ma; TASSIGN(ma,0);
    MatAS msa; TASSIGN(msa,48*Hidden/2);
    MatB mb; TASSIGN(mb,shape::WeightL1+index*shape::WeightSlab);
    TileLeft<F4,M,Part> a; TASSIGN(a,bank*32768);
    TileLeftScale<E8,M,Part/32> sa; TASSIGN(sa,GetScaleAddr(a.data()));
    TEXTRACT(a,ma,first,k);
    TEXTRACT(sa,msa,first,k/32);

    if constexpr (shape::joint_mmad(Width,Step)) {
        using MatBoth=Tile<TileType::Mat,E8,G,2*Width,BLayout::ColMajor,G,2*Width,SLayout::ColMajor,32>;
        MatBoth scales;
        TASSIGN(scales,shape::ScaleL1+scale_bank*shape::ScaleSlab);
        TileRight<F4,Part,2*Width> values; TASSIGN(values,bank*32768);
        TileRightScale<E8,Part/32,2*Width> exponents;
        TASSIGN(exponents,GetScaleAddr(values.data()));
        TEXTRACT(values,mb,phase*Step,0);
        TEXTRACT(exponents,scales,k/32,0);
        set_flag(PIPE_MTE1,PIPE_M,EVENT_ID0);
        if (phase+1==Group || i+1==Steps) refill(packet,packets,index);
        wait_flag(PIPE_MTE1,PIPE_M,EVENT_ID0);
        if (i) TMATMUL_MX(gate,gate,a,sa,values,exponents);
        else TMATMUL_MX(gate,a,sa,values,exponents);
        if (i+2<Steps) set_flag(PIPE_M,PIPE_MTE1,a_free);
    } else {
        using MatBS=Tile<TileType::Mat,E8,G,Width,BLayout::ColMajor,G,Width,SLayout::ColMajor,32>;
        MatBS sg,su;
        TASSIGN(sg,shape::ScaleL1+scale_bank*shape::ScaleSlab);
        TASSIGN(su,shape::ScaleL1+scale_bank*shape::ScaleSlab+G*Width);
        TileRight<F4,Part,Width> bg,bu; TASSIGN(bg,0); TASSIGN(bu,32768);
        TileRightScale<E8,Part/32,Width> sbg,sbu;
        TASSIGN(sbg,GetScaleAddr(bg.data())); TASSIGN(sbu,GetScaleAddr(bu.data()));
        if (i) wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID4);
        TEXTRACT(bg,mb,phase*Step,0);
        TEXTRACT(sbg,sg,k/32,0);
        set_flag(PIPE_MTE1,PIPE_M,EVENT_ID0);
        wait_flag(PIPE_MTE1,PIPE_M,EVENT_ID0);
        if (i) TMATMUL_MX(gate,gate,a,sa,bg,sbg);
        else TMATMUL_MX(gate,a,sa,bg,sbg);
        if (i+1<Steps) set_flag(PIPE_M,PIPE_MTE1,EVENT_ID4);
        if (i) wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID5);
        TEXTRACT(bu,mb,phase*Step,Width);
        TEXTRACT(sbu,su,k/32,0);
        set_flag(PIPE_MTE1,PIPE_M,EVENT_ID1);
        if (phase+1==Group || i+1==Steps) refill(packet,packets,index);
        wait_flag(PIPE_MTE1,PIPE_M,EVENT_ID1);
        if (i) TMATMUL_MX(up,up,a,sa,bu,sbu);
        else TMATMUL_MX(up,a,sa,bu,sbu);
        if (i+1<Steps) set_flag(PIPE_M,PIPE_MTE1,EVENT_ID5);
        if (i+2<Steps) set_flag(PIPE_M,PIPE_MTE1,a_free);
    }
}

__aicore__ inline void preload_scale(__gm__ int64_t* args,int slot,int col,int width,int bank) {
    if (width==96) fetch_scales<96>(args,slot,col,bank);
    else if (width==128) fetch_scales<128>(args,slot,col,bank);
    else fetch_scales<64>(args,slot,col,bank);
}

__aicore__ inline void refill_scale(__gm__ int64_t* args,int j,const PacketSource& packets) {
    if (j+2>=packets.schedule.count) return;
    const int bank=j%2;
    const auto credit=static_cast<event_t>(4+bank);
    set_flag(PIPE_MTE1,PIPE_MTE2,credit);
    wait_flag(PIPE_MTE1,PIPE_MTE2,credit);
    const auto& next=packets.schedule.jobs[j+2];
    preload_scale(args,next.slot,next.col,next.width,bank);
}

template<int Width,int M,int Step>
__aicore__ inline void multiply(__gm__ int64_t* args,const shape::Job& job,int j,const PacketSource& packets,
    TileAcc<float,M,AccWidth<Width,Step>>& gate,TileAcc<float,M,Width>& up) {
    constexpr int Full=Hidden/Step, Tail=Hidden%Step;
    const int first=job.first_row, packet_begin=job.packet_begin, scale_bank=j%2;
    const auto scale_credit=static_cast<event_t>(4+scale_bank);
    wait_flag(PIPE_MTE2,PIPE_MTE1,scale_credit);
    for (int i=0;i<Full;++i)
        step<Width,M,Step,Step>(i,first,packet_begin,packets,scale_bank,gate,up);
    if constexpr(Tail)
        step<Width,M,Step,Tail>(Full,first,packet_begin,packets,scale_bank,gate,up);
    refill_scale(args,j,packets);
}
} // namespace weight_pipeline
