// Copyright (c) PyPTO Contributors.
#pragma once

// Fill the original Hybrid slab from the single production W13 carrier.
// K64 blocks keep their physical pitch and are gathered directly into L1.
namespace weight_pipeline {
namespace k = grouped_w13::k192;
constexpr int SlabBytes=131072;
static_assert(k::GateL1+2*SlabBytes==k::WeightScaleL1);

struct WeightView {
    __gm__ uint8_t* expert;
    int col;
};

template <int N, int Ks>
__aicore__ inline void load_slice(WeightView source, int k, int rows, int offset)
{
    constexpr int Bytes = N * 32;
    constexpr int Pitch = dsv41_k7::kTp8ExpertInter * 32;
    using Raw = Tile<TileType::Mat, uint8_t, Ks / 64, Bytes, BLayout::RowMajor, DYNAMIC,
                     Bytes, SLayout::NoneBox, 512>;
    using GM = GlobalTensor<uint8_t, Shape<1, 1, 1, DYNAMIC, Bytes>,
                            pto::Stride<Pitch, Pitch, Pitch, Pitch, 1>, Layout::ND>;
    Raw gate(rows), up(rows);
    TASSIGN(gate, offset);
    TASSIGN(up, offset + rows * Bytes);
    GM gate_src(source.expert + shape::w13_stock_offset(source.col, k, 0), typename GM::Shape(rows));
    GM up_src(source.expert + shape::w13_stock_offset(source.col, k, 1), typename GM::Shape(rows));
    TLOAD<TLoadL2Hint::NotAllocDrop>(gate, gate_src);
    TLOAD<TLoadL2Hint::NotAllocDrop>(up, up_src);
}

template <int N, int Ks>
__aicore__ inline void fetch(WeightView source, int pair, int at)
{
    constexpr int Full = Hidden / Ks, Tail = Hidden % Ks;
    static_assert(2 * N * Ks <= SlabBytes && Ks % 64 == 0 && Tail % 64 == 0);
    const int offset = k::GateL1 + pair * SlabBytes;
    if constexpr (Tail) {
        if (at == Full) load_slice<N, Ks>(source, at * Ks, Tail / 64, offset);
        else {
            load_slice<N, Ks>(source, at * Ks, Ks / 64, offset);
            const int second = at + 1 == Full ? Tail : Ks;
            load_slice<N, Ks>(source, (at + 1) * Ks, second / 64, offset + Ks * N);
        }
    } else {
        load_slice<N, Ks>(source, at * Ks, Ks / 64, offset);
        load_slice<N, Ks>(source, (at + 1) * Ks, Ks / 64, offset + Ks * N);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(pair));
}

template<int N,int M,int Ks,int Part,int Next>
__aicore__ inline void step(WeightView source, WeightView next, int i,
                            TileAcc<float,M,N>& gate,TileAcc<float,M,N>& up) {
    constexpr int Steps=(Hidden+Ks-1)/Ks;
    const int pair=(i/2)&1, inner=i&1, pos=i*Ks;
    const int b0=k::GateL1+pair*SlabBytes+inner*Ks*N;
    const event_t ready=static_cast<event_t>(pair);
    if (!inner) wait_flag(PIPE_MTE2,PIPE_MTE1,ready);
    const auto a_free=static_cast<event_t>(2+inner);
    if (i>=2) wait_flag(PIPE_M,PIPE_MTE1,a_free);

    using MatA=Tile<TileType::Mat,F4,M,Hidden,BLayout::ColMajor,M,Hidden,SLayout::RowMajor,512>;
    using MatAS=Tile<TileType::Mat,E8,M,Hidden/32,BLayout::RowMajor,M,Hidden/32,SLayout::RowMajor,32>;
    using MatB=Tile<TileType::Mat,F4,Part,N,BLayout::RowMajor,Part,N,SLayout::ColMajor,512>;
    using MatBS=Tile<TileType::Mat,E8,Hidden/32,N,BLayout::ColMajor,Hidden/32,N,SLayout::ColMajor,32>;
    MatA x; TASSIGN(x,0);
    MatAS sx; TASSIGN(sx,M*Hidden/2);
    MatB bg,bu; TASSIGN(bg,b0); TASSIGN(bu,b0+Part*N/2);
    MatBS sg,su; TASSIGN(sg,k::WeightScaleL1); TASSIGN(su,k::UpScaleL1);
    TileLeft<F4,M,Part> a; TASSIGN(a,inner*32768);
    TileLeftScale<E8,M,Part/32> sa; TASSIGN(sa,GetScaleAddr(a.data()));
    TileRight<F4,Part,N> b,bb; TASSIGN(b,0); TASSIGN(bb,32768);
    TileRightScale<E8,Part/32,N> scales,ss; TASSIGN(scales,GetScaleAddr(b.data())); TASSIGN(ss,GetScaleAddr(bb.data()));
    TEXTRACT(a,x,0,pos);
    TEXTRACT(sa,sx,0,pos/32);
    if(i) wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID4);
    TEXTRACT(b,bg,0,0);
    TEXTRACT(scales,sg,pos/32,0);
    set_flag(PIPE_MTE1,PIPE_M,EVENT_ID0);
    wait_flag(PIPE_MTE1,PIPE_M,EVENT_ID0);
    if (i) TMATMUL_MX(gate,gate,a,sa,b,scales);
    else TMATMUL_MX(gate,a,sa,b,scales);
    if (i+1<Steps) set_flag(PIPE_M,PIPE_MTE1,EVENT_ID4);

    if(i) wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID5);
    TEXTRACT(bb,bu,0,0);
    TEXTRACT(ss,su,pos/32,0);
    set_flag(PIPE_MTE1,PIPE_M,EVENT_ID1);
    if (inner || i+1==Steps) {
        const int replacement=i-inner+4;
        if (replacement<Steps || Next) {
            set_flag(PIPE_MTE1,PIPE_MTE2,ready);
            wait_flag(PIPE_MTE1,PIPE_MTE2,ready);
            if (replacement<Steps) fetch<N,Ks>(source,pair,replacement);
            else if constexpr(Next!=0) fetch<Next,k::BlockK<Next>>(next,pair,pair*2);
        }
    }
    wait_flag(PIPE_MTE1,PIPE_M,EVENT_ID1);
    if (i) TMATMUL_MX(up,up,a,sa,bb,ss);
    else TMATMUL_MX(up,a,sa,bb,ss);
    if (i+1<Steps) set_flag(PIPE_M,PIPE_MTE1,EVENT_ID5);
    if (i+2<Steps) set_flag(PIPE_M,PIPE_MTE1,a_free);
}

template<int N,int M,int Next>
__aicore__ inline void multiply(__gm__ int64_t* args,int row,bool primed,bool chained,WeightView weight,
    WeightView next,__gm__ E8* scales,TileAcc<float,M,N>& gate,TileAcc<float,M,N>& up) {
    constexpr int Ks=k::BlockK<N>, Full=Hidden/Ks, Tail=Hidden%Ks;
    k::prime_scales<N,288>(scales);
    grouped_w13::load_x4<M,false>(args,row);
    if (!primed) fetch<N,Ks>(weight,0,0);
    if (!chained) fetch<N,Ks>(weight,1,2);
    wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID6);
    for(int i=0;i<Full;++i) step<N,M,Ks,Ks,Next>(weight,next,i,gate,up);
    if constexpr(Tail) step<N,M,Ks,Tail,Next>(weight,next,Full,gate,up);
    set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID7);
    wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID7);
}
} // namespace weight_pipeline
