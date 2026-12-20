// Copyright (c) PyPTO Contributors.
#pragma once
#include <dsv41_k7/moe_route_a.hpp>

namespace track3::moe::route_a_kernel {
#ifdef __DAV_VEC__
constexpr int EncodedUb=0, EncodedScaleUb=8192, LUTUb=190464;
using Lut = Tile<TileType::Vec, uint8_t, 1, 1536>;
using Exponents = Tile<TileType::Vec, uint8_t, 1, 96>;
__aicore__ inline void prepare_lut(__gm__ int64_t* args) {
    using GM=GlobalTensor<uint8_t,Shape<1,1,1,1,1536>,pto::Stride<1536,1536,1536,1536,1>,Layout::ND>;
    Lut lut; TASSIGN(lut,LUTUb);
    GM source(ptr_of<uint8_t>(args,grouped_w13::Lut));
    TLOAD(lut,source);
    set_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
    wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID5);
}

template <int Width, int Planes>
using Payload=Tile<TileType::Vec,int8_t,1,Planes*MaxRows*32>;
template <int Planes>
using ScaleOut=Tile<TileType::Vec,int8_t,3,Planes*32>;

#elif defined(__DAV_CUBE__)
template <int Dest,int Width,int Lane,int M,int SrcWidth>
__aicore__ inline void fix_piece(TileAcc<float,M,SrcWidth>& gate,
    TileAcc<float,M,SrcWidth>& up,int from,int dest_col) {
    using Tile=pto::Tile<TileType::Vec,float,M,Dest,BLayout::RowMajor,M,Width,SLayout::NoneBox,512>;
    constexpr auto target=Lane ? AccToVecMode::SingleModeVec1 : AccToVecMode::SingleModeVec0;
    Tile dst;
    TASSIGN(dst,grouped_w13::GateRaw+dest_col*4);
    TEXTRACT<Tile,TileAcc<float,M,SrcWidth>,target>(dst,gate,0,from);
    TASSIGN(dst,grouped_w13::UpRaw+dest_col*4);
    TEXTRACT<Tile,TileAcc<float,M,SrcWidth>,target>(dst,up,0,from);
}

#endif
}  // namespace track3::moe::route_a_kernel
