// Copyright (c) PyPTO Contributors.
#pragma once
#if defined(__DAV_VEC__)
namespace hybrid_front {
constexpr int Hidden=5120, Groups=Hidden/32;
using Bytes=Tile<TileType::Vec,uint8_t,1,Hidden>;
using Lut=Tile<TileType::Vec,uint8_t,1,256>;
using Scales=Tile<TileType::Vec,uint8_t,1,16*Groups>;
using X4=Tile<TileType::Vec,uint8_t,1,Hidden/2>;
using SX4=Tile<TileType::Vec,uint8_t,1,Groups>;

__tf__ __aicore__ inline void encode(
    X4::TileDType __out__ x_arg,SX4::TileDType __out__ sx_arg,Bytes::TileDType __in__ input_arg,
    Lut::TileDType __in__ lut_arg,Scales::TileDType __in__ scales_arg,uint16_t token,uint16_t comp) {
    auto* x=reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(x_arg));
    auto* sx=reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(sx_arg));
    auto* in=reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(input_arg));
    auto* lut=reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(lut_arg));
    auto* scales=reinterpret_cast<__ubuf__ uint16_t*>(__cce_get_tile_ptr(scales_arg));
    __VEC_SCOPE__ {
        const auto u8=pset_b8(PAT_ALL),u16=pset_b16(PAT_ALL);
        RegTensor<uint8_t> table;
        vlds(table,lut,0,NORM);
        for (uint16_t start=0;start<static_cast<uint16_t>(Hidden);start+=512) {
            RegTensor<uint8_t> p,q,even,odd,lo,hi,packed;
            vlds(p,in,start,NORM);
            vlds(q,in,start+256,NORM);
            vdintlv(even,odd,p,q);
            vselr(lo,table,even);
            vselr(hi,table,odd);
            vshls(hi,hi,static_cast<uint16_t>(4),u8,MODE_ZEROING);
            vor(packed,lo,hi,u8);
            vsts(packed,x,start/2,NORM_B8,u8);
        }
        uint32_t pairs=Hidden/64, groups=Groups;
        const auto pair_mask=CreatePredicate<uint16_t>(pairs),group_mask=CreatePredicate<uint8_t>(groups);
        RegTensor<int16_t> lane;
        RegTensor<uint16_t> offsets,words;
        RegTensor<uint8_t> orig,adjusted,neutral;
        MaskReg zero;
        vci(lane,static_cast<int16_t>(0),INC_ORDER);
        vshls(offsets,(RegTensor<uint16_t>&)lane,static_cast<uint16_t>(4),u16,MODE_ZEROING);
        vadds(offsets,offsets,token,u16,MODE_ZEROING);
        vgather2(words,scales,(vector_u16&)offsets,pair_mask);
        orig=(RegTensor<uint8_t>&)words;
        vdup(neutral,static_cast<uint8_t>(127),u8,MODE_ZEROING);
        vcmps_eq(zero,(RegTensor<int8_t>&)orig,static_cast<int8_t>(0),u8);
        vadds(adjusted,orig,static_cast<uint8_t>(3*comp-8),u8,MODE_ZEROING);
        vsel(adjusted,neutral,adjusted,zero);
        vsts(adjusted,sx,0,NORM_B8,group_mask);
    }
}

template<int Size>
using FrontGM=GlobalTensor<uint8_t,Shape<1,1,1,1,Size>,pto::Stride<Size,Size,Size,Size,1>,Layout::ND>;

__aicore__ __attribute__((noinline)) inline void prepare(__gm__ int64_t* args,int row) {
    const int token=row/6, component=row%6;
    Bytes b; TASSIGN(b,0);
    Lut lut; TASSIGN(lut,5120);
    Scales scale; TASSIGN(scale,5632);
    X4 x; TASSIGN(x,8192);
    SX4 s; TASSIGN(s,10752);
    FrontGM<5120> in(ptr_of<uint8_t>(args,grouped_w13::InputFp8)+token*5120);
    FrontGM<256> table(ptr_of<uint8_t>(args,grouped_w13::Lut)+component*256);
    FrontGM<16*Groups> exponents(ptr_of<uint8_t>(args,grouped_w13::InputScale));
    TLOAD(b,in); TLOAD(lut,table); TLOAD(scale,exponents);
    set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
    wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
    encode(x.data(),s.data(),b.data(),lut.data(),scale.data(),token,component);
    FrontGM<Hidden/2> x_out(ptr_of<uint8_t>(args,grouped_w13::X4)+row*(Hidden/2));
    FrontGM<Groups> s_out(ptr_of<uint8_t>(args,grouped_w13::XScale)+row*Groups);
    set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
    wait_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);
    TSTORE(x_out,x); TSTORE(s_out,s);
    set_flag(PIPE_MTE3,PIPE_S,EVENT_ID0);
    wait_flag(PIPE_MTE3,PIPE_S,EVENT_ID0);
    dsb(DSB_DDR);
}
} // namespace hybrid_front
#endif
