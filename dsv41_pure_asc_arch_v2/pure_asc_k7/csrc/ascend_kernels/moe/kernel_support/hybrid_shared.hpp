// Copyright (c) PyPTO Contributors.
#pragma once
namespace shared_pipeline {
using namespace mk2_fused;
// Reuse only the third W13 slab after Shared's MTE1 readers retire.
constexpr int SharedBase=shape::WeightL1+2*shape::WeightSlab;
static_assert(SW2_L1_SW+1600<=shape::WeightSlab);
static_assert(SharedBase%512==0 && SharedBase+SW2_L1_SW+1600<=512*1024);

template<bool Input=true,bool Weight=true>
__aicore__ inline void load(__gm__ int64_t* args,int w2_col) {
    constexpr int G = SHARED_W2_K / MX_GROUP; // 10
    using MatX = Tile<TileType::Mat, F8, T_PAD, SHARED_W2_K, BLayout::ColMajor, T_PAD, SHARED_W2_K, SLayout::RowMajor, 512>;
    using MatSX = Tile<TileType::Mat, E8, T_PAD, G, BLayout::RowMajor, T_PAD, G, SLayout::RowMajor, 32>;
    using MatW = Tile<TileType::Mat, F8, SHARED_W2_K, W2_N, BLayout::ColMajor, SHARED_W2_K, W2_N, SLayout::RowMajor, 512>;
    using MatSW = Tile<TileType::Mat, E8, G, W2_N, BLayout::ColMajor, G, W2_N, SLayout::ColMajor, 32>;
    MatX mx;  TASSIGN(mx, SharedBase + SW2_L1_X);
    MatSX msx; TASSIGN(msx, SharedBase + SW2_L1_SX);
    MatW mw;  TASSIGN(mw, SharedBase + SW2_L1_W);
    MatSW msw; TASSIGN(msw, SharedBase + SW2_L1_SW);

    GlobalTensor<F8, pto::Shape<1, 1, 1, T_PAD, SHARED_W2_K>, pto::Stride<5120, 5120, 5120, SHARED_W2_K, 1>, pto::Layout::ND>
        gx(ptr_of<F8>(args, ARG_SHARED_X));
    GlobalTensor<E8, TileShape2D<E8, T_PAD, G, pto::Layout::MX_A_ZZ>, BaseShape2D<E8, T_PAD, G, pto::Layout::MX_A_ZZ>, pto::Layout::MX_A_ZZ>
        gsx(ptr_of<E8>(args, ARG_SHARED_SX));
    GlobalTensor<F8, pto::Shape<1, 5, 20, 16, 32>, pto::Stride<1638400, 10240, 512, 32, 1>, pto::Layout::NZ>
        gw(ptr_of<F8>(args, ARG_SHARED_W) + (int64_t)w2_col * SHARED_W2_K);
    GlobalTensor<E8, TileShape2D<E8, G, W2_N, pto::Layout::MX_B_NN>, BaseShape2D<E8, G, W2_N, pto::Layout::MX_B_NN>, pto::Layout::MX_B_NN>
        gsw(ptr_of<E8>(args, ARG_SHARED_SW) + (int64_t)w2_col * G);

    if constexpr (Input) {
        TLOAD(mx, gx);
        TLOAD(msx, gsx);
    }
    if constexpr (Weight) {
        TLOAD<TLoadL2Hint::NotAllocKeep>(mw, gw);
        TLOAD<TLoadL2Hint::NotAllocKeep>(msw, gsw);
    }
    if constexpr (Input) set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID7);
}

__aicore__ inline void compute() {
    constexpr int G = SHARED_W2_K / MX_GROUP; // 10
    using MatX = Tile<TileType::Mat, F8, T_PAD, SHARED_W2_K, BLayout::ColMajor, T_PAD, SHARED_W2_K, SLayout::RowMajor, 512>;
    using MatSX = Tile<TileType::Mat, E8, T_PAD, G, BLayout::RowMajor, T_PAD, G, SLayout::RowMajor, 32>;
    using MatW = Tile<TileType::Mat, F8, SHARED_W2_K, W2_N, BLayout::ColMajor, SHARED_W2_K, W2_N, SLayout::RowMajor, 512>;
    using MatSW = Tile<TileType::Mat, E8, G, W2_N, BLayout::ColMajor, G, W2_N, SLayout::ColMajor, 32>;
    using LeftA = Tile<TileType::Left, F8, T_PAD, 64, BLayout::ColMajor, T_PAD, 64, SLayout::RowMajor, 512>;
    using ScaleA = Tile<TileType::ScaleLeft, E8, T_PAD, 2, BLayout::RowMajor, T_PAD, 2, SLayout::RowMajor, 32>;
    using RightB = Tile<TileType::Right, F8, 64, W2_N, BLayout::RowMajor, 64, W2_N, SLayout::ColMajor, 512>;
    using ScaleB = Tile<TileType::ScaleRight, E8, 2, W2_N, BLayout::ColMajor, 2, W2_N, SLayout::ColMajor, 32>;
    using AccT = Tile<TileType::Acc, float, T_PAD, W2_N, BLayout::ColMajor, T_PAD, W2_N, SLayout::RowMajor, 1024>;

    MatX mx;  TASSIGN(mx, SharedBase + SW2_L1_X);
    MatSX msx; TASSIGN(msx, SharedBase + SW2_L1_SX);
    MatW mw;  TASSIGN(mw, SharedBase + SW2_L1_W);
    MatSW msw; TASSIGN(msw, SharedBase + SW2_L1_SW);

    wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID7);
    AccT acc; TASSIGN(acc, SW2_L0C_ACC);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    for (int step = 0; step < 5; ++step) {
        const int bank = step & 1;
        const event_t ev = static_cast<event_t>(bank);
        LeftA a;  TASSIGN(a, bank * 1024);
        ScaleA sa; TASSIGN(sa, GetScaleAddr(a.data()));
        RightB b; TASSIGN(b, bank * 10240);
        ScaleB sb; TASSIGN(sb, GetScaleAddr(b.data()));
        wait_flag(PIPE_M, PIPE_MTE1, ev);
        TEXTRACT(a, mx, 0, step * 64);
        TEXTRACT(sa, msx, 0, step * 2);
        TEXTRACT(b, mw, step * 64, 0);
        TEXTRACT(sb, msw, step * 2, 0);
        set_flag(PIPE_MTE1, PIPE_M, ev);
        wait_flag(PIPE_MTE1, PIPE_M, ev);
        if (step == 0) TMATMUL_MX(acc, a, sa, b, sb);
        else           TMATMUL_MX(acc, acc, a, sa, b, sb);
        set_flag(PIPE_M, PIPE_MTE1, ev);
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
}

} // namespace shared_pipeline
