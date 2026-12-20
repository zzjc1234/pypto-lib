// Copyright (c) PyPTO Contributors.
#pragma once

#include "target_route_c.hpp"
#include "kernels/mxfp8_projection_m16.hpp"

#ifdef __DAV_CUBE__
namespace dsv41_k7::runtime::route_c {

using namespace dsv41;

template <typename T, int Rows, int Cols>
using GateNz = Tile<TileType::Mat, T, Rows, Cols,
    BLayout::ColMajor, Rows, Cols, SLayout::RowMajor, 512>;

__aicore__ inline void preload_gate(__gm__ bfloat16_t* weights, int first_column)
{
    using Weight = dsv41::GM<bfloat16_t, GateColumns, WeightK>;
    GateNz<bfloat16_t, GateColumns, WeightK> tile;
    for (int panel = 0; panel < WeightPanels; ++panel) {
        TASSIGN(tile, gate_l1(panel));
        Weight gm(weights + first_column * kHiddenSize + panel * WeightK,
                  {GateColumns, WeightK}, {GateColumns, kHiddenSize});
        TLOAD<TLoadL2Hint::NotAllocKeep>(tile, gm);
    }
}

__aicore__ inline void gate(__gm__ bfloat16_t* x, __gm__ float* output, int first_column)
{
    // Same ten K512 BF16 MADs and eight valid rows as track_b_gate_n32.
    constexpr int CubeK = 512;
    using Input = dsv41::GM<bfloat16_t, Top6Rows, WeightK>;
    using InputNz = Tile<TileType::Mat, bfloat16_t, M, WeightK,
        BLayout::ColMajor, Top6Rows, WeightK, SLayout::RowMajor, 512>;
    using WeightZn = Tile<TileType::Mat, bfloat16_t, WeightK, GateColumns,
        BLayout::RowMajor, WeightK, GateColumns, SLayout::ColMajor, 512>;
    using Left = Tile<TileType::Left, bfloat16_t, M, CubeK,
        BLayout::ColMajor, Top6Rows, CubeK, SLayout::RowMajor, 512,
        PadValue::Null, CompactMode::Normal>;
    using Right = Tile<TileType::Right, bfloat16_t, CubeK, GateColumns,
        BLayout::RowMajor, CubeK, GateColumns, SLayout::ColMajor, 512,
        PadValue::Null, CompactMode::Normal>;

    set_atomic_none();
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
    TileAcc<float, M, GateColumns, Top6Rows> acc;
    TASSIGN(acc, 0);
    InputNz input;
    WeightZn weight;
    Left left;
    Right right;
    constexpr int InputBytes = M * WeightK * sizeof(bfloat16_t);
    auto load_input = [&](int panel) __aicore__ {
        const auto event = static_cast<event_t>(panel % 2);
        TASSIGN(input, (panel % 2) * InputBytes);
        Input rows(x + panel * WeightK, {Top6Rows, WeightK}, {Top6Rows, kHiddenSize});
        TLOAD(input, rows);
        set_flag(PIPE_MTE2, PIPE_MTE1, event);
    };
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    load_input(0);
    load_input(1);
    for (int panel = 0; panel < WeightPanels; ++panel) {
        const auto event = static_cast<event_t>(panel % 2);
        TASSIGN(input, (panel % 2) * InputBytes);
        TASSIGN(weight, gate_l1(panel));
        wait_flag(PIPE_MTE2, PIPE_MTE1, event);
        for (int slot = 0; slot < 2; ++slot) {
            const auto cube_event = static_cast<event_t>(slot);
            TASSIGN(left, slot * L0SlotBytes);
            TASSIGN(right, slot * L0SlotBytes);
            wait_flag(PIPE_M, PIPE_MTE1, cube_event);
            TEXTRACT(left, input, 0, slot * CubeK);
            TEXTRACT(right, weight, slot * CubeK, 0);
            set_flag(PIPE_MTE1, PIPE_M, cube_event);
            wait_flag(PIPE_MTE1, PIPE_M, cube_event);
            if (panel == 0 && slot == 0) TMATMUL(acc, left, right);
            else TMATMUL_ACC(acc, acc, left, right);
            set_flag(PIPE_M, PIPE_MTE1, cube_event);
        }
        if (panel + 2 < WeightPanels) {
            set_flag(PIPE_MTE1, PIPE_MTE2, event);
            wait_flag(PIPE_MTE1, PIPE_MTE2, event);
            load_input(panel + 2);
        }
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    store_acc<float, GateColumns, Top6Rows>(acc, output + first_column, kTargetExperts);
}

using SharedStage = ProjectionStage<GateColumns, WeightK, 0, ProjectionSlot>;

__aicore__ inline void bind_shared_weights(SharedStage& stage, int panel)
{
    const int base = SharedL1 + panel * SharedPanelBytes;
    stage.bind_weight(base);
    TASSIGN(stage.weight_scale, base + SharedWeightBytes);
}

__aicore__ inline void preload_shared(__gm__ F* weight, __gm__ S* scales, int col)
{
    using WeightScale = dsv41::GM<S, WeightK / Group, GateColumns, Layout::MX_B_NN>;
    SharedStage stage;
    for (int panel = 0; panel < WeightPanels; ++panel) {
        bind_shared_weights(stage, panel);
        stage.load_weight(weight + col * kHiddenSize, kHiddenSize, kTp8ExpertInter, panel * WeightK);
        WeightScale gm(scales + col * (kHiddenSize / Group) + panel * (WeightK / Group) * 16,
                       {WeightK / Group, GateColumns}, {kHiddenSize / Group, kTp8ExpertInter});
        TLOAD(stage.weight_scale, gm);
    }
}

__aicore__ inline void shared(__gm__ F* x, __gm__ S* scales, __gm__ bfloat16_t* output)
{
    using Input = dsv41::GM<F, M, WeightK>;
    using InputScale = dsv41::GM<S, M, WeightK / Group, Layout::MX_A_ZZ>;
    SharedStage stage;
    constexpr int InputBytes = M * WeightK + M * (WeightK / Group);
    auto bind_input = [&](int panel) __aicore__ {
        const int base = (panel % 2) * InputBytes;
        TASSIGN(stage.activation, base);
        TASSIGN(stage.activation_scale, base + M * WeightK);
    };
    auto load_input = [&](int panel) __aicore__ {
        const auto event = static_cast<event_t>(panel % 2);
        bind_input(panel);
        Input rows(x + panel * WeightK, {M, WeightK}, {M, kHiddenSize});
        InputScale row_scales(scales + panel * (WeightK / Group) * M,
                             {M, WeightK / Group}, {M, kHiddenSize / Group});
        TLOAD(stage.activation, rows);
        TLOAD(stage.activation_scale, row_scales);
        set_flag(PIPE_MTE2, PIPE_MTE1, event);
    };
    Acc<GateColumns> acc;
    TASSIGN(acc, 0);
    MxCubePipeline cube;
    cube.start();
    load_input(0);
    load_input(1);
    for (int panel = 0; panel < WeightPanels; ++panel) {
        const auto event = static_cast<event_t>(panel % 2);
        bind_input(panel);
        bind_shared_weights(stage, panel);
        wait_flag(PIPE_MTE2, PIPE_MTE1, event);
        for (int k = 0; k < WeightK; k += 512)
            cube.multiply<GateColumns, WeightK, 512>(acc, stage.activation, stage.activation_scale,
                                                    stage.weight, stage.weight_scale, k, k);
        if (panel + 2 < WeightPanels) {
            set_flag(PIPE_MTE1, PIPE_MTE2, event);
            wait_flag(PIPE_MTE1, PIPE_MTE2, event);
            load_input(panel + 2);
        }
    }
    cube.drain();
    store_acc<bfloat16_t, GateColumns>(acc, output, 320);
}

}  // namespace dsv41_k7::runtime::route_c
#endif
