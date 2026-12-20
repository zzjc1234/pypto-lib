#pragma once

#include "target_rank.hpp"

namespace dsv41_k7::runtime {

// Fixed storage geometry of the S=8 adaptive leaf. Draft's smaller routed
// top-k constrains live data, while the grouped leaf still scans 48 slots.
inline constexpr uint32_t kGroupedMoeSlots = kStepRows * kTargetTopK;
inline constexpr uint32_t kGroupedMoeRows = 16;
inline constexpr uint32_t kGroupedMoePackRows = 6 * kStepRows;
inline constexpr uint32_t kGroupedMoePackedBytes = 320 / 2;
inline constexpr uint32_t kGroupedMoePackedScaleBytes = 32;
inline constexpr uint32_t kGroupedMoeFp8Stride = 2304;
inline constexpr uint32_t kGroupedMoeFp8ScaleBytes = 3 * 96;

struct TargetMoeWorkspace {
    uint64_t normalized;
    uint64_t payload;
    uint64_t scales;
    uint64_t wire;
    uint64_t gate;
    uint64_t up;
    uint64_t activate;
    TargetRouterInputs router;
    TargetMoeInputs leaf;
};

TargetMoeWorkspace make_target_moe_workspace(StagedTargetRank &rank, uint64_t active,
                                               const std::filesystem::path &activation_lut, uint64_t ipc_wire);
void bind_target_moe_layer(StagedTargetRank &rank, const TargetMoeWorkspace &work, uint32_t layer,
                            TargetLayerInputs &inputs);

}  // namespace dsv41_k7::runtime
