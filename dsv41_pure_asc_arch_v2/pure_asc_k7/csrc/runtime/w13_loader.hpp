#pragma once

#include "stream_expert_weights.hpp"

namespace dsv41_k7::runtime {

inline constexpr size_t kW13OriginalExpertBytes = kHiddenSize * 320;
inline constexpr size_t kW13OriginalExpertScaleBytes = 2 * (kHiddenSize / 32) * 320;
inline constexpr size_t kW13CompactExpertBytes = kHiddenSize * kTp8ExpertInter;
inline constexpr size_t kW13CompactExpertScaleBytes = 2 * (kHiddenSize / 32) * kTp8ExpertInter;
inline constexpr size_t kW13CompactLayerBytes = kTargetExperts * kW13CompactExpertBytes;
inline constexpr size_t kW13CompactLayerScaleBytes = kTargetExperts * kW13CompactExpertScaleBytes;
inline constexpr unsigned kW13LoaderThreads = kExpertLoaderThreads;

using W13DeviceBuffers = ExpertWeightBuffers;
using W13LoadStats = ExpertWeightLoadStats;

// One expert in gate/up order. Each payload half contains 80 K64 tiles,
// with N288 groups of 32 bytes in each tile. MX_B scales use only N288.
void pack_w13_payload(const uint8_t* source, uint8_t* destination);
void pack_w13_scales(const uint8_t* source, uint8_t* destination);

W13LoadStats load_target_w13(const Weights& weights, uint32_t rank, uint32_t first_layer,
                            uint32_t layer_count, const W13DeviceBuffers& destination);

}  // namespace dsv41_k7::runtime
