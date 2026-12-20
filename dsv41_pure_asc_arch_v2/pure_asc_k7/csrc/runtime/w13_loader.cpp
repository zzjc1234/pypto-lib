#include "w13_loader.hpp"

#include <cstring>
#include <stdexcept>

#include "fp4_host_transpose.hpp"

#ifdef TRACK3_MOE_V7
#include "w13_scatter_format.hpp"
#endif

namespace dsv41_k7::runtime {

void pack_w13_payload(const uint8_t* source, uint8_t* destination)
{
    constexpr int original_panel_n = 64;
    constexpr int source_pitch = original_panel_n;
    constexpr int source_k_pair = 256;
    constexpr int source_k_half = source_k_pair / 2;
    constexpr int tile_k = 64;
    constexpr int tile_n = 16;
    static_assert(kHiddenSize % source_k_pair == 0 && kTp8ExpertInter % tile_n == 0);
    for (int half = 0; half < 2; ++half) {
        for (int k = 0; k < kHiddenSize; k += tile_k) {
            for (int n = 0; n < kTp8ExpertInter; n += tile_n) {
                const int panel = (n / original_panel_n * 2 + (k / source_k_half) % 2) *
                    (kHiddenSize / source_k_pair) + k / source_k_pair;
                const auto* tile = source + (panel * source_k_half + k % source_k_half) * source_pitch +
                    half * (original_panel_n / 2) + n % original_panel_n / 2;
                fp4_host::transpose_fp4_tile<source_pitch>(tile, destination, tile_k);
                destination += tile_n * (tile_k / 2);
            }
        }
    }
}

void pack_w13_scales(const uint8_t* source, uint8_t* destination)
{
    constexpr int tile = 16;
    constexpr int panel_tiles = 64 / tile;
    constexpr size_t bytes = tile * (kHiddenSize / 32);
    for (int half = 0; half < 2; ++half) {
        for (int n = 0; n < kTp8ExpertInter / tile; ++n) {
            const auto tile_index = n / panel_tiles * 2 * panel_tiles + half * panel_tiles + n % panel_tiles;
            std::memcpy(destination, source + tile_index * bytes, bytes);
            destination += bytes;
        }
    }
}

W13LoadStats load_target_w13(const Weights& weights, uint32_t rank, uint32_t first_layer,
                            uint32_t layer_count, const W13DeviceBuffers& destination)
{
    if (rank >= kTpWorldSize || first_layer >= kTargetLayers || !layer_count ||
        layer_count > kTargetLayers - first_layer)
        throw std::invalid_argument("Invalid rank or layer range for Target W13");
    for (const auto* name : {"routed_w13", "routed_w13_scale"}) {
        if (!weights.accepts_tensor_carrier(name))
            throw std::runtime_error(std::string("Target W13 requires an approved weight carrier for ") + name);
    }
#ifdef TRACK3_MOE_V7
    constexpr auto payload = pack_w13_scatter_payload;
    constexpr auto scales = pack_w13_scatter_scales;
#else
    constexpr auto payload = pack_w13_payload;
    constexpr auto scales = pack_w13_scales;
#endif
    return stream_expert_weights(weights, rank, size_t{first_layer} * kTargetExperts,
                                 size_t{layer_count} * kTargetExperts,
                                 {"routed_w13", kW13OriginalExpertBytes, kW13CompactExpertBytes, payload},
                                 {"routed_w13_scale", kW13OriginalExpertScaleBytes, kW13CompactExpertScaleBytes, scales},
                                 destination);
}
}  // namespace dsv41_k7::runtime
