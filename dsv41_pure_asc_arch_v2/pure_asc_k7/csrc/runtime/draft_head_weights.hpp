// Copyright (c) PyPTO Contributors.
#pragma once

#include <cstddef>
#include <cstring>
#include <dsv41_k7/draft_if.hpp>

namespace dsv41_k7::runtime {

// Transform one N tile from [N/16, D/16, 16, 16] to
// [D/K, N/16, K/16, 16, 16]. Every copy preserves a full NZ slab segment.
inline void pack_head_tile(const std::byte* nz, uint8_t* packed, int columns)
{
    constexpr size_t slab_stride = kHiddenSize * draft::kHeadFractal * sizeof(uint16_t);
    constexpr size_t slab_segment = draft::kL1HeadPanelK * draft::kHeadFractal * sizeof(uint16_t);
    const int slabs = columns / draft::kHeadFractal;
    for (int step = 0; step < kHiddenSize / draft::kL1HeadPanelK; ++step) {
        for (int slab = 0; slab < slabs; ++slab) {
            std::memcpy(packed + (step * slabs + slab) * slab_segment,
                        nz + slab * slab_stride + step * slab_segment, slab_segment);
        }
    }
}

}  // namespace dsv41_k7::runtime
