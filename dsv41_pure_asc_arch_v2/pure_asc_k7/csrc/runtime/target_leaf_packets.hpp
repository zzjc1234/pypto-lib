#pragma once

#include <array>
#include <cstdint>

#include <dsv41_k7/comm_if.hpp>
#include <dsv41_k7/engram_if.hpp>
#include <dsv41_k7/indexer_if.hpp>

#include "target_stage_bindings.hpp"

namespace dsv41_k7::runtime {

using LeafArguments = std::array<uint64_t, 48>;

struct TargetMlaInputs {
    // Ordered Tensor descriptor addresses, from Query through Scales B.
    std::array<uint64_t, 18> tensors;
    uint64_t wire_row;
    uint64_t gather_plan;
    uint64_t latent_ready;
    uint64_t stripe_ready;
    uint64_t fault;
    uint64_t trace;
    uint32_t epoch;
    uint32_t layer;
};

LeafArguments make_target_mla_args(const TargetMlaInputs &inputs);

struct TargetMoeInputs {
    std::array<uint64_t, 24> tensors;
    uint64_t wire_row;
    uint64_t stripe_ready;
    uint64_t fault;
    uint64_t trace;
    uint64_t w13_bytes;
    uint64_t w13_scale_bytes;
    uint64_t w2_bytes;
    uint64_t w2_scale_bytes;
    uint64_t w2_layout;
    uint64_t p5_control;
    uint64_t scatter_plan;
    uint64_t scatter_schedule;
    uint32_t epoch;
    uint32_t layer;
#ifdef DSV41_T8_MOE_V6
    // Host-only. Validate the original producer descriptors before
    // lowering the leaf argument vector to physical bases.
    std::array<uint64_t,24> physical{};
#endif
};

LeafArguments make_target_moe_args(const TargetMoeInputs &inputs);

void validate_target_source(const indexer::Packet &source, uint32_t layer);
void validate_target_engram(const engram::LookupArgs &lookup, uint32_t layer);
void validate_target_hc(const comm::FusedHc640Packet &hc, uint32_t rank);

}  // namespace dsv41_k7::runtime
