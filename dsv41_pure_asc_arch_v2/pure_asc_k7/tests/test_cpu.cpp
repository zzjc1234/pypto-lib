#include <cstdio>
#include <stdexcept>

#include <dsv41_k7/abi.hpp>
#include <dsv41_k7/attn_if.hpp>
#include <dsv41_k7/comm_if.hpp>
#include <dsv41_k7/draft_if.hpp>
#include <dsv41_k7/engine_run.hpp>
#include <dsv41_k7/engram_if.hpp>
#include <dsv41_k7/moe_if.hpp>
#include <dsv41_k7/select_if.hpp>
#include "runtime/weights_mmap.hpp"

using namespace dsv41_k7;
static_assert(sizeof(EnginePacket) == 128);
static_assert(offsetof(StepReceipt, live) == 16 && offsetof(StepReceipt, position) == 20);
static_assert(offsetof(StepReceipt, active_u_sum) == 128);
static_assert(physical_lane(31, 2) == 95);
static_assert(select::SharedPrefix{16384}.visible_rows(16392) == 0);
static_assert(engram::locate(1, engram::kBankRows[1] - 1).owner == 7);

int main()
try {
    const runtime::Weights weights;
    unsigned checksum = 0;
    for (uint32_t rank = 0; rank < kTpWorldSize; ++rank) {
        const auto lm = weights.rank_view("lm_head_weight", rank, 0, 32);
        const auto moe = weights.rank_view("routed_w13", rank, 0, 32);
        const auto tail = weights.rank_view("draft_routed_w2", rank, 0, 32);
        const auto slab = weights.engram_view(rank, engram::kPayloadStart, 32);
        for (const auto* view : {&lm, &moe, &tail, &slab}) {
            for (size_t i = 0; i < view->size(); ++i)
                checksum += std::to_integer<unsigned>(view->data()[i]);
        }
    }
    try {
        weights.rank_view("lm_head_weight", 7, weights.tensor("lm_head_weight").bytes / 8 - 1, 2);
        throw std::runtime_error("An out-of-rank mapping succeeded");
    } catch (const std::out_of_range&) {
    }
    if (!checksum) throw std::runtime_error("Mapped sample windows are all zero");
    std::printf("B=1 S=8 ABI OK; 1017 tensors=%zu Engram slabs=8; TP8 sample checksum=%u\n",
                weights.tensor_count(), checksum);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
