// Copyright (c) PyPTO Contributors.
#include "runtime/target_layer_packets.hpp"
#include "runtime/target_leaf_packets.hpp"
#include "runtime/w2_compact_loader.hpp"
#include "host_build_graph/tensor.h"

#include <acl/acl.h>
#include <dsv41_k7/moe_p5.hpp>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace {
using namespace dsv41_k7;
using namespace dsv41_k7::runtime;
alignas(64) std::array<simpler::hbg::Tensor, 2> descriptors;
size_t descriptor_uploads = 0;

void require(bool pass, const char *message)
{
    if (!pass) throw std::runtime_error(message);
}

void check_binding()
{
    alignas(64) std::array<uint8_t, moe::kW2BurstPanelBytes> panel{};
    TargetMoeInputs input{};
    for (size_t slot = 0; slot < input.tensors.size(); ++slot) input.tensors[slot] = 0x10000 + 256 * slot;
    input.wire_row = 7;
    input.layer = 39;
    input.epoch = 9;
    input.stripe_ready = 0x21000;
    input.fault = 0x22000;
#ifdef TRACK3_MOE_P5_COHORTS
    input.p5_control = 0x23000;
#endif
    input.w13_bytes = kW13CompactLayerBytes;
    input.w13_scale_bytes = kW13CompactLayerScaleBytes;
    const auto addr = reinterpret_cast<uint64_t>(descriptors.data());
    bind_target_w2_burst(input, {panel.data(), kW2BurstLayerBytes}, addr, sizeof(descriptors));
    require(descriptor_uploads == 1, "Expected one descriptor transfer for the interleaved bank");
    require(descriptors[0].buffer.addr == reinterpret_cast<uint64_t>(panel.data()) &&
                descriptors[0].numel() == kW2BurstLayerBytes && descriptors[0].dtype == DataType::UINT8 &&
                descriptors[1].buffer.addr == reinterpret_cast<uint64_t>(panel.data()) + moe::kW2BurstPanelPayloadBytes &&
                descriptors[1].numel() == moe::kW2BurstPanelScaleBytes && descriptors[1].dtype == DataType::FP8E8M0,
            "Incorrect interleaved W2 descriptor byte range or scale alias");
    const auto packet = make_target_moe_args(input);
    static_assert(sizeof(packet) == 384);
    require(packet[0] == addr && packet[1] == addr + sizeof(descriptors[0]) && packet[24] == 8 &&
                packet[25] == 1 && packet[26] == 7 && packet[27] == moe::kW2BurstLayout &&
                packet[moe::p5::ControlArg] == input.p5_control &&
                packet[43] == 9 && packet[44] == input.stripe_ready && packet[45] == 39 &&
                packet[46] == 0 && packet[47] == input.fault,
            "Interleaved W2 packet changed the persistent leaf contract");
#ifdef TRACK3_MOE_P5_COHORTS
    for (auto control : {uint64_t{0}, input.p5_control + 8}) {
        auto invalid = input;
        invalid.p5_control = control;
        bool rejected = false;
        try { make_target_moe_args(invalid); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Missing or unaligned P5 readiness buffer must fail closed");
    }
#endif
    input.w2_layout = 0;
    bool rejected = false;
    try { make_target_moe_args(input); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "Mixed compact and interleaved W2 contracts must fail closed");
}

#ifdef TRACK3_MOE_P5_SMALL_UNION
void check_p5_schedule()
{
    using namespace moe::p5;
    for (int count = 1; count <= Slots; ++count) {
        const int first = head_count(count);
        require(first <= count && first <= HeadSlots, "P5 head out of range");
        if (count >= 17 && count <= 32)
            require(first > 0 && first < count && coordinator(count) == 0,
                    "Small-union P5 needs two nonempty cohorts and a head publisher");
        else
            require(first == (count < HeadSlots ? count : HeadSlots) && coordinator(count) == HeadSlots - 1,
                    "P5 schedule changed outside the small-union range");
    }
    constexpr std::array<int, Routes> expected{16, 16, 32, 32, 32, 48, 48, 48};
    for (unsigned mask = 1; mask < (1u << Routes); ++mask) {
        int live = 0;
        for (int token = 0; token < Routes; ++token) live += (mask >> token) & 1;
        require(route_count(mask) == live && physical_rows(live) == expected[live - 1],
                "Incorrect P5 W13 M bucket");
#ifdef TRACK3_MOE_P5_TOKEN_WINDOWS
        const auto window = front_window(mask);
        const int base = window >> 8, rows = window & 255;
        require(rows >= physical_rows(live) && rows <= TokenRows && rows % 16 == 0 &&
                    base >= 0 && base + rows <= TokenRows,
                "Invalid W13 token dictionary window");
        for (int token = 0; token < Routes; ++token)
            if (mask & (1u << token))
                require(base <= token * Components && (token + 1) * Components <= base + rows,
                        "W13 token window skipped a routed component");
#endif
    }
    for (int count = 17; count <= 32; ++count) {
        std::array<unsigned, Slots> masks{};
        for (int token = 0; token < Routes; ++token)
            for (int pick = 0; pick < 6; ++pick) masks[(6 * token + pick) % count] |= 1u << token;
        int offsets[Slots + 1]{};
        for (int slot = 0; slot < count; ++slot)
            offsets[slot + 1] = offsets[slot] + physical_rows(route_count(masks[slot]));
        const int head_rows = offsets[head_count(count)];
        const int tail_rows = offsets[count] - head_rows;
        require(head_rows > 0 && tail_rows > 0 && head_rows % 16 == 0 && tail_rows % 16 == 0 &&
                    offsets[count] <= FrontRows,
                "P5 head and tail must partition the batched activation buffer on NZ tile boundaries");
#ifdef TRACK3_MOE_P5_TOKEN_WINDOWS
        const int head = head_count(count), max_head_routes = Slots - (count - head);
        std::array<bool, 2 * HeadSlots> workers{};
        for (int owner = 0; owner < HeadSlots; ++owner) {
            for (int role = 1; role <= 2; ++role) {
                const int worker = compact_worker_small(count, head, owner, role);
                require(0 <= worker && worker < 2 * HeadSlots && !workers[worker],
                        "P5 worker permutation duplicates or drops a compact lane");
                workers[worker] = true;
                if (worker >= max_head_routes) continue;
                if (count >= 26)
                    require(owner < head || owner >= count, "P5 head compact assigned behind a whole tail");
                else if (role == 1)
                    for (int wave = 0; wave < 3; ++wave) {
                        const int job = w13_job(owner, count, wave, count <= 21);
                        require(job < 0 || job / 2 < head, "P5 head compact assigned behind a tail panel");
                    }
            }
        }
        require(compact_worker_small(count, head, coordinator(count), 2) < head,
                "P5 head publisher is assigned a tail route");
#endif
    }
    std::puts("TARGET_P5_CPU_PASS union=17..32 route_masks=255 nonempty_head_and_tail=16");
}
#endif
} // namespace

// Exercise the real host descriptor emitter without creating an ACL context.
extern "C" aclError aclrtMemcpy(void *dst, size_t dst_max, const void *src, size_t count, aclrtMemcpyKind kind)
{
    if (dst != descriptors.data() || dst_max != sizeof(descriptors) || count != sizeof(descriptors) ||
        kind != ACL_MEMCPY_HOST_TO_DEVICE)
        return ACL_ERROR_INVALID_PARAM;
    std::memcpy(dst, src, count);
    ++descriptor_uploads;
    return ACL_SUCCESS;
}

int main(int argc, char **argv) try {
    if (argc != 2) throw std::invalid_argument("usage: test_w2_burst_cpu FIXTURE_U38_BURST");
    check_binding();
#ifdef TRACK3_MOE_P5_SMALL_UNION
    check_p5_schedule();
#endif
    const std::filesystem::path input(argv[1]);
    const Weights model;
    require_target_w2_filepin(model);
    std::ifstream ids(input / "arg2.bin", std::ios::binary);
    std::ifstream golden(input / "w2-burst.bin", std::ios::binary);
    std::vector<uint8_t> actual(kW2BurstExpertBytes), expected(kW2BurstExpertBytes);
    size_t hit = 0;
    for (int32_t expert = 0; ids.read(reinterpret_cast<char *>(&expert), sizeof(expert));) {
        if (expert < 0) break;
        require(expert < kTargetExperts, "Invalid expert ID in real 1017 fixture");
        const auto weight = model.rank_view("routed_w2", 0, expert*kW2OriginalExpertBytes, kW2OriginalExpertBytes);
        const auto scale = model.rank_view("routed_w2_scale", 0, expert*kW2OriginalExpertScaleBytes, kW2OriginalExpertScaleBytes);
        pack_w2_burst(reinterpret_cast<const uint8_t *>(weight.data()),
                      reinterpret_cast<const uint8_t *>(scale.data()), actual.data());
        require(static_cast<bool>(golden.read(reinterpret_cast<char *>(expected.data()), expected.size())),
                "Incomplete real-1017 W2 reference");
        if (actual != expected) {
            size_t offset = 0;
            while (actual[offset] == expected[offset]) ++offset;
            std::fprintf(stderr, "W2 byte mismatch expert=%d offset=%zu got=%u expected=%u\n", expert, offset,
                         static_cast<unsigned>(actual[offset]), static_cast<unsigned>(expected[offset]));
            return 2;
        }
        ++hit;
    }
    require(hit == 38 && golden.peek() == EOF, "Real U38 W2 fixture was not fully compared");
    std::printf("TARGET_W2_BURST_CPU_PASS rank=0 experts=%zu bytes=%zu packet_bytes=384 descriptor_uploads=%zu fallback=0\n",
                hit, hit * actual.size(), descriptor_uploads);
    return 0;
} catch (const std::exception &error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
