#include "runtime/draft_binder.hpp"
#include "runtime/w13_loader.hpp"
#include "runtime/w2_compact_loader.hpp"

#include "host_build_graph/tensor.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace dsv41_k7;
using namespace dsv41_k7::runtime;
constexpr std::array<std::pair<size_t, size_t>, 4> kTarget{{{0, 0}, {0, 383}, {39, 0}, {39, 383}}};
constexpr std::array<std::pair<size_t, size_t>, 3> kDraft{{{0, 0}, {1, 64}, {2, 127}}};
constexpr size_t kTargetPayload = kTargetLayers * kW13CompactLayerBytes;
constexpr size_t kTargetScales = kTargetLayers * kW13CompactLayerScaleBytes;

void require(bool condition, const char* what)
{
    if (!condition) throw std::runtime_error(what);
}

void acl(aclError code, const char* operation)
{
    if (code != ACL_SUCCESS) throw std::runtime_error(std::string(operation) + " ACL=" + std::to_string(code));
}

class Device {
public:
    explicit Device(int number) : id_(number)
    {
        acl(aclInit(nullptr), "aclInit");
        const auto code = aclrtSetDevice(id_);
        if (code != ACL_SUCCESS) {
            aclFinalize();
            acl(code, "aclrtSetDevice");
        }
    }
    ~Device()
    {
        aclrtResetDevice(id_);
        aclFinalize();
    }
private:
    int id_;
};

class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t bytes) { acl(aclrtMalloc(&data, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "alloc"); }
    ~DeviceBuffer() { aclrtFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    void* data{};
};

void download(void* host, const void* device, size_t bytes)
{
    acl(aclrtMemcpy(host, bytes, device, bytes, ACL_MEMCPY_DEVICE_TO_HOST), "readback");
}

template <typename T>
T object_at(uint64_t address)
{
    T object{};
    download(&object, reinterpret_cast<const void*>(address), sizeof(T));
    return object;
}

struct Compare {
    explicit Compare(const char* fixture) : file(fixture, std::ios::binary)
    {
        require(static_cast<bool>(file), "Cannot open Track 3 golden");
    }

    std::vector<uint8_t> next(size_t bytes)
    {
        std::vector<uint8_t> expected(bytes);
        require(static_cast<bool>(file.read(reinterpret_cast<char*>(expected.data()), bytes)), "Truncated golden");
        return expected;
    }

    void cpu(const Weights& weights, uint32_t rank, size_t expert, const char* name,
             size_t input, size_t output, void (*pack)(const uint8_t*, uint8_t*))
    {
        const auto source = weights.rank_view(name, rank, expert * input, input);
        std::vector<uint8_t> actual(output);
        pack(reinterpret_cast<const uint8_t*>(source.data()), actual.data());
        if (next(output) != actual) mismatch(rank, expert, name);
    }

    void device(uint32_t rank, size_t expert, const char* name, const void* base, size_t stride)
    {
        std::vector<uint8_t> actual(stride);
        download(actual.data(), static_cast<const uint8_t*>(base) + expert * stride, stride);
        if (next(stride) != actual) mismatch(rank, expert, name);
    }

    void complete() { require(file.peek() == std::char_traits<char>::eof(), "Unexpected trailing golden data"); }

    static void mismatch(uint32_t rank, size_t expert, const char* name)
    {
        throw std::runtime_error(std::string("Mismatch in ") + name + " rank=" + std::to_string(rank) +
                                 " expert=" + std::to_string(expert));
    }

    std::ifstream file;
};

void check_draft_descriptors(DraftBinder& binder, uint32_t rank)
{
    DraftTailInputs input{};
    // Descriptor readback only. The caller-owned leaf placeholders must
    // never be dispatched as a Target/Draft graph or used as peer windows.
    const auto placeholder = binder.reserve(128);
    input.target_residual = binder.reserve(kStepRows * 4 * kHiddenSize * sizeof(float));
    input.target_mix = binder.reserve(kStepRows * 4 * sizeof(float));
    input.draft_residual = binder.reserve(kSpecDraftTokens * 4 * kHiddenSize * sizeof(float));
    input.draft_mix = binder.reserve(kSpecDraftTokens * 4 * sizeof(float));
    input.context = {placeholder, placeholder, placeholder, placeholder, placeholder, placeholder, placeholder,
                     {placeholder, placeholder, placeholder}, {placeholder, placeholder, placeholder},
                     placeholder, placeholder, placeholder};
    input.selection = {placeholder, placeholder, placeholder};
    input.anchor = binder.reserve(64);
    input.accept.fill(placeholder);
    input.accept[20] = 16392;
    input.accept[21] = 1;
    input.promote = placeholder;
    input.commit.fill(placeholder);
    input.initial_mode = draft::kDraftPropose;
    const std::array<uint64_t, 4> windows{binder.reserve(64), binder.reserve(64),
                                         binder.reserve(64), binder.reserve(64)};
    std::memcpy(input.markov_mesh.data(), windows.data(), sizeof(windows));
    input.markov_mesh[8] = rank;
    input.markov_mesh[9] = kTpWorldSize;
    input.markov_mesh[10] = 1;
    for (auto &layer : input.layers) {
        layer.attention = {placeholder, placeholder, placeholder, placeholder, placeholder};
        layer.attention_collective = {placeholder, placeholder, placeholder, placeholder,
                                      placeholder, placeholder, placeholder};
        layer.moe = {placeholder, placeholder, placeholder, placeholder, placeholder, placeholder, 0, 0};
        layer.moe_collective = layer.attention_collective;
        layer.grouped_tp8.fill(placeholder);
        layer.grouped_tp8[43] = 1;
    }
    const auto launch = binder.bind_tail(input);
    const auto tail = object_at<draft::DraftTailPacket>(launch.tail);
    require(tail.rank == rank && tail.world == kTpWorldSize && tail.version == draft::kDraftTailAbi &&
            tail.draft_head == launch.draft_head.packet && tail.target_head == launch.target_head &&
            tail.enabled == launch.enabled, "Draft tail rank/launch mismatch");
    const auto packet = object_at<draft::HeadPacket>(tail.draft_head);
    require(packet.rank == rank && packet.rows == kSpecDraftTokens &&
            packet.weights == binder.weight("lm_head_weight").address, "Draft head rank/weight mismatch");
    const auto layers = object_at<std::array<draft::DraftLayerPacket, kDraftLayers>>(tail.draft_layers);
    for (int i = 0; i < kDraftLayers; ++i) {
        const auto moe = object_at<draft::DraftMoeBinding>(layers[i].moe);
        const auto args = object_at<std::array<uint64_t, 48>>(moe.grouped_tp8);
        const auto w2 = object_at<simpler::hbg::Tensor>(args[0]);
        const auto w13 = object_at<simpler::hbg::Tensor>(args[5]);
        require(w2.buffer.addr == binder.weight("draft_routed_w2", i).address &&
                w13.buffer.addr == binder.weight("draft_routed_w13", i).address && args[45] == static_cast<uint64_t>(i),
                "Draft per-layer MoE descriptor mismatch");
    }
    const auto markov = object_at<draft::MarkovLayout>(tail.markov);
    require(std::equal(input.markov_mesh.begin(), input.markov_mesh.end(), markov.mesh) &&
            markov.previous_weight == binder.weight("markov_markov_w1").address &&
            markov.enabled == tail.enabled, "Draft Markov mesh/embedding mismatch");
    const auto commit = object_at<std::array<uint64_t, 10>>(tail.commit);
    require(commit[3] == tail.enabled, "Draft commit enable binding mismatch");
    const auto vocab_base = uint64_t{rank} * draft::kVocabPerRank;
    const auto expected_weight = binder.weight("markov_markov_w2").address + vocab_base * 256 * sizeof(uint16_t);
    for (uint32_t step = 0; step < kSpecDraftTokens; ++step) {
        const auto score = object_at<std::array<uint64_t, 9>>(markov.score[step]);
        const auto projection = object_at<simpler::hbg::Tensor>(score[1]);
        require(score[6] == vocab_base && score[7] == draft::kVocabPerRank && score[8] == step &&
                projection.buffer.addr == expected_weight &&
                markov.select[step][5] == commit[6] + step * 64,
                "Draft Markov projection or proposal offset mismatch");
    }
}

void cpu_run(const Weights& weights, Compare& golden)
{
    for (uint32_t rank = 0; rank < kTpWorldSize; ++rank) {
        for (const auto& [layer, expert] : kTarget) {
            const auto index = layer * kTargetExperts + expert;
            golden.cpu(weights, rank, index, "routed_w13", kW13OriginalExpertBytes,
                       kW13CompactExpertBytes, pack_w13_payload);
            golden.cpu(weights, rank, index, "routed_w13_scale", kW13OriginalExpertScaleBytes,
                       kW13CompactExpertScaleBytes, pack_w13_scales);
        }
        for (const auto& [layer, expert] : kDraft) {
            const auto index = layer * kDraftExperts + expert;
            golden.cpu(weights, rank, index, "draft_routed_w13", kW13OriginalExpertBytes,
                       kW13CompactExpertBytes, pack_w13_payload);
            golden.cpu(weights, rank, index, "draft_routed_w13_scale", kW13OriginalExpertScaleBytes,
                       kW13CompactExpertScaleBytes, pack_w13_scales);
            golden.cpu(weights, rank, index, "draft_routed_w2", kW2OriginalExpertBytes,
                       kW2CompactExpertBytes, pack_w2_payload);
            golden.cpu(weights, rank, index, "draft_routed_w2_scale", kW2OriginalExpertScaleBytes,
                       kW2CompactExpertScaleBytes, pack_w2_scales);
        }
    }
    golden.complete();
    std::puts("CPU parity exact target_ranks=8 target_experts=32 draft_ranks=8 draft_experts=24");
}

int board_run(const Weights& weights, Compare& golden, int id)
{
    const Device device(id);
    const DeviceBuffer payload(kTargetPayload), scales(kTargetScales);
    double slowest = 0;
    constexpr const char* draft_banks[] = {
        "draft_routed_w13", "draft_routed_w13_scale", "draft_routed_w2", "draft_routed_w2_scale",
    };
    for (uint32_t rank = 0; rank < kTpWorldSize; ++rank) {
        const auto stat = load_target_w13(weights, rank, 0, kTargetLayers,
                                         {payload.data, kTargetPayload, scales.data, kTargetScales});
        slowest = std::max(slowest, stat.wall_seconds);
        for (const auto& [layer, expert] : kTarget) {
            const auto index = layer * kTargetExperts + expert;
            golden.device(rank, index, "routed_w13", payload.data, kW13CompactExpertBytes);
            golden.device(rank, index, "routed_w13_scale", scales.data, kW13CompactExpertScaleBytes);
        }
        std::printf("Target W13 rank=%u experts=%zu input_bytes=%zu h2d_bytes=%zu wall_s=%.6f parity=exact\n",
                    rank, stat.experts, stat.source_bytes, stat.uploaded_bytes, stat.wall_seconds);
        std::fflush(stdout);
        DraftBinder binder(weights, rank);
        for (const auto& [layer, expert] : kDraft) {
            for (auto name : draft_banks) {
                const auto bank = binder.weight(name, layer);
                golden.device(rank, expert, name, reinterpret_cast<const void*>(bank.address),
                              bank.bytes / kDraftExperts);
            }
        }
        check_draft_descriptors(binder, rank);
        std::printf("Draft rank=%u layers=3 banks=%zu bytes=%lu tail=valid head=valid markov_vocabulary=valid parity=exact\n",
                    rank, binder.bank_count(), static_cast<unsigned long>(binder.weight_bytes()));
        std::fflush(stdout);
    }
    golden.complete();
    std::printf("ranks_bound=8 physical_cards=1 w13_cpu_workers=%u w13_max_s=%.6f goal_lt_6s=%s fallback=0\n",
                kW13LoaderThreads, slowest, slowest < 6 ? "true" : "false");
    return slowest < 6 ? 0 : 2;
}
}  // namespace

int main(int argc, char** argv)
try {
    if (argc != 3) throw std::invalid_argument("usage: test_w13_1c REFERENCE --cpu|TASK_DEVICE");
    const Weights weights;
    Compare golden(argv[1]);
    const std::string mode = argv[2];
    if (mode == "--cpu") {
        cpu_run(weights, golden);
        return 0;
    }
    size_t parsed = 0;
    const auto id = std::stoi(mode, &parsed);
    if (parsed != mode.size() || id < 0) throw std::invalid_argument("Expected one allocated physical card");
    return board_run(weights, golden, id);
} catch (const std::exception& err) {
    std::fprintf(stderr, "%s\n", err.what());
    return 1;
}
