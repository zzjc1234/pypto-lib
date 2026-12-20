#include "runtime/w2_compact_loader.hpp"

#include <acl/acl.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace dsv41_k7;
using namespace dsv41_k7::runtime;

constexpr std::array<std::pair<int, int>, 7> kExperts{{
    {0, 0}, {0, 383}, {1, 17}, {17, 128}, {20, 255}, {39, 0}, {39, 383},
}};

void check(aclError result, const char* operation)
{
    if (result != ACL_SUCCESS)
        throw std::runtime_error(std::string(operation) + " ACL status=" + std::to_string(result));
}

struct Device {
    explicit Device(int device) : id(device)
    {
        check(aclInit(nullptr), "aclInit");
        const auto result = aclrtSetDevice(id);
        if (result != ACL_SUCCESS) {
            aclFinalize();
            check(result, "aclrtSetDevice");
        }
    }
    ~Device()
    {
        aclrtResetDevice(id);
        aclFinalize();
    }
    int id;
};

struct Buffer {
    explicit Buffer(size_t bytes)
    {
        check(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc W2 device bank");
    }
    ~Buffer() { aclrtFree(ptr); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void* ptr{};
};

template<class Read>
size_t check_reference(const std::filesystem::path& fixture, Read read)
{
    std::ifstream stream(fixture, std::ios::binary);
    std::vector<uint8_t> expected_w(kW2CompactExpertBytes), expected_s(kW2CompactExpertScaleBytes);
    std::vector<uint8_t> actual_w(expected_w.size()), actual_s(expected_s.size());
    for (const auto& [layer, expert] : kExperts) {
        if (!stream.read(reinterpret_cast<char*>(expected_w.data()), expected_w.size()) ||
            !stream.read(reinterpret_cast<char*>(expected_s.data()), expected_s.size()))
            throw std::runtime_error("Truncated Track 3 W2 golden " + fixture.string());
        read(layer * kTargetExperts + expert, actual_w.data(), actual_s.data());
        if (actual_w != expected_w || actual_s != expected_s)
            throw std::runtime_error("1017 compact W2 mismatch at layer " + std::to_string(layer) +
                                     " expert " + std::to_string(expert));
    }
    if (stream.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("Trailing bytes in Track 3 W2 golden");
    return kExperts.size() * (expected_w.size() + expected_s.size());
}
}  // namespace

int main(int argc, char** argv)
try {
    if (argc != 3) throw std::invalid_argument("usage: test_w2_compact GOLDEN --cpu|TASK_DEVICE");

    const Weights weights;
    const std::filesystem::path fixture(argv[1]);
    if (std::string(argv[2]) == "--cpu") {
        const auto compared = check_reference(fixture, [&weights](size_t expert, uint8_t* w, uint8_t* s) {
            const auto payload = weights.rank_view("routed_w2", 0, expert * kW2OriginalExpertBytes,
                                                   kW2OriginalExpertBytes);
            const auto scales = weights.rank_view("routed_w2_scale", 0, expert * kW2OriginalExpertScaleBytes,
                                                  kW2OriginalExpertScaleBytes);
            pack_w2_payload(reinterpret_cast<const uint8_t*>(payload.data()), w);
            pack_w2_scales(reinterpret_cast<const uint8_t*>(scales.data()), s);
        });
        std::printf("CPU parity rank=0 experts=%zu exact_bytes=%zu filepin_tensors=%zu/%zu\n", kExperts.size(),
                    compared, weights.filepin_tensor_count(), weights.tensor_count());
        std::printf("W2=%s\nW2_scales=%s\nEngram=%s\n", weights.tensor("routed_w2").path.c_str(),
                    weights.tensor("routed_w2_scale").path.c_str(), weights.engram_path(0).c_str());
        return 0;
    }

    const std::string number(argv[2]);
    size_t used = 0;
    const auto device_id = std::stoi(number, &used);
    if (used != number.size() || device_id < 0) throw std::invalid_argument("Expected one allocated card");
    if (weights.tensor("routed_w2").path.parent_path().parent_path() != kFilepinRoot ||
        weights.tensor("routed_w2_scale").path.parent_path().parent_path() != kFilepinRoot)
        throw std::runtime_error("Rank-load timing requires RAM-backed payload and scale mappings");

    const Device device(device_id);
    constexpr size_t payload_bytes = kTargetLayers * kW2CompactLayerBytes;
    constexpr size_t scale_bytes = kTargetLayers * kW2CompactLayerScaleBytes;
    const Buffer payload(payload_bytes), scales(scale_bytes);
    const auto stats = load_target_w2(weights, 0, 0, kTargetLayers, {payload.ptr, payload_bytes, scales.ptr, scale_bytes});
    std::printf("rank=0 layers=%d experts=%zu cpu_workers=%u source_bytes=%zu uploaded_bytes=%zu wall_s=%.6f\n",
                kTargetLayers, stats.experts, kW2LoaderThreads, stats.source_bytes, stats.uploaded_bytes,
                stats.wall_seconds);
    std::fflush(stdout);
    const auto compared = check_reference(fixture, [&payload, &scales](size_t expert, uint8_t* w, uint8_t* s) {
        auto* src_w = static_cast<const uint8_t*>(payload.ptr) + expert * kW2CompactExpertBytes;
        auto* src_s = static_cast<const uint8_t*>(scales.ptr) + expert * kW2CompactExpertScaleBytes;
        check(aclrtMemcpy(w, kW2CompactExpertBytes, src_w, kW2CompactExpertBytes, ACL_MEMCPY_DEVICE_TO_HOST),
              "W2 payload parity D2H");
        check(aclrtMemcpy(s, kW2CompactExpertScaleBytes, src_s, kW2CompactExpertScaleBytes, ACL_MEMCPY_DEVICE_TO_HOST),
              "W2 scale parity D2H");
    });
    std::printf("H2D parity rank=0 experts=%zu exact_bytes=%zu hit_count=%zu fallback=0 goal_lt_12s=%s\n",
                kExperts.size(), compared, stats.experts, stats.wall_seconds < 12.0 ? "true" : "false");
    return stats.wall_seconds < 12.0 ? 0 : 2;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
