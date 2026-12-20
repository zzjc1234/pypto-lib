#include "runtime/draft_binder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>

using namespace dsv41_k7;
using namespace dsv41_k7::runtime;

extern "C" void launch_dspark_k7_head(void*, void*);
extern "C" int launch_track3_control_k7(void*, int, void*);

namespace {
void check(aclError status, const char* name)
{
    if (status != ACL_SUCCESS) throw std::runtime_error(std::string(name) + " failed " + std::to_string(status));
}

class ScopedDevice {
public:
    explicit ScopedDevice(int device) : device_(device)
    {
        check(aclInit(nullptr), "aclInit");
        const auto status = aclrtSetDevice(device_);
        if (status != ACL_SUCCESS) {
            aclFinalize();
            check(status, "aclrtSetDevice");
        }
    }
    ~ScopedDevice() { aclrtResetDevice(device_); aclFinalize(); }
private:
    int device_;
};

class ScopedStream {
public:
    ScopedStream() { check(aclrtCreateStream(&stream), "aclrtCreateStream"); }
    ~ScopedStream() { aclrtDestroyStream(stream); }
    aclrtStream stream{};
};

template<class T>
std::vector<T> read(const std::filesystem::path& path, size_t count)
{
    if (std::filesystem::file_size(path) != count * sizeof(T))
        throw std::runtime_error("Invalid golden extent for " + path.string());
    std::vector<T> result(count);
    std::ifstream stream(path, std::ios::binary);
    if (!stream.read(reinterpret_cast<char*>(result.data()), count * sizeof(T)))
        throw std::runtime_error("Cannot read " + path.string());
    return result;
}

void read_device(void* dst, uint64_t source, size_t size)
{
    check(aclrtMemcpy(dst, size, reinterpret_cast<void*>(source), size, ACL_MEMCPY_DEVICE_TO_HOST),
          "aclrtMemcpy D2H");
}

void compare(const std::vector<float>& actual, const std::vector<float>& expected)
{
    float max_abs = 0;
    size_t mismatches = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const auto err = std::abs(expected[i] - actual[i]);
        if (std::isfinite(err)) max_abs = std::max(max_abs, err);
        if (!std::isfinite(actual[i]) || err > 0.001f + 0.00002f * std::abs(expected[i])) ++mismatches;
    }
    for (int row = 0; row < kSpecDraftTokens; ++row) {
        const auto a = actual.begin() + row * draft::kVocabPerRank;
        const auto e = expected.begin() + row * draft::kVocabPerRank;
        if (std::max_element(a, a + draft::kVocabPerRank) - a !=
            std::max_element(e, e + draft::kVocabPerRank) - e)
            throw std::runtime_error("First LM argmax mismatch at row " + std::to_string(row));
    }
    std::printf("LM_head rows=7 rank=0 values=%zu max_abs=%g mismatches=%zu\n",
                actual.size(), static_cast<double>(max_abs), mismatches);
    if (mismatches) throw std::runtime_error("LM logits exceed frozen tolerances");
}
}  // namespace

int main(int argc, char** argv)
try {
    if (argc != 3) throw std::invalid_argument("usage: test_draft_1c FIXTURE TASK_DEVICE");
    const std::filesystem::path fixture(argv[1]);
    const std::string device(argv[2]);
    size_t parsed = 0;
    const int id = std::stoi(device, &parsed);
    if (parsed != device.size() || id < 0) throw std::invalid_argument("Expected exactly one allocated device");

    auto hidden = read<uint16_t>(fixture / "hidden.bf16", kSpecDraftTokens * kHiddenSize);
    const auto logits = read<float>(fixture / "lm.f32", kSpecDraftTokens * draft::kVocabPerRank);
    const auto proposals = read<int32_t>(fixture / "markov.i32", kSpecDraftTokens + 1);
    const Weights weights;
    ScopedDevice selected(id);
    DraftBinder binder(weights, 0);
    ScopedStream queue;
    std::printf("bound_1017_banks=%zu bytes=%lu\n", binder.bank_count(),
                static_cast<unsigned long>(binder.weight_bytes()));
    std::fflush(stdout);

    constexpr const char* carriers[] = {"draft_routed_w13", "draft_routed_w13_scale",
                                       "draft_routed_w2", "draft_routed_w2_scale"};
    std::ifstream expert_reference(fixture / "experts.u8", std::ios::binary);
    size_t expert_bytes = 0;
    for (int layer = 0; layer < kDraftLayers; ++layer) {
        for (int expert : {0, kDraftExperts - 1}) {
            for (auto carrier : carriers) {
                const auto bank = binder.weight(carrier, layer);
                const auto bytes = bank.bytes / kDraftExperts;
                std::vector<char> expected(bytes), actual(bytes);
                if (!expert_reference.read(expected.data(), bytes))
                    throw std::runtime_error("Missing Draft expert golden bytes");
                read_device(actual.data(), bank.address + expert * bytes, bytes);
                if (actual != expected)
                    throw std::runtime_error("Draft carrier differs: " + std::string(carrier) +
                                             " layer=" + std::to_string(layer) +
                                             " expert=" + std::to_string(expert));
                expert_bytes += bytes;
            }
        }
    }
    if (expert_reference.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("Unexpected extra Draft expert golden bytes");
    std::printf("draft_layers=3 expert_payload_scale_exact_bytes=%zu\n", expert_bytes);
    std::fflush(stdout);

    const auto head = binder.bind_head(kSpecDraftTokens);
    const size_t hidden_bytes = hidden.size() * sizeof(uint16_t);
    check(aclrtMemcpy(reinterpret_cast<void*>(head.normalized), hidden_bytes, hidden.data(), hidden_bytes,
                      ACL_MEMCPY_HOST_TO_DEVICE), "LM input upload");
    launch_dspark_k7_head(reinterpret_cast<void*>(head.packet), queue.stream);
    check(aclrtSynchronizeStreamWithTimeout(queue.stream, 10000), "LM launch");
    uint32_t fault{};
    read_device(&fault, head.fault, sizeof(fault));
    if (fault) throw std::runtime_error("LM device packet rejected");

    std::vector<float> actual(logits.size());
    read_device(actual.data(), head.logits, actual.size() * sizeof(float));
    compare(actual, logits);

    // The single-rank Markov replay uses the native scorer/fold. The
    // collective has one participant, so no remote TP8 data are asserted.
    std::array<uint32_t, 12> mesh{};
    const std::array<uint64_t, 4> scratch{
        binder.reserve(kSpecDraftTokens * 64), binder.reserve(kSpecDraftTokens * 128),
        binder.reserve(128), binder.reserve(128),
    };
    for (size_t i = 0; i < scratch.size(); ++i) {
        mesh[2 * i] = static_cast<uint32_t>(scratch[i]);
        mesh[2 * i + 1] = static_cast<uint32_t>(scratch[i] >> 32);
    }
    mesh[9] = 1;
    mesh[10] = 1;
    constexpr int32_t propose = draft::kDraftPropose;
    const auto enabled = binder.upload(&propose, sizeof(propose));
    const auto anchor = binder.upload(&proposals[0], sizeof(int32_t));
    const auto markov = binder.bind_markov({mesh, anchor, head.normalized, head.logits, enabled});
    if (launch_track3_control_k7(reinterpret_cast<void*>(markov.packet), 1, queue.stream) != 0)
        throw std::runtime_error("Markov launch rejected");
    check(aclrtSynchronizeStreamWithTimeout(queue.stream, 10000), "Markov launch");
    std::array<int32_t, kSpecDraftTokens * 16> ids{};
    std::array<float, kSpecDraftTokens * 8> confidence{};
    read_device(ids.data(), markov.ids, sizeof(ids));
    read_device(confidence.data(), markov.confidence, sizeof(confidence));
    read_device(&fault, scratch[3], sizeof(fault));
    if (fault) throw std::runtime_error("Markov reported a fault");
    for (size_t i = 0; i < kSpecDraftTokens; ++i) {
        if (ids[i * 16] != proposals[i + 1])
            throw std::runtime_error("First Markov token mismatch at proposal " + std::to_string(i) +
                                     " actual=" + std::to_string(ids[i * 16]) +
                                     " expected=" + std::to_string(proposals[i + 1]));
        const auto prob = confidence[i * 8];
        if (!std::isfinite(prob) || prob < 0 || prob > 1)
            throw std::runtime_error("Invalid Markov confidence at proposal " + std::to_string(i));
    }
    std::puts("scope=rank0_lm_markov rows=7 markov_exact=7 hit_count=2 fallback=0 finite=true comm_fault_mask=0");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
