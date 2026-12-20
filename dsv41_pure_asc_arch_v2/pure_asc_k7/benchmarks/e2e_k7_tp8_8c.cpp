#include "runtime/target_binder.hpp"
#include "runtime/engine_host.hpp"
#include "runtime/target_cache.hpp"
#include "runtime/target_layer_packets.hpp"
#include "runtime/target_rank.hpp"
#include "runtime/target_prepare_host.hpp"
#include "runtime/target_model_packets.hpp"
#include "runtime/draft_rank_packets.hpp"
#include "runtime/agentx_replay.hpp"
#include "runtime/weights_mmap.hpp"
#include "host_build_graph/tensor.h"

#include <algorithm>
#include <charconv>
#include <string_view>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <fstream>
#include <future>
#include <optional>
#include <nlohmann/json.hpp>

namespace {
uint32_t number(const char *text)
{
    uint32_t value = 0;
    const auto *end = text + std::strlen(text);
    const auto parsed = std::from_chars(text, end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::invalid_argument("Expected a single nonnegative device or rank number");
    return value;
}

uint32_t allocated_device()
{
    const auto *allocated = std::getenv("TASK_DEVICE");
    if (!allocated) throw std::invalid_argument("Rank smoke requires a single task-submit device");
    const auto device = number(allocated);
    if (device >= dsv41_k7::kTpWorldSize)
        throw std::invalid_argument("Rank smoke requires a single task-submit device");
    return device;
}

void acl_check(aclError rc, const char *operation)
{
    if (rc != ACL_SUCCESS)
        throw std::runtime_error(std::string(operation) + " ACL " + std::to_string(rc));
}

struct AclDevice {
    explicit AclDevice(uint32_t device) : id(device)
    {
        acl_check(aclInit(nullptr), "Cache smoke init");
        const auto rc = aclrtSetDevice(id);
        if (rc != ACL_SUCCESS) {
            aclFinalize();
            acl_check(rc, "Cache smoke device");
        }
    }
    ~AclDevice()
    {
        aclrtResetDevice(id);
        aclFinalize();
    }
    AclDevice(const AclDevice &) = delete;
    AclDevice &operator=(const AclDevice &) = delete;
    uint32_t id;
};

struct DeviceBuffer {
    explicit DeviceBuffer(size_t bytes)
    {
        acl_check(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "Cache smoke allocation");
    }
    ~DeviceBuffer() { aclrtFree(ptr); }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    void *ptr{};
};

void check_w2_upload(uint32_t rank)
{
    using namespace dsv41_k7;
    using namespace dsv41_k7::runtime;
    const Weights weights;
    require_target_w2_filepin(weights);
    constexpr size_t payload_bytes = kTargetLayers * kW2CompactLayerBytes;
    constexpr size_t scale_bytes = kTargetLayers * kW2CompactLayerScaleBytes;
    const auto packet_bytes = target_expert_descriptor_bytes();
    const DeviceBuffer payload(payload_bytes), scales(scale_bytes), descriptors(kTargetLayers * packet_bytes);
    std::array<W2DeviceBuffers, kTargetLayers> layers{};
    const auto stats = upload_target_w2(weights, rank, {payload.ptr, payload_bytes, scales.ptr, scale_bytes}, layers);
    for (size_t layer = 0; layer < layers.size(); ++layer) {
        TargetMoeInputs inputs{};
        const auto address = reinterpret_cast<uint64_t>(descriptors.ptr) + layer * packet_bytes;
        bind_target_w2(inputs, layers[layer], address, packet_bytes);
        std::array<simpler::hbg::Tensor, 2> actual{};
        acl_check(aclrtMemcpy(actual.data(), sizeof(actual), reinterpret_cast<void *>(address), packet_bytes,
                              ACL_MEMCPY_DEVICE_TO_HOST), "W2 descriptors readback");
        if (inputs.tensors[0] != address || inputs.tensors[1] != address + sizeof(actual[0]) ||
            actual[0].buffer.addr != reinterpret_cast<uint64_t>(payload.ptr) + layer * kW2CompactLayerBytes ||
            actual[1].buffer.addr != reinterpret_cast<uint64_t>(scales.ptr) + layer * kW2CompactLayerScaleBytes ||
            actual[0].dtype != DataType::UINT8 || actual[1].dtype != DataType::FP8E8M0 ||
            actual[0].numel() != kW2CompactLayerBytes || actual[1].numel() != kW2CompactLayerScaleBytes)
            throw std::runtime_error("Target compact W2 descriptor readback mismatch");
    }
    std::printf("TARGET_W2_BIND_PASS rank=%u layers=%zu experts=%zu bytes=%zu fallback=0\n",
                rank, layers.size(), stats.experts, stats.uploaded_bytes);
}

void check_cache_upload(const char *manifest, uint32_t rank, bool with_w2)
{
    using namespace dsv41_k7::runtime;
    const auto image = plan_target_cache(manifest, rank);
    const AclDevice device(allocated_device());
    const DeviceBuffer cache(image.bytes);
    const auto buffers = upload_target_cache(image, reinterpret_cast<uint64_t>(cache.ptr), image.bytes);
    const WeightView reference(image.path, image.bytes, 0, image.bytes);
    size_t compared = 0;
    for (size_t i = 0; i < buffers.size(); ++i) {
        const auto block = image.blocks[i];
        std::vector<std::byte> actual(block.bytes);
        acl_check(aclrtMemcpy(actual.data(), actual.size(), reinterpret_cast<void *>(buffers[i]),
                              actual.size(), ACL_MEMCPY_DEVICE_TO_HOST), "Cache smoke readback");
        if (std::memcmp(actual.data(), reference.data() + block.offset, actual.size()))
            throw std::runtime_error("Committed rank cache readback mismatch");
        compared += actual.size();
    }
    std::printf("K7_CACHE_UPLOAD_PASS device=%u rank=%u position=%u blocks=%zu exact_bytes=%zu\n",
                device.id, rank, image.coverage.position, buffers.size(), compared);
    if (with_w2) check_w2_upload(rank);
}

void check_rank_stage(const char *manifest, uint32_t rank)
{
    using namespace dsv41_k7;
    using namespace dsv41_k7::runtime;
    const Weights weights;
    require_rank_filepin(weights);
    const auto image = plan_target_cache(manifest, rank);
    const AclDevice device(allocated_device());
    StagedTargetRank staged(weights, image, rank);
    for (size_t layer = 0; layer < kTargetLayers; ++layer) {
        TargetMoeInputs moe{};
        staged.bind_routed(layer, moe);
        if (moe.w2_layout != moe::kW2BurstLayout || moe.w2_bytes != kW2BurstLayerBytes || moe.w2_scale_bytes)
            throw std::runtime_error("Staged rank lacks the interleaved W2 carrier");
        for (const auto slot : {0, 1, 5, 6}) {
            simpler::hbg::Tensor descriptor{};
            acl_check(aclrtMemcpy(&descriptor, sizeof(descriptor), reinterpret_cast<void *>(moe.tensors[slot]),
                                  sizeof(descriptor), ACL_MEMCPY_DEVICE_TO_HOST), "Read routed expert descriptor");
            const auto bytes = slot == 0 ? kW2BurstLayerBytes : slot == 1 ? moe::kW2BurstPanelScaleBytes :
                slot == 5 ? kW13CompactLayerBytes : kW13CompactLayerScaleBytes;
            const auto dtype = slot == 0 || slot == 5 ? DataType::UINT8 : DataType::FP8E8M0;
            if (!descriptor.buffer.addr || descriptor.buffer.size != bytes || descriptor.dtype != dtype)
                throw std::runtime_error("Staged rank expert descriptor does not match its carrier");
        }
    }
    const auto head = staged.draft().bind_head(kStepRows);
    if (!head.packet || !head.logits || !staged.cache(TargetCacheBlock::kDraft))
        throw std::runtime_error("Staged rank lacks a live LM Head or Draft cache");
    std::printf("TARGET_RANK_STAGE_PASS rank=%u device=%u position=%u layers=%d "
                "w13_experts=%zu w2_experts=%zu draft_banks=%zu fallback=0\n",
                rank, device.id, image.coverage.position, kTargetLayers, staged.w13_stats().experts,
                staged.w2_stats().experts, staged.draft().bank_count());
}

dsv41_k7::runtime::IpcMesh::Devices allocated_tp8_devices()
{
    using namespace dsv41_k7::runtime;
    const auto *allocated = std::getenv("TASK_DEVICE");
    if (!allocated) throw std::invalid_argument("TP8 staging needs an eight-device slot allocation");
    const std::string list(allocated);
    IpcMesh::Devices devices{};
    size_t start = 0;
    for (size_t rank = 0; rank < devices.size(); ++rank) {
        const auto stop = list.find(',', start);
        if ((stop == std::string::npos) != (rank + 1 == devices.size()))
            throw std::invalid_argument("TP8 staging requires exactly eight allocated devices");
        const auto device = number(list.substr(start, stop - start).c_str());
        if (device >= devices.size()) throw std::invalid_argument("Invalid 880 device number");
        devices[rank] = static_cast<int32_t>(device);
        if (stop != std::string::npos) start = stop + 1;
    }

    return devices;
}

void check_tp8_stage(const char *manifest, const char *fixture)
{
    using namespace dsv41_k7::runtime;
    const auto devices = allocated_tp8_devices();
    const Weights weights;
    require_rank_filepin(weights);
    const AclDevice first(devices.front());
    const EngineMesh mesh(devices, target_rank_ipc_bytes());
    auto ranks = stage_target_ranks(mesh, weights, manifest);
    std::array<TargetPrepareBinding, dsv41_k7::kTpWorldSize> prepared{};
    for (uint32_t rank = 0; rank < ranks.size(); ++rank) {
        mesh.select(rank);
        const auto image = plan_target_cache(manifest, rank);
        prepared[rank] = bind_target_prepare(*ranks[rank], fixture, image.coverage);
    }
    mesh.synchronize(5000);
    std::printf("TP8_STAGE_PASS ranks=%zu position=16384 fixture=%s\n", ranks.size(), fixture);
}

void require_tail_e2e_transport()
{
#if !defined(DSV41_TARGET_HC80) || !defined(DSV41_K7_SOURCE_DIRECT_PULL) || \
    (!defined(DSV41_TARGET_H0_PROJECT_AHEAD) && !defined(DSV41_TARGET_HC_ASYNC))
    throw std::runtime_error("Tail E2E requires Target HC80, Source direct pull, and either H0 lookahead or HC Async");
#endif
}

void run_agentx(const std::filesystem::path &inputs, const std::filesystem::path &libraries,
                const std::filesystem::path &luts, const std::filesystem::path &output,
                bool diagnostic, const std::filesystem::path &source_baseline = {},
                const std::filesystem::path &source_previous = {}, bool tail_pipeline = false)
{
    using namespace dsv41_k7;
    using namespace dsv41_k7::runtime;
    if (tail_pipeline) require_tail_e2e_transport();
    const auto cache = inputs / "cache" / "manifest.json", reference = inputs / "reference.json";
    const AgentXReplay lineage(cache, reference);
    const auto devices = allocated_tp8_devices();
    const Weights weights;
    require_rank_filepin(weights);
    if (weights.disk_weights()) {
        std::printf("DSV41_ALLOW_DISK_WEIGHTS=1: %zu 1017 disk tensors from %s\n",
                    weights.tensor_count(), kDiskWeightsRoot);
        std::fflush(stdout);
    }
    std::array<TargetCacheImage, kTpWorldSize> images;
    for (uint32_t rank = 0; rank < images.size(); ++rank) images[rank] = plan_target_cache(cache, rank);
    const AclDevice device(devices.front());
    const EngineLibrary mode_a(libraries / "libdsv41_k7_modeA.so", false);
    const EngineLibrary mode_b(libraries / "libdsv41_k7_modeB.so", true);
    const EngineMesh mesh(devices, target_rank_ipc_bytes());
    auto staged = stage_target_ranks(mesh, weights, cache);
    if (tail_pipeline) {
        std::array<std::future<void>, kTpWorldSize> packing;
        for (uint32_t rank = 0; rank < packing.size(); ++rank) {
            packing[rank] = std::async(std::launch::async, [&, rank] {
                mesh.select(rank);
                staged[rank]->draft().stage_mla_v9(weights);
            });
        }
        for (auto& work : packing) work.get();
        std::puts("DRAFT_MLA_V9_PACKED ranks=8 layers=3 banks=5");
    }
    for (uint32_t rank = 0; rank < kTpWorldSize; ++rank) {
        mesh.select(rank);
        size_t free = 0, total = 0;
        acl_check(aclrtGetMemInfo(ACL_HBM_MEM, &free, &total), "Query Markov HBM capacity");
        std::printf("MARKOV_TABLE_CAPACITY rank=%u free=%zu total=%zu table=%zu\n",
                    rank, free, total, draft::kMarkovTableBytes);
        std::fflush(stdout);
        if (free < draft::kMarkovTableBytes)
            throw std::runtime_error("Insufficient per-rank HBM for the exact TP8 Markov table");
    }
    for (uint32_t rank = 0; rank < kTpWorldSize; ++rank) {
        mesh.select(rank);
        auto &draft = staged[rank]->draft();
        const auto table = draft.allocate_markov_table();
        mode_a.build_markov_table(draft.weight("markov_markov_w1").address, draft.markov_w2_shard(),
                                  table, mesh.stream(rank));
    }
    mesh.synchronize(15000);
    std::printf("MARKOV_TABLE_READY ranks=%d predecessors=%d bytes_per_rank=%zu\n",
                kTpWorldSize, draft::kMarkovPredecessorRows, draft::kMarkovTableBytes);
    std::fflush(stdout);

    constexpr uint32_t steps = 16;
    constexpr uint32_t stride = 64 / sizeof(ProfEvent);
    constexpr uint32_t capacity = ((steps * kEngineTraceReservePerStep + stride - 1) / stride) * stride;

    std::array<SourceL2Probe, kTpWorldSize> probes{};
    const auto restore = [&](bool profile) {
        std::array<std::future<EngineRankBatch>, kTpWorldSize> upload;
        for (uint32_t rank = 0; rank < upload.size(); ++rank) {
            upload[rank] = std::async(std::launch::async, [&, rank, profile] {
                mesh.select(rank);
                auto &state = *staged[rank];
                state.reset_ipc();
                state.restore_cache(images[rank]);
                auto prepared = bind_target_prepare(state, inputs / "prepare", images[rank].coverage);
                prepared.inputs.hc_notice = state.prepare_hc_notice(mesh.stream(rank));
                const auto peers = mesh.windows().bases(rank);
                const auto carry = reserve_rank_draft_carry(state);
                TargetDiagPacket capture{};
                auto *capture_config = profile && rank == 0 ? &capture : nullptr;
                const auto model = bind_target_model(state, prepared, peers, rank, images[rank].history_capacity,
                                                     {carry.source_journal, carry.taps}, luts, capture_config,
                                                     source_baseline.empty() ? nullptr : &probes[rank]);
                const auto draft = bind_rank_draft(state, prepared, model.final_residual, model.final_mix,
                                                  peers, rank, 0, carry, images[rank].history_capacity, model.activation_lut,
                                                  tail_pipeline, tail_pipeline && profile);
                TargetRunBuffers buffers{};
                buffers.layers = state.reserve(sizeof(LayerDesc) * kTargetLayers);
                buffers.packet = state.reserve(sizeof(EnginePacket));
                buffers.run = state.reserve(sizeof(EngineRun));
                buffers.input = state.reserve(sizeof(TargetInputs));
                buffers.steps = state.reserve(sizeof(StepReceipt) * steps);
                buffers.lane_status = state.reserve(sizeof(EngineLaneStatus) * kTotalCores);
                buffers.batch_receipt = state.reserve(sizeof(EngineBatchReceipt));
                if (profile) {
                    buffers.trace_cap_per_core = capacity;
                    buffers.trace = state.reserve(sizeof(ProfEvent) * capacity * kTotalCores);
                }
                const auto layers = upload_target_layers(model.layers, images[rank].coverage,
                                                        state.reserve(target_layer_packet_bytes()), target_layer_packet_bytes());
                auto launch = bind_target_launch(layers, prepared.inputs, buffers, images[rank].coverage,
                                                       attach_draft(draft), rank, CommTransport::kHccsOneHop,
                                                       profile, steps, 16384 + 1536);
                if (capture_config) {
                    capture.output = state.reserve(kTargetDiagBytes);
                    acl_check(aclrtMemset(reinterpret_cast<void *>(capture.output), kTargetDiagBytes, 0,
                                          kTargetDiagBytes), "Clear HC640 diagnostic tensors");
                    launch.run.diagnostic = state.upload(&capture, sizeof(capture));
                }
                draft::HeadPacket head{};
                acl_check(aclrtMemcpy(&head, sizeof(head), reinterpret_cast<void *>(draft.target_head), sizeof(head),
                                      ACL_MEMCPY_DEVICE_TO_HOST), "Read staged Target head");
                return EngineRankBatch{launch, buffers, images[rank].coverage, head.logits, draft.draft_head.logits,
                                       capture.output};
            });
        }
        EngineBatches ranks;
        std::exception_ptr error;
        for (size_t rank = 0; rank < ranks.size(); ++rank) {
            try { ranks[rank] = upload[rank].get(); } catch (...) { if (!error) error = std::current_exception(); }
        }
        if (error) std::rethrow_exception(error);
        mesh.synchronize(5000);
        return ranks;
    };
    if (!source_baseline.empty()) {
        const bool archived = source_previous.empty();
        const auto capture_root = archived ? output / "source-l2" : output;
        if (!std::filesystem::create_directory(capture_root))
            throw std::runtime_error("Source L2 comparison needs a new output directory");
        using Data = std::vector<std::byte>;
        using Snapshot = std::array<std::array<Data, 11>, kTpWorldSize>;
        const auto read_capture = [](const std::filesystem::path& path, void* data, size_t bytes) {
            std::ifstream file(path, std::ios::binary);
            if (!file.read(static_cast<char*>(data), bytes) || file.peek() != std::ifstream::traits_type::eof())
                throw std::runtime_error("Bad archived Slot 444 Source field " + path.string());
        };
        nlohmann::json expected_layer_u;
        if (archived) {
            std::ifstream counts(source_baseline / "slot444-first-layer-u.json");
            expected_layer_u = nlohmann::json::parse(counts).at("slot444_first_step");
        }
        bool layer_u_match = true;
        const auto collect = [&](const EngineLibrary& library, const char* label, Snapshot& snap) {
            auto batch = restore(library.profile());
            for (auto& rank : batch) {
                rank.launch.run.diagnostic = 0;
                rank.launch.run.watchdog = true;
                rank.launch.run.step_limit = 1;
            }
            const auto result = run_engine_batch(mesh, library, batch, 5000);
            const auto dir = capture_root / label;
            std::filesystem::create_directory(dir);
            for (size_t rank = 0; rank < probes.size(); ++rank) {
                mesh.select(rank);
                const auto path = dir / ("rank" + std::to_string(rank));
                std::filesystem::create_directory(path);
                const auto& step = result[rank].steps.at(0);
                std::ofstream receipt(path / "step.bin", std::ios::binary);
                if (!receipt.write(reinterpret_cast<const char*>(&step), sizeof(step)))
                    throw std::runtime_error("Write first-step Source probe receipt");
                if (library.profile()) {
                    nlohmann::json counts = nlohmann::json::array();
                    for (uint32_t i = 0; i < result[rank].lanes[0].trace_count; ++i) {
                        const auto& event = result[rank].trace.at(i);
                        if (event.stage_id == kStageTargetMk2)
                            counts.push_back(event.layer_or_meta >> 8);
                    }
                    if (counts.size() != kTargetLayers) throw std::runtime_error("Missing layer U in Source probe");
                    std::ofstream layer_u(path / "layer-u.json");
                    layer_u << counts.dump() << '\n';
                    if (archived && counts != expected_layer_u.at(rank)) layer_u_match = false;
                }
                for (size_t field = 0; field < probes[rank].fields.size(); ++field) {
                    const auto& spec = probes[rank].fields[field];
                    auto& buffer = snap[rank][field];
                    buffer.resize(spec.bytes);
                    acl_check(aclrtMemcpy(buffer.data(), buffer.size(),
                                         reinterpret_cast<const void*>(spec.address), spec.bytes,
                                         ACL_MEMCPY_DEVICE_TO_HOST), spec.name);
                    std::ofstream file(path / (std::string(spec.name) + ".bin"), std::ios::binary);
                    if (!file.write(reinterpret_cast<const char*>(buffer.data()), buffer.size()))
                        throw std::runtime_error("Write first-step Source probe field");
                }
            }
            std::printf("SOURCE_L2 arm=%s first_u=%u position=%d\n", label,
                        result[0].steps[0].active_u_sum, result[0].steps[0].position);
            std::fflush(stdout);
            return result;
        };
        Snapshot golden;
        EnginePhase expected;
        std::vector<std::pair<const EngineLibrary*, const char*>> arms;
        std::optional<EngineLibrary> previous_a;
        if (archived) {
            const auto reference_arm = capture_root / "slot444-a";
            std::filesystem::create_directory_symlink(source_baseline / "slot444-a", reference_arm);
            for (size_t rank = 0; rank < probes.size(); ++rank) {
                const auto path = reference_arm / ("rank" + std::to_string(rank));
                auto& step = expected[rank].steps.emplace_back();
                read_capture(path / "step.bin", &step, sizeof(step));
            }
        } else {
            const EngineLibrary source_ref(source_baseline / "libdsv41_k7_modeA.so", false);
            expected = collect(source_ref, "slot444-a", golden);
            previous_a.emplace(source_previous / "libdsv41_k7_modeA.so", false);
            arms.emplace_back(&*previous_a, "slot455-a");
        }
        arms.emplace_back(&mode_a, "stream-a");
        arms.emplace_back(&mode_b, "stream-b");
        nlohmann::json report;
        report["slot444_warmup_u"] = expected[0].steps[0].active_u_sum;
        bool pass = true;
        for (const auto& arm : arms) {
            Snapshot actual;
            const auto result = collect(*arm.first, arm.second, actual);
            auto& part = report[arm.second];
            part["warmup_u"] = result[0].steps[0].active_u_sum;
            part["fields"] = nlohmann::json::object();
            unsigned differences = 0;
            for (size_t rank = 0; rank < probes.size(); ++rank) {
                for (size_t field = 0; field < probes[rank].fields.size(); ++field) {
                    auto& ref = golden[rank][field];
                    const auto& val = actual[rank][field];
                    const auto name = probes[rank].fields[field].name;
                    if (archived && ref.empty()) {
                        const auto path = capture_root / "slot444-a" / ("rank" + std::to_string(rank)) /
                                          (std::string(name) + ".bin");
                        ref.resize(val.size());
                        read_capture(path, ref.data(), ref.size());
                    }
                    auto& record = part["fields"][name];
                    const auto mismatch = std::mismatch(ref.begin(), ref.end(), val.begin(), val.end());
                    if (mismatch.first != ref.end()) {
                        record["first_mismatch_by_rank"][std::to_string(rank)] = mismatch.first - ref.begin();
                        ++differences;
                    } else {
                        record["matching_ranks"].push_back(rank);
                    }
                }
            }
            part["differing_fields_by_rank"] = differences;
            try {
                compare_agentx_modes(expected, result);
                part["exact_trajectory"] = true;
            } catch (const std::runtime_error &error) {
                part["exact_trajectory"] = false;
                part["trajectory_difference"] = error.what();
            }
            if (std::string_view(arm.second) != "slot455-a")
                pass = pass && differences == 0 && part["exact_trajectory"].get<bool>() &&
                       result[0].steps[0].active_u_sum == 935;
        }
        if (archived) {
            report["slot444_per_layer_u_match"] = layer_u_match;
            pass = pass && layer_u_match;
        }
        report["stream_matches_slot444"] = pass;
        {
            std::ofstream file(capture_root / "source-l2-comparison.json");
            if (!(file << report.dump(2) << '\n')) throw std::runtime_error("Write Source L2 comparison");
        }
        std::printf("%s\n", report.dump(2).c_str());
        if (!pass) throw std::runtime_error("Source L2 streaming parity failed");
        if (archived) run_agentx_diagnostic(mesh, devices, mode_a, mode_b, cache, reference, output / "agentx", restore);
    } else if (diagnostic) run_agentx_diagnostic(mesh, devices, mode_a, mode_b, cache, reference, output, restore, tail_pipeline);
    else run_agentx_paired(mesh, devices, mode_a, mode_b, cache, reference, output, restore, 2);
#ifdef DSV41_TARGET_HC_ASYNC
    if (diagnostic) {
        // The captures have synchronized all streams. Release each rank's
        // private allocations before the mesh closes the shared IPC windows.
        std::array<std::future<void>, kTpWorldSize> teardown;
        for (size_t rank = 0; rank < staged.size(); ++rank) {
            teardown[rank] = std::async(std::launch::async, [&, rank] { staged[rank].reset(); });
        }
        for (auto& task : teardown) task.get();
        std::puts("HC_ASYNC_AGENTX rank teardown complete");
        std::fflush(stdout);
    }
#endif
}
}  // namespace

int main(int argc, char** argv)
try {
    using namespace dsv41_k7::runtime;
    if (argc == 2 && std::strcmp(argv[1], "--plan") == 0) {
        const Weights weights;
        const auto layers = plan_target_weights(weights);
        unsigned source = 0, engram = 0;
        size_t views = 0;
        uint64_t routed_bytes = 0;
        for (const auto &layer : layers) {
            source += !layer.source.empty();
            engram += !layer.engram.empty();
            views += layer.dense.size() + layer.routed.size() + layer.source.size() + layer.engram.size();
            for (const auto &slice : layer.routed) routed_bytes += slice.bytes;
        }
        std::printf("B=1 S=8 TP8 1017 tensors=%zu Engram slabs=8; Target layers=%zu Source=%u "
                    "Engram layers=%u slices/rank=%zu routed bytes/rank=%llu\n",
                    weights.tensor_count(), layers.size(), source, engram, views,
                    static_cast<unsigned long long>(routed_bytes));
        return 0;
    }
    if (argc == 3 && std::strcmp(argv[1], "--state-plan") == 0) {
        std::ifstream in(argv[2]);
        if (!in) throw std::runtime_error("Cannot open 16K cache coverage");
        const auto state = nlohmann::json::parse(in);
        using U = uint32_t;
        const TargetStateCoverage coverage{
            state.at("position").get<U>(), state.at("active_rows").get<U>(),
            state.at("window_committed").get<U>(), state.at("source_committed").get<U>(),
            state.at("draft_committed").get<U>(),
        };
        validate_target_state(coverage);
        std::puts("Target cache coverage validated");
        return 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--w2-plan") == 0) {
        const Weights weights;
        require_target_w2_filepin(weights);
        std::printf("Target W2 burst pto-filepin=%zu/%zu disk=%zu panel_bytes=%zu bytes/rank=%zu fallback=0\n",
                    weights.filepin_tensor_count(), weights.tensor_count(),
                    weights.disk_weights() ? weights.tensor_count() : 0, dsv41_k7::moe::kW2BurstPanelBytes,
                    kW2BurstLayerBytes * dsv41_k7::kTargetLayers);
        return 0;
    }
    if (argc == 3 && std::strcmp(argv[1], "--cache-plan") == 0) {
        uint64_t bytes = 0;
        for (uint32_t rank = 0; rank < dsv41_k7::kTpWorldSize; ++rank)
            bytes += plan_target_cache(argv[2], rank).bytes;
        std::printf("Native committed rank caches validated bytes=%llu\n", static_cast<unsigned long long>(bytes));
        return 0;
    }
    if (argc == 3 && std::strcmp(argv[1], "--rank-plan") == 0) {
        const Weights weights;
        require_rank_filepin(weights);
        const auto layers = plan_target_weights(weights);
        for (uint32_t rank = 0; rank < dsv41_k7::kTpWorldSize; ++rank)
            plan_target_cache(argv[2], rank);
        std::printf("TP8 rank plan has %zu layers and %zu/%zu verified %s carriers\n",
                    layers.size(), weights.disk_weights() ? weights.tensor_count() : weights.filepin_tensor_count(),
                    weights.tensor_count(), weights.disk_weights() ? "disk" : "RAM");
        return 0;
    }
    if (argc == 4 && std::strcmp(argv[1], "--rank-stage") == 0) {
        check_rank_stage(argv[2], number(argv[3]));
        return 0;
    }
    if (argc == 4 && std::strcmp(argv[1], "--tp8-stage") == 0) {
        check_tp8_stage(argv[2], argv[3]);
        return 0;
    }
    if ((argc == 3 || (argc == 4 && std::strcmp(argv[3], "--tail-e2e") == 0)) &&
        std::strcmp(argv[1], "--agentx-plan") == 0) {
        if (argc == 4) {
            require_tail_e2e_transport();
            std::puts("Tail E2E transport preflight passed");
        }
        const std::filesystem::path input(argv[2]);
        const Weights weights;
        require_rank_filepin(weights);
        const auto cache = input / "cache" / "manifest.json";
        const AgentXReplay reference(cache, input / "reference.json");
        require_target_mla_l0b(weights);
        for (uint32_t rank = 0; rank < dsv41_k7::kTpWorldSize; ++rank)
            plan_target_cache(cache, rank);
        std::printf("AgentX 1017 preflight ranks=8 position=%d rows=8 %s carriers=%zu\n", reference.position(),
                    weights.disk_weights() ? "disk" : "RAM",
                    weights.disk_weights() ? weights.tensor_count() : weights.filepin_tensor_count());
        return 0;
    }
    if (argc == 8 && std::strcmp(argv[1], "--compare-agentx-source-l2") == 0) {
        run_agentx(argv[2], argv[3], argv[4], argv[5], false, argv[6], argv[7]);
        return 0;
    }
    if (argc == 7 && std::strcmp(argv[1], "--gate-agentx-source-l2") == 0) {
        run_agentx(argv[2], argv[3], argv[4], argv[5], true, argv[6]);
        return 0;
    }
    if (argc == 6 && std::strcmp(argv[1], "--run-agentx-tail-e2e") == 0) {
        run_agentx(argv[2], argv[3], argv[4], argv[5], true, {}, {}, true);
        return 0;
    }
    if (argc == 6 && (!std::strcmp(argv[1], "--run-agentx") || !std::strcmp(argv[1], "--run-agentx-diag"))) {
        run_agentx(argv[2], argv[3], argv[4], argv[5], !std::strcmp(argv[1], "--run-agentx-diag"));
        return 0;
    }
    if (argc == 4 && (std::strcmp(argv[1], "--cache-upload") == 0 ||
                      std::strcmp(argv[1], "--prefill-w2-upload") == 0)) {
        const bool with_w2 = std::strcmp(argv[1], "--prefill-w2-upload") == 0;
        check_cache_upload(argv[2], number(argv[3]), with_w2);
        return 0;
    }
    if (argc != 3 || std::strcmp(argv[1], "--library") != 0) {
        std::fprintf(stderr, "usage: %s --plan | --w2-plan | --state-plan CACHE_COVERAGE.json | --cache-plan MANIFEST | "
                             "--cache-upload MANIFEST RANK | --prefill-w2-upload MANIFEST RANK | "
                             "--rank-plan MANIFEST | --rank-stage MANIFEST RANK | --tp8-stage MANIFEST PREPARE_FIXTURE | "
                             "--agentx-plan INPUTS [--tail-e2e] | --run-agentx[-diag] INPUTS LIBRARIES ACTIVATION_LUT OUTPUT | "
                             "--library /path/to/libdsv41_k7_mode{A,B}.so\n", argv[0]);
        return 2;
    }
    const std::filesystem::path path(argv[2]);
    const auto name = path.filename().string();
    const bool profile = name == "libdsv41_k7_modeB.so";
    if (!profile && name != "libdsv41_k7_modeA.so")
        throw std::invalid_argument("Use the canonical Mode A or Mode B engine library filename");
    const EngineLibrary library(path, profile);
    std::printf("Persistent engine ABI and Mode %c entry resolved\n", library.profile() ? 'B' : 'A');
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
