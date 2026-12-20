// Copyright (c) PyPTO Contributors.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>

#include <nlohmann/json.hpp>
#include <tensor.h>

#include "dsv41_k7/indexer_if.hpp"
#include "dsv41_k7/prof_trace.hpp"
#include "../csrc/ascend_kernels/mla/kv_run_plan.hpp"
#include "../csrc/runtime/engine_host.hpp"
#include "../csrc/runtime/pmu_capture.hpp"
#include "../csrc/runtime/target_leaf_packets.hpp"
#include "../csrc/runtime/weights_mmap.hpp"
#include "../track1-engine/engram_smoke_common.hpp"

extern "C" void launch_mla_A(void*, void*);
extern "C" void launch_mla_B(void*, void*);
extern "C" void launch_index_A(void*, void*);
extern "C" void launch_index_B(void*, void*);

namespace {
using namespace dsv41_k7;
using namespace dsv41_k7::runtime;
using namespace track1::smoke;
using track3::mla::KvChunkPlan;
using Json = nlohmann::json;
using Launch = void (*)(void*, void*);

class ParityError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

constexpr char Scope[] = "1c-real1017-mla-idx";
constexpr char Checkpoint[] = "DeepSeek-V4.1-Flash-1017";
constexpr char Pinned[] = "/mnt/pto-cache/shared/ds41f-q8-u1023-1217b-rest";
constexpr int Samples = 20;
constexpr int Warmup = 5;
constexpr int TraceCap = 8;
constexpr int Window = 128;
constexpr int Top = indexer::kTop;
constexpr int Heads = 8;
constexpr int HeadDim = 512;
constexpr int RopePairs = 32;
constexpr int Padded = 16;
constexpr int Width = 1024;
constexpr int Group = 32;
constexpr int PartialStride = 4224;
constexpr int SignalBytes = 64;
constexpr int Plans = kStepRows * 4 * 2 * 3;
constexpr size_t TraceBytes = kTotalCores * TraceCap * sizeof(ProfEvent);
using DType = DataType;

void require(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error(reason);
}

Json read_json(const fs::path& path) {
    std::ifstream stream(path);
    require(stream.good(), "Missing fixture record " + path.string());
    return Json::parse(stream);
}

void save(const fs::path& path, const Json& value) {
    std::ofstream stream(path);
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream << value.dump(2) << '\n';
}

void dump(const fs::path& path, const Bytes& bytes) {
    std::ofstream stream(path, std::ios::binary);
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

template <typename T>
T cell(const Bytes& bytes, size_t index) {
    T value;
    std::memcpy(&value, bytes.data() + index * sizeof(T), sizeof(T));
    return value;
}

struct Bank {
    const char* name;
    size_t bytes;
    int layers;
    int slot;
};

class Fixture {
public:
    Fixture(const fs::path& root, const char* name, int context, int layer, int ratio)
        : path(root / name), label(name), record(read_json(path / "case.json")),
          context(context), layer(layer), ratio(ratio) {
        position = record.at("position").get<int>();
        rank = record.at("rank").get<int>();
        window_rows = record.at("window_rows").get<int>();
        attention_rows = record.at("attention_rows").get<int>();
        const auto& variant = record.at("captured_variant");
        require(record.at("checkpoint") == Checkpoint &&
                (variant == "submission" || variant == "cpu_reference_real1017") &&
                record.at("context") == context && record.at("layer") == layer &&
                record.at("rows") == kStepRows && record.at("batch") == 1 &&
                record.at("comm_fault_mask") == 0 && record.at("active_u_sum").get<int>() > 0 &&
                record.at("capture").is_string() && !record.at("capture").get<std::string>().empty() &&
                record.at("reference").is_string() && !record.at("reference").get<std::string>().empty() &&
                rank >= 0 && rank < kTpWorldSize && window_rows >= Window && attention_rows >= Top &&
                position > 16000 &&
                (position == context - kStepRows || (context == 16384 && position == context)) &&
                record.at("committed_position") == position,
                label + ": expected a real aligned 1017 B1/S8 capture and trusted reference");

        add("window_ids", kStepRows * Window * sizeof(int32_t));
        validate_ids("window_ids", window_rows);
        if (ratio == 0) {
            validate_mla();
        } else {
            validate_index();
        }
    }

    const Bytes& operator[](const char* name) const { return data.at(name); }

    void verify_weights(const Json& manifest, Device* device = nullptr,
                        std::map<std::string, uint64_t>* uploaded = nullptr) const {
        for (const auto& bank : banks()) {
            const auto path = fs::path(Pinned) / (std::string(bank.name) + ".bin");
            const auto total = bank.bytes * bank.layers * kTpWorldSize;
            const auto offset = bank.bytes * (rank * bank.layers + bank.slot);
            const auto& spec = manifest.at(bank.name);
            require(spec.at("file") == path.filename().string() && spec.at("nbytes") == total,
                    "1017 pack size mismatch for " + path.string());
            WeightView view(path, total, offset, bank.bytes);
            if (!device || std::string(bank.name).compare(0, 3, "wo_") != 0) {
                // Touch only the selected slice of the published RAM-backed carrier.
                const volatile std::byte* bytes = view.data();
                const auto first = bytes[0];
                const auto last = bytes[view.size() - 1];
                (void)first;
                (void)last;
            } else {
                (*uploaded)[bank.name] = device->allocate(view.size(), view.data());
            }
        }
    }

    fs::path path;
    std::string label;
    Json record;
    int context, layer, ratio, position, rank, window_rows, attention_rows;
    int page_rows = 0, score_pages = 0, score_entries = 0, attention_page_rows = 0;
    int attention_entries = 0, committed_attention = 0;

    std::array<KvChunkPlan, Plans> plans(const char* compressed_ids) const {
        std::array<KvChunkPlan, Plans> result{};
        for (int row = 0; row < kStepRows; ++row) {
            for (int part = 0; part < 4; ++part) {
                for (int lane = 0; lane < 2; ++lane) {
                    for (int chunk = 0; chunk < 3; ++chunk) {
                        const bool window = chunk == 2;
                        const int count = window ? 16 : 32;
                        const int start = window ? row * Window + part * 32 + lane * 16
                                                 : row * Top + part * 128 + chunk * 64 + lane * 32;
                        int32_t ids[32];
                        for (int i = 0; i < count; ++i)
                            ids[i] = cell<int32_t>((*this)[window ? "window_ids" : compressed_ids], start + i);
                        auto& plan = result[track3::mla::kv_plan_index(row, part, lane, chunk)];
                        require(track3::mla::build_kv_chunk(ids, count, window ? window_rows : attention_rows, plan),
                                label + ": invalid real KV chunk");
                    }
                }
            }
        }
        return result;
    }

private:
    std::vector<Bank> banks() const {
        constexpr size_t qa = kHiddenSize * 1280;
        constexpr size_t qb = 1280 * Heads * HeadDim;
        if (ratio == 0) {
            constexpr size_t oa = Heads * HeadDim * Width;
            constexpr size_t ob = Width * kHiddenSize;
            return {{"wq_a", qa, 40, layer}, {"wq_a_scale", qa / Group, 40, layer},
                    {"wq_b", qb, 40, layer}, {"wq_b_scale", qb / Group, 40, layer},
                    {"wo_a", oa, 40, layer}, {"wo_a_scale", oa / Group, 40, layer},
                    {"wo_b", ob, 40, layer}, {"wo_b_scale", ob / Group, 40, layer}};
        }
        const int slot = ratio == 2 ? 0 : 3;
        constexpr size_t iq = 1280 * indexer::kIndexHeads * indexer::kIndexDim;
        constexpr size_t comp = kHiddenSize * HeadDim * sizeof(uint16_t);
        std::vector<Bank> out{{"wq_a", qa, 40, layer}, {"wq_a_scale", qa / Group, 40, layer},
            {"index_wq_b", iq, 8, slot}, {"index_wq_b_scale", iq / Group, 8, slot},
            {"index_weights_proj", kHiddenSize * indexer::kIndexHeads * sizeof(uint16_t), 8, slot},
            {"index_wk", HeadDim * indexer::kIndexDim * sizeof(uint16_t), 8, slot}};
        if (ratio == 2) {
            out.push_back({"c2a_compressor_wkv", comp, 3, 0});
            out.push_back({"c2a_compressor_wgate", comp, 3, 0});
        } else {
            out.push_back({"c1a_compressor_wkv", comp, 1, 0});
        }
        return out;
    }

    void add(const char* name, size_t bytes) {
        data.emplace(name, read(path / (std::string(name) + ".bin"), bytes));
    }

    void validate_ids(const char* name, int rows) const {
        const auto& bytes = (*this)[name];
        for (size_t i = 0; i < bytes.size() / sizeof(int32_t); ++i) {
            const int id = cell<int32_t>(bytes, i);
            require(id >= 0 && id < rows, label + ": out-of-range " + name);
        }
    }

    void validate_mla() {
        add("q", kStepRows * Heads * HeadDim * sizeof(uint16_t));
        add("sink", Heads * sizeof(float));
        add("window", size_t(window_rows) * 544);
        add("compressed", size_t(attention_rows) * 320);
        add("compressed_ids", kStepRows * Top * sizeof(int32_t));
        add("cos", kStepRows * RopePairs * sizeof(float));
        add("sin", kStepRows * RopePairs * sizeof(float));
        add("h0_ref", kStepRows * kHiddenSize * sizeof(uint16_t));
        validate_ids("compressed_ids", attention_rows);
        for (auto name : {"q", "h0_ref"}) {
            const auto& bytes = (*this)[name];
            bool seen_value = false;
            for (size_t i = 0; i < bytes.size() / 2; ++i) {
                const auto value = cell<uint16_t>(bytes, i);
                require((value & 0x7f80) != 0x7f80, label + ": nonfinite " + name);
                seen_value |= value != 0xa5a5 && (value & 0x7fff) != 0;
            }
            require(seen_value, label + ": unpopulated " + name);
        }
    }

    void validate_index() {
        require(record.at("ratio") == ratio, label + ": wrong compression ratio");
        page_rows = ratio == 2 ? indexer::kC2APageRows : indexer::kC1APageRows;
        score_pages = record.at("score_pages").get<int>();
        score_entries = record.at("score_entries").get<int>();
        attention_page_rows = record.at("attention_page_rows").get<int>();
        attention_entries = record.at("attention_entries").get<int>();
        committed_attention = record.at("committed_attention_rows").get<int>();
        const int committed_keys = position / ratio;
        const int keys = (position + kStepRows) / ratio;
        require(score_pages > 0 && score_entries >= (keys + page_rows - 1) / page_rows &&
                attention_page_rows > 0 &&
                attention_entries >= (committed_keys + attention_page_rows - 1) / attention_page_rows &&
                committed_attention >= committed_keys && attention_rows - committed_attention >= kStepRows,
                label + ": incomplete committed or provisional page geometry");
        add("query_payload", kStepRows * indexer::kIndexHeads * indexer::kIndexDim / 2);
        add("query_scale", kStepRows * indexer::kIndexHeads * indexer::kIndexDim / Group);
        add("query_weights", kStepRows * indexer::kIndexHeads * sizeof(uint16_t));
        for (size_t i = 0; i < kStepRows * indexer::kIndexHeads; ++i)
            require((cell<uint16_t>((*this)["query_weights"], i) & 0x7f80) != 0x7f80,
                    label + ": nonfinite index query weight");
        add("key_payload", size_t(score_pages) * page_rows * indexer::kIndexDim / 2);
        add("key_scale", size_t(score_pages) * page_rows * indexer::kIndexDim / Group);
        add("score_table", size_t(score_entries) * sizeof(int32_t));
        add("attention_table", size_t(attention_entries) * sizeof(int32_t));
        add("logical_ref", kStepRows * Top * sizeof(int32_t));
        add("physical_ref", kStepRows * Top * sizeof(int32_t));
        validate_ids("physical_ref", attention_rows);
        for (int i = 0; i < (keys + page_rows - 1) / page_rows; ++i) {
            const int page = cell<int32_t>((*this)["score_table"], i);
            require(page >= 0 && page < score_pages, label + ": missing visible score page");
        }
        for (int row = 0; row < kStepRows; ++row) {
            int previous = -1;
            for (int i = row * Top; i < (row + 1) * Top; ++i) {
                const int id = cell<int32_t>((*this)["logical_ref"], i);
                const int visible = (position + row + 1) / ratio;
                require(id > previous && id < visible, label + ": invalid ordered causal Top512");
                const int end = (id + 1) * ratio - 1;
                int64_t physical;
                if (end < position) {
                    const auto page = cell<int32_t>((*this)["attention_table"], id / attention_page_rows);
                    physical = int64_t(page) * attention_page_rows + id % attention_page_rows;
                    require(physical >= 0 && physical < committed_attention, label + ": invalid attention page");
                } else {
                    physical = committed_attention + end - position;
                }
                require(physical == cell<int32_t>((*this)["physical_ref"], i),
                        label + ": reference remap disagrees with the captured tables");
                previous = id;
            }
        }
    }

    std::map<std::string, Bytes> data;
};

class Replay {
public:
    Replay(Device& device, const Fixture& fixture, const Json& manifest)
        : f(fixture), d(device), trace(d.allocate(TraceBytes)), faults(d.allocate(kTotalCores * sizeof(uint32_t))) {
        if (f.ratio == 0) bind_mla(manifest);
        else bind_index();
    }

    Json run(bool mode_b, const fs::path& out, const std::string& stem) {
        clear(trace, TraceBytes);
        clear(faults, kTotalCores * sizeof(uint32_t));
        poison_outputs();
        for (int i = 1; i < Warmup; ++i) launch(mode_b, false);
        poison_outputs();
        launch(mode_b, false);
        validate(out, stem);
        std::vector<double> samples;
        for (int i = 0; i < Samples; ++i) {
            if (i == Samples - 1) poison_outputs();
            samples.push_back(launch(mode_b, true));
        }
        const int hits = validate(out, stem);
        if (mode_b) save_trace(out, stem);
        else {
            const auto raw = copy(trace, TraceBytes);
            require(std::all_of(raw.begin(), raw.end(), [](auto b) { return b == 0; }),
                    f.label + ": Mode A wrote trace data");
        }
        auto ordered = samples;
        std::sort(ordered.begin(), ordered.end());
        return {
            {"samples_us", samples}, {"us_per_layer", (ordered[Samples / 2 - 1] + ordered[Samples / 2]) / 2},
            {"hit_count", hits}, {"fallback_count", 0}, {"device_fault_count", 0},
            {"source_comm_fault_mask", f.record.at("comm_fault_mask")}, {"finite", true}, {"numeric_parity", true},
            {"reference_variant", f.record.at("captured_variant")},
            {"h0_min_cosine", min_cosine}, {"h0_max_abs_error", max_abs},
            {"case", f.label}, {"position", f.position}, {"context", f.context}, {"rank", f.rank},
            {"rows", kStepRows}, {"layer", f.layer}, {"ratio", f.ratio},
            {"active_u_sum", f.record.at("active_u_sum")},
        };
    }

    const Fixture& f;

private:
    void poison_outputs() {
        if (f.ratio == 0) {
            clear(output, f["h0_ref"].size(), 0xff);
        } else {
            clear(logical, f["logical_ref"].size(), 0xff);
            clear(physical, f["physical_ref"].size(), 0xff);
            clear(run_plan, Plans * sizeof(KvChunkPlan));
        }
    }

    void clear(uint64_t address, size_t size, int value = 0) {
        check(aclrtMemset(reinterpret_cast<void*>(address), size, value, size), "clear benchmark buffer");
    }

    Bytes copy(uint64_t addr, size_t size) {
        Bytes actual(size);
        check(aclrtMemcpy(actual.data(), size, reinterpret_cast<void*>(addr), size, ACL_MEMCPY_DEVICE_TO_HOST),
              "read benchmark buffer");
        return actual;
    }

    void compare(uint64_t addr, const void* expected, size_t size, const fs::path& path) {
        const auto actual = copy(addr, size);
        const auto* want = static_cast<const uint8_t*>(expected);
        const auto it = std::mismatch(actual.begin(), actual.end(), want);
        if (it.first != actual.end()) {
            dump(path, actual);
            throw ParityError(path.string() + ": first mismatch at byte " +
                                     std::to_string(it.first - actual.begin()));
        }
    }

    void check_h0(const fs::path& out, const std::string& stem) {
        const auto& expected = f["h0_ref"];
        const auto actual = copy(output, expected.size());
        if (f.record.at("captured_variant") == "submission") {
            if (actual != expected) {
                dump(out / (stem + ".h0_ref.actual.bin"), actual);
                throw ParityError(f.label + ": H0 differs from the native reference");
            }
        } else {
            const auto to_float = [](uint16_t raw) {
                uint32_t encoded = uint32_t(raw) << 16;
                float value;
                std::memcpy(&value, &encoded, sizeof(value));
                return value;
            };
            for (int row = 0; row < kStepRows; ++row) {
                double dot = 0, aa = 0, bb = 0;
                double row_max = 0;
                for (int col = 0; col < kHiddenSize; ++col) {
                    const auto i = row * kHiddenSize + col;
                    const double a = to_float(cell<uint16_t>(actual, i));
                    const double b = to_float(cell<uint16_t>(expected, i));
                    require(std::isfinite(a) && std::isfinite(b), f.label + ": nonfinite H0");
                    dot += a * b;
                    aa += a * a;
                    bb += b * b;
                    row_max = std::max(row_max, std::abs(a - b));
                }
                const double cosine = dot / std::sqrt(aa * bb);
                min_cosine = std::min(min_cosine, cosine);
                max_abs = std::max(max_abs, row_max);
                if (!(cosine >= 0.9999 && row_max <= 0.01)) {
                    dump(out / (stem + ".h0_ref.actual.bin"), actual);
                    throw ParityError(f.label + ": CPU H0 parity mismatch in row " + std::to_string(row) +
                        " cosine=" + std::to_string(cosine) + " max_abs=" + std::to_string(row_max));
                }
            }
        }
        if (first_h0.empty()) {
            first_h0 = actual;
        } else if (actual != first_h0) {
            dump(out / (stem + ".h0_profile.actual.bin"), actual);
            dump(out / (stem + ".h0_first.actual.bin"), first_h0);
            throw ParityError(f.label + ": H0 differs across launches or profiling modes");
        }
    }

    void bind_mla(const Json& manifest) {
        std::map<std::string, uint64_t> weights;
        f.verify_weights(manifest, &d, &weights);
        std::array<Tensor, 18> tensors{};
        const auto tensor = [&](int i, uint64_t ptr, uint32_t rows, uint32_t cols, DType dtype) {
            const uint32_t shape[]{rows, cols};
            tensors[i].init_external(reinterpret_cast<void*>(ptr), uint64_t(rows) * cols * get_element_size(dtype),
                                     shape, 2, dtype, 0);
        };
        output = d.allocate(f["h0_ref"].size());
        tensor(0, d.upload(f["q"]), kStepRows, Heads * HeadDim, DType::BFLOAT16);
        tensor(1, d.upload(f["sink"]), 1, Heads, DType::FLOAT32);
        tensor(2, d.upload(f["window"]), f.window_rows, 544, DType::UINT8);
        tensor(3, d.upload(f["compressed"]), f.attention_rows, 320, DType::UINT8);
        tensor(4, d.upload(f["window_ids"]), kStepRows, Window, DType::INT32);
        tensor(5, d.upload(f["compressed_ids"]), kStepRows, Top, DType::INT32);
        tensor(6, weights.at("wo_a"), Heads * HeadDim, Width, DType::FP8E4M3FN);
        tensor(7, weights.at("wo_a_scale"), Heads * HeadDim / Group, Width, DType::FP8E8M0);
        tensor(8, weights.at("wo_b"), Width, kHiddenSize, DType::FP8E4M3FN);
        tensor(9, weights.at("wo_b_scale"), Width / Group, kHiddenSize, DType::FP8E8M0);
        tensor(10, d.upload(f["cos"]), kStepRows, RopePairs, DType::FLOAT32);
        tensor(11, d.upload(f["sin"]), kStepRows, RopePairs, DType::FLOAT32);
        tensor(12, d.allocate(4 * kStepRows * PartialStride * sizeof(float)), 4 * kStepRows,
               PartialStride, DType::FLOAT32);
        tensor(13, output, kStepRows, kHiddenSize, DType::BFLOAT16);
        tensor(14, d.allocate(Padded * Heads * HeadDim), Padded, Heads * HeadDim, DType::FP8E4M3FN);
        tensor(15, d.allocate(Padded * Heads * HeadDim / Group), Padded, Heads * HeadDim / Group, DType::FP8E8M0);
        tensor(16, d.allocate(Padded * Width), Padded, Width, DType::FP8E4M3FN);
        tensor(17, d.allocate(Padded * Width / Group), Padded, Width / Group, DType::FP8E8M0);
        const auto descriptors = d.allocate(sizeof(tensors), tensors.data());
        const auto plans = f.plans("compressed_ids");
        latent = d.allocate(16 * SignalBytes);
        stripes = d.allocate(kNumClusters * SignalBytes);
        TargetMlaInputs inputs{};
        for (size_t i = 0; i < tensors.size(); ++i) inputs.tensors[i] = descriptors + i * sizeof(Tensor);
        inputs.gather_plan = d.allocate(sizeof(plans), plans.data());
        inputs.latent_ready = latent;
        inputs.stripe_ready = stripes;
        inputs.fault = faults;
        inputs.trace = trace;
        inputs.epoch = 1;
        inputs.layer = f.layer;
        mla = make_target_mla_args(inputs);
        packet = d.allocate(sizeof(mla));
    }

    void bind_index() {
        constexpr size_t cells = kStepRows * kNumClusters * Top;
        logical = d.allocate(f["logical_ref"].size());
        physical = d.allocate(f["physical_ref"].size());
        run_plan = d.allocate(Plans * sizeof(KvChunkPlan));
        candidate_keys = d.allocate(cells * sizeof(uint16_t));
        candidate_ids = d.allocate(cells * sizeof(uint32_t));
        const indexer::Packet p{
            d.upload(f["query_payload"]), d.upload(f["query_scale"]), d.upload(f["query_weights"]),
            d.upload(f["key_payload"]), d.upload(f["key_scale"]), d.upload(f["score_table"]),
            d.upload(f["attention_table"]), d.upload(f["window_ids"]),
            candidate_keys, candidate_ids,
            logical, physical, run_plan, trace, faults, indexer::kB1IndexerVersion,
            uint32_t(f.position), uint32_t(f.ratio), uint32_t(f.page_rows), uint32_t(f.score_pages),
            uint32_t(f.score_entries), uint32_t(f.attention_page_rows), uint32_t(f.attention_entries),
            uint32_t(f.committed_attention), uint32_t(f.attention_rows), uint32_t(f.window_rows),
            TraceCap, uint32_t(f.layer),
        };
        packet = d.allocate(sizeof(p), &p);
    }

    double launch(bool mode_b, bool timed) {
        Launch entry;
        if (f.ratio == 0) {
            if (epoch == 0) {
                clear(latent, 16 * SignalBytes);
                clear(stripes, kNumClusters * SignalBytes);
            }
            mla[27] = mla[43] = ++epoch;
            check(aclrtMemcpy(reinterpret_cast<void*>(packet), sizeof(mla), mla.data(), sizeof(mla),
                              ACL_MEMCPY_HOST_TO_DEVICE), "upload MLA epoch");
            entry = mode_b ? launch_mla_B : launch_mla_A;
        } else {
            entry = mode_b ? launch_index_B : launch_index_A;
        }
        if (timed) check(timer.begin(d.stream), "record begin");
        entry(reinterpret_cast<void*>(packet), d.stream);
        if (timed) check(timer.end(d.stream), "record end");
        check(aclrtSynchronizeStreamWithTimeout(d.stream, 5000), "synchronize replay");
        if (!timed) return 0;
        float ms = 0;
        check(timer.elapsed_ms(&ms), "read elapsed");
        require(std::isfinite(ms) && ms > 0, f.label + ": invalid ACL event span");
        return ms * 1000.0;
    }

    int validate(const fs::path& out, const std::string& stem) {
        const auto raw = copy(faults, kTotalCores * sizeof(uint32_t));
        for (int lane = 0; lane < kTotalCores; ++lane) {
            if (const auto code = cell<int32_t>(raw, lane)) {
                dump(out / (stem + ".faults.bin"), raw);
                throw std::runtime_error(f.label + ": lane " + std::to_string(lane) +
                                         " fault " + std::to_string(code));
            }
        }
        const auto expected = [&](uint64_t address, const char* name) {
            const auto& bytes = f[name];
            compare(address, bytes.data(), bytes.size(), out / (stem + "." + name + ".actual.bin"));
        };
        if (f.ratio == 0) {
            const auto ready = copy(stripes, kNumClusters * SignalBytes);
            for (int i = 0; i < kNumClusters; ++i)
                require(cell<uint32_t>(ready, i * SignalBytes / sizeof(uint32_t)) == epoch,
                        f.label + ": missing output stripe " + std::to_string(i));
            check_h0(out, stem);
            return kNumClusters;
        }
        expected(logical, "logical_ref");
        expected(physical, "physical_ref");
        const size_t cells = kStepRows * kNumClusters * Top;
        const auto keys = copy(candidate_keys, cells * sizeof(uint16_t));
        const auto ids = copy(candidate_ids, cells * sizeof(uint32_t));
        for (size_t i = 0; i < cells; ++i) {
            const auto id = cell<uint32_t>(ids, i);
            if (id == UINT32_MAX) continue;
            const auto key = cell<uint16_t>(keys, i);
            const auto bits = key & 0x8000 ? uint16_t(key ^ 0x8000) : uint16_t(~key);
            if ((bits & 0x7f80) == 0x7f80)
                throw ParityError(f.label + ": nonfinite retained score for logical ID " + std::to_string(id));
        }
        const auto plans = f.plans("physical_ref");
        compare(run_plan, plans.data(), sizeof(plans), out / (stem + ".runs.actual.bin"));
        return kStepRows * Top;
    }

    void save_trace(const fs::path& out, const std::string& stem) {
        const auto raw = copy(trace, TraceBytes);
        for (int lane = 0; lane < kTotalCores; ++lane) {
            const auto event = cell<ProfEvent>(raw, lane * TraceCap + (f.ratio == 0 ? TraceCap - 1 : 0));
            require(event.start_tick && event.dur_ticks && event.layer_or_meta == f.layer &&
                    event.stage_id == (f.ratio == 0 ? kStageTargetMk1 : kStageSourceIdx),
                    f.label + ": incomplete Mode B trace lane " + std::to_string(lane));
        }
        dump(out / (stem + ".trace.bin"), raw);
    }

    Device& d;
    GraphTimerA5 timer;
    uint64_t trace, faults, packet{}, output{}, logical{}, physical{}, run_plan{}, candidate_keys{}, candidate_ids{};
    uint64_t latent{}, stripes{};
    LeafArguments mla{};
    uint32_t epoch{};
    Bytes first_h0;
    double min_cosine = 1.0;
    double max_abs = 0.0;
};
}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string action = argc > 1 ? argv[1] : "";
        const int basic_args = action == "--plan" ? 3 : 4;
        const bool only_16k = argc == basic_args + 1 && std::string(argv[basic_args]) == "--16k";
        require((action == "--plan" || action == "--run") && (argc == basic_args || only_16k),
                "usage: bench_mla_idx_s8_1c --plan FIXTURES [--16k] | --run FIXTURES NEW_OUTPUT_DIR [--16k]");
        const auto manifest = read_json(fs::path(kWeightsRoot) / "manifest.json");
        require(fs::path(manifest.at("source_checkpoint").get<std::string>()).filename() == Checkpoint &&
                manifest.at("tp_size") == kTpWorldSize, "Expected the real 1017 TP8 pack manifest");
        std::vector<Fixture> cases;
        cases.reserve(only_16k ? 3 : 5);
        cases.emplace_back(argv[2], "mla-16k", 16384, 2, 0);
        cases.emplace_back(argv[2], "c2a-16k", 16384, 2, 2);
        cases.emplace_back(argv[2], "c1a-16k", 16384, 20, 1);
        if (!only_16k) {
            cases.emplace_back(argv[2], "c2a-128k", 131072, 2, 2);
            cases.emplace_back(argv[2], "c1a-128k", 131072, 20, 1);
        }
        if (only_16k) {
            const auto& first = cases.front().record;
            for (const auto& fixture : cases) {
                require(fixture.position == 16384 && fixture.rank == cases.front().rank &&
                        fixture.record.at("checkpoint_index") == first.at("checkpoint_index") &&
                        fixture.record.at("prompt_sha256") == first.at("prompt_sha256") &&
                        fixture.record.at("verification_ids") == first.at("verification_ids"),
                        "16K replay requires the same committed step, checkpoint and rank in each case");
            }
            require(first.at("verification_ids").is_array() && first.at("verification_ids").size() == kStepRows,
                    "16K replay requires all eight verification IDs");
        }
        for (const auto& fixture : cases) fixture.verify_weights(manifest.at("tensors"));
        if (action == "--plan") {
            for (const auto& fixture : cases) std::cout << fixture.label << " " << fixture.record.dump() << '\n';
            std::cout << Scope << " plan accepted " << cases.size() << " cases\n";
            return 0;
        }
        const std::string device = std::getenv("TASK_DEVICE") ? std::getenv("TASK_DEVICE") : "";
        require(device.size() == 1 && device[0] >= '0' && device[0] <= '7', "Expected one TASK_DEVICE from task-submit");
        const fs::path out = argv[3];
        require(fs::create_directory(out), "Expected a new output directory");
        Device dev(std::stoi(device));
        std::vector<std::unique_ptr<Replay>> replays;
        for (const auto& fixture : cases)
            replays.push_back(std::make_unique<Replay>(dev, fixture, manifest.at("tensors")));

        Json result{{"scope", Scope}, {"device", std::stoi(device)}, {"warmup", Warmup},
                    {"case_order", Json::array()}};
        for (const auto& fixture : cases) result["case_order"].push_back(fixture.label);
        std::vector<Replay*> ready;
        for (auto& replay : replays) {
            const auto& name = replay->f.label;
            try {
                result["cases"][name]["mode_a"] = replay->run(false, out, name + ".A");
                ready.push_back(replay.get());
            } catch (const ParityError& e) {
                result["cases"][name]["parity_error"] = e.what();
                std::cerr << Scope << " " << e.what() << '\n';
            }
            save(out / "timings.json", result);
        }
        std::vector<Replay*> profiled;
        result["pmu_case_order"] = Json::array();
        for (auto* replay : ready) {
            const auto& name = replay->f.label;
            try {
                result["cases"][name]["mode_b_swimlane"] = replay->run(true, out, name + ".B");
                profiled.push_back(replay);
                result["pmu_case_order"].push_back(name);
            } catch (const ParityError& e) {
                result["cases"][name]["parity_error"] = e.what();
                std::cerr << Scope << " " << e.what() << '\n';
            }
            save(out / "timings.json", result);
        }
        require(!profiled.empty(), "No cases passed dual-mode parity");
        fs::create_directory(out / "pmu");
        for (auto metric : kPmuMetrics) {
            PmuCapture capture(out / "pmu" / metric.name, {static_cast<uint32_t>(std::stoi(device))}, metric);
            for (auto* replay : profiled) {
                const auto& name = replay->f.label;
                result["cases"][name]["mode_b_pmu"][metric.name] =
                    replay->run(true, out, name + "." + metric.name);
            }
            capture.finish();
            save(out / "timings.json", result);
        }
        for (auto* replay : profiled) {
            auto& stats = result["cases"][replay->f.label];
            const double a = stats["mode_a"]["us_per_layer"];
            stats["probe_overhead_us"] =
                stats["mode_b_pmu"]["PipeUtilization"]["us_per_layer"].get<double>() - a;
            stats["swimlane_overhead_us"] = stats["mode_b_swimlane"]["us_per_layer"].get<double>() - a;
        }
        save(out / "timings.json", result);
        std::cout << Scope << " parity and profiling complete for " << profiled.size()
                  << "/" << cases.size() << " cases\n";
        return profiled.size() == cases.size() ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << Scope << " " << e.what() << '\n';
        return 1;
    }
}
