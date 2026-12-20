#include "draft_binder.hpp"
#include "draft_head_weights.hpp"
#include "w13_loader.hpp"
#include "w2_compact_loader.hpp"
#include "host_build_graph/tensor.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace dsv41_k7::runtime {
namespace {
constexpr const char* kDraftW2BurstBank = "draft_routed_w2_burst";
constexpr std::array<ExpertBankFormat, 2> kDraftW13Formats{{
    {"draft_routed_w13", kW13OriginalExpertBytes, kW13CompactExpertBytes, pack_w13_payload},
    {"draft_routed_w13_scale", kW13OriginalExpertScaleBytes, kW13CompactExpertScaleBytes, pack_w13_scales},
}};
constexpr const char* kRoutedBanks[] = {
    "draft_routed_w13", "draft_routed_w13_scale", kDraftW2BurstBank,
};
struct BankSpec {
    const char* name;
    const char* dtype;
    std::array<uint64_t, 3> trailing_shape;
};
constexpr BankSpec kLayerBanks[] = {
    {"draft_hc_attn_fn", "float32", {24, 20480}},
    {"draft_hc_attn_scale", "float32", {3}},
    {"draft_hc_attn_base", "float32", {24}},
    {"draft_attn_norm_weight", "bfloat16", {5120}},
    {"draft_hc_ffn_fn", "float32", {24, 20480}},
    {"draft_hc_ffn_scale", "float32", {3}},
    {"draft_hc_ffn_base", "float32", {24}},
    {"draft_ffn_norm_weight", "bfloat16", {5120}},
    {"draft_q_norm_weight", "bfloat16", {1280}},
    {"draft_kv_norm_weight", "bfloat16", {512}},
    {"draft_attn_sink", "float32", {8}},
    {"draft_gate_weight", "bfloat16", {128, 5120}},
    {"draft_correction_bias", "float32", {128}},
    {"draft_wq_a", "float8_e4m3fn", {5120, 1280}},
    {"draft_wq_a_scale", "float8_e8m0fnu", {160, 1280}},
    {"draft_wq_b", "float8_e4m3fn", {1280, 4096}},
    {"draft_wq_b_scale", "float8_e8m0fnu", {40, 4096}},
    {"draft_wkv", "float8_e4m3fn", {5120, 512}},
    {"draft_wkv_scale", "float8_e8m0fnu", {160, 512}},
    {"draft_wo_a", "float8_e4m3fn", {4096, 1024}},
    {"draft_wo_a_scale", "float8_e8m0fnu", {128, 1024}},
    {"draft_wo_b", "float8_e4m3fn", {1024, 5120}},
    {"draft_wo_b_scale", "float8_e8m0fnu", {32, 5120}},
    {"draft_shared_w1", "float8_e4m3fn", {5120, 288}},
    {"draft_shared_w1_scale", "float8_e8m0fnu", {160, 288}},
    {"draft_shared_w2", "float8_e4m3fn", {320, 5120}},
    {"draft_shared_w2_scale", "float8_e8m0fnu", {10, 5120}},
    {"draft_shared_w3", "float8_e4m3fn", {5120, 288}},
    {"draft_shared_w3_scale", "float8_e8m0fnu", {160, 288}},
};
constexpr BankSpec kRankBanks[] = {
    {"draft_main_proj_weight", "float8_e4m3fn", {15360, 5120}},
    {"draft_main_proj_scale", "float8_e8m0fnu", {480, 5120}},
    {"draft_main_norm_weight", "bfloat16", {5120}},
    {"draft_embedding_weight", "bfloat16", {16160, 5120}},
    {"markov_final_norm_weight", "bfloat16", {5120}},
    {"markov_markov_w1", "bfloat16", {129280, 256}},
    {"markov_markov_w2", "bfloat16", {129280, 256}},
    {"markov_confidence_weight", "float32", {1, 5376}},
    {"lm_head_weight", "bfloat16", {5120, 16160}},
    {"final_norm_weight", "bfloat16", {5120}},
};

void check(aclError status, const char* operation)
{
    if (status != ACL_SUCCESS)
        throw std::runtime_error(std::string(operation) + " ACL status=" + std::to_string(status));
}

void copy_to(uint8_t* dst, const void* src, size_t bytes)
{
    check(aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "Draft H2D copy");
}

uint64_t tensor(DraftBinder& binder, uint64_t address, DataType type, std::initializer_list<uint32_t> shape)
{
    const auto view = simpler::hbg::make_tensor_external(reinterpret_cast<void*>(address), shape.begin(),
                                                        static_cast<uint32_t>(shape.size()), type);
    static_assert(sizeof(view) == 128);
    return binder.upload(&view, sizeof(view));
}

bool valid_addresses(std::initializer_list<uint64_t> addresses)
{
    return std::all_of(addresses.begin(), addresses.end(), [](uint64_t address) {
        return address && address % sizeof(uint32_t) == 0;
    });
}

void validate(const DraftTailInputs& in, uint32_t rank)
{
    const auto& c = in.context;
    if (!valid_addresses({in.target_residual, in.target_mix, in.draft_residual, in.draft_mix,
                          in.selection.native_head,
                          in.selection.candidate_scores, in.selection.candidate_ids, c.main_quant,
                          c.main_project, c.main_partial, c.main_full, c.main_rms, c.main_mesh, c.context_quant,
                          c.query_embed, c.query_identity, c.first_prepare, in.promote}) ||
        (in.initial_mode != draft::kDraftPropose && in.initial_mode != draft::kDraftSeedContext))
        throw std::invalid_argument("Missing Draft context, selection, or accept binding");
    if (in.markov_mesh[8] != rank || in.markov_mesh[9] != kTpWorldSize || !valid_addresses({in.anchor}))
        throw std::invalid_argument("Expected the matching TP8 Markov mesh and anchor");
    for (size_t i = 0; i < 20; ++i)
        if (i != 8 && i != 9 && !valid_addresses({in.accept[i]}))
            throw std::invalid_argument("Missing accept tensor descriptor at slot " + std::to_string(i));
    if (in.accept[20] < kStepRows || in.accept[20] > INT32_MAX || in.accept[21] != 1)
        throw std::invalid_argument("Expected valid rope capacity and device-controlled K7 acceptance");
    for (size_t i = 0; i < in.commit.size(); ++i)
        if (i != 3 && i != 6 && i != 7 && !valid_addresses({in.commit[i]}))
            throw std::invalid_argument("Missing Draft commit state");
    for (size_t i = 0; i < in.layers.size(); ++i) {
        const auto& layer = in.layers[i];
        const auto& a = layer.attention;
        const auto& m = layer.moe;
        const auto& h0 = layer.attention_collective;
        const auto& h1 = layer.moe_collective;
        if (!valid_addresses({c.context_project[i], c.context_publish[i], a.mk1, a.hc, a.mesh_post,
                              a.hc_notice, a.hc_epoch, h0.send, h0.post, h0.hc_epoch,
                              m.native_descriptors, m.shared_activation, m.hc, m.hc_notice, m.hc_epoch,
                              h1.send, h1.post, h1.hc_epoch}) ||
            !valid_addresses({layer.grouped_tp8[2], layer.grouped_tp8[8], layer.grouped_tp8[9],
                              layer.grouped_tp8[14], layer.grouped_tp8[44]}) ||
            layer.grouped_tp8[43] == 0 || layer.grouped_tp8[43] > UINT32_MAX)
            throw std::invalid_argument("Incomplete Draft layer packet " + std::to_string(i));
    }
}
}  // namespace

DraftBinder::DraftBinder(const Weights& weights, uint32_t rank) : rank_(rank)
{
    if (rank >= kTpWorldSize) throw std::out_of_range("Invalid Draft TP8 rank");
    check(aclrtGetCurrentContext(&context_), "aclrtGetCurrentContext");
    try {
        load_weights(weights);
    } catch (...) {
        release();
        throw;
    }
}

DraftBinder::~DraftBinder() { release(); }

void DraftBinder::release() noexcept
{
    aclrtContext current{};
    aclrtGetCurrentContext(&current);
    if (current != context_ && aclrtSetCurrentContext(context_) != ACL_SUCCESS) return;
    for (auto it = allocations_.rbegin(); it != allocations_.rend(); ++it) aclrtFree(*it);
    if (current && current != context_) aclrtSetCurrentContext(current);
}

uint8_t* DraftBinder::allocate(size_t bytes, bool zero)
{
    if (!bytes) throw std::invalid_argument("Cannot allocate an empty Draft buffer");
    void* pointer{};
    check(aclrtMalloc(&pointer, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "Draft aclrtMalloc");
    try {
        allocations_.push_back(pointer);
    } catch (...) {
        aclrtFree(pointer);
        throw;
    }
    if (zero) check(aclrtMemset(pointer, bytes, 0, bytes), "Draft aclrtMemset");
    return static_cast<uint8_t*>(pointer);
}

void DraftBinder::load_weights(const Weights& weights)
{
    const auto load_dense = [&](const BankSpec& spec, bool layered) {
        const char* name = spec.name;
        const auto& tensor = weights.tensor(name);
        std::vector<uint64_t> expected{kTpWorldSize};
        if (layered) expected.push_back(kDraftLayers);
        for (auto dim : spec.trailing_shape)
            if (dim) expected.push_back(dim);
        if (tensor.shape != expected || tensor.dtype != spec.dtype)
            throw std::runtime_error(std::string("Incorrect 1017 Draft tensor shape or dtype for ") + name);
        const size_t bytes = tensor.bytes / kTpWorldSize;
        auto* device = allocate(bytes, false);
        if (std::strcmp(name, "lm_head_weight") == 0) {
            constexpr int chunk_columns = 8 * draft::kHeadTileN;
            constexpr size_t column_bytes = kHiddenSize * sizeof(uint16_t);
            std::vector<uint8_t> packed(chunk_columns * column_bytes);
            const auto view = weights.rank_view(name, rank_, 0, bytes);
            for (int column = 0; column < draft::kVocabPerRank; column += chunk_columns) {
                const int columns = std::min(chunk_columns, draft::kVocabPerRank - column);
                for (int tile = 0; tile < columns; tile += draft::kHeadTileN) {
                    const auto* nz = view.data() + (column + tile) * column_bytes;
                    pack_head_tile(nz, packed.data() + tile * column_bytes,
                                   std::min(draft::kHeadTileN, columns - tile));
                }
                copy_to(device + column * column_bytes, packed.data(), columns * column_bytes);
            }
        } else {
            constexpr size_t chunk = 64 * 1024 * 1024;
            for (size_t offset = 0; offset < bytes; offset += chunk) {
                const auto view = weights.rank_view(name, rank_, offset, std::min(chunk, bytes - offset));
                copy_to(device + offset, view.data(), view.size());
            }
        }
        weight_bytes_ += bytes;
        banks_.emplace(name, DraftDeviceBuffer{reinterpret_cast<uint64_t>(device), bytes});
    };
    for (const auto& spec : kRankBanks) load_dense(spec, false);
    for (const auto& spec : kLayerBanks) load_dense(spec, true);
    constexpr size_t experts = kDraftLayers * kDraftExperts;
    const auto& payload = kDraftW13Formats[0];
    const auto& scales = kDraftW13Formats[1];
    const size_t payload_bytes = payload.compact_bytes * experts;
    const size_t scale_bytes = scales.compact_bytes * experts;
    auto* packed_payload = allocate(payload_bytes, false);
    auto* packed_scales = allocate(scale_bytes, false);
    stream_expert_weights(weights, rank_, 0, experts, payload, scales,
                          {packed_payload, payload_bytes, packed_scales, scale_bytes});
    banks_.emplace(payload.name, DraftDeviceBuffer{reinterpret_cast<uint64_t>(packed_payload), payload_bytes});
    banks_.emplace(scales.name, DraftDeviceBuffer{reinterpret_cast<uint64_t>(packed_scales), scale_bytes});

    // Draft and Target use the same padded N160 packet format with different
    // expert counts. Keep just one physical W2 bank per Draft rank.
    const size_t burst_bytes = experts * kW2BurstExpertBytes;
    auto* packed_w2 = allocate(burst_bytes, false);
    const auto staged = stream_interleaved_expert_weights(weights, rank_, 0, experts,
        {"draft_routed_w2", kW2OriginalExpertBytes, 0, nullptr},
        {"draft_routed_w2_scale", kW2OriginalExpertScaleBytes, 0, nullptr},
        {packed_w2, burst_bytes, kW2BurstExpertBytes, pack_w2_burst});
    if (staged.experts != experts || staged.uploaded_bytes != burst_bytes)
        throw std::runtime_error("Incomplete 1017 Draft W2 burst bank");
    banks_.emplace(kDraftW2BurstBank, DraftDeviceBuffer{reinterpret_cast<uint64_t>(packed_w2), burst_bytes});
    weight_bytes_ += payload_bytes + scale_bytes + burst_bytes;
    banks_.emplace("markov_lm_head_weight", banks_.at("lm_head_weight"));
}

void DraftBinder::stage_mla_v9(const Weights& weights)
{
    if (!mla_v9_banks_.empty()) throw std::logic_error("Draft MLA has already been staged");
    struct Geometry { const char* name; int k; int n; int panel; };
    const Geometry plans[] = {
        {"draft_wq_a", 5120, 1280, 64}, {"draft_wkv", 5120, 512, 64},
        {"draft_wq_b", 1280, 4096, 128}, {"draft_wo_a", 4096, 1024, 64},
        {"draft_wo_b", 1024, 5120, 160},
    };
    for (const auto& plan : plans) {
        const size_t bytes = size_t(plan.k) * plan.n;
        const auto& tensor = weights.tensor(plan.name);
        if (tensor.dtype != "float8_e4m3fn" || tensor.bytes != bytes * kDraftLayers * kTpWorldSize)
            throw std::runtime_error("Unexpected 1017 Draft MLA carrier extent");
        auto* device = allocate(bytes * kDraftLayers, false);
        std::vector<uint8_t> packed(bytes);
        for (int layer = 0; layer < kDraftLayers; ++layer) {
            const auto input = weights.rank_view(plan.name, rank_, bytes * layer, bytes);
            const auto* nz = reinterpret_cast<const uint8_t*>(input.data());
            for (int start = 0; start < plan.n;) {
                const int width = plan.n == 1280 && start >= 1024 ? 32 : plan.panel;
                const size_t panel = size_t(start) * plan.k;
                // NZ [N32, K, 32] to L0B [K32, N16, 16, 32].
                for (int k0 = 0; k0 < plan.k; k0 += 32) {
                    for (int n0 = 0; n0 < width; n0 += 16) {
                        for (int n = 0; n < 16; ++n) {
                            auto* dst = packed.data() + panel + k0 * width + n0 * 32 + n * 32;
                            const auto* src = nz + panel + (n0 / 32) * plan.k * 32 +
                                k0 * 32 + (n0 % 32) + n;
                            for (int k = 0; k < 32; ++k) dst[k] = src[k * 32];
                        }
                    }
                }
                start += width;
            }
            copy_to(device + bytes * layer, packed.data(), bytes);
        }
        mla_v9_banks_.emplace(plan.name, DraftDeviceBuffer{reinterpret_cast<uint64_t>(device),
                                                           bytes * kDraftLayers});
        weight_bytes_ += bytes * kDraftLayers;
    }
}

DraftDeviceBuffer DraftBinder::mla_v9_weight(const std::string& name, int layer) const
{
    if (layer < 0 || layer >= kDraftLayers) throw std::out_of_range("Invalid packed Draft MLA layer");
    const auto bank = mla_v9_banks_.at(name);
    const auto bytes = bank.bytes / kDraftLayers;
    return {bank.address + layer * bytes, bytes};
}

DraftDeviceBuffer DraftBinder::weight(const std::string& name, int layer) const
{
    const auto bank = banks_.at(name);
    if (layer == -1) return bank;
    if (layer < 0 || layer >= kDraftLayers) throw std::out_of_range("Invalid Draft layer");
    const auto matches = [&name](const char* item) { return name == item; };
    if (std::none_of(std::begin(kLayerBanks), std::end(kLayerBanks),
                     [&name](const BankSpec& spec) { return name == spec.name; }) &&
        std::none_of(std::begin(kRoutedBanks), std::end(kRoutedBanks), matches))
        throw std::invalid_argument("Weight has no Draft layer axis");
    const auto length = bank.bytes / kDraftLayers;
    return {bank.address + layer * length, length};
}

uint64_t DraftBinder::reserve(size_t bytes)
{
    return reinterpret_cast<uint64_t>(allocate(bytes, true));
}

uint64_t DraftBinder::upload(const void* source, size_t bytes)
{
    auto* device = allocate(bytes, false);
    copy_to(device, source, bytes);
    return reinterpret_cast<uint64_t>(device);
}

DraftHeadBinding DraftBinder::bind_head(uint32_t rows, uint64_t residual, uint64_t mix,
                                        uint32_t trace_per_core, uint64_t shared_fault)
{
    if (rows != kStepRows && rows != kSpecDraftTokens)
        throw std::invalid_argument("LM head requires the full Target or Draft row count");
    draft::HeadPacket head{};
    head.normalized = reserve(draft::kPaddedRows * kHiddenSize * sizeof(uint16_t));
    head.logits = reserve(rows * draft::kVocabPerRank * sizeof(float));
    head.fault = shared_fault ? shared_fault : reserve(64);
    head.weights = weight("lm_head_weight").address;
    head.weight_layout = draft::kHeadKPanels;
    head.rows = rows;
    head.rank = rank_;
    if (residual || mix) {
        if (!valid_addresses({residual, mix})) throw std::invalid_argument("Incomplete head RMS binding");
        const auto gain = weight(rows == kStepRows ? "final_norm_weight" : "markov_final_norm_weight").address;
        uint32_t eps_bits;
        std::memcpy(&eps_bits, &kRmsNormEps, sizeof(eps_bits));
        const std::array<uint64_t, 12> norm{
            tensor(*this, residual, DataType::FLOAT32, {rows, 4, kHiddenSize}),
            tensor(*this, mix, DataType::FLOAT32, {rows, 4}),
            tensor(*this, gain, DataType::BFLOAT16, {kHiddenSize}), 0,
            tensor(*this, head.normalized, DataType::BFLOAT16, {draft::kPaddedRows, kHiddenSize}),
            0, 0, 0, rows, 1, 0, eps_bits};
        head.norm = upload(norm.data(), sizeof(norm));
    }
    head.trace_capacity = trace_per_core;
    if (trace_per_core) head.trace = reserve(size_t{kNumClusters} * trace_per_core * sizeof(ProfEvent));
    return {upload(&head, sizeof(head)), head.normalized, head.logits, head.fault};
}

uint64_t DraftBinder::allocate_markov_table()
{
    if (markov_table_) throw std::logic_error("Markov table is already allocated");
    markov_table_ = reinterpret_cast<uint64_t>(allocate(draft::kMarkovTableBytes, false));
    return markov_table_;
}

uint64_t DraftBinder::markov_w2_shard() const
{
    constexpr size_t rank_bytes = 256 * sizeof(uint16_t);
    return weight("markov_markov_w2").address + uint64_t{rank_} * draft::kVocabPerRank * rank_bytes;
}

DraftMarkovBinding DraftBinder::bind_markov(const DraftMarkovInputs& input)
{
    const auto& mesh = input.mesh;
    if (mesh[8] != rank_ || (mesh[9] != 1 && mesh[9] != kTpWorldSize) ||
        (mesh[9] == 1 && rank_ != 0) || mesh[10] == 0 || mesh[11] > UINT32_MAX - kSpecDraftTokens ||
        !valid_addresses({input.anchor, input.hidden, input.logits, input.enabled}))
        throw std::invalid_argument("Invalid K7 Markov input geometry");
    std::array<uint64_t, 4> windows{};
    std::memcpy(windows.data(), mesh.data(), sizeof(windows));
    if (!valid_addresses({windows[0], windows[1], windows[2], windows[3]}))
        throw std::invalid_argument("Invalid K7 Markov mesh windows");

    draft::MarkovLayout markov{};
    std::copy(mesh.begin(), mesh.end(), markov.mesh);
    constexpr size_t rank_bytes = 256 * sizeof(uint16_t);
    constexpr size_t id_stride = 16 * sizeof(uint32_t);
    constexpr size_t confidence_stride = 8 * sizeof(float);
    const uint64_t base = uint64_t{rank_} * draft::kVocabPerRank;
    const auto projection_bank = markov_w2_shard();
    const auto confidence_bank = weight("markov_confidence_weight").address;
    markov.embedding = reserve(draft::kPaddedRows * rank_bytes);
    markov.previous_weight = weight("markov_markov_w1").address;
    markov.anchor = input.anchor;
    markov.enabled = input.enabled;
    const auto ids = reserve(kSpecDraftTokens * id_stride);
    const auto confidence = reserve(kSpecDraftTokens * confidence_stride);
    const auto scores = reserve(64 * sizeof(float));
    const auto scoring_ids = reserve(64 * sizeof(uint32_t));
    const auto local_score = reserve(64);
    const auto local_ids = reserve(64);
    const auto rank_pair = reserve(64);
    const auto winner_score = reserve(64);
    const auto embedding_t = tensor(*this, markov.embedding, DataType::BFLOAT16, {draft::kPaddedRows, 256});
    const auto projection_t = tensor(*this, projection_bank, DataType::BFLOAT16, {draft::kVocabPerRank, 256});
    const auto logits_t = tensor(*this, input.logits, DataType::FLOAT32, {kSpecDraftTokens, draft::kVocabPerRank});
    const auto hidden_t = tensor(*this, input.hidden, DataType::BFLOAT16, {draft::kPaddedRows, kHiddenSize});
    const auto conf_weight_t = tensor(*this, confidence_bank, DataType::FLOAT32, {1, kHiddenSize + 256});
    const auto confidence_t = tensor(*this, confidence, DataType::FLOAT32, {kSpecDraftTokens, 8});
    const auto enabled_t = tensor(*this, input.enabled, DataType::INT32, {1});
    const auto scores_t = tensor(*this, scores, DataType::FLOAT32, {1, 64});
    const auto scoring_ids_t = tensor(*this, scoring_ids, DataType::INT32, {1, 64});
    const auto local_score_t = tensor(*this, local_score, DataType::FLOAT32, {1, 16});
    const auto local_ids_t = tensor(*this, local_ids, DataType::INT32, {1, 16});
    for (uint64_t step = 0; step < kSpecDraftTokens; ++step) {
        const std::array<uint64_t, 9> projection{embedding_t, projection_t, logits_t, scores_t,
            scoring_ids_t, enabled_t, base, draft::kVocabPerRank, step};
        const std::array<uint64_t, 6> conf{hidden_t, embedding_t, conf_weight_t, enabled_t, confidence_t, step};
        const std::array<uint64_t, 7> fold{scores_t, scoring_ids_t, enabled_t, local_score_t, local_ids_t, base, 1};
        markov.score[step] = upload(projection.data(), sizeof(projection));
        markov.confidence[step] = upload(conf.data(), sizeof(conf));
        const uint64_t select[] = {upload(fold.data(), sizeof(fold)), local_score, local_ids,
                                  rank_pair, winner_score, ids + step * id_stride};
        std::copy(std::begin(select), std::end(select), markov.select[step]);
    }
    return {upload(&markov, sizeof(markov)), ids, confidence};
}

DraftLaunchBinding DraftBinder::bind_tail(const DraftTailInputs& input, uint32_t trace_per_core)
{
    validate(input, rank_);
    const auto enabled = upload(&input.initial_mode, sizeof(input.initial_mode));
    const auto fault = reserve(64);
    const auto target = bind_head(kStepRows, input.target_residual, input.target_mix, trace_per_core, fault);
    const auto draft_head = bind_head(kSpecDraftTokens, input.draft_residual, input.draft_mix, trace_per_core, fault);
    std::array<draft::DraftLayerPacket, kDraftLayers> layers{};
    for (size_t i = 0; i < layers.size(); ++i) {
        auto layer = input.layers[i];
        auto& grouped = layer.grouped_tp8;
        constexpr size_t slots[] = {5, 6};
        for (size_t bank = 0; bank < kDraftW13Formats.size(); ++bank) {
            const auto& format = kDraftW13Formats[bank];
            const auto storage = weight(format.name, i);
            const auto dtype = bank == 0 ? DataType::UINT8 : DataType::FP8E8M0;
            grouped[slots[bank]] = tensor(*this, storage.address, dtype,
                                          {kDraftExperts, static_cast<uint32_t>(format.compact_bytes)});
        }
        const auto w2 = weight(kDraftW2BurstBank, i);
        grouped[0] = tensor(*this, w2.address, DataType::UINT8,
                            {kDraftExperts, static_cast<uint32_t>(kW2BurstExpertBytes)});
        // The host has already consumed grouped[27:29] to build the HC
        // binding. Slot 27 in the uploaded device packet is the W2 layout.
        grouped[moe::kW2BurstLayoutArg] = moe::kW2BurstLayout;
        grouped[24] = 1;
        grouped[25] = 1;
        grouped[45] = i;
        grouped[47] = reserve(kTotalCores * sizeof(uint32_t));
        layer.moe.grouped_tp8 = upload(grouped.data(), sizeof(grouped));
        const auto moe_binding = upload(&layer.moe, sizeof(layer.moe));
        const DraftCollectiveBinding h0{layer.attention_collective, layer.attention_stream, 0,
                                        layer.moe.reserved ? moe_binding : 0};
        const DraftCollectiveBinding h1{layer.moe_collective, layer.moe_stream, layer.next_attention, 0,
                                        layer.attention.mla_v9};
        layers[i] = {upload(&layer.attention, sizeof(layer.attention)),
                     upload(&h0, sizeof(h0)),
                     moe_binding,
                     upload(&h1, sizeof(h1))};
    }
    const auto markov = bind_markov({input.markov_mesh, input.anchor, draft_head.normalized,
                                     draft_head.logits, enabled});
    auto commit = input.commit;
    commit[3] = enabled;
    commit[6] = markov.ids;
    commit[7] = markov.confidence;
    draft::DraftTailPacket tail{};
    tail.version = draft::kDraftTailAbi;
    tail.world = kTpWorldSize;
    tail.rank = rank_;
    tail.target_head = target.packet;
    tail.target_select = upload(&input.selection, sizeof(input.selection));
    auto accept = input.accept;
    accept[8] = tensor(*this, input.anchor, DataType::INT32, {1, 16});
    accept[9] = tensor(*this, enabled, DataType::INT32, {1});
    const std::array<uint64_t, 2> accept_and_promote{upload(accept.data(), sizeof(accept)), input.promote};
    tail.accept = upload(accept_and_promote.data(), sizeof(accept_and_promote));
    tail.draft_context = upload(&input.context, sizeof(input.context));
    tail.draft_layers = upload(layers.data(), sizeof(layers));
    tail.draft_head = draft_head.packet;
    tail.markov = markov.packet;
    tail.commit = upload(commit.data(), sizeof(commit));
    tail.enabled = enabled;
    tail.fault = fault;
    tail.markov_table = markov_table_;
    return {upload(&tail, sizeof(tail)), target.packet, draft_head, enabled, fault};
}
}  // namespace dsv41_k7::runtime
