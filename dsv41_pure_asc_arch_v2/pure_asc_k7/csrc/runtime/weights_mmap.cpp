#include "weights_mmap.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <linux/magic.h>
#include <stdexcept>
#include <system_error>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>

#include <nlohmann/json.hpp>

#include <dsv41_k7/draft_if.hpp>
#include <dsv41_k7/engram_if.hpp>

namespace dsv41_k7::runtime {
namespace {
using Json = nlohmann::json;
constexpr char kCheckpointIndex[] = "74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8";

Json load_manifest_file(const std::filesystem::path& file)
{
    if (std::filesystem::file_size(file) > 1024 * 1024)
        throw std::runtime_error(file.string() + " exceeds the manifest size limit");
    std::ifstream stream(file);
    if (!stream) throw std::runtime_error("Cannot open " + file.string());
    return Json::parse(stream);
}

Json load_manifest(const std::filesystem::path& dir)
{
    return load_manifest_file(dir / "manifest.json");
}

uint64_t positive(const Json& entry)
{
    if (!entry.is_number_unsigned() || entry.get<uint64_t>() == 0)
        throw std::runtime_error("Expected a positive unsigned integer in the weight manifest");
    return entry.get<uint64_t>();
}

uint64_t dtype_size(const std::string& dtype)
{
    if (dtype == "bfloat16") return 2;
    if (dtype == "float32") return 4;
    if (dtype == "uint8" || dtype == "float8_e4m3fn" || dtype == "float8_e8m0fnu") return 1;
    throw std::runtime_error("Unsupported weight dtype " + dtype);
}

Json load_disk_tensors(const std::filesystem::path& root)
{
    const auto dense = load_manifest_file(root / "dense.json");
    const auto routed = load_manifest_file(root / "routed.json");
    for (const auto* pack : {&dense, &routed}) {
        if (positive(pack->at("version")) != 1 || positive(pack->at("tp")) != kTpWorldSize ||
            pack->at("index_sha256") != kCheckpointIndex)
            throw std::runtime_error("Expected the 1017 Pure TP8 disk pack in " + root.string());
    }

    Json tensors = Json::object();
    const auto add = [&](const std::string& name, const Json& shape, const std::string& dtype) {
        const std::string file = name + ".raw";
        if (std::filesystem::path(file).filename() != file)
            throw std::runtime_error("Invalid disk weight filename " + file);
        if (tensors.contains(name)) throw std::runtime_error("Duplicate disk weight " + name);
        tensors[name] = {{"file", file}, {"shape", shape}, {"dtype", dtype},
                         {"nbytes", std::filesystem::file_size(root / file)}};
    };
    const auto& specs = dense.at("specs");
    if (!specs.is_object() || specs.empty()) throw std::runtime_error("Missing dense disk weights");
    for (const auto& [name, spec] : specs.items()) {
        if (!spec.is_array() || spec.size() != 3)
            throw std::runtime_error("Invalid dense disk weight metadata for " + name);
        const auto torch_dtype = spec.at(2).get<std::string>();
        if (torch_dtype.compare(0, 6, "torch.") != 0 || dtype_size(torch_dtype.substr(6)) != positive(spec.at(1)))
            throw std::runtime_error("Invalid dense disk weight dtype for " + name);
        add(name, spec.at(0), torch_dtype.substr(6));
    }
    const auto& shapes = routed.at("shapes");
    constexpr std::array<const char*, 8> names{
        "routed_w13", "routed_w13_scale", "routed_w2", "routed_w2_scale",
        "draft_routed_w13", "draft_routed_w13_scale", "draft_routed_w2", "draft_routed_w2_scale",
    };
    if (!shapes.is_object() || shapes.size() != names.size())
        throw std::runtime_error("Invalid routed disk weight inventory");
    for (size_t i = 0; i < names.size(); ++i)
        add(names[i], shapes.at(names[i]), i % 2 ? "float8_e8m0fnu" : "uint8");

    auto& draft = tensors.at("draft_embedding_weight");
    const auto& embedding = tensors.at("target_embedding_weight");
    if (draft.at("shape") != embedding.at("shape") || draft.at("dtype") != embedding.at("dtype") ||
        draft.at("nbytes") != embedding.at("nbytes"))
        throw std::runtime_error("Unexpected disk placement for the shared embedding carrier");
    draft = embedding;
    const auto head = tensors.at("lm_head_weight");
    tensors["markov_lm_head_weight"] = head;
    return tensors;
}

void verify_file(const std::filesystem::path& path, uint64_t bytes)
{
    if (!std::filesystem::is_regular_file(path) || std::filesystem::file_size(path) != bytes)
        throw std::runtime_error("Weight file extent mismatch for " + path.string());
}

bool matches_filepin(const std::filesystem::path& original, const std::filesystem::path& cached,
                     uint64_t bytes)
{
    // Published filepin groups are root-owned, immutable to the runner and
    // atomically visible. Recheck identity against the installed pack before
    // selecting one, even if a group was republished under the same name.
    struct stat info {};
    if (lstat(cached.c_str(), &info) != 0 || !S_ISREG(info.st_mode) || info.st_uid != 0 ||
        (info.st_mode & 0222) != 0 || info.st_size < 0 || static_cast<uint64_t>(info.st_size) != bytes)
        return false;
    const auto window = static_cast<size_t>(std::min<uint64_t>(bytes, 4096));
    for (const auto offset : {uint64_t{0}, (bytes - window) / 2, bytes - window}) {
        try {
            const WeightView disk(original, bytes, offset, window);
            const WeightView ram(cached, bytes, offset, window);
            if (std::memcmp(disk.data(), ram.data(), window) != 0) return false;
        } catch (const std::runtime_error&) {
            // The filepin group can be withdrawn between lstat and open.
            return false;
        }
    }
    return true;
}

std::filesystem::path filepin_weight(const std::string& filename)
{
    const auto* group = filename == "routed_w13.bin" ? "ds41f-q8-u1023-1217b-up" :
        filename == "routed_w2.bin" ? "ds41f-q8-u1023-1217b-down" : "ds41f-q8-u1023-1217b-rest";
    return std::filesystem::path(kFilepinRoot) / group / filename;
}

void verify_tensor(const WeightTensor& tensor, std::vector<uint64_t> shape, const char* dtype)
{
    if (tensor.shape != shape || tensor.dtype != dtype)
        throw std::runtime_error("1017 weight layout mismatch for " + tensor.path.string());
}

void validate_range(uint64_t total, uint64_t offset, size_t bytes)
{
    if (offset > total || bytes == 0 || bytes > total - offset)
        throw std::out_of_range("Weight mapping extends beyond the selected rank");
}

void normalize_padded_scales(std::byte* data, uint64_t offset, size_t bytes)
{
    // The installed raw pack uses E8M0 scale one for the padded K32
    // group. The filepin pack uses zero for that group, paired with zero
    // FP8 payload. Keep the r3 carrier identical in both modes.
    constexpr size_t columns = 16, group_k = 32;
    constexpr size_t active_groups = kTp8ExpertInter / group_k;
    constexpr size_t panel_bytes = columns * (active_groups + 1);
    constexpr size_t last_pair = columns * (active_groups - 1);
    for (size_t i = 0; i < bytes; ++i) {
        const auto lane = (offset + i) % panel_bytes;
        if (lane < last_pair || lane % 2 == 0) continue;
        if (data[i] != std::byte{0} && data[i] != std::byte{127})
            throw std::runtime_error("Unexpected E8M0 padding in the disk Shared W2 carrier");
        data[i] = std::byte{0};
    }
}
}  // namespace

WeightView::WeightView(const std::filesystem::path& path, uint64_t file_bytes, uint64_t offset, size_t bytes,
                       bool normalize_shared_w2_padding)
    : mapping_(MAP_FAILED), lead_(0), size_(bytes)
{
    static_assert(sizeof(off_t) >= sizeof(uint64_t));
    validate_range(file_bytes, offset, bytes);
    if (file_bytes > static_cast<uint64_t>(std::numeric_limits<off_t>::max()))
        throw std::out_of_range("Weight file exceeds the file offset range");
    const auto page = sysconf(_SC_PAGE_SIZE);
    if (page <= 0) throw std::runtime_error("Cannot read mmap page size");
    lead_ = offset % page;
    if (bytes > std::numeric_limits<size_t>::max() - lead_)
        throw std::out_of_range("Weight mapping exceeds the address range");

    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) throw std::system_error(errno, std::generic_category(), path.string());
    struct stat info {};
    if (fstat(fd, &info) != 0 || !S_ISREG(info.st_mode) || info.st_size != static_cast<off_t>(file_bytes)) {
        close(fd);
        throw std::runtime_error("Weight file changed before mmap for " + path.string());
    }
    const int protection = normalize_shared_w2_padding ? PROT_READ | PROT_WRITE : PROT_READ;
    const int mode = normalize_shared_w2_padding ? MAP_PRIVATE : MAP_SHARED;
    mapping_ = mmap(nullptr, bytes + lead_, protection, mode, fd, offset - lead_);
    const int map_error = errno;
    close(fd);
    if (mapping_ == MAP_FAILED) throw std::system_error(map_error, std::generic_category(), path.string());
    if (normalize_shared_w2_padding) {
        try {
            normalize_padded_scales(static_cast<std::byte*>(mapping_) + lead_, offset, bytes);
        } catch (...) {
            munmap(mapping_, size_ + lead_);
            throw;
        }
    }
}

WeightView::~WeightView()
{
    munmap(mapping_, size_ + lead_);
}

Weights::Weights(std::filesystem::path root, std::filesystem::path engram) : engram_(std::move(engram))
{
    struct statfs cache_fs {};
    const bool filepin_available = statfs(kFilepinRoot, &cache_fs) == 0 && cache_fs.f_type == TMPFS_MAGIC;
    const auto* opt_in = std::getenv("DSV41_ALLOW_DISK_WEIGHTS");
    disk_weights_ = !filepin_available && (root == kWeightsRoot || root == kDiskWeightsRoot) &&
                    opt_in && std::strcmp(opt_in, "1") == 0;

    Json tensors;
    if (disk_weights_) {
        root = kDiskWeightsRoot;
        tensors = load_disk_tensors(root);
    } else {
        if (root == kDiskWeightsRoot || (root == kWeightsRoot && !filepin_available))
            throw std::runtime_error("1017 weights require pto-filepin or an explicit DSV41_ALLOW_DISK_WEIGHTS=1 on the disk host");
        auto m = load_manifest(root);
        const std::filesystem::path source = m.at("source_checkpoint").get<std::string>();
        if (source.filename() != "DeepSeek-V4.1-Flash-1017" || positive(m.at("format_version")) != 1 ||
            positive(m.at("tp_size")) != kTpWorldSize || positive(m.at("weight_bank_size")) != kTargetLayers ||
            positive(m.at("draft_weight_bank_size")) != kDraftLayers ||
            positive(m.at("num_routed_experts")) != kTargetExperts ||
            positive(m.at("draft_routed_experts")) != kDraftExperts)
            throw std::runtime_error("Expected the 1017 Pure TP8 Target and Draft pack");
        tensors = std::move(m.at("tensors"));
    }
    if (!tensors.is_object() || tensors.empty()) throw std::runtime_error("Missing weight tensors");
    // Aliases such as draft_embedding_weight must resolve to the same
    // physical carrier and should run only one identity comparison.
    std::map<std::string, std::filesystem::path> carriers;
    for (const auto& entry : tensors.items()) {
        const auto& value = entry.value();
        const auto filename = value.at("file").get<std::string>();
        if (std::filesystem::path(filename).extension() != (disk_weights_ ? ".raw" : ".bin") ||
            std::filesystem::path(filename).filename() != filename)
            throw std::runtime_error("Invalid weight filename " + filename);
        WeightTensor tensor{root / filename, {}, value.at("dtype").get<std::string>(), positive(value.at("nbytes"))};
        auto size = dtype_size(tensor.dtype);
        const auto& shape = value.at("shape");
        if (!shape.is_array()) throw std::runtime_error("Invalid shape for " + filename);
        for (const auto& extent : shape) {
            const auto axis = positive(extent);
            if (axis > tensor.bytes / size) throw std::runtime_error("Shape exceeds byte extent for " + filename);
            tensor.shape.push_back(axis);
            size *= axis;
        }
        if (tensor.shape.empty() || tensor.shape.front() != kTpWorldSize || size != tensor.bytes)
            throw std::runtime_error("Invalid rank-major shape or byte extent for " + filename);
        verify_file(tensor.path, tensor.bytes);
        if (filepin_available && root == kWeightsRoot) {
            auto [carrier, added] = carriers.try_emplace(filename, tensor.path);
            if (added) {
                auto cached = filepin_weight(filename);
                if (!std::filesystem::is_regular_file(cached))
                    cached = std::filesystem::path(kFilepinRoot) / "dsv41-k7-1017-small" / filename;
                if (matches_filepin(tensor.path, cached, tensor.bytes)) carrier->second = std::move(cached);
            }
            if (carrier->second != tensor.path) ++filepin_tensor_count_;
            tensor.path = carrier->second;
        }
        tensors_.emplace(entry.key(), std::move(tensor));
    }

    constexpr uint64_t target = kTargetLayers * kTargetExperts;
    constexpr uint64_t draft_layers = kDraftLayers, draft_experts = kDraftExperts;
    constexpr uint64_t draft = draft_layers * draft_experts;
    verify_tensor(tensor("routed_w13"), {8, target, 5, 2, 2560, 64}, "uint8");
    verify_tensor(tensor("routed_w13_scale"), {8, target, 102400}, "float8_e8m0fnu");
    verify_tensor(tensor("routed_w2"), {8, target, 20, 320, 128}, "uint8");
    verify_tensor(tensor("routed_w2_scale"), {8, target, 51200}, "float8_e8m0fnu");
    verify_tensor(tensor("draft_routed_w13"), {8, draft, 5, 2, 2560, 64}, "uint8");
    verify_tensor(tensor("draft_routed_w13_scale"), {8, draft, 102400}, "float8_e8m0fnu");
    verify_tensor(tensor("draft_routed_w2"), {8, draft_layers, draft_experts, 20, 320, 128}, "uint8");
    verify_tensor(tensor("draft_routed_w2_scale"), {8, draft, 51200}, "float8_e8m0fnu");
    verify_tensor(tensor("lm_head_weight"), {8, kHiddenSize, draft::kVocabPerRank}, "bfloat16");
    if (tensor("draft_embedding_weight").path != tensor("target_embedding_weight").path ||
        tensor("markov_lm_head_weight").path != tensor("lm_head_weight").path)
        throw std::runtime_error("Unexpected placement for shared embedding and LM-head carriers");

    const auto e = load_manifest(engram_);
    if (e.at("checkpoint_index") != kCheckpointIndex || positive(e.at("rank_bytes")) != engram::kSlabBytes ||
        positive(e.at("total_bytes")) != kTpWorldSize * engram::kSlabBytes || !e.at("slabs").is_array() ||
        e.at("slabs").size() != kTpWorldSize)
        throw std::runtime_error("Expected the matching 1017 Device Engram slab manifest");
    const std::filesystem::path cached_engram(kCachedEngramRoot);
    const auto manifest = engram_ / "manifest.json";
    bool engram_ready = filepin_available && engram_ == kEngramRoot &&
        matches_filepin(manifest, cached_engram / "manifest.json", std::filesystem::file_size(manifest));
    // The manifest at kEngramRoot declares the matching 1017 layout. The
    // disk installation stores the actual payload in its prebound carriers.
    if (disk_weights_) engram_ = kDiskEngramRoot;
    for (uint32_t rank = 0; rank < kTpWorldSize; ++rank) {
        const auto name = "rank-" + std::to_string(rank) + ".slab";
        const std::filesystem::path declared = e.at("slabs").at(rank).get<std::string>();
        if (declared.filename() != name) throw std::runtime_error("Incorrect Engram rank order");
        verify_file(engram_path(rank), engram::kSlabBytes);
        engram_ready = engram_ready &&
            matches_filepin(engram_ / name, cached_engram / name, engram::kSlabBytes);
    }
    if (engram_ready) engram_ = cached_engram;
}

bool Weights::accepts_tensor_carrier(const std::string& name) const
{
    const auto parent = tensor(name).path.parent_path();
    return disk_weights_ ? parent == kDiskWeightsRoot : parent.parent_path() == kFilepinRoot;
}

bool Weights::accepts_engram_carrier(uint32_t rank) const
{
    return engram_path(rank).parent_path() == (disk_weights_ ? kDiskEngramRoot : kCachedEngramRoot);
}

WeightView Weights::rank_view(const std::string& name, uint32_t rank, uint64_t offset, size_t bytes) const
{
    if (rank >= kTpWorldSize) throw std::out_of_range("Invalid TP8 rank");
    const auto& entry = tensor(name);
    const auto stride = entry.bytes / kTpWorldSize;
    validate_range(stride, offset, bytes);
    const bool normalize_padding = disk_weights_ && (name == "shared_w2_scale" || name == "draft_shared_w2_scale");
    return WeightView(entry.path, entry.bytes, rank * stride + offset, bytes, normalize_padding);
}

std::filesystem::path Weights::engram_path(uint32_t rank) const
{
    if (rank >= kTpWorldSize) throw std::out_of_range("Invalid Engram rank");
    if (disk_weights_) return engram_ / ("engram-rank" + std::to_string(rank) + ".raw");
    return engram_ / ("rank-" + std::to_string(rank) + ".slab");
}

WeightView Weights::engram_view(uint32_t rank, uint64_t offset, size_t bytes) const
{
    return WeightView(engram_path(rank), engram::kSlabBytes, offset, bytes);
}
}  // namespace dsv41_k7::runtime
