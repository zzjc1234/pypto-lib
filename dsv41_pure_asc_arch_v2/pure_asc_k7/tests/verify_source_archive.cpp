#include "source_index_archive.hpp"

#include <fstream>
#include <iostream>
#include <string>
#include <nlohmann/json.hpp>

using namespace dsv41_k7::runtime;

int main(int argc, char** argv)
{
    if (argc != 3) throw std::runtime_error("verify_source_archive MANIFEST CACHE_ROOT");
    std::ifstream config(argv[1]);
    const auto manifest = nlohmann::json::parse(config);
    const int h = manifest.at("history_capacity");
    const int anchor = manifest.at("position");
    const std::string root = argv[2];
    unsigned banks = 0, panels = 0, rolling = 0;
    for (const auto& rank : manifest.at("ranks")) {
        std::ifstream f(root + "/" + rank.at("file").get<std::string>(), std::ios::binary);
        const auto& idx = rank.at("components").at("idx");
        const auto& table = rank.at("components").at("pages");
        std::vector<uint8_t> native(idx.at("bytes").get<size_t>());
        std::vector<int32_t> pages(table.at("bytes").get<size_t>() / 4);
        f.seekg(idx.at("offset").get<std::streamoff>());
        if (!f.read(reinterpret_cast<char*>(native.data()), native.size())) throw std::runtime_error("index read");
        f.seekg(table.at("offset").get<std::streamoff>());
        if (!f.read(reinterpret_cast<char*>(pages.data()), pages.size() * 4)) throw std::runtime_error("page read");
        for (int bank = 0; bank < kSourceArchiveBanks; ++bank) {
            const int ratio = bank == 3 ? 1 : 2;
            const int rows = 128 / ratio;
            const auto* page = pages.data() + bank * (h / 64);
            const auto* input = native.data() + bank * (h + 16) * kSourceIndexRecord;
            std::vector<uint8_t> actual(source_archive_bytes(anchor, ratio));
            if (!pack_source_archive_bank(actual.data(), input, page, h, anchor, ratio))
                throw std::runtime_error("committed history not eligible");
            ++banks;
            if (anchor == kSourceRollingSeed && ratio == 1) {
                for (int owner = 0; owner < kSourceArchiveOwners; ++owner) {
                    const auto* stripe = actual.data() + kSourceArchiveBankBytes + owner * kSourceRollingStripe;
                    for (int offset = 0; offset + kSourceArchiveKeys <= kSourceRollingKeys; offset += 8) {
                        const int phase = offset % 16 / 8;
                        const auto* scales = stripe + 2 * kSourceRollingPayload + phase * kSourceRollingScales +
                                             (offset - phase * 8) * 4;
                        for (int key = 0; key < 128; ++key) {
                            const int striped = offset + key;
                            const int logical = (striped / 8 * 8 + owner) * 8 + striped % 8;
                            const int physical = page[logical / rows] * rows + logical % rows;
                            const auto* record = input + physical * 68;
                            if (std::memcmp(stripe + striped * 32, record, 32) ||
                                std::memcmp(stripe + kSourceRollingPayload + striped * 32, record + 32, 32))
                                throw std::runtime_error("rolling FP4 bytes");
                            for (int scale = 0; scale < 4; ++scale) {
                                const int byte = ((key / 16) * 16 + (key % 16) / 2 + (scale / 2) * 8) * 4
                                                 + (key % 2) * 2 + scale % 2;
                                if (scales[byte] != record[64 + scale])
                                    throw std::runtime_error("rolling scale bytes");
                            }
                        }
                        ++rolling;
                    }
                }
            }
            for (int owner = 0; owner < 8; ++owner) {
                for (int tile = 0; tile < 32; ++tile) {
                    if ((owner + tile * 64 + 120) * 8 + 7 >= anchor / ratio) break;
                    const auto* panel = actual.data() + (owner * 32 + tile) * 8704;
                    for (int key = 0; key < 128; ++key) {
                        const int logical = tile * 512 + owner * 8 + (key / 8) * 64 + key % 8;
                        const int physical = page[logical / rows] * rows + logical % rows;
                        const auto* row = input + physical * 68;
                        if (std::memcmp(panel + key * 32, row, 32) ||
                            std::memcmp(panel + 4096 + key * 32, row + 32, 32))
                            throw std::runtime_error("packed FP4 bytes");
                        for (int scale = 0; scale < 4; ++scale) {
                            const int group = key / 16;
                            const int lane = key % 16;
                            const int word = group * 16 + (lane / 2) + (scale / 2) * 8;
                            const int byte = word * 4 + (lane % 2) * 2 + scale % 2;
                            if (panel[8192 + byte] != row[64 + scale])
                                throw std::runtime_error("packed scale bytes");
                        }
                    }
                    ++panels;
                }
            }
        }
    }
    std::cout << "SOURCE_ARCHIVE_1017_CPU_PASS ranks=8 banks=" << banks << " panels=" << panels
              << " rolling=" << rolling << std::endl;
    return banks == 32 ? 0 : 1;
}
