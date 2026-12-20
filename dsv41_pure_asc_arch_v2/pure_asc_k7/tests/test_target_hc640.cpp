#include "runtime/target_hc640_v1.hpp"

#include <array>
#include <cassert>
#include <cstdio>

using namespace dsv41_k7;
using namespace dsv41_k7::runtime;

int main()
{
    std::array<bool, comm::kPullLanes> streaming{};
    std::array<int, 3> phase_roles{};
    for (int cluster = 0; cluster < kNumClusters; ++cluster) {
        for (int role = 1; role <= kAivPerCluster; ++role) {
            const auto lane = comm::hc_streaming_lane(cluster, role);
            assert(lane >= 0 && lane < comm::kPullLanes && !streaming[lane]);
            assert((lane < comm::kPushLanes) == (role == 2 && cluster < comm::kPushLanes));
            streaming[lane] = true;
            if (lane < comm::kPushLanes) ++phase_roles[0];
            else if (lane >= comm::kHcPostFirst && lane < comm::kHcSidecarFirst) ++phase_roles[1];
            else if (lane >= comm::kHcSidecarFirst) ++phase_roles[2];
        }
    }
    assert(phase_roles[0] == 15 && phase_roles[1] == 32 && phase_roles[2] == 16);
    for (int rank = 0; rank < kTpWorldSize; ++rank) {
        bool owner[2][kTpWorldSize]{};
        for (int part = 0; part < comm::kHcSidecarLanes; ++part) {
            const int peer = part < comm::kPushRemoteLanes ? rank ^ (part % (kTpWorldSize - 1) + 1) : rank;
            const int half = part < comm::kPushRemoteLanes ? part / (kTpWorldSize - 1) : part - comm::kPushRemoteLanes;
            assert(!owner[half][peer]);
            owner[half][peer] = true;
        }
        for (const auto &half : owner)
            for (bool assigned : half) assert(assigned);
    }
    constexpr size_t prefix = 8 * 1024 * 1024;
    constexpr size_t offset = 128 * 1024;
    std::array<uint64_t, kTpWorldSize> peers{};
    for (uint32_t rank = 0; rank < kTpWorldSize; ++rank) peers[rank] = (rank + 1ULL) << 28;
    uint64_t handoffs = 0;
    for (uint32_t rank = 0; rank < kTpWorldSize; ++rank) {
        const TargetHcLocal local{0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000,
                                       0x8000, 0x9000, 0xa000};
        for (uint32_t bank = 0; bank < 2; ++bank) {
            const auto p = bind_target_hc_direct(peers, rank, bank, offset, prefix, local);
            assert(p.rank == rank && p.metadata_layout == comm::HcMetadataLayout::kAssembledSplitGm);
            assert(p.hc.epoch_counters == 0);
            for (uint32_t peer = 0; peer < kTpWorldSize; ++peer) {
                const auto window = peers[peer] + offset + bank * sizeof(TargetHcWindow);
                assert(p.scatter.peer[peer].payload == window + offsetof(TargetHcWindow, scatter));
                assert(p.scatter.peer[peer].ready == window + offsetof(TargetHcWindow, ready));
                assert(p.scatter.peer[peer].retired == window + offsetof(TargetHcWindow, retired));
                assert(p.collapse.peer[peer].ready != p.scatter.peer[peer].ready);
                assert(p.collapse.peer[peer].retired != p.metadata.peer[peer].retired);
                assert(p.collapse.peer[peer].payload == window + offsetof(TargetHcWindow, collapse));
                assert(p.metadata.peer[peer].payload == window + offsetof(TargetHcWindow, metadata));
                assert(p.metadata.peer[peer].retired < window + sizeof(TargetHcWindow));
            }
            const auto assembled = p.metadata.peer[rank].payload;
            assert(p.next_parts == assembled + offsetof(comm::HcAssembledMeta, projection));
            assert(p.next_residual_squares == assembled + offsetof(comm::HcAssembledMeta, residual_squares));
            assert(p.next_collapse_squares == assembled + offsetof(comm::HcAssembledMeta, collapse_squares));
        }
        for (uint32_t restore = 0; restore < 2; ++restore) {
            std::array<uint32_t, 2> retired{}, completions{};
            for (uint32_t step = 0; step < 64; ++step) {
                const auto target = 1 + step * kTargetLayers;
                for (uint32_t layer = 0; layer < kTargetLayers; ++layer) {
                    for (bool ffn : {false, true}) {
                        const auto epoch = target_hc_epoch(target, layer, ffn);
                        assert(epoch.bank == static_cast<uint32_t>(ffn));
                        assert(epoch.previous == retired[epoch.bank]);
                        assert(epoch.current == target_hc_generation(target, layer, ffn));
                        assert(++completions[epoch.bank] == (epoch.current + 1) / 2);
                        retired[epoch.bank] = epoch.current;
                        ++handoffs;
                    }
                }
            }
        }
    }
    bool rejected = false;
    try { target_hc_epoch(2, 0, false); } catch (const std::invalid_argument &) { rejected = true; }
    assert(rejected);
    std::printf("HC640: %llu handoffs, 8 ranks, both banks, both restores and 64 streaming roles PASS\n",
                static_cast<unsigned long long>(handoffs));
}
