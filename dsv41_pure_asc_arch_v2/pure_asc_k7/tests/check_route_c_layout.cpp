// Copyright (c) PyPTO Contributors.
#include <array>
#include <cassert>
#include <iostream>
#include "target_route_c.hpp"

namespace c = dsv41_k7::runtime::route_c;

struct Interval {
    int begin;
    int end;
    constexpr bool disjoint(Interval other) const { return end <= other.begin || other.end <= begin; }
};

int main()
{
    constexpr std::array<Interval, 2> hc{{{48 * 1024, 108 * 1024}, {176 * 1024, 236 * 1024}}};
    constexpr Interval shared{c::SharedL1, c::SharedL1 + c::WeightPanels * c::SharedPanelBytes};
    for (const auto interval : hc) assert(interval.disjoint(shared));

    int shared_count = 0, gate_count = 0, early_shared_count = 0, early_gate_count = 0;
    for (int cluster = 0; cluster < dsv41_k7::kNumClusters; ++cluster) {
        const bool shared_owner = c::shared_owner(cluster);
        const bool gate_owner = c::gate_owner(cluster);
        assert(!(shared_owner && gate_owner));
        if (cluster < dsv41_k7::kTpWorldSize) assert(shared_owner);
        shared_count += shared_owner;
        gate_count += gate_owner;
        early_shared_count += shared_owner && cluster >= dsv41_k7::kTpWorldSize;
        early_gate_count += gate_owner && cluster >= dsv41_k7::kTpWorldSize;
    }
    assert(shared_count == 18 && gate_count == 12 && early_shared_count == 10 && early_gate_count == 12);
    std::cout << "{\"gate_l1\":[";
    for (int panel = 0; panel < c::WeightPanels; ++panel) {
        const Interval block{c::gate_l1(panel), c::gate_l1(panel) + c::GateWeightStep};
        assert(block.begin >= 64 * 1024 && block.end <= 512 * 1024);
        for (const auto interval : hc) assert(interval.disjoint(block));
        if (panel) {
            assert(c::gate_l1(panel - 1) + c::GateWeightStep <= block.begin);
            std::cout << ',';
        }
        std::cout << block.begin;
    }
    std::cout << "],\"shared_l1\":" << c::SharedL1
              << ",\"shared_after_credits\":8,\"early_shared\":" << early_shared_count
              << ",\"early_gate\":" << early_gate_count << "}\n";
}
