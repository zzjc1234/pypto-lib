#include "dsv41_k7/source_peer_layout.hpp"

#include <array>
#include <cassert>
#include <iostream>

using namespace dsv41_k7::source_peer_layout;

int main()
{
    // Nonuniform addresses model separately imported windows on each rank.
    std::array<std::array<uint64_t, kWorld>, kWorld> view{};
    for (unsigned reader = 0; reader < kWorld; ++reader) {
        for (unsigned peer = 0; peer < kWorld; ++peer) {
            view[reader][peer] = UINT64_C(0x120000000000) + (reader * UINT64_C(0x722300000)) +
                                 (peer * UINT64_C(0x11c00000));
        }
    }
    constexpr unsigned words = kPhaseCount * kWorld * kWordsPerRank;
    unsigned checked = 0, old_wrong = 0;
    for (unsigned step = 0; step < 16; ++step) {
        for (unsigned phase = 0; phase < kPhaseCount; ++phase) {
            const uint32_t epoch = step * kPhaseCount + phase + 1;
            const unsigned ready = ready_word(phase, epoch);
            assert(ready < words && failure_word(phase, epoch) + 1 == ready);
            assert(ready / (kWorld * kWordsPerRank) == phase);
            assert(ready % kWordsPerRank > 16);
            assert(ready != ready_word(phase, epoch + kPhaseCount));
            assert(ready == ready_word(phase, epoch + 2 * kPhaseCount));
            for (unsigned reader = 0; reader < kWorld; ++reader) {
                for (unsigned hop = 1; hop < kWorld; ++hop) {
                    const unsigned peer = reader ^ hop;
                    assert(peer != reader);
                    const uint64_t local_symbol = view[reader][reader] + ready * 4;
                    const uint64_t read = local_symbol + view[reader][peer] - view[reader][reader];
                    const uint64_t publisher_symbol = view[peer][peer] + ready * 4;
                    assert(read - view[reader][peer] == publisher_symbol - view[peer][peer]);
                    const unsigned old_reader_word = (phase * kWorld + reader) * kWordsPerRank + 31;
                    const unsigned old_publish_word = (phase * kWorld + peer) * kWordsPerRank + 31;
                    old_wrong += old_reader_word != old_publish_word;
                    ++checked;
                }
            }
        }
    }
    assert(old_wrong == checked && checked == 7168);
    std::cout << "SOURCE_PEER_LAYOUT_PASS observers=" << checked << " old_mismatches=" << old_wrong
              << " banks=2 epochs=16 phases=8\n";
}
