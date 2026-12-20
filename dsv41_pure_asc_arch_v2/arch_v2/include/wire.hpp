#pragma once
#include <cstdint>

namespace decode::wire {
// Separate rings and tag words for Target, Source offers and Draft.
// The backend supplies monotone step IDs, never the 1-bit bank as a tag.
enum class Domain { target, source, draft };
struct Key {
    Domain domain;
    std::uint64_t step;
    unsigned hop;
    constexpr unsigned hops() const {
        return domain == Domain::target ? 80 : domain == Domain::draft ? 6 : 8;
    }
    constexpr bool valid() const { return hop < hops(); }
    constexpr unsigned slot() const { return unsigned(step & 1)*hops() + hop; }
    constexpr bool operator==(const Key &) const = default;
};

// Host specification of completion, NOT a device-side scan or a new inbox.
// Feed arrivals only after MTE2 -> V. Poison still drains the control path.
struct Arrivals {
    Key wanted;
    unsigned mask{};
    bool fault{};
    constexpr void consume(Key observed, unsigned rank, bool failed=false) {
        if (failed || !wanted.valid() || observed != wanted || rank >= 8 || (mask & (1u<<rank)))
            fault = true;
        else mask |= 1u<<rank;
    }
    constexpr bool complete() const { return !fault && mask == 0xff; }
};

// Each peer publishes Done only after its last read of the entire step.
// Reuse is checked once per bank, never on every hop.
struct Retire {
    Domain domain;
    std::uint64_t step;
    unsigned done{};
    bool fault{};
    constexpr void observe(Domain d, std::uint64_t epoch, unsigned rank) {
        if (d != domain || epoch != step || rank >= 8 || (done & (1u<<rank))) fault = true;
        else done |= 1u<<rank;
    }
    constexpr bool permits(Key next) const {
        return next.valid() && !fault && done == 0xff && next.domain == domain &&
               next.step >= 2 && next.step-2 == step;
    }
};
} // namespace decode::wire
