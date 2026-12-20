#pragma once
#include <array>
#include <bit>
#include <cstdint>
#include <initializer_list>
#include <type_traits>

namespace flow {
using Mask = std::uint64_t;
constexpr Mask bit(unsigned n) { return Mask{1} << n; }
enum class Core { C, V, V0, V1 };  // V = same contract on both vector sides
enum class Pipe { MTE2, MTE1, M, FIX, V, MTE3, S };
struct At {
    Core core;
    Pipe pipe;          // publishing queue
    Pipe first = pipe;  // first access in a multi-queue body
    constexpr bool operator==(const At&) const = default;
    constexpr bool legal(Pipe p) const {
        return core==Core::C ? p!=Pipe::V && p!=Pipe::MTE3
                             : p!=Pipe::M && p!=Pipe::MTE1 && p!=Pipe::FIX;
    }
};
enum class Pool { L1, L0A, L0B, L0C, UB, bound }; // bound = existing external view
constexpr unsigned KiB = 1024;
constexpr unsigned capacity[] = {512*KiB,64*KiB,64*KiB,256*KiB,248*KiB};
struct Tile {
    Pool pool = Pool::bound;
    unsigned offset = 0, bytes = 0, generation = 0;
};
struct Ring {
    Pool pool;
    unsigned base, stride, depth;
    constexpr Tile operator[](unsigned turn) const {
        return {pool, base + turn % depth * stride, stride, turn / depth};
    }
};

enum class Reach { cluster, rank, peer };
enum class Kind { covered, ordered, event, pair, quorum, peer };
enum class Error { ok, capacity, producer, order, stale, alias, endpoint, ticket, orphan };
template<class P> struct Use {
    P port; Reach reach;
    constexpr Use(P p, Reach r = Reach::cluster) : port(p), reach(r) {}
};
template<class P> constexpr Use<P> defer_wait(P port, Reach r = Reach::cluster) {
    return {port, r}; // metadata only, never stalls an issuer
}
template<class P> struct Signal {
    P src, dst;
    At writer, reader;
    Kind kind;
    unsigned id; // meaningful only for event, pair, quorum
    bool reuse;
};

// A bounded issue window. The sequence of publish() calls witnesses acyclicity.
// Order in the source alone does not imply completion on another hardware queue.
template<class P, class Team, unsigned Limit=unsigned(P::count)> struct Program {
    static constexpr unsigned N = Limit;
    static_assert(N && N <= 64);
    struct Node {
        Team team; P port; At at; Tile out;
        Mask before{}, incoming{}, outgoing{}, readers{};
        bool retired{};
    };
    std::array<Node,N> nodes{};
    std::array<unsigned,N> pos{};
    std::array<Signal<P>,4*N> links{};
    std::array<std::array<unsigned,N>,N> index{};
    std::array<unsigned,5> top{};
    std::array<Ring,N> rings{};
    unsigned ring_count{};
    Mask seen{};
    unsigned size{}, edges{};
    Error error{};

    constexpr Ring ring(Pool pool, unsigned bytes, unsigned depth, unsigned align = 512) {
        if (ring_count < N && unsigned(pool) < top.size() && bytes && depth && std::has_single_bit(align) && align >= 32) {
            auto &head = top[unsigned(pool)];
            auto round = [=](std::uint64_t n) { return (n + align - 1) / align * align; };
            auto start = round(head), pitch = round(bytes);
            auto cap = capacity[unsigned(pool)];
            if (start < cap && pitch <= (cap-start)/depth) {
                head = unsigned(start + depth*pitch);
                return rings[ring_count++] = {pool,unsigned(start),unsigned(pitch),depth};
            }
        }
        error = Error::capacity;
        return {Pool::bound,0,0,1};
    }

    constexpr void publish(Team team, P key, At at, std::initializer_list<Use<P>> inputs, Tile out = {}) {
        if (error != Error::ok) return;
        if (unsigned(key) >= N || (seen & bit(unsigned(key)))) { error = Error::producer; return; }
        if (!at.legal(at.first) || !at.legal(at.pipe)) {
            error = Error::endpoint; return;
        }
        const auto i = size;
        pos[unsigned(key)] = i;
        auto &n = nodes[i] = {team,key,at,out};
        for (unsigned j=0; j<i; ++j)
            if (nodes[j].at.core == at.core && nodes[j].at.pipe == at.first)
                n.before |= nodes[j].before | bit(j);
        for (auto [p, reach] : inputs) {
            if (unsigned(p) >= N || !(seen & bit(unsigned(p)))) { error = Error::order; return; }
            auto j = pos[unsigned(p)];
            if (nodes[j].retired) { error = Error::stale; return; }
            if (n.incoming & bit(j)) { error = Error::alias; return; }
            connect(j, i, reach, false);
            if (error != Error::ok) return;
            nodes[j].readers |= bit(i);
        }
        if (out.pool != Pool::bound) rebind(i);
        seen |= bit(unsigned(key));
        ++size;
    }
    constexpr Error status() const {
        if (error != Error::ok) return error;
        if (size != N) return Error::producer;
        for (auto &n : nodes)
            if (n.out.pool != Pool::bound && !n.readers) return Error::orphan;
        return Error::ok;
    }
    constexpr Tile tile(P p) const { return nodes[pos[unsigned(p)]].out; }
    constexpr auto signal(unsigned i, unsigned j) const { return links[index[i][j]]; }
private:
    constexpr void rebind(unsigned i) {
        auto t = nodes[i].out;
        bool owned = false;
        for (unsigned s=0; s<ring_count; ++s) {
            auto r = rings[s];
            if (r.pool == t.pool && t.bytes == r.stride && t.offset >= r.base &&
                (t.offset-r.base)%r.stride == 0 && (t.offset-r.base)/r.stride < r.depth) owned = true;
        }
        if (!owned) { error = Error::alias; return; }
        for (unsigned j=0; j<i; ++j) {
            auto &old = nodes[j];
            auto a = old.out;
            if (old.retired || a.pool != t.pool || a.offset+a.bytes <= t.offset || t.offset+t.bytes <= a.offset) continue;
            if (a.offset != t.offset || a.bytes != t.bytes || (old.readers & bit(i))) { error = Error::alias; return; }
            if (t.generation != a.generation+1) { error = Error::stale; return; }
            if (!old.readers) { error = Error::orphan; return; }
            // One return per independent last reader. An existing direct RAW also orders reuse.
            for (Mask m=old.readers & ~nodes[i].incoming; m; m &= m-1) {
                connect(std::countr_zero(m), i, Reach::cluster, true);
                if (error != Error::ok) return;
            }
            old.retired = true;
            return;
        }
        if (t.generation) error = Error::stale;
    }

    constexpr bool precedes(unsigned a, unsigned b) const {
        return a == b || (nodes[b].before & bit(a));
    }
    // Crossing the rank boundary needs a second, independently numbered
    // rendezvous that has observed ALL previous returns before this producer.
    constexpr bool drained(unsigned r, unsigned i) const {
        for (unsigned e=0; e<edges; ++e) {
            auto &q = links[e];
            if (q.kind == Kind::quorum && precedes(r,pos[unsigned(q.src)]) &&
                precedes(pos[unsigned(q.dst)],i)) return true;
        }
        return false;
    }
    constexpr void connect(unsigned i, unsigned j, Reach reach, bool reuse) {
        auto &a=nodes[i], &b=nodes[j];
        At x{a.at.core,a.at.pipe}, y{b.at.core,b.at.first};
        Kind k;
        if (reuse && precedes(i,j) && x != y) k = Kind::covered; // existing path proves WAR
        else if (reach != Reach::cluster) {
            if (a.out.pool != Pool::bound || x.core != y.core ||
                (x.core != Core::V && x.core != Core::C) ||
                (reach == Reach::peer && (x.core != Core::V || x.pipe != Pipe::S))) {
                error = Error::endpoint; return;
            }
            k = reach == Reach::rank ? Kind::quorum : Kind::peer;
        } else if (x.core == y.core) k = x == y ? Kind::ordered : Kind::event;
        else if (x.core == Core::C || y.core == Core::C) k = Kind::pair;
        else { error = Error::endpoint; return; } // no V0 -> V1 mailbox

        // Conservative shared 0..10 for intra-block bases and rank tickets.
        // A base also owns its +16 side. Reserve 11..15 and pipe EVENT_ID7.
        unsigned id = 0;
        if (k != Kind::covered && k != Kind::ordered && k != Kind::peer) {
            unsigned limit = k == Kind::event ? 7 : 11;
            unsigned free = (1u<<limit)-1;
            for (unsigned l=0; l<edges; ++l) {
                auto &p=links[l];
                if (p.kind == Kind::covered || p.kind == Kind::ordered || p.kind == Kind::peer) continue;
                if ((k == Kind::event) != (p.kind == Kind::event)) continue;
                if (k == Kind::event && (p.writer.pipe != x.pipe || p.reader.pipe != y.pipe)) continue;
                auto r = pos[unsigned(p.dst)];
                if (precedes(r,i) && ((p.kind != Kind::quorum && k != Kind::quorum)
                                       || drained(r,i))) continue;
                free &= ~(1u<<p.id);
            }
            if (!free) { error = Error::ticket; return; }
            id = std::countr_zero(free);
        }
        if (edges == links.size()) { error = Error::capacity; return; }
        index[i][j] = edges;
        links[edges++] = {a.port,b.port,x,y,k,id,reuse};
        b.before |= bit(i) | a.before;
        b.incoming |= bit(i);
        a.outgoing |= bit(j);
    }
};

// Grant only declared data reads. A return credit alone never grants access.
template<const auto &G, auto Dst> struct Inputs {
    template<auto Src> static consteval Tile get() {
        static_assert(std::is_same_v<decltype(Src),decltype(Dst)>);
        static_assert(unsigned(Src) < G.N && unsigned(Dst) < G.N);
        static_assert(G.nodes[G.pos[unsigned(Src)]].readers & bit(G.pos[unsigned(Dst)]),
                      "undeclared input");
        return G.tile(Src);
    }
};

// For set/wait_intra_block the +16 is applied on the Cube side only.
// A symmetric pair expands to two commands on Cube and one on each Vector.
template<Core L, auto S, class Emit> constexpr void intra_ids(Emit emit) {
    static_assert(S.kind == Kind::pair && L != Core::V);
    constexpr Core side = S.writer.core == Core::C ? S.reader.core : S.writer.core;
    if constexpr (L != Core::C || side != Core::V1) emit.template operator()<S.id>();
    if constexpr (L == Core::C && side != Core::V0) emit.template operator()<S.id+16>();
}

// Only referenced instructions survive instantiation. No device graph walk.
template<Mask M, class F> [[gnu::always_inline]] constexpr void each(F f) {
    if constexpr (M) {
        f.template operator()<std::countr_zero(M)>();
        each<M & (M-1)>(f);
    }
}
template<const auto &G, Core Lane, class Driver, class Body>
[[gnu::always_inline]] constexpr void lower(Driver &io, Body body) {
    static_assert(G.status() == Error::ok, "invalid pipeline contract");
    static_assert(Lane != Core::V);
    each<(~Mask{} >> (64-G.N))>([&]<unsigned i>() {
        constexpr auto n = G.nodes[i];
        if constexpr (Lane == n.at.core || (n.at.core == Core::V && Lane != Core::C)) {
            each<n.incoming>([&]<unsigned j>() {
                constexpr auto s = G.signal(j,i);
                if constexpr (s.kind != Kind::covered) io.template finalize<Lane,s>();
            });
            body.template operator()<Lane,n.team,n.port,n.out>();
            each<n.outgoing>([&]<unsigned j>() {
                constexpr auto s = G.signal(i,j);
                if constexpr (s.kind != Kind::covered && s.kind != Kind::ordered) io.template publish<Lane,s>();
            });
        }
    });
}
} // namespace flow
