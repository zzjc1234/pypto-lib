#include "include/decode.hpp"
#include "include/wire.hpp"
#include <cstdio>
#include <type_traits>

namespace {
using namespace decode;

// Exercise the same lowering as a device policy. Keep all bookkeeping on the host.
template<const auto &G> struct Ledger {
    std::array<unsigned,G.N> bodies{};
    std::array<Mask,G.edges> sent{}, taken{};
    bool ok{true};

    constexpr void record(Mask &word, unsigned n) {
        if (word & bit(n)) ok=false;
        word |= bit(n);
    }
    template<Core L, auto S> constexpr void note(auto &side) {
        auto &m=side[G.index[G.pos[unsigned(S.src)]][G.pos[unsigned(S.dst)]]];
        if constexpr (S.kind == Kind::pair) {
            intra_ids<L,S>([&]<unsigned id>() { record(m,id+(L==Core::V1 ? 16 : 0)); });
        } else record(m,unsigned(L));
    }
    template<Core L, auto S> constexpr void publish() { note<L,S>(sent); }
    template<Core L, auto S> constexpr void finalize() { note<L,S>(taken); }

    template<Team Owner> struct Module {
        Ledger &ledger;
        template<Core L, auto P, Tile T> constexpr void issue(auto inputs) {
            if constexpr (std::is_same_v<decltype(P),Port>) {
                if constexpr (P == Port::QaLoad)
                    static_assert(inputs.template get<Port::Prime>().pool == Pool::L1);
            }
            constexpr auto i = G.pos[unsigned(P)];
            static_assert(G.nodes[i].team == Owner && G.tile(P).offset == T.offset);
            if (ledger.bodies[i] & bit(unsigned(L))) ledger.ok=false;
            ledger.bodies[i] |= bit(unsigned(L));
        }
    };
    constexpr bool balanced() {
        Module<Team::attn> a{*this};
        Module<Team::moe> m{*this};
        Module<Team::hc> h{*this};
        run<G,Core::C>(*this,a,m,h);
        run<G,Core::V0>(*this,a,m,h);
        run<G,Core::V1>(*this,a,m,h);
        for (unsigned i=0;i<G.N;++i) {
            auto c=G.nodes[i].at.core;
            auto expected=c==Core::V ? bit(unsigned(Core::V0))|bit(unsigned(Core::V1)) : bit(unsigned(c));
            if (bodies[i] != expected) return false;
        }
        for (unsigned e=0;e<G.edges;++e) {
            auto k=G.links[e].kind;
            if ((taken[e]!=0) != (k!=Kind::covered)) return false;
            if (k==Kind::ordered ? sent[e]!=0 : sent[e]!=taken[e]) return false;
        }
        return ok;
    }
};
static_assert(plain.status()==Error::ok && Ledger<plain>{}.balanced());
static_assert(layer.status()==Error::ok && tail.status()==Error::ok);
static_assert(Ledger<layer>{}.balanced() && Ledger<tail>{}.balanced());

constexpr bool requires_return(Port reader, Port reuse) {
    auto i=layer.pos[unsigned(reader)], j=layer.pos[unsigned(reuse)];
    return (layer.nodes[j].incoming & bit(i)) && layer.signal(i,j).reuse;
}
static_assert(requires_return(Port::W2Read,Port::Prime));
static_assert(requires_return(Port::Score,Port::X4) && requires_return(Port::WindowPV,Port::X4));
constexpr bool depends(Port p, Port ancestor) {
    return layer.nodes[layer.pos[unsigned(p)]].before & bit(layer.pos[unsigned(ancestor)]);
}
static_assert(layer.signal(layer.pos[unsigned(Port::EarlyKey)],layer.pos[unsigned(Port::Score)]).reader.pipe
              == Pipe::MTE1);
static_assert(!depends(Port::Prime,Port::W2Acc) && !depends(Port::Prime,Port::H1Pull));
static_assert(!depends(Port::Inverse,Port::EarlyKey));
static_assert(layer.pos[unsigned(Port::Probability)] < layer.pos[unsigned(Port::SourceReady)]);
static_assert(!depends(Port::WindowPV,Port::Ids) && depends(Port::SparsePV,Port::Ids));
static_assert(!depends(Port::X4,Port::Plan) && depends(Port::FirstW13,Port::Plan));

// Two unordered readers, forced rollover, then deliberately broken contracts.
enum class Test { write, left, right, again, exit, count };
constexpr auto example(Error fault=Error::ok) {
    using enum Test;
    Program<Test,Team> g;
    constexpr auto a=Team::attn;
    auto r=g.ring(Pool::UB,fault==Error::capacity ? 249*KiB : 1024,1);
    if (fault==Error::order) g.publish(a,left,vec,{write});
    g.publish(a,write,pull,{},r[0]);
    if (fault==Error::producer) g.publish(a,write,vec,{});
    if (fault==Error::orphan) {
        g.publish(a,again,pull,{},r[1]);
        return g;
    }
    if (fault==Error::endpoint) g.publish(a,left,vec,{all(write)});
    g.publish(a,left,vec,{write});
    g.publish(a,right,store,{write});
    auto next=r[1];
    if (fault==Error::alias) next.offset+=32;
    g.publish(a,again,pull,{},next);
    g.publish(a,exit,vec,{fault==Error::stale ? write : again});
    return g;
}
inline constexpr auto forked=example();
static_assert(forked.status()==Error::ok && Ledger<forked>{}.balanced());
static_assert(forked.signal(1,3).reuse && forked.signal(2,3).reuse &&
              forked.signal(1,3).kind==Kind::event && forked.signal(2,3).kind==Kind::event);
static_assert([]{
    for (auto e:{Error::capacity,Error::order,Error::producer,Error::endpoint,Error::alias,Error::stale,Error::orphan})
        if (example(e).status()!=e) return false;
    return true;
}());
static_assert([]{
    // Eight simultaneous sends on one pipe pair cannot use seven available IDs.
    enum class Load { count=9 };
    Program<Load,Team> g;
    g.publish(Team::attn,Load(0),pull,{});
    for (int i=1;i<9;++i) g.publish(Team::attn,Load(i),vec,{Load(0)});
    return g.status()==Error::ticket;
}());

constexpr bool wire_check() {
    using namespace wire;
    bool used[160]{};
    for (unsigned s=0;s<2;++s) for (unsigned h=0;h<80;++h) {
        auto i=Key{Domain::target,s,h}.slot();
        if (i>=160 || used[i]) return false;
        used[i]=true;
    }
    constexpr Key old{Domain::target,0,79}, next{Domain::target,2,79};
    Arrivals a{old};
    Retire done{old.domain,old.step};
    if (old.slot()!=next.slot() || Key{Domain::target,1,79}.slot()==old.slot()) return false;
    for (unsigned r=0;r<8;++r) {
        if (done.permits(next) || a.complete()) return false;
        a.consume(old,r^3);
        done.observe(old.domain,0,r);
    }
    if (!a.complete() || !done.permits(next) || done.permits({Domain::draft,2,1})) return false;
    Arrivals stale{old}, failed{old};
    stale.consume(next,0);
    failed.consume(old,7,true);
    a.consume(old,3);
    return a.fault && stale.fault && failed.fault && !a.complete();
}
static_assert(wire_check());
} // namespace

#ifdef ARCH_V2_EMIT
// Non-elidable writes reveal any dynamic dispatch or table walks in the host expansion.
namespace {
struct Sink {
    volatile unsigned *p;
    template<Core L, auto S> void publish() { *p=unsigned(S.kind)*256+S.id; }
    template<Core L, auto S> void finalize() { *p=unsigned(S.kind)*256+S.id+0x10000; }
    template<Core L, auto P, Tile T> void issue(auto) { *p=T.offset+unsigned(P); }
};
}
extern "C" void emit_c(volatile unsigned *p) { Sink h{p}; run<layer,Core::C>(h,h,h,h); }
extern "C" void emit_v0(volatile unsigned *p) { Sink h{p}; run<layer,Core::V0>(h,h,h,h); }
extern "C" void emit_v1(volatile unsigned *p) { Sink h{p}; run<layer,Core::V1>(h,h,h,h); }
#else
int main() {
    std::printf("PASS  Source %u nodes / %u edges   Plain %u / %u   Tail %u / %u   C,V0,V1 balanced\n",
                decode::layer.size,decode::layer.edges,decode::plain.size,decode::plain.edges,
                decode::tail.size,decode::tail.edges);
}
#endif
