#pragma once
#include "flow.hpp"

namespace decode {
using namespace flow;
enum class Team { attn, moe, hc };
enum class Port {
    W2Bank, W2Read, W2Acc, Prime, W2Fix, Restore, FfnWire, History, H1Ready, H1Pull,
    Post, Squares, Rms, H1K, KReady, X, QaLoad, QaAcc, Raw, RawReady, Inverse, NewKV,
    EarlyKey, Head, Score, Probability, WindowPV, NewPV,
    Ids, SparseKey, SparsePV, Fold, Faces, Merged, OA, OAPanel, OB, ObReady,
    H0Ready, H0Pull, H0Post, H0Stats, H0Rms, Gate, X4, Plan, FirstWeight, W13Read, FirstW13, Activation, NextW2,
    IndexQ, Offers, SourceReady, count
};
enum class End {
    LastH1, Tap, LM, Accept, DraftIn, Att0, H00, M0, H10, Att1, H01, M1, H11,
    Att2, H02, M2, H12, DraftLM, Commit, count
};

constexpr At read{Core::C,Pipe::MTE1}, load{Core::C,Pipe::MTE2}, mma{Core::C,Pipe::M};
constexpr At fix{Core::C,Pipe::FIX}, cube{Core::C,Pipe::S}, vec{Core::V,Pipe::V};
constexpr At pull{Core::V,Pipe::MTE2}, store{Core::V,Pipe::MTE3}, control{Core::V,Pipe::S};
constexpr At from_l1{Core::C,Pipe::FIX,Pipe::MTE1}, from_gm{Core::C,Pipe::FIX,Pipe::MTE2};
constexpr At from_ub{Core::V,Pipe::MTE3,Pipe::V}, gather{Core::V,Pipe::MTE3,Pipe::MTE2};
constexpr auto all(auto p) { return defer_wait(p, Reach::rank); }
constexpr auto peer(auto p) { return defer_wait(p, Reach::peer); }

// Interior window, either new Source IDs or a retained selection. Each name denotes ONE tile or a completed group.
// A composite declares its first true reader and the pipe retiring the whole group.
template<bool Source> consteval auto layer_window() {
    using enum Port;
    using enum Team;
    Program<Port,Team,unsigned(Source ? count : IndexQ)> g;
    auto bank = g.ring(Pool::L1,64*KiB,1);
    auto q = g.ring(Pool::L1,16*KiB,1);
    auto key = g.ring(Pool::L1,32*KiB,2);
    auto prob = g.ring(Pool::L1,4*KiB,1);
    auto a = g.ring(Pool::L0A,32*KiB,1);
    auto b = g.ring(Pool::L0B,32*KiB,1);
    auto acc = g.ring(Pool::L0C,32*KiB,1);
    auto stripes = g.ring(Pool::UB,10*KiB,1);
    auto state = g.ring(Pool::UB,16*KiB,1);
    auto history = g.ring(Pool::UB,32*KiB,1);
    auto partial = g.ring(Pool::UB,16*KiB,3);

    // W2(i-1) forks into the old accumulator, Prime(i), and independent history.
    g.publish(moe, W2Bank, load, {}, bank[0]);
    g.publish(moe, W2Read, read, {W2Bank}, b[0]);
    g.publish(moe, W2Acc, mma, {W2Read}, acc[0]);
    g.publish(attn, Prime, load, {}, bank[1]);  // generated WAR from W2Read
    g.publish(attn, History, {Core::V1,Pipe::MTE2}, {}, history[0]);
    if constexpr (!Source) {
        g.publish(attn, Ids, {Core::V1,Pipe::S}, {}); // already committed and retained
        g.publish(attn, SparseKey, {Core::V1,Pipe::MTE3,Pipe::MTE2}, {Ids}, key[1]);
    }
    g.publish(moe, W2Fix, fix, {W2Acc}, partial[0]);
    g.publish(moe, Restore, vec, {W2Fix});
    g.publish(moe, FfnWire, store, {Restore});
    g.publish(attn, EarlyKey, {Core::V1,Pipe::MTE3,Pipe::V}, {History}, key[0]);
    g.publish(hc, H1Ready, control, {all(FfnWire)});
    g.publish(hc, H1Pull, pull, {peer(H1Ready)}, stripes[0]);
    g.publish(hc, Post, vec, {H1Pull}, state[0]);
    g.publish(hc, Squares, store, {Post});
    g.publish(hc, Rms, {Core::V,Pipe::V,Pipe::MTE2}, {Post,all(Squares)});
    g.publish(hc, H1K, store, {Rms});
    g.publish(hc, KReady, control, {all(H1K)});
    g.publish(attn, X, load, {KReady}, q[0]);
    g.publish(attn, QaLoad, read, {Prime,X}, a[0]);
    g.publish(attn, QaAcc, mma, {QaLoad}, acc[1]);
    g.publish(attn, Raw, fix, {QaAcc});
    g.publish(attn, RawReady, cube, {all(Raw)});
    g.publish(attn, Inverse, {Core::V0,Pipe::MTE3,Pipe::MTE2}, {RawReady});
    g.publish(attn, NewKV, gather, {RawReady});
    if constexpr (Source) g.publish(attn, IndexQ, from_gm, {Inverse});
    g.publish(attn, Head, from_gm, {Inverse});
    g.publish(attn, Score, from_l1, {Head,EarlyKey}, partial[1]);
    g.publish(attn, Probability, from_ub, {Score}, prob[0]);
    if constexpr (Source) g.publish(attn, Offers, gather, {IndexQ,H1K});
    g.publish(attn, WindowPV, from_l1, {Probability,EarlyKey}, partial[2]);
    g.publish(attn, NewPV, from_gm, {Head,NewKV}, partial[3]);
    if constexpr (Source) {
        // The first blocking S rendezvous must follow the independent Window issues.
        g.publish(attn, SourceReady, control, {all(Offers)});
        g.publish(attn, Ids, gather, {peer(SourceReady)});
        g.publish(attn, SparseKey, gather, {all(Ids)}, key[1]);
    }
    g.publish(attn, SparsePV, from_l1, {Head,SparseKey}, partial[4]);
    g.publish(attn, Fold, vec, {WindowPV,NewPV,SparsePV});
    g.publish(attn, Faces, store, {Fold});
    g.publish(attn, Merged, gather, {all(Faces)});
    g.publish(attn, OA, from_gm, {Merged});
    g.publish(attn, OAPanel, cube, {all(OA)});
    g.publish(attn, OB, from_gm, {OAPanel});
    g.publish(attn, ObReady, cube, {all(OB)});
    g.publish(hc, H0Ready, control, {ObReady});
    g.publish(hc, H0Pull, pull, {peer(H0Ready)}, stripes[1]);
    g.publish(hc, H0Post, vec, {H0Pull}, state[1]);
    g.publish(hc, H0Stats, store, {H0Post});
    g.publish(hc, H0Rms, {Core::V,Pipe::V,Pipe::MTE2}, {H0Post,all(H0Stats)});
    g.publish(hc, Gate, from_ub, {H0Rms});
    g.publish(moe, X4, from_ub, {H0Rms}, key[2]);  // requires BOTH uses of EarlyKey to retire
    g.publish(hc, Plan, control, {all(Gate)});
    g.publish(moe, FirstWeight, load, {Plan}, bank[2]);
    g.publish(moe, W13Read, read, {FirstWeight,X4}, b[1]);
    g.publish(moe, FirstW13, {Core::C,Pipe::FIX,Pipe::M}, {W13Read});
    g.publish(moe, Activation, from_ub, {FirstW13}, bank[3]);
    g.publish(moe, NextW2, read, {Activation});
    return g;
}

// Each H0/H1 adapter here owns a complete Draft hop (including visibility).
consteval auto tail_window() {
    using enum End;
    using enum Team;
    Program<End,Team> g;
    g.publish(hc, LastH1, store, {});
    g.publish(hc, Tap, store, {});  // retained views from L36..38
    g.publish(hc, LM, from_gm, {LastH1});
    g.publish(hc, Accept, control, {LM});
    g.publish(hc, DraftIn, gather, {Accept,Tap});
    auto draft = [&](End input, End attention, End h0, End experts, End h1) {
        g.publish(attn, attention, from_gm, {input});
        g.publish(hc, h0, gather, {attention});
        g.publish(moe, experts, gather, {h0});
        g.publish(hc, h1, gather, {experts});
    };
    draft(DraftIn, Att0, H00, M0, H10);
    draft(H10, Att1, H01, M1, H11);
    draft(H11, Att2, H02, M2, H12);
    g.publish(hc, DraftLM, from_gm, {H12});
    g.publish(hc, Commit, control, {DraftLM,Accept});
    return g;
}
inline constexpr auto layer = layer_window<true>();
inline constexpr auto plain = layer_window<false>();
inline constexpr auto tail = tail_window();

// Module bodies receive named ports and a compile-time view, no flag argument.
template<const auto &G, Core Side, class Backend, class A, class B, class C>
[[gnu::always_inline]] constexpr void run(Backend &hw, A &attn, B &moe, C &hc) {
    lower<G,Side>(hw,[&]<Core L, Team team, auto key, Tile dst>() {
        if constexpr (team == Team::attn) attn.template issue<L,key,dst>(Inputs<G,key>{});
        if constexpr (team == Team::moe)  moe.template issue<L,key,dst>(Inputs<G,key>{});
        if constexpr (team == Team::hc)   hc.template issue<L,key,dst>(Inputs<G,key>{});
    });
}
} // namespace decode
