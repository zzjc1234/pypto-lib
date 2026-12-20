// Copyright (c) PyPTO Contributors.
#pragma once

#include <dsv41_k7/indexer_if.hpp>
#include <dsv41_k7/prof_trace.hpp>
#include "../mla/kv_run_plan.hpp"
#include "index_score_radix.hpp"
#include "indexer_remap.hpp"

namespace track3::indexer {
using namespace dsv41_k7;
using dsv41_k7::indexer::Packet;
using namespace score_core;

constexpr int QueryHalf = 4 * dsv41_k7::indexer::kIndexHeads;
constexpr int PanelKeys = 256;
constexpr int KeySlots = 4;
constexpr int KeySlotBytes = 65536;
constexpr int DotBytes = QueryHalf * PanelKeys * sizeof(float);
constexpr int BitsOffset = 247808;
constexpr int ValidOffset = 248832;
static_assert(65536 + KeySlots * KeySlotBytes < kAicL1Bytes);
static_assert(QueryHalf * 2 * PanelKeys * sizeof(float) == 256 * 1024);
static_assert(score::Page8HistBase + 4 * 512 <= BitsOffset);

template <typename T>
__aicore__ inline __gm__ T* ptr(uint64_t address) {
    return reinterpret_cast<__gm__ T*>(address);
}

__aicore__ inline int valid_keys(const __gm__ Packet& p, int query_row) {
    return (p.anchor + query_row + 1) >> (p.ratio == 2 ? 1 : 0);
}

__aicore__ inline int score_page(const __gm__ Packet& p, int logical, int visible) {
    if (logical >= visible) return -1;
    const auto page = static_cast<int32_t>(
        __builtin_cce_ld_dev(ptr<uint32_t>(p.score_table) + attention_page(logical, p.score_page_rows), 0));
    return page >= 0 && static_cast<uint32_t>(page) < p.score_pages ? page : -1;
}

__aicore__ inline void join() {
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    SYNCALL<SyncCoreType::Mix>();
}

#if defined(__DAV_CUBE__)
template <int PageRows>
__aicore__ inline bool load_key_panel(const __gm__ Packet& p, int logical, int slot, int count) {
    using Payload = Tile<TileType::Mat, F4, 128, PanelKeys, BLayout::RowMajor, 128, PageRows, SLayout::ColMajor>;
    using Scales = Tile<TileType::Mat, S, 4, PageRows, BLayout::ColMajor, 4, PageRows, SLayout::ColMajor, 32>;
    const int base = 65536 + slot * KeySlotBytes;
    bool any = false;
    for (int part = 0; part < PanelKeys / PageRows; ++part) {
        const int page = score_page(p, logical + part * PageRows, count);
        if (page < 0) continue;  // Every score lane masks unavailable columns.
        any = true;
        Payload key;
        Scales scales;
        TASSIGN(key, base + part * PageRows * 32);
        TASSIGN(scales, base + 16384 + 4096 + part * PageRows * 4);
        GM<F4, 128, PageRows, 128, PageRows, Layout::DN> key_gm(
            ptr<F4>(p.key_payload) + int64_t(page) * PageRows * 64);
        GM<S, 4, PageRows, 4, PageRows, Layout::MX_B_DN> scale_gm(
            ptr<S>(p.key_scale) + int64_t(page) * PageRows * 4);
        TLOAD(key, key_gm);
        TLOAD(scales, scale_gm);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot + 2));
    return any;
}

template <int PageRows>
__aicore__ inline void score_cube(const __gm__ Packet& p, int first, int last, int visible) {
    using Query = Tile<TileType::Mat, F4, 256, 128, BLayout::ColMajor, 256, 128, SLayout::RowMajor>;
    using QScale = Tile<TileType::Mat, S, 256, 4, BLayout::RowMajor, 256, 4, SLayout::RowMajor, 32>;
    using A = TileLeft<F4, QueryHalf, 128>;
    using SA = TileLeftScale<S, QueryHalf, 4>;
    using Key = Tile<TileType::Mat, F4, 128, PanelKeys, BLayout::RowMajor, 128, PanelKeys, SLayout::ColMajor>;
    using KS = Tile<TileType::Mat, S, 4, PanelKeys, BLayout::ColMajor, 4, PanelKeys, SLayout::ColMajor, 32>;
    using B = TileRight<F4, 128, PanelKeys>;
    using SB = TileRightScale<S, 4, PanelKeys>;
    using Dot = TileAcc<float, QueryHalf, PanelKeys>;
    using Receipt = Tile<TileType::Vec, bfloat16_t, QueryHalf, PanelKeys>;

    Query query;
    QScale scales;
    TASSIGN(query, 0);
    TASSIGN(scales, 83200 - 32768);
    GM<F4, 256, 128, 256, 128> qg(ptr<F4>(p.query_payload));
    GM<S, 256, 4, 256, 4, Layout::MX_A_ND> sg(ptr<S>(p.query_scale));
    TLOAD(query, qg);
    TLOAD(scales, sg);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    A a0, a1;
    SA s0, s1;
    TASSIGN(a0, 0);
    TASSIGN(a1, 16384);
    TASSIGN(s0, GetScaleAddr(a0.data()));
    TASSIGN(s1, GetScaleAddr(a1.data()));
    TEXTRACT(a0, query, 0, 0);
    TEXTRACT(a1, query, QueryHalf, 0);
    TEXTRACT(s0, scales, 0, 0);
    TEXTRACT(s1, scales, QueryHalf, 0);

    bool valid[KeySlots]{};
    const int panels = last - first;
    for (int slot = 0; slot < KeySlots && slot < panels; ++slot) {
        valid[slot] = load_key_panel<PageRows>(p, (first + slot) * PanelKeys, slot, visible);
    }
    int emitted = 0;
    for (int item = 0; item < panels; ++item) {
        const int slot = item % KeySlots;
        const auto ready = static_cast<event_t>(slot + 2);
        const int bank = emitted & 1;
        const auto right_free = static_cast<event_t>(bank + 2);
        wait_flag(PIPE_MTE2, PIPE_MTE1, ready);
        if (valid[slot]) {
            const int base = 65536 + slot * KeySlotBytes;
            Key key;
            KS ks;
            B right;
            SB scale;
            Dot d0, d1;
            TASSIGN(key, base);
            TASSIGN(ks, base + 20480);
            TASSIGN(right, bank * 16384);
            TASSIGN(scale, GetScaleAddr(right.data()));
            TASSIGN(d0, 0);
            TASSIGN(d1, DotBytes);
            if (emitted >= 2) wait_flag(PIPE_M, PIPE_MTE1, right_free);
            TMOV(right, key);
            TMOV(scale, ks);
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            if (emitted > 0) wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
            TMATMUL_MX(d0, a0, s0, right, scale);
            set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
            if (emitted > 0) wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
            TMATMUL_MX(d1, a1, s1, right, scale);
            set_flag(PIPE_M, PIPE_MTE1, right_free);
            set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);

            Receipt receive;
            TASSIGN(receive, bank * score::Page8DotBytes);
            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
            if (emitted >= 2) wait_intra_block(PIPE_FIX, bank * 2 + 1);
            TMOV<Receipt, Dot, AccToVecMode::SingleModeVec0>(receive, d0);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
            set_intra_block(PIPE_FIX, bank * 2);
            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
            if (emitted >= 2) wait_intra_block(PIPE_FIX, bank * 2 + 17);
            TMOV<Receipt, Dot, AccToVecMode::SingleModeVec1>(receive, d1);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
            set_intra_block(PIPE_FIX, bank * 2 + 16);
            ++emitted;
        }
        if (item + KeySlots < panels) {
            set_flag(PIPE_MTE1, PIPE_MTE2, ready);
            wait_flag(PIPE_MTE1, PIPE_MTE2, ready);
            valid[slot] = load_key_panel<PageRows>(p, (first + item + KeySlots) * PanelKeys, slot, visible);
        }
    }
    for (int slot = 0; slot < 2 && slot < emitted; ++slot) {
        wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(slot + 2));
        wait_intra_block(PIPE_FIX, slot * 2 + 1);
        wait_intra_block(PIPE_FIX, slot * 2 + 17);
    }
    if (emitted != 0) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    }
}
#endif

#if defined(__DAV_VEC__)
__aicore__ inline void score_vector(const __gm__ Packet& p, int cluster, int lane, int first, int last,
                                    int visible) {
    constexpr int WeightBase = 249856 + 8 * 32 * sizeof(float);
    static_assert(WeightBase + 8 * 32 * sizeof(bfloat16_t) <= kAivUbUsableBytes);
    prepare_weights<8>(ptr<bfloat16_t>(p.query_weights), 8);
    int emitted = 0;
    for (int panel = first; panel < last; ++panel) {
        const int logical = panel * PanelKeys;
        const int bank = emitted & 1;
        int page[4];
        bool any = false;
        for (int part = 0; part < 4; ++part) {
            page[part] = score_page(p, logical + part * 64, visible);
            any = any || page[part] >= 0;
        }
        if (any) wait_intra_block(PIPE_V, bank * 2);
        Vec<int32_t, 1, 256> raw_valid;
        Vec<uint16_t, 1, 256> valid;
        TASSIGN(raw_valid, BitsOffset);
        TASSIGN(valid, ValidOffset);
        score::compact_validity(reinterpret_cast<__ubuf__ uint32_t*>(raw_valid.data()),
                                page[0], page[1], page[2], page[3]);
        pipe_barrier(PIPE_ALL);
        TCVT(valid, raw_valid, RoundMode::CAST_NONE);
        const int span0 = minimum(128, visible > logical ? visible - logical : 0);
        const int span1 = minimum(128, visible > logical + 128 ? visible - logical - 128 : 0);
        for (int row = 0; row < 4; ++row) {
            const int count = valid_keys(p, 4 * lane + row);
            const int low = minimum(128, count > logical ? count - logical : 0);
            const int high = minimum(128, count > logical + 128 ? count - logical - 128 : 0);
            score::score_cache_page8(score::ub<bfloat16_t>(bank * score::Page8DotBytes),
                score::ub<bfloat16_t>(WeightBase + lane * 4 * 64),
                score::ub<uint16_t>(score::Page8CacheBase), score::ub<uint16_t>(score::Page8HistBase),
                (panel - first) * PanelKeys, span0, span1, row, low, high, any,
                score::ub<uint16_t>(ValidOffset), true);
        }
        if (any) {
            set_intra_block(PIPE_V, bank * 2 + 1);
            ++emitted;
        }
    }
    const int count = minimum((last - first) * PanelKeys, visible - first * PanelKeys);
    score::local_topk(ptr<uint16_t>(p.candidate_keys), ptr<uint32_t>(p.candidate_ids),
                      lane, first * PanelKeys, count, cluster);
}

struct PageCache {
    const __gm__ uint32_t* table;
    uint32_t last = UINT32_MAX;
    int32_t block = -1;

    __aicore__ inline int32_t fetch(uint32_t page) {
        if (page != last) {
            block = static_cast<int32_t>(__builtin_cce_ld_dev(
                const_cast<__gm__ uint32_t*>(table + page), 0));
            last = page;
        }
        return block;
    }
};

struct CachedPages {
    PageCache& cache;
    __aicore__ inline int32_t operator()(uint32_t page) const { return cache.fetch(page); }
};

using PublishedPlanTile = Vec<int32_t, 1, 384>;
using CompressedIdTile = Vec<int32_t, 1, 32>;
using WindowIdTile = Vec<int32_t, 1, 16>;

struct UbKvWriter {
    PublishedPlanTile& plan;
    int chunk;

    __aicore__ inline void operator()(int run, int source, int step, int destination, int rows) const {
        const int word = (chunk * mla::KvRunLimit + run) * 4;
        plan.SetValue(word, source);
        plan.SetValue(word + 1, step);
        plan.SetValue(word + 2, destination);
        plan.SetValue(word + 3, rows);
    }
};

__aicore__ __attribute__((noinline)) inline void publish_kv_shard(const __gm__ Packet& p, int worker) {
    const int token = worker / 8;
    const int part = worker / 2 % 4;
    const int lane = worker % 2;
    const int base = token * 512 + part * 128 + lane * 32;
    const int window_base = token * 128 + part * 32 + lane * 16;
    CompressedIdTile low, high;
    WindowIdTile window;
    PublishedPlanTile plan;
    TASSIGN(low, 0);
    TASSIGN(high, 128);
    TASSIGN(window, 256);
    TASSIGN(plan, 512);

    GM<int32_t, 1, 32, 1, 32> lo(ptr<int32_t>(p.logical_top) + base);
    GM<int32_t, 1, 32, 1, 32> hi(ptr<int32_t>(p.logical_top) + base + 64);
    GM<int32_t, 1, 16, 1, 16> win(ptr<int32_t>(p.window_indices) + window_base);
    TLOAD(low, lo);
    TLOAD(high, hi);
    TLOAD(window, win);
    TEXPANDS(plan, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

    PageCache cache{ptr<uint32_t>(p.attention_table)};
    const AttentionGeometry geom{p.anchor, p.ratio, p.attention_page_rows,
                                 p.attention_table_entries, p.committed_attention_rows};
    int32_t ids[32];
    int bad = 0;
    for (int chunk = 0; chunk < 3; ++chunk) {
        const int rows = chunk == 2 ? 16 : 32;
        const int limit = chunk == 2 ? p.window_rows : p.attention_rows;
        if (chunk == 2) {
            for (int i = 0; i < rows; ++i) {
                const int32_t id = window.GetValue(i);
                ids[i] = id >= 0 && static_cast<uint32_t>(id) < p.window_rows ? id : -1;
            }
        } else {
            auto& tile = chunk == 0 ? low : high;
            for (int i = 0; i < rows; ++i) {
                ids[i] = resolve_attention_id(geom, tile.GetValue(i), token, CachedPages{cache});
                tile.SetValue(i, ids[i]);
            }
        }
        bad |= mla::emit_kv_runs(ids, rows, limit, UbKvWriter{plan, chunk}) < 0;
    }
    if (bad) {
        __builtin_cce_st_dev(2u, ptr<uint32_t>(p.faults) + 32 + worker, 0);
        return;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    GM<int32_t, 1, 32, 1, 32> lo_out(ptr<int32_t>(p.physical_top) + base);
    GM<int32_t, 1, 32, 1, 32> hi_out(ptr<int32_t>(p.physical_top) + base + 64);
    GM<int32_t, 1, 384, 1, 384> plan_out(ptr<int32_t>(p.run_plan) + worker * 384);
    TSTORE(lo_out, low);
    TSTORE(hi_out, high);
    TSTORE(plan_out, plan);
}

#endif
}

namespace dsv41_k7::indexer {
__aicore__ void run_indexer_s8_b1(const __gm__ Packet& p, int cluster, int role) {
    using namespace track3::indexer;
    if (p.version != kB1IndexerVersion ||
        !((p.ratio == 2 && p.score_page_rows == kC2APageRows) ||
          (p.ratio == 1 && p.score_page_rows == kC1APageRows)) || p.anchor + kStepRows < p.anchor ||
        p.anchor + kStepRows > kMaxContext || p.anchor < 4 ||
        p.score_pages == 0 || p.attention_page_rows == 0 || p.window_rows == 0 ||
        p.attention_rows < kStepRows || p.committed_attention_rows > p.attention_rows - kStepRows ||
        !p.query_payload || !p.query_scale || !p.query_weights || !p.key_payload || !p.key_scale ||
        !p.score_table || !p.attention_table || !p.window_indices || !p.candidate_keys ||
        !p.candidate_ids || !p.logical_top || !p.physical_top || !p.run_plan || !p.faults) {
        if (p.faults && cluster == 0 && role == 0) __builtin_cce_st_dev(1u, ptr<uint32_t>(p.faults), 0);
        return;
    }
    const int visible = valid_keys(p, kStepRows - 1);
    if (p.score_table_entries < static_cast<uint32_t>((visible + p.score_page_rows - 1) / p.score_page_rows)) {
        if (p.faults && cluster == 0 && role == 0) __builtin_cce_st_dev(3u, ptr<uint32_t>(p.faults), 0);
        return;
    }
    const int panels = (visible + PanelKeys - 1) / PanelKeys;
    const int owners = minimum(panels, kNumClusters);
    set_atomic_none();
#if DSV41_PROFILE_MODE == 1
    CoreTracer trace;
    trace.init(p.trace, p.trace_capacity, role == 0 ? cluster : 32 + 2 * cluster + role - 1);
    const auto start = DSV41_PROF_BEGIN(trace);
#if defined(TRACK4_INDEXER_PHASE_TRACE)
    trace.idx = 1; // Keep slot zero for the complete span.
    auto phase = start;
#define TRACK4_INDEXER_MARK(stage) do { trace.end(phase, stage, p.layer); phase = trace.begin(); } while (0)
#endif
#endif
#ifndef TRACK4_INDEXER_MARK
#define TRACK4_INDEXER_MARK(stage) ((void)0)
#endif
    if (cluster < owners) {
        const int first = panels * cluster / owners;
        const int last = panels * (cluster + 1) / owners;
#ifdef __DAV_CUBE__
        set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
        if (p.score_page_rows == kC2APageRows) score_cube<kC2APageRows>(p, first, last, visible);
        else score_cube<kC1APageRows>(p, first, last, visible);
#else
        set_mask_norm();
        set_vector_mask(-1, -1);
        score_vector(p, cluster, role - 1, first, last, visible);
#endif
    }
    TRACK4_INDEXER_MARK(21); // Score and local Top512.
    join();
    TRACK4_INDEXER_MARK(22); // Local candidate rendezvous.
#if defined(__DAV_VEC__)
    const int worker = cluster * 2 + role - 1;
    if (worker < kStepRows) {
        score::merge_b1(ptr<uint16_t>(p.candidate_keys), ptr<uint32_t>(p.candidate_ids),
                        ptr<uint32_t>(p.logical_top), worker, owners);
    }
#endif
    TRACK4_INDEXER_MARK(23); // Global Top512.
    join();
    TRACK4_INDEXER_MARK(24); // Make logical IDs visible to 64 publishers.
#if defined(__DAV_VEC__)
    publish_kv_shard(p, worker);
#endif
    TRACK4_INDEXER_MARK(25); // Physical IDs and run plan publication.
    join();
    TRACK4_INDEXER_MARK(26); // Retire all GM publications.
#undef TRACK4_INDEXER_MARK
#if DSV41_PROFILE_MODE == 1
    trace.idx = 0;
    DSV41_PROF_END(trace, start, kStageSourceIdx, p.layer);
#endif
}
}
