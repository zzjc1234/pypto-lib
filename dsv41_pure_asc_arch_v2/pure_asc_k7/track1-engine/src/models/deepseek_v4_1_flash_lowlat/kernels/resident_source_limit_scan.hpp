// Copyright (c) PyPTO Contributors.
#pragma once

// Included in dsv41::aux::source_scan.
constexpr int WideKeys = 2 * LongKeys;
// AIV1 can stage a key panel while the same cluster still consumes
// Window's L1 query/probabilities or runs the 512-wide index projection.
constexpr int WidePayloadL1 = 128 * 1024;
constexpr int ArchiveStride = 32;
constexpr int ArchivePanelBytes = WideKeys * 68;
constexpr int ArchiveReceiptFree = 8;
constexpr int WideDotBytes = Heads * WideKeys * sizeof(bfloat16_t);
// Committed panels bypass DataReady. Their FIX can reach either AIV
// during index or KV packing, so the score slots must be disjoint from prep UB.
constexpr int WideDotsUb = 224 * 1024;
static_assert(WideDotsUb + StagingLanes * WideDotBytes <= 248 * 1024);
// This is an AIV FFTS generation. The post-scan MIX drains all consumers
// before the peer offer publication uses the same flag ID.
constexpr int SourceLiveIndexReady = 8;
constexpr int RollingSeed = 16384;
constexpr int RollingKeys = RollingSeed / MaxRanks;
constexpr int RollingPayload = RollingKeys * 32;
constexpr int RollingScales = RollingKeys * 4;
constexpr int RollingStripe = 2 * (RollingPayload + RollingScales);
constexpr int RollingBase = MaxRanks * ArchiveStride * ArchivePanelBytes;

__aicore__ inline bool archive_aligned(int group)
{
    return group / MaxRanks % CoarseTileWords == 0;
}
__aicore__ inline int committed_panel(__gm__ uint8_t* archive, const LongScan& shape,
                                      int ratio, int tile, int end, __gm__ int32_t* plan,
                                      int archive_tokens)
{
    if (!archive || tile + 1 >= end || tile * CoarseTileWords + 15 >= shape.blocks) return -1;
    const int first = shape.rank_first + tile * CoarseTileWords * MaxRanks;
    const int last = first + 15 * MaxRanks;
    const int start_block = shape.planned ? plan[first] : first;
    const int last_block = shape.planned ? plan[last] : last;
    if (start_block < 0 || last_block - start_block != 15 * MaxRanks ||
        (last_block + 1) * Coarse * ratio > archive_tokens ||
        (last_block + 1) * Coarse > shape.length) return -1;
    if (!archive_aligned(start_block) && !(ratio == 1 && archive_tokens == RollingSeed)) return -1;
    return start_block;
}
static_assert(WidePayloadL1 + 2 * StagingLanes * ArchivePanelBytes <= 512 * 1024);

#ifdef __DAV_CUBE__
__aicore__ inline void load_committed_panel(__cbuf__ uint8_t* dst, __gm__ uint8_t* archive, int group)
{
    const int owner = group % MaxRanks;
    if (archive_aligned(group)) {
        const int slot = owner * ArchiveStride + group / (MaxRanks * CoarseTileWords);
        pto_copy_gm_to_cbuf_align_v2<uint8_t>(dst, archive + slot * ArchivePanelBytes,
                                            0, 1, ArchivePanelBytes, 0, 0, false, 0, 0, 0);
    } else {
        auto* stripe = archive + RollingBase + owner * RollingStripe;
        const int key = group / MaxRanks * Coarse;
        const int phase = (key / Coarse) & 1;
        const int offset = (key - phase * Coarse) * 4;
        pto_copy_gm_to_cbuf_align_v2<uint8_t>(dst, stripe + key * 32,
                                            0, 1, WideKeys * 32, 0, 0, false, 0, 0, 0);
        pto_copy_gm_to_cbuf_align_v2<uint8_t>(dst + WideKeys * 32, stripe + RollingPayload + key * 32,
                                            0, 1, WideKeys * 32, 0, 0, false, 0, 0, 0);
        pto_copy_gm_to_cbuf_align_v2<uint8_t>(dst + WideKeys * 64,
                                            stripe + 2 * RollingPayload + phase * RollingScales + offset,
                                            0, 1, WideKeys * 4, 0, 0, false, 0, 0, 0);
    }
}

__aicore__ __attribute__((noinline)) inline unsigned score_wide_cube(
    __gm__ int64_t* scan, LongScan shape, int begin, int mid, int end, __gm__ uint8_t* archive)
{
    const int row = shape.row;
    const int first = (mid - begin + 1) / 2;
    const int second = (end - mid + 1) / 2;
    const int ratio = scan[14];
    auto* plan = phase2_data<int32_t>(scan, 6) + row * (Pool + 16);
    const int archive_tokens = archive ? static_cast<int>(scan[21]) : 0;
    using Q = Tile<TileType::Mat, F4, Heads, Dim, BLayout::ColMajor, Heads, Dim, SLayout::RowMajor>;
    using QS = Tile<TileType::Mat, S, Heads, 4, BLayout::RowMajor, Heads, 4, SLayout::RowMajor, 32>;
    using K = Tile<TileType::Mat, F4, Dim, WideKeys, BLayout::RowMajor, Dim, WideKeys, SLayout::ColMajor>;
    using KS = Tile<TileType::Mat, S, 4, WideKeys, BLayout::ColMajor, 4, WideKeys, SLayout::ColMajor, 32>;
    using Dot = TileAcc<float, Heads, WideKeys>;
    using Out = Tile<TileType::Vec, bfloat16_t, Heads, WideKeys>;
    Q query;
    QS scales;
    TASSIGN(query, 0);
    TASSIGN(scales, 8192);
    GM<F4, Heads, Dim> data(phase2_data<F4>(scan, 0) + row * Heads * Dim / 2);
    GM<S, Heads, 4, Layout::MX_A_ND> qscale(phase2_data<S>(scan, 1) + row * Heads * 4);
    TLOAD(query, data);
    TLOAD(scales, qscale);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE1>();
    TileLeft<F4, Heads, Dim> left;
    TileLeftScale<S, Heads, 4> left_scale;
    TASSIGN(left, 0);
    TASSIGN(left_scale, GetScaleAddr(left.data()));
    TEXTRACT(left, query, 0, 0);
    TEXTRACT(left_scale, scales, 0, 0);
    const int panels = first + second;
    unsigned coverage = 0;
    for (int i = 0; i < panels; ++i) {
        const int bank = i & 1;
        const auto rhs_free = static_cast<event_t>(EVENT_ID2 + bank);
        const auto acc_free = static_cast<event_t>(EVENT_ID4 + bank);
        const auto acc_ready = static_cast<event_t>(EVENT_ID0 + bank);
        // The first lane has either the same number of panels or one more.
        // Interleaving lets its partner consume the first FIX receipt early.
        const bool lane = (i & 1) != 0;
        const int ordinal = i / 2;
        const int slot = ordinal % StagingLanes;
        const int l1 = slot + (lane ? StagingLanes : 0);
        const int flag = slot + (lane ? 16 : 0);
        const int tile = (lane ? mid : begin) + ordinal * 2;
        const int panel = committed_panel(archive, shape, ratio, tile, lane ? end : mid, plan, archive_tokens);
        K keys;
        KS codes;
        TileRight<F4, Dim, WideKeys> right;
        TileRightScale<S, 4, WideKeys> right_scale;
        Dot dot;
        Out receipt;
        TASSIGN(keys, WidePayloadL1 + l1 * ArchivePanelBytes);
        TASSIGN(codes, WidePayloadL1 + l1 * ArchivePanelBytes + WideKeys * 64);
        TASSIGN(right, bank * 16384);
        TASSIGN(right_scale, GetScaleAddr(right.data()));
        TASSIGN(dot, bank * Heads * WideKeys * sizeof(float));
        TASSIGN(receipt, WideDotsUb + slot * WideDotBytes);
        if (archive && ordinal >= StagingLanes)
            wait_intra_block(PIPE_MTE2, ArchiveReceiptFree + flag);
#if DSV41_PROFILE_MODE == 1
        // At most six 128-key panels per cluster within the long-scan range.
        coverage += panel < 0 ? 16u : archive_aligned(panel) ? 1u : 257u;
#endif
        if (panel >= 0) {
            auto* payload = reinterpret_cast<__cbuf__ uint8_t*>(WidePayloadL1 + l1 * ArchivePanelBytes);
            load_committed_panel(payload, archive, panel);
            PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE1>();
        } else {
            wait_intra_block(PIPE_MTE1, DataReady + flag);
        }
        if (i >= 2) wait_flag(PIPE_M, PIPE_MTE1, rhs_free);
        TMOV(right, keys);
        TMOV(right_scale, codes);
        PtoSetWaitFlag<PIPE_MTE1, PIPE_M>();
        if (i >= 2) wait_flag(PIPE_FIX, PIPE_M, acc_free);
        TMATMUL_MX<AccPhase::Final>(dot, left, left_scale, right, right_scale);
        if (i + 2 < panels) set_flag(PIPE_M, PIPE_MTE1, rhs_free);
        set_flag(PIPE_M, PIPE_FIX, acc_ready);
        wait_flag(PIPE_M, PIPE_FIX, acc_ready);
        if (lane) {
            TMOV<STPhase::Final, Out, Dot, AccToVecMode::SingleModeVec1,
                 ReluPreMode::NormalRelu>(receipt, dot);
        } else {
            TMOV<STPhase::Final, Out, Dot, AccToVecMode::SingleModeVec0,
                 ReluPreMode::NormalRelu>(receipt, dot);
        }
        set_intra_block(PIPE_FIX, ScoresReady + flag);
        if (i + 2 < panels) set_flag(PIPE_FIX, PIPE_M, acc_free);
    }
    return coverage;
}
#endif

#ifdef __DAV_VEC__
using WideDots = Tile<TileType::Vec, bfloat16_t, Heads, WideKeys>;
using WideScore = Tile<TileType::Vec, bfloat16_t, 1, WideKeys>;
constexpr int WideRawUb = StagingLanes * WideDotBytes;
constexpr int WideFactorUb = WideRawUb + 2 * StagingLanes * RawSlotBytes;
constexpr int WideSortUb = 64 * 1024;
constexpr int WideRunsUb = WideSortUb + SelectedUb;
constexpr int WideCoarseUb = WideRunsUb + ScoreBytes;
static_assert(WideFactorUb + Heads * 6 + WideKeys * 2 < WideSortUb);
static_assert(WideCoarseUb + LongPoolPrefix * sizeof(uint32_t) <= WideDotsUb);

__tf__ __aicore__ inline void weight_wide_panel(WideDots::TileDType __in__ dots,
                                                WeightTile::TileDType __in__ weights,
                                                WideScore::TileDType __out__ scores)
{
    auto* dot = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(dots);
    auto* factors = (__ubuf__ float*)__cce_get_tile_ptr(weights);
    auto* result = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(scores);
    __VEC_SCOPE__ {
        const MaskReg lanes = pset_b32(PAT_ALL);
        RegTensor<float> acc[2];
        RegTensor<bfloat16_t> rounded[2];
        vbr(acc[0], 0.0f);
        vbr(acc[1], 0.0f);
        for (uint16_t head = 0; head < Heads; ++head) {
            RegTensor<float> factor;
            vlds(factor, factors, head, BRC_B32);
            #pragma unroll
            for (uint16_t half = 0; half < 2; ++half) {
                RegTensor<bfloat16_t> raw;
                RegTensor<float> term;
                vlds(raw, dot, head * WideKeys + half * LongKeys, UNPK_B16);
                vcvt(term, raw, lanes, PART_EVEN);
                vmul(term, term, factor, lanes, MODE_ZEROING);
                vadd(acc[half], acc[half], term, lanes, MODE_ZEROING);
                vcvt(rounded[half], acc[half], lanes, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(acc[half], rounded[half], lanes, PART_EVEN);
            }
        }
        vsts(rounded[0], result, 0, PK_B32, lanes);
        vsts(rounded[1], result, LongKeys, PK_B32, lanes);
    }
}

__tf__ __aicore__ inline void committed_positions(LongBlocks::TileDType __out__ info, int first)
{
    auto* dst = reinterpret_cast<__ubuf__ int32_t*>(__cce_get_tile_ptr(info));
    __VEC_SCOPE__ {
        const MaskReg lanes = pset_b32(PAT_VL8);
        RegTensor<int32_t> ids, mask;
        vci(ids, 0, INC_ORDER);
        vmuls(ids, ids, MaxRanks * Coarse, lanes, MODE_ZEROING);
        vadds(ids, ids, first, lanes, MODE_ZEROING);
        vbr(mask, 255);
        vsts(ids, dst, 0, NORM_B32, lanes);
        vsts(mask, dst, CoarseTileWords, NORM_B32, lanes);
    }
}

__aicore__ inline void stage_wide_keys(const LongKeyPlan& keys, int tile, int end, int slot,
                                         const dsv41_k7::SourceWorkProbe& probe, __gm__ uint8_t* archive, int archive_tokens,
                                         bool& live_index_pending)
{
    auto work = probe.begin();
    const int base = WideRawUb + slot * 2 * RawSlotBytes;
    const int panel = committed_panel(archive, keys.shape, keys.ratio, tile, end, keys.plan, archive_tokens);
    if (panel >= 0) {
        const int first = panel * Coarse;
        LongBlocks low, high;
        TASSIGN(low, base + LongKeys * (RawStride + sizeof(uint32_t)));
        TASSIGN(high, base + RawSlotBytes + LongKeys * (RawStride + sizeof(uint32_t)));
        committed_positions(low.data(), first);
        committed_positions(high.data(), first + CoarseTileWords * MaxRanks * Coarse);
        probe.vector_done();
        probe.mark(work, dsv41_k7::kSrcCommittedPanel);
        return;
    }
    // Streaming producer layers scan the natural increasing stripe. Only
    // the first panel touching a provisional record needs the all-writer gate.
    if (live_index_pending) {
        const int last_tile = tile + 1 < end ? tile + 1 : tile;
        int last = (last_tile + 1) * CoarseTileWords - 1;
        if (last >= keys.shape.blocks) last = keys.shape.blocks - 1;
        const int logical = (keys.shape.rank_first + last * MaxRanks) * Coarse + Coarse - 1;
        if (logical >= keys.shape.anchor / keys.ratio && keys.shape.length > keys.shape.anchor / keys.ratio) {
            wait_flag_dev(PIPE_S, SourceLiveIndexReady);
            dsb(DSB_DDR);
            live_index_pending = false;
        }
    }
    keys.load(tile, base);
    keys.load(tile + 1, base + RawSlotBytes, tile + 1 < end);
    const auto event = static_cast<event_t>(slot);
    set_flag(PIPE_MTE2, PIPE_V, event);
    // The probe drains the existing MTE2->V wait before recording the load.
    wait_flag(PIPE_MTE2, PIPE_V, event);
    probe.vector_done();
    probe.mark(work, dsv41_k7::kSrcScanLoad);
    work = probe.begin();
    for (int half = 0; half < 2; ++half) {
        LongRaw raw;
        LongCodes codes;
        TASSIGN(raw, base + half * RawSlotBytes);
        TASSIGN(codes, base + half * RawSlotBytes + LongKeys * RawStride);
        gather_long_codes(codes.data(), raw.data());
    }
    set_flag(PIPE_V, PIPE_MTE3, event);
    wait_flag(PIPE_V, PIPE_MTE3, event);
    probe.vector_done();
    probe.mark(work, dsv41_k7::kSrcScanScale);
    work = probe.begin();
    const int l1 = slot + get_subblockid() * StagingLanes;
    auto* payload = reinterpret_cast<__cbuf__ uint8_t*>(WidePayloadL1 + l1 * ArchivePanelBytes);
    auto* scale = reinterpret_cast<__cbuf__ uint8_t*>(WidePayloadL1 + l1 * ArchivePanelBytes + WideKeys * 64);
    for (int half = 0; half < 2; ++half) {
        auto* raw = reinterpret_cast<__ubuf__ uint8_t*>(base + half * RawSlotBytes);
        const int offset = half * LongKeys * 32;
        copy_ubuf_to_cbuf(payload + offset, raw, 0, LongKeys, 1, RawStride / 32 - 1, 0);
        copy_ubuf_to_cbuf(payload + WideKeys * 32 + offset, raw + 32, 0, LongKeys, 1, RawStride / 32 - 1, 0);
        copy_ubuf_to_cbuf(scale + half * LongKeys * 4, raw + LongKeys * RawStride, 0, 1, LongKeys * 4 / 32, 0, 0);
    }
    set_intra_block(PIPE_MTE3, DataReady + slot);
    probe.stores_done();
    probe.mark(work, dsv41_k7::kSrcScanCBUF);
}

__aicore__ __attribute__((noinline)) inline void score_wide_vector(
    __gm__ int64_t* scan, LongScan shape, int begin, int end, __gm__ uint32_t* runs,
    __gm__ uint32_t* coarse, int split, int span, const dsv41_k7::SourceWorkProbe& probe, __gm__ uint8_t* archive,
    bool live_index_pending)
{
    if (begin >= end) {
        if (live_index_pending) wait_flag_dev(PIPE_S, SourceLiveIndexReady);
        return;
    }
    auto work = probe.begin();
    WeightTile factors;
    WordTile<CoarseTileWords> maxima;
    Tile<TileType::Vec, bfloat16_t, 1, Heads> rounded;
    WideScore score;
    TASSIGN(factors, WideFactorUb);
    TASSIGN(rounded, WideFactorUb + Heads * sizeof(float));
    constexpr int ScoreUb = WideFactorUb + Heads * (sizeof(float) + sizeof(bfloat16_t));
    TASSIGN(score, ScoreUb);
    GM<float, 1, Heads> src(phase2_data<float>(scan, 2) + shape.row * Heads);
    TLOAD(factors, src);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
    TCVT(rounded, factors, RoundMode::CAST_RINT);
    TCVT(factors, rounded, RoundMode::CAST_NONE);
    TMULS(factors, factors, 0.015625f);
    TCVT(rounded, factors, RoundMode::CAST_RINT);
    TCVT(factors, rounded, RoundMode::CAST_NONE);
    const LongKeyPlan keys{phase2_data<uint8_t>(scan, 3), phase2_data<int32_t>(scan, 4),
        phase2_data<int32_t>(scan, 6) + shape.row * (Pool + 16),
        static_cast<int>(scan[11]), static_cast<int>(scan[12]), static_cast<int>(scan[13]),
        static_cast<int>(scan[14]), shape};
    ScoreRecords ranked;
    TASSIGN(ranked, WideRunsUb);
    TEXPANDS(ranked, 0xffffffffu);
    {
        for (int i = 0; i < StagingLanes && begin + i * 2 < end; ++i) {
            for (int h = 0; h < 2; ++h) {
                LongRaw raw;
                TASSIGN(raw, WideRawUb + (2 * i + h) * RawSlotBytes);
                TEXPANDS(raw, static_cast<uint8_t>(0));
            }
        }
    }
    PtoSetWaitFlag<PIPE_V, PIPE_MTE2>();
    probe.vector_done();
    probe.mark(work, dsv41_k7::kSrcScanFactors);
    for (int i = 0; i < StagingLanes && begin + i * 2 < end; ++i)
        stage_wide_keys(keys, begin + i * 2, end, i, probe, archive, archive ? scan[21] : 0, live_index_pending);

    for (int tile = begin; tile < end; tile += 2) {
        const int slot = ((tile - begin) / 2) % StagingLanes;
        WideDots dots;
        TASSIGN(dots, WideDotsUb + slot * WideDotBytes);
        work = probe.begin();
        wait_intra_block(PIPE_V, ScoresReady + slot);
        probe.vector_done();
        probe.mark(work, dsv41_k7::kSrcWaitScore);
        work = probe.begin();
        weight_wide_panel(dots.data(), factors.data(), score.data());
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        probe.mark(work, dsv41_k7::kSrcScoreWeight);
        work = probe.begin();
        for (int half = 0; half < 2 && tile + half < end; ++half) {
            const int i = tile + half;
            const int raw = WideRawUb + (slot * 2 + half) * RawSlotBytes;
            LongBlocks blocks;
            ScoreRecords run;
            LongScores part;
            TASSIGN(blocks, raw + LongKeys * (RawStride + sizeof(uint32_t)));
            TASSIGN(run, WideRunsUb + (i - begin) * LongKeys * sizeof(uint32_t));
            TASSIGN(part, ScoreUb + half * LongKeys * sizeof(bfloat16_t));
            PtoSetWaitFlag<PIPE_S, PIPE_V>();
            pack_long_scores(run.data(), part.data(), blocks.data());
            if (coarse) {
                TASSIGN(maxima, WideCoarseUb + (i - begin) * CoarseTileWords * sizeof(int32_t));
                const int first = i * CoarseTileWords;
                const int left = shape.blocks - first;
                PtoSetWaitFlag<PIPE_V, PIPE_S>();
                reduce_coarse_tile(run.data(), maxima.data(), shape.rank_first + first * MaxRanks,
                    left < CoarseTileWords ? left : CoarseTileWords, ((shape.anchor + shape.row + 1) / keys.ratio - 1) / Coarse);
            }
        }
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        probe.mark(work, dsv41_k7::kSrcScorePack);
        if (tile + 2 * StagingLanes < end) {
            if (archive) set_intra_block(PIPE_S, ArchiveReceiptFree + slot);
            stage_wide_keys(keys, tile + 2 * StagingLanes, end, slot, probe, archive, archive ? scan[21] : 0, live_index_pending);
        }
    }
    work = probe.begin();
    ScoreSort sort(WideSortUb);
    ScoreRecords result;
    TASSIGN(result, WideSortUb);
    const int width = sort_width((end - begin) * LongKeys);
    const int keep = producer_width(span);
    rank_scores<0>(ranked.data(), sort.ids.data(), sort.keys.data(), sort.a.data(), sort.b.data(), width);
    copy_ranked(ranked.data(), sort.a.data(), result.data(), keep < width ? keep : width);
    using Run = Tile<TileType::Vec, uint32_t, 1, Top, BLayout::RowMajor, 1, DYNAMIC>;
    if (keep > width) {
        Run invalid(keep - width);
        TASSIGN(invalid, WideSortUb + width * sizeof(uint32_t));
        TEXPANDS(invalid, 0xffffffffu);
    }
    probe.vector_done();
    probe.mark(work, dsv41_k7::kSrcProducerSort);
    work = probe.begin();
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    Run packed(keep);
    TASSIGN(packed, WideSortUb);
    GM<uint32_t, 1, DYNAMIC> dst(runs + split * keep, {1, keep}, {1, keep});
    TSTORE(dst, packed);
    if (coarse) {
        const int words = (end - begin) * CoarseTileWords;
        using Tail = Tile<TileType::Vec, uint32_t, 1, LongPoolPrefix, BLayout::RowMajor, 1, DYNAMIC>;
        Tail values(words);
        TASSIGN(values, WideCoarseUb);
        GM<uint32_t, 1, DYNAMIC> out(coarse + begin * CoarseTileWords, {1, words}, {1, words});
        TSTORE(out, values);
    }
    probe.stores_done();
    probe.mark(work, dsv41_k7::kSrcProducerStore);
    if (live_index_pending) wait_flag_dev(PIPE_S, SourceLiveIndexReady);
}

#endif

__aicore__ __attribute__((noinline)) inline unsigned run_wide_scan(const __gm__ SourceArgs& args, int cluster,
                                             const dsv41_k7::SourceWorkProbe& probe = {},
                                             __gm__ uint8_t* archive = nullptr, bool live_index_pending = false)
{
    const int row = cluster % ScanRows;
    const int split = cluster / ScanRows;
    auto* scan = pointer<int64_t>(args.scan);
    LongScan shape(scan, row);
    const int each = shape.tiles / ScanSplits;
    const int extra = shape.tiles % ScanSplits;
    const int begin = split * each + (split < extra ? split : extra);
    const int end = begin + each + (split < extra);
    if (begin >= end) {
#ifdef __DAV_VEC__
        if (live_index_pending) wait_flag_dev(PIPE_S, SourceLiveIndexReady);
#endif
        return 0;
    }
    const int mid = begin + (end - begin + 1) / 2;
#ifdef __DAV_CUBE__
    return score_wide_cube(scan, shape, begin, mid, end, archive);
#else
    const int first = shape.tiles < ScanSplits ? shape.tiles : ScanSplits;
    const int span = (shape.tiles + ScanProducers - 1) / ScanProducers;
    auto* coarse = args.coarse_enabled ? long_pool_slot(args.coarse, args.coarse.rank, row) : nullptr;
    const bool second = get_subblockid() != 0;
    auto* runs = scan_runs(args, row);
    score_wide_vector(scan, shape, second ? mid : begin, second ? end : mid,
                      runs, coarse, second ? first + split : split, span, probe, archive, live_index_pending);
    return 0;
#endif
}
