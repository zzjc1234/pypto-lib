// Included by comm_950.cpp after the shared HCCS transfer leaves.
namespace {
constexpr int kNotifyWireLanes = kPushRemoteLanes + 2;

__aicore__ inline bool notify_epoch_valid(uint32_t epoch, uint32_t previous)
{
    // The bound below keeps every scaled counter strictly below UINT32_MAX.
    return epoch && epoch <= 0x0fffffffu && previous == (epoch > 2 ? epoch - 2 : 0);
}

__aicore__ inline void notify_add(uint64_t word)
{
    dsb(DSB_DDR);
    __builtin_cce_st_dev(1u, addr<uint32_t>(word + 8), 0);
}

__aicore__ inline uint32_t notify_fault(const __gm__ HcEpochCounters& c, uint32_t fault)
{
    if (fault) {
        __builtin_cce_st_dev(fault, addr<uint32_t>(c.fault + 16), 0);
        dsb(DSB_DDR);
    }
    return fault;
}

__aicore__ __attribute__((noinline)) uint32_t notify_wait(const __gm__ HcEpochCounters& c, uint64_t word,
                                                        uint32_t expected)
{
    auto* target = addr<uint32_t>(word);
    auto* failed = addr<uint32_t>(c.fault);
    constexpr uint32_t attempts = 8000000;
    for (uint32_t i = 0; i < attempts; ++i) {
        const uint32_t observed = __builtin_cce_ld_dev(target, 0);
        if (observed == expected) {
            dsb(DSB_DDR);
            return 0;
        }
        if (observed > expected) return kBadPacket;
        if ((i & 127u) == 0) {
            const auto fault = static_cast<uint32_t>(__builtin_cce_ld_dev(failed, 0));
            if (fault) return fault;
        }
    }
    return kTimeout;
}

#if defined(__DAV_VEC__)
__aicore__ inline Fragment notify_fragment(int rank, int lane)
{
    if (lane < kPushRemoteLanes) return fragment(rank, lane);
    return {rank, lane - kPushRemoteLanes};
}

__aicore__ inline uint32_t confirm_scatter(const __gm__ FusedHc640Packet& p,
                                          const __gm__ HcEpochCounters& c, Fragment f, uint32_t epoch)
{
    auto* ready = addr<WireTag>(p.scatter.peer[p.rank].ready) + 2 * f.peer + f.half;
    if (!wait_seen(*ready, epoch)) return kTimeout | (1u << f.peer);
    notify_add(c.incoming[f.half]);
    return 0;
}

template <bool Profile>
__aicore__ __attribute__((noinline)) uint32_t post_notify(const __gm__ FusedHc640Packet& p,
                                                         const __gm__ HcEpochCounters& c, int work,
                                                         uint32_t ordinal, __gm__ HcPhaseRecord* trace)
{
    constexpr int rows_per_half = kStepRows / 2;
    const int row = work / kHcStripes, stripe = work % kHcStripes;
    const int half = row / rows_per_half;
    const auto fault = notify_wait(c, c.incoming[half], ordinal * kTpWorldSize);
    if (fault) return fault;
    mark<Profile>(trace, kHcRsReady);
    const auto& win = p.scatter.peer[p.rank];
    const int col = stripe * kHcStripe * 2;
    for (int source = 0; source < kTpWorldSize; ++source)
        invalidate(addr<uint8_t>(win.payload) + (source * kStepRows + row) * kShardRowBytes + col,
                   kHcStripe * 2);
    dsb(DSB_DDR);
    mark<Profile>(trace, kHcRsCacheReady);
    hc_detail::post_stripe<kShardedHcCols>(p.hc, stripe, row, row + 1);
    mark<Profile>(trace, kHcPostOut);
    notify_add(c.post[half]);
    return 0;
}

template <bool Profile>
__aicore__ inline uint32_t send_tail(const __gm__ FusedHc640Packet& p, const __gm__ HcEpochCounters& c,
                                     Fragment f, uint32_t epoch, uint32_t previous, uint32_t ordinal,
                                     __gm__ HcPhaseRecord* trace)
{
    constexpr int half_tiles = (kStepRows / 2) * kHcStripes;
    auto fault = notify_wait(c, c.post[f.half], ordinal * half_tiles);
    if (fault) return fault;
    mark<Profile>(trace, kHcRowsReady);
    // The half's post counter is the last reader proof for its scatter inbox.
    credit_after_read(p.scatter, p.rank, f, epoch);
    fault = push_fragment<PushPayload::kCollapse, WirePhase::kPublish>(p.collapse, p.rank, f.peer,
                                                                        f.half, epoch, previous);
    if (fault) return fault;
    mark<Profile>(trace, kHcCollapseSent);
    fault = notify_wait(c, c.project[f.half], ordinal * (kHcStreams / 2));
    if (fault) return fault;
    mark<Profile>(trace, kHcProjectOut);
    fault = metadata_half<true, true>(p, f.peer, f.half, epoch, previous);
    if (fault) return fault;
    mark<Profile>(trace, kHcMetaSent);
    fault = push_fragment<PushPayload::kCollapse, WirePhase::kAcquire>(p.collapse, p.rank, f.peer,
                                                                        f.half, epoch, 0);
    if (fault) return fault;
    mark<Profile>(trace, kHcCollapseReady);
    fault = metadata_half<false, true>(p, f.peer, f.half, epoch, 0);
    mark<Profile>(trace, kHcMetaReady);
    return fault;
}

template <bool Profile>
__aicore__ __attribute__((noinline)) uint32_t wire_notify(const __gm__ FusedHc640Packet& p,
                                                          const __gm__ HcEpochCounters& c, int lane,
                                                          uint32_t epoch, uint32_t previous, uint32_t ordinal,
                                                          __gm__ HcPhaseRecord* trace)
{
    const auto f = notify_fragment(p.rank, lane);
    auto fault = push_fragment<PushPayload::kScatter, WirePhase::kPublish>(
        p.scatter, p.rank, f.peer, f.half, epoch, previous);
    if (fault) return fault;
    mark<Profile>(trace, kHcRsSent);
    fault = confirm_scatter(p, c, f, epoch);
    if (fault) return fault;
    fault = send_tail<Profile>(p, c, f, epoch, previous, ordinal, trace);
    if (!fault) notify_add(c.done);
    return fault;
}
#endif

template <bool Profile>
__aicore__ uint32_t fused_notify(const __gm__ FusedHc640Packet& p, uint32_t epoch, uint32_t previous,
                                int cluster, int role, __gm__ HcPhaseRecord* trace)
{
    if (!p.hc.epoch_counters || !notify_epoch_valid(epoch, previous))
        return kBadPacket;
    const auto& c = *addr<const HcEpochCounters>(p.hc.epoch_counters);
    const uint32_t ordinal = (epoch + 1) / 2;
    uint32_t fault = 0;
#if defined(__DAV_VEC__)
    if (!role) return kBadPacket;
    const int lane = cluster * kAivPerCluster + role - 1;
    if (lane < kNotifyWireLanes) fault = wire_notify<Profile>(p, c, lane, epoch, previous, ordinal, trace);
    if (lane >= kHcPostFirst && lane < kHcPostFirst + kHcPostLanes)
        fault = post_notify<Profile>(p, c, lane - kHcPostFirst, ordinal, trace);
#elif defined(__DAV_CUBE__)
    if (role) return kBadPacket;
    if (cluster >= kHcProjectionAic) {
        const int stream = cluster - kHcProjectionAic;
        constexpr int half_tiles = (kStepRows / 2) * kHcStripes;
        fault = notify_wait(c, c.post[0], ordinal * half_tiles);
        if (!fault) fault = notify_wait(c, c.post[1], ordinal * half_tiles);
        if (!fault) {
            mark<Profile>(trace, kHcProjectInput);
            hc_detail::project_split<kHcStreams * kShardedHcCols, kHcStreams * kShardedHcCols, kHcCoeffs>(
                addr<float>(p.hc.residual_out) + stream * kShardedHcCols,
                addr<float>(p.hc.weight_fn) + stream * kShardedHcCols,
                addr<float>(p.hc.projection) + stream * kStepRows * kHcCoeffs);
            notify_add(c.project[stream / (kHcStreams / 2)]);
            mark<Profile>(trace, kHcProjectOut);
        }
    }
#endif
    if (fault) return notify_fault(c, fault);
    mark<Profile>(trace, kHcLocalDone);
    const auto result = notify_wait(c, c.done, ordinal * kNotifyWireLanes);
    mark<Profile>(trace, kHcFusedDone);
    return notify_fault(c, result);
}

__aicore__ inline uint32_t notify_retire(const __gm__ FusedHc640Packet& p, uint32_t epoch)
{
    if (!p.hc.epoch_counters || !epoch || epoch > 0x0fffffffu) return kBadPacket;
    const auto& c = *addr<const HcEpochCounters>(p.hc.epoch_counters);
    return notify_wait(c, c.done, ((epoch + 1) / 2) * kNotifyWireLanes);
}
} // namespace
