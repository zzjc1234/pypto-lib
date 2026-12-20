#pragma once

// Target-only, HC80 + Route C. Keep the baseline flag space free for
// snapshots, fresh layers and the two Engram boundaries.
#if defined(__CCE_AICORE__)
namespace dsv41_k7::runtime::t8 {
#ifdef DSV41_T8_LAYOUT
// dav-c310 uses a 2 KiB preload unit. The PC is local to the actual
// role's image. Never materialize a host pointer or assume a link address.
template<int Blocks>
__aicore__ __attribute__((always_inline)) inline void fetch_text()
{
    static_assert(Blocks > 0 && Blocks <= 6);
    const uint64_t pc = get_pc() & 0xffffffffffffULL;
    preload(reinterpret_cast<const void*>(pc), Blocks);
}
#endif

#ifdef DSV41_T8_WAVE2
// These are role-private PCs in the running image. A/B are linked
// separately, so never use host symbols or offsets from a previous ELF.
// All slots start empty at launch. They are hints, never data addresses.
struct HotText {
    uint64_t attention{}, front{}, back{}, pull{}, route{};
    __aicore__ __attribute__((always_inline)) static inline void remember(uint64_t& dst)
    {
        dst = get_pc() & 0xffffffffffffULL;
    }
    template<int Blocks>
    __aicore__ __attribute__((always_inline)) static inline void issue(uint64_t pc)
    {
        static_assert(Blocks >= 1 && Blocks <= 3);
        if (pc) preload(reinterpret_cast<const void*>(pc - 128), Blocks);
    }
};
#endif

#ifdef DSV41_T8_FLOW
// IDs 5 and 6 are vector FFTS generations. The carry consumes
// 0..3 before the next H0, and Ready/H0 norm share 10 in sequence.
#ifdef DSV41_T8_MOE_V6
// Vec0 forwards the existing Top6/X4 #14. It is consumed on MTE2
// before the first weight packet. No additional FFTS generation.
constexpr int DictionaryLocal = 2;
#endif
constexpr int Plan = 5;
constexpr int Activation = 6;
constexpr int PlanLocal = 14;
constexpr int ActivationLocal = 15;
constexpr int InsertLocal = 11; // AIV1, consumed at 11+16

// The vector cohort is the sole producer. Each AIV0 forwards the
// global completion to its own Cube. There is no reverse Cube quorum.
template<int Event, int Local>
__aicore__ __attribute__((always_inline)) inline void release_to_cube(int role)
{
#ifdef __DAV_VEC__
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0, Event));
    wait_flag_dev(PIPE_S, Event);
    if (role == 1) set_intra_block(PIPE_S, Local);
#elif defined(__DAV_CUBE__)
    wait_intra_block(PIPE_S, Local);
#endif
    dsb(DSB_DDR);
}
#endif

#ifdef DSV41_T8_WAVE2
// AIV FFTS 14, AIC FFTS 11 and local tickets 12/13. The cohorts
// publish independently. Never wait for the other side before sending.
__aicore__ inline void vector_fence()
{
#ifdef __DAV_VEC__
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0, pto::SYNC_AIV_ONLY_ALL));
    wait_flag_dev(PIPE_S, pto::SYNC_AIV_ONLY_ALL);
    dsb(DSB_DDR);
#endif
}

__aicore__ inline void release_vector_stores()
{
#ifdef __DAV_VEC__
    vector_fence();
    if (get_subblockid() == 0) set_intra_block(PIPE_S, 12);
#else
    wait_intra_block(PIPE_S, 12);
    dsb(DSB_DDR);
#endif
}

__aicore__ inline void cube_fence()
{
#ifdef __DAV_CUBE__
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0, pto::SYNC_AIC_FLAG));
    wait_flag_dev(PIPE_S, pto::SYNC_AIC_FLAG);
#endif
}

template<bool CubeAlreadyJoined = false>
__aicore__ inline void exchange_ready()
{
#ifdef __DAV_CUBE__
    if constexpr (!CubeAlreadyJoined) cube_fence();
    set_intra_block(PIPE_S, 13);
    set_intra_block(PIPE_S, 29);
    release_vector_stores();
#else
    release_vector_stores();
    wait_intra_block(PIPE_S, 13);
    dsb(DSB_DDR);
#endif
}

// The last Done/fault is a scalar publication from C3. No vector
// produces additional data between last-reader release and this edge.
__aicore__ inline void release_done()
{
#ifdef __DAV_CUBE__
    cube_fence();
    set_intra_block(PIPE_S, 13);
    set_intra_block(PIPE_S, 29);
#else
    wait_intra_block(PIPE_S, 13);
    dsb(DSB_DDR);
#endif
}
#endif
}  // namespace dsv41_k7::runtime::t8
#endif
