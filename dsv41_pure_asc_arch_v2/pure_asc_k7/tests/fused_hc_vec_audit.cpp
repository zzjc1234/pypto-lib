#include <pto/pto-inst.hpp>

#include "comm/comm_950.cpp"

extern "C" __aicore__ void fused_hc_vec_audit(__gm__ const uint64_t* args)
{
    const auto lane = static_cast<int>(args[3]);
    const auto epoch = static_cast<uint32_t>(args[1]);
    const auto previous = static_cast<uint32_t>(args[2]);
#ifdef HC_ENABLE_PHASE_PROFILE
    const auto fault = dsv41_k7::comm::run_fused_hc640_profiled(args[0], epoch, previous,
                                                               lane / 2, lane % 2 + 1, args[4]);
#else
    const auto fault = dsv41_k7::comm::run_fused_hc640(args[0], epoch, previous, lane / 2, lane % 2 + 1);
#endif
    if (!fault) dsv41_k7::comm::retire_fused_hc640(args[0], epoch, lane / 2, lane % 2 + 1);
}
