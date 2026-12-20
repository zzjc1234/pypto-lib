#include <pto/pto-inst.hpp>

#ifdef __CCE_AICORE__
#include "comm_device.hpp"
#include "comm_950.cpp"

namespace dsv41_k7::comm {
namespace {
__aicore__ void join()
{
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    pto::SYNCALL<pto::SyncCoreType::Mix>();
}
}

__aicore__ void run_hc_stage(uint64_t packet, int cluster, int role)
{
    run_hc_sharded_640(packet, cluster, role);
    join();
}

__aicore__ uint32_t run_mesh_stage(uint64_t packet, int cluster, int role, uint32_t transport)
{
    const auto fault = run_collective_hop(packet, cluster, role, transport);
    join();
    return fault;
}
}
#endif
