#include "native_k7_layers.cpp"

#ifdef __CCE_AICORE__
#include "ascend_kernels/select/indexer_s8.hpp"
#endif

#ifdef __CCE_AICORE__
#include "ascend_kernels/draft/markov_table_tp8.hpp"
#endif
#include "engine_tail.cpp"

extern "C" __global__ AICORE void DsparkK7BuildMarkovTable(__gm__ void* w1, __gm__ void* w2, __gm__ void* table)
{
#if defined(__CCE_AICORE__) && defined(__DAV_CUBE__)
    dsv41_k7::draft::markov_table::build(reinterpret_cast<__gm__ bfloat16_t*>(w1),
        reinterpret_cast<__gm__ bfloat16_t*>(w2), reinterpret_cast<__gm__ float*>(table), get_block_idx());
#endif
}

extern "C" int launch_dspark_k7_markov_table(void* w1, void* w2, void* table, void* stream)
{
    if (!w1 || !w2 || !table) return -1;
    DsparkK7BuildMarkovTable<<<dsv41_k7::kNumClusters, nullptr, stream>>>(w1, w2, table);
    return 0;
}
