#pragma once

#include "target_stage_bindings.hpp"
#include "resident_native_target.hpp"

namespace dsv41_k7::runtime {

__aicore__ void target_hc_attention(uint64_t packet, int, int cluster, int role)
{
    const auto &binding = *reinterpret_cast<__gm__ const TargetHcPrep *>(packet);
    if (!binding.collapse) return;
#if defined(__DAV_VEC__)
    if (role == 1 && cluster < kStepRows)
        resident_prepare::run(reinterpret_cast<__gm__ const uint64_t *>(binding.collapse), cluster);
#endif
    resident::join();
    resident::hc_fresh_squares(binding.attention_hc, cluster, role);
}

__aicore__ void target_hc_ffn(uint64_t packet, int layer, int cluster, int role)
{
    const auto &binding = *reinterpret_cast<__gm__ const TargetFfnHc *>(packet);
    auto *epoch = reinterpret_cast<__gm__ uint32_t *>(binding.hc_epoch);
    const auto current = static_cast<uint32_t>(__builtin_cce_ld_dev(epoch, 0)) + 2 * layer + 1;
#ifdef DSPARK_RESIDENT_TP8_EMBED
    resident::hc_fresh_squares(binding.projection, cluster, role);
    resident::join();
    const resident::HcMergeHook hook{binding.projection, binding.notice, current, false};
#else
    const resident::HcMergeHook hook{binding.projection, binding.notice, current, true};
#endif
    hook(cluster, role);
}

namespace {
__aicore__ uint32_t run_native_mesh(uint64_t packet, uint32_t transport, int layer, bool ffn, int cluster, int role)
{
    if (transport != static_cast<uint32_t>(CommTransport::kHccsRingPull)) return kBadPacket;
    const auto &binding = *reinterpret_cast<__gm__ const TargetMesh *>(packet);
    auto *epoch = reinterpret_cast<__gm__ uint32_t *>(binding.hc_epoch);
    const auto current = static_cast<uint32_t>(__builtin_cce_ld_dev(epoch, 0)) + 2 * layer + ffn;
    resident::mesh_resident<kStepRows, kStepRows>(
        binding.send, binding.post, binding.normalize, cluster, role, binding.notice, current,
        binding.squares, binding.tap);
#if defined(__DAV_VEC__)
    auto *post = reinterpret_cast<__gm__ int64_t *>(binding.post);
    auto *fault = resident::mesh_data<uint32_t>(post, 15);
    return static_cast<uint32_t>(__builtin_cce_ld_dev(fault + cluster, 0));
#else
    return 0;
#endif
}
}

__aicore__ uint32_t target_mesh0(uint64_t packet, uint32_t transport, int layer, int cluster, int role)
{
    return run_native_mesh(packet, transport, layer, false, cluster, role);
}

__aicore__ uint32_t target_mesh1(uint64_t packet, uint32_t transport, int layer, int cluster, int role)
{
    return run_native_mesh(packet, transport, layer, true, cluster, role);
}

}  // namespace dsv41_k7::runtime
