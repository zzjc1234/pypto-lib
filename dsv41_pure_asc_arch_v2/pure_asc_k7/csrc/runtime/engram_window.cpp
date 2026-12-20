#include <acl/acl.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include <dsv41_k7/engram_if.hpp>
#include "platform_comm/comm_context.h"
#include "engram_window.hpp"

namespace {
using namespace dsv41_k7;
using namespace dsv41_k7::engram;

class MappedSlab {
public:
    explicit MappedSlab(const char *path) {
        const int fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd == -1) return;
        struct stat info {};
        if (fstat(fd, &info) == 0 && S_ISREG(info.st_mode) && uint64_t(info.st_size) == kSlabBytes)
            data_ = mmap(nullptr, kSlabBytes, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
    }
    ~MappedSlab() {
        if (data_ != MAP_FAILED) munmap(data_, kSlabBytes);
    }
    MappedSlab(const MappedSlab &) = delete;
    MappedSlab &operator=(const MappedSlab &) = delete;
    const void *data() const { return data_ == MAP_FAILED ? nullptr : data_; }

private:
    void *data_ = MAP_FAILED;
};
}

extern "C" int dsv41_upload_engram_ipc(const char *slab_path, uint32_t rank, const uint64_t *peer_windows,
                                     uint64_t window_bytes, uint64_t offset, uint64_t device_bases)
{
    if (!slab_path || rank >= kTpWorldSize || !peer_windows || offset % 64 || !device_bases)
        return -1;
    if (offset > window_bytes || kSlabBytes > window_bytes - offset)
        return -2;
    ShardBases bases{};
    for (int owner = 0; owner < kTpWorldSize; ++owner) {
        const auto base = peer_windows[owner];
        if (!base || base % 64 || base > UINT64_MAX - offset - kSlabBytes) return -3;
        for (int peer = 0; peer < owner; ++peer) {
            if (base + offset == bases.base[peer]) return -3;
        }
        bases.base[owner] = base + offset;
    }
    MappedSlab slab(slab_path);
    if (!slab.data()) return -4;
    constexpr size_t ChunkBytes = 64 * 1024 * 1024;
    const auto *source = static_cast<const uint8_t *>(slab.data());
    auto *target = reinterpret_cast<uint8_t *>(bases.base[rank]);
    for (uint64_t at = 0; at < kSlabBytes; at += ChunkBytes) {
        const auto size = kSlabBytes - at < ChunkBytes ? kSlabBytes - at : ChunkBytes;
        const auto rc = aclrtMemcpy(target + at, size, source + at, size, ACL_MEMCPY_HOST_TO_DEVICE);
        if (rc != ACL_SUCCESS) return rc;
    }
    return aclrtMemcpy(reinterpret_cast<void *>(device_bases), sizeof(bases), &bases,
                       sizeof(bases), ACL_MEMCPY_HOST_TO_DEVICE);
}

extern "C" int dsv41_upload_engram_window(const char *slab_path, uint32_t rank, uint64_t local_window_base,
                                        uint64_t offset, uint64_t context, uint64_t device_bases)
{
    // The installed communication ABI publishes the peer window bases in
    // logical rank order, including this rank's own device-local address.
    constexpr size_t PrefixBytes = offsetof(CommContext, windowsIn) + kTpWorldSize * sizeof(uint64_t);
    static_assert(PrefixBytes == 80);
    if (rank >= kTpWorldSize || !local_window_base || !context) return -1;
    CommContext windows{};
    const auto rc = aclrtMemcpy(&windows, sizeof(windows), reinterpret_cast<const void *>(context),
                                PrefixBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    if (rc != ACL_SUCCESS) return rc;
    if (windows.rankId != rank || windows.rankNum != kTpWorldSize || windows.windowsIn[rank] != local_window_base)
        return -2;
    return dsv41_upload_engram_ipc(slab_path, rank, windows.windowsIn, windows.winSize, offset, device_bases);
}
