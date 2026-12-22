// SPDX-License-Identifier: Apache-2.0
#include "util/host_observation.hpp"

#include "codegen/util/cuda_check.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <vector>

namespace simpatico {

namespace {

// Pinned storage one thread reuses as the destination of its device-to-host observation copies.
// Thread-exit destruction may run after the CUDA context is gone, so the destructor ignores the
// cudaFreeHost result, the convention stream_pool::shutdown follows.
class pinned_staging_slab {
 public:
  pinned_staging_slab() = default;
  ~pinned_staging_slab()
  {
    if (data_) (void)cudaFreeHost(data_);
  }
  pinned_staging_slab(pinned_staging_slab const&)            = delete;
  pinned_staging_slab& operator=(pinned_staging_slab const&) = delete;

  // Storage of at least `bytes`, or nullptr above the cap. It is valid until the next call, which
  // does not wait for pending copies.
  void* reserve(std::size_t bytes)
  {
    if (bytes > pinned_staging_cap_bytes) return nullptr;
    if (data_ && bytes <= capacity_) return data_;
    // Allocate before releasing so a failed growth leaves the current slab usable.
    auto const grown =
      std::min(pinned_staging_cap_bytes, std::max({bytes, 2 * capacity_, initial_bytes}));
    void* fresh = nullptr;
    throw_if_cuda_error(cudaHostAlloc(&fresh, grown, cudaHostAllocPortable),
                        "host observation: pinned staging allocation");
    if (data_) (void)cudaFreeHost(data_);
    data_     = fresh;
    capacity_ = grown;
    return data_;
  }

 private:
  static constexpr std::size_t initial_bytes = std::size_t{64} << 10;
  void* data_                                = nullptr;
  std::size_t capacity_                      = 0;
};

}  // namespace

void read_device_bytes_completed(void* destination,
                                 void const* source,
                                 std::size_t bytes,
                                 ::cuda::stream_ref stream)
{
  device_read const read{destination, source, bytes};
  read_device_bytes_completed(std::span{&read, 1}, stream);
}

void read_device_bytes_completed(std::span<device_read const> reads, ::cuda::stream_ref stream)
{
  // Each read starts at an 8-byte boundary of the staging storage.
  auto const staged_offset = [](std::size_t offset) { return (offset + 7) & ~std::size_t{7}; };
  std::size_t staged_bytes = 0;
  for (auto const& read : reads) {
    staged_bytes = staged_offset(staged_bytes) + read.bytes;
  }
  try {
    thread_local pinned_staging_slab slab;
    auto* const staging = static_cast<std::byte*>(slab.reserve(staged_bytes));
    std::size_t offset  = 0;
    for (auto const& read : reads) {
      offset = staged_offset(offset);
      throw_if_cuda_error(cudaMemcpyAsync(staging ? staging + offset : read.destination,
                                          read.source,
                                          read.bytes,
                                          cudaMemcpyDeviceToHost,
                                          stream.get()),
                          "host observation: device-to-host copy");
      offset += read.bytes;
    }
    throw_if_cuda_error(cudaStreamSynchronize(stream.get()), "host observation: stream wait");
    if (staging) {
      offset = 0;
      for (auto const& read : reads) {
        offset = staged_offset(offset);
        std::memcpy(read.destination, staging + offset, read.bytes);
        offset += read.bytes;
      }
    }
  } catch (...) {
    // A copy may still be queued into a destination or the staging storage.
    (void)cudaStreamSynchronize(stream.get());
    throw;
  }
}

std::shared_ptr<std::uint64_t> pinned_completion_slot()
{
  struct pool {
    std::mutex mu;
    std::vector<std::uint64_t*> free;  // Holds room for every slot, so a release never allocates.
    std::size_t slots = 0;
  };
  static auto* const slots = new pool;
  std::uint64_t* slot      = nullptr;
  {
    std::lock_guard lock(slots->mu);
    if (slots->free.empty()) {
      constexpr std::size_t kSlabSlots = 512;
      slots->free.reserve(slots->slots + kSlabSlots);
      void* slab = nullptr;
      throw_if_cuda_error(
        cudaHostAlloc(&slab, kSlabSlots * sizeof(std::uint64_t), cudaHostAllocPortable),
        "pinned completion slot allocation");
      slots->slots += kSlabSlots;
      for (std::size_t i = 0; i < kSlabSlots; ++i)
        slots->free.push_back(static_cast<std::uint64_t*>(slab) + i);
    }
    slot = slots->free.back();
    slots->free.pop_back();
  }
  // Unlocked: if the control block cannot be allocated, the deleter returns the slot.
  return {slot, [](std::uint64_t* released) {
            std::lock_guard lock(slots->mu);
            slots->free.push_back(released);
          }};
}

}  // namespace simpatico
