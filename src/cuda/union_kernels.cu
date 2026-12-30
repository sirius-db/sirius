/*
 * Copyright 2026, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * @file union_kernels.cu
 * @brief CUDA kernel definitions and host launchers for @c sirius::op::detail::unite.
 */

#include "cuda/union_kernels.cuh"

#include <cuda/accumulation_cuda.cuh>
#include <cuda/utility>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>

namespace sirius::op::detail {

namespace {

/// Maximum direct source pointers passed by value per zero-scratch kernel launch.
constexpr std::size_t k_max_direct_sources = 8;

/// Thread block size and grid cap shared across all bitwise-OR union kernels.
constexpr unsigned k_or_kernel_threads     = 256;
constexpr std::size_t k_or_kernel_max_grid = 4096;

/**
 * @brief Fixed-size by-value batch of direct source pointers for zero-scratch GPU OR kernels
 *
 * Passing source pointers by value avoids allocating any device metadata buffer when device
 * memory is tight or unavailable.
 */
struct direct_source_batch {
  std::array<uint4 const*, k_max_direct_sources> pointers{};  ///< Aligned @c uint4 source bases
  std::size_t count = 0;                                      ///< Active entries in @c pointers
};

/**
 * @brief Grid-stride bitwise-OR loop over a by-value @c direct_source_batch
 *
 * @param[in,out] destination Chunk owner's destination buffer receiving the bitwise OR
 * @param[in]     sources     Batch of @c sources.count direct peer or mapped-host source pointers
 * @param[in]     word_count  Number of @c uint4 words to OR
 */
__device__ __forceinline__ void or_direct_sources_impl(uint4* __restrict__ destination,
                                                       direct_source_batch const& sources,
                                                       std::size_t word_count)
{
  auto const stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (auto index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < word_count;
       index += stride) {
    uint4 value = destination[index];
    for (std::size_t source = 0; source < sources.count; ++source) {
      uint4 const word = sources.pointers[source][index];
      value.x |= word.x;
      value.y |= word.y;
      value.z |= word.z;
      value.w |= word.w;
    }
    destination[index] = value;
  }
}

/**
 * @brief ORs every source scratch slot into the chunk owner's destination chunk
 *
 * Slot `i` of @p scratch holds source `i`'s copy of the chunk, starting at `i * slot_stride`
 * @c uint4 elements from @p scratch.
 *
 * @param[in,out] destination  The chunk owner's destination chunk
 * @param[in]     scratch      First source slot; slot `i` starts at `i * slot_stride` @c uint4
 *                             elements
 * @param[in]     slot_stride  Stride between consecutive source slots, in @c uint4 elements
 * @param[in]     source_count Number of filled source slots
 * @param[in]     word_count   Number of @c uint4 words to OR
 */
__global__ void or_chunk_slots(uint4* __restrict__ destination,
                               uint4 const* __restrict__ scratch,
                               std::size_t slot_stride,
                               std::size_t source_count,
                               std::size_t word_count)
{
  auto const stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (auto index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < word_count;
       index += stride) {
    uint4 value = destination[index];
    for (std::size_t source = 0; source < source_count; ++source) {
      uint4 const slot = scratch[source * slot_stride + index];
      value.x |= slot.x;
      value.y |= slot.y;
      value.z |= slot.z;
      value.w |= slot.w;
    }
    destination[index] = value;
  }
}

/**
 * @brief Zero-scratch Stage 1 kernel that directly reads peer GPU chunks over mutual RMM pool
 *        access and ORs them into @p destination
 *
 * @param[in,out] destination The chunk owner's destination chunk
 * @param[in]     sources     By-value batch of peer device chunk pointers
 * @param[in]     word_count  Number of @c uint4 words to OR
 */
__global__ void or_p2p_read_kernel(uint4* __restrict__ destination,
                                   direct_source_batch sources,
                                   std::size_t word_count)
{
  or_direct_sources_impl(destination, sources, word_count);
}

/**
 * @brief Zero-scratch Stage 2 kernel that directly reads device-mapped pinned host memory runs
 *        and ORs them into @p destination
 *
 * @param[in,out] destination The chunk owner's destination chunk sub-range
 * @param[in]     sources     By-value batch of mapped pinned host device pointers
 * @param[in]     word_count  Number of @c uint4 words to OR
 */
__global__ void or_zerocopy_host_kernel(uint4* __restrict__ destination,
                                        direct_source_batch sources,
                                        std::size_t word_count)
{
  or_direct_sources_impl(destination, sources, word_count);
}

/**
 * @brief Computes the grid block count for a @c uint4 bitwise-OR kernel over @p word_count words
 *
 * @param[in] word_count Number of 16-byte @c uint4 words
 * @return Grid dimension capped at @c k_or_kernel_max_grid
 */
[[nodiscard]] unsigned or_kernel_blocks(std::size_t word_count) noexcept
{
  return static_cast<unsigned>(std::min<std::size_t>(
    ::cuda::ceil_div(word_count, std::size_t{k_or_kernel_threads}), k_or_kernel_max_grid));
}

}  // namespace

void enqueue_or_chunk(std::byte* chunk,
                      std::byte const* scratch,
                      std::size_t slot_bytes,
                      std::size_t sources,
                      std::size_t bytes,
                      cudaStream_t stream)
{
  if (bytes == 0 || sources == 0) { return; }
  assert(bytes % sizeof(uint4) == 0);
  assert(slot_bytes % sizeof(uint4) == 0);
  auto const words  = bytes / sizeof(uint4);
  auto const blocks = or_kernel_blocks(words);
  check_cuda(cudaGetLastError(), "pending CUDA error before or_chunk_slots");
  or_chunk_slots<<<blocks, k_or_kernel_threads, 0, stream>>>(
    reinterpret_cast<uint4*>(chunk),
    reinterpret_cast<uint4 const*>(scratch),
    slot_bytes / sizeof(uint4),
    sources,
    words);
  check_cuda(cudaGetLastError(), "or_chunk_slots", /*kernel_launch=*/true);
}

void enqueue_or_p2p_read(std::byte* chunk,
                         std::span<std::byte const* const> peer_chunks,
                         std::size_t bytes,
                         cudaStream_t stream)
{
  if (bytes == 0 || peer_chunks.empty()) { return; }
  assert(bytes % sizeof(uint4) == 0);
  auto const words  = bytes / sizeof(uint4);
  auto const blocks = or_kernel_blocks(words);

  for (std::size_t begin = 0; begin < peer_chunks.size(); begin += k_max_direct_sources) {
    auto const count = std::min(k_max_direct_sources, peer_chunks.size() - begin);
    direct_source_batch batch{};
    batch.count = count;
    for (std::size_t i = 0; i < count; ++i) {
      batch.pointers[i] = reinterpret_cast<uint4 const*>(peer_chunks[begin + i]);
    }
    check_cuda(cudaGetLastError(), "pending CUDA error before or_p2p_read_kernel");
    or_p2p_read_kernel<<<blocks, k_or_kernel_threads, 0, stream>>>(
      reinterpret_cast<uint4*>(chunk), batch, words);
    check_cuda(cudaGetLastError(), "or_p2p_read_kernel", /*kernel_launch=*/true);
  }
}

void enqueue_or_zerocopy_host(std::byte* chunk,
                              std::span<std::span<mapped_host_run const> const> remote_slots,
                              std::size_t bytes,
                              cudaStream_t stream)
{
  if (bytes == 0 || remote_slots.empty()) { return; }
  assert(bytes % sizeof(uint4) == 0);

  for (std::size_t batch_begin = 0; batch_begin < remote_slots.size();
       batch_begin += k_max_direct_sources) {
    auto const batch_count = std::min(k_max_direct_sources, remote_slots.size() - batch_begin);
    std::array<std::size_t, k_max_direct_sources> run_idx{};
    std::array<std::size_t, k_max_direct_sources> run_off{};

    std::size_t offset = 0;
    while (offset < bytes) {
      std::size_t step = bytes - offset;
      direct_source_batch batch{};
      batch.count = batch_count;
      for (std::size_t i = 0; i < batch_count; ++i) {
        auto const slot = remote_slots[batch_begin + i];
        assert(run_idx[i] < slot.size());
        auto const& run  = slot[run_idx[i]];
        auto const avail = run.bytes - run_off[i];
        assert(avail > 0);
        step              = std::min(step, avail);
        batch.pointers[i] = reinterpret_cast<uint4 const*>(run.dev_ptr + run_off[i]);
      }
      assert(step > 0 && step % sizeof(uint4) == 0);

      auto const words  = step / sizeof(uint4);
      auto const blocks = or_kernel_blocks(words);
      check_cuda(cudaGetLastError(), "pending CUDA error before or_zerocopy_host_kernel");
      or_zerocopy_host_kernel<<<blocks, k_or_kernel_threads, 0, stream>>>(
        reinterpret_cast<uint4*>(chunk + offset), batch, words);
      check_cuda(cudaGetLastError(), "or_zerocopy_host_kernel", /*kernel_launch=*/true);

      offset += step;
      for (std::size_t i = 0; i < batch_count; ++i) {
        run_off[i] += step;
        auto const slot = remote_slots[batch_begin + i];
        if (run_off[i] == slot[run_idx[i]].bytes) {
          ++run_idx[i];
          run_off[i] = 0;
        }
      }
    }
  }
}

std::optional<std::byte const*> try_resolve_mapped_host_pointer_on_current_device(
  void* host_ptr) noexcept
{
  if (host_ptr == nullptr) { return std::nullopt; }
  cudaPointerAttributes attrs{};
  if (cudaPointerGetAttributes(&attrs, host_ptr) != cudaSuccess ||
      attrs.type != cudaMemoryTypeHost) {
    (void)cudaGetLastError();
    return std::nullopt;
  }
  void* dev_ptr = nullptr;
  if (cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0) != cudaSuccess || dev_ptr == nullptr) {
    (void)cudaGetLastError();
    return std::nullopt;
  }
  if (reinterpret_cast<std::uintptr_t>(dev_ptr) % alignof(uint4) != 0) { return std::nullopt; }
  return static_cast<std::byte const*>(dev_ptr);
}

std::optional<std::byte const*> try_resolve_mapped_host_pointer(int device, void* host_ptr) noexcept
{
  if (host_ptr == nullptr) { return std::nullopt; }
  scoped_device_noexcept guard{device};
  if (guard.status() != cudaSuccess) {
    (void)cudaGetLastError();
    return std::nullopt;
  }
  return try_resolve_mapped_host_pointer_on_current_device(host_ptr);
}

std::optional<std::vector<mapped_host_run>> try_resolve_mapped_host_runs(
  int device, std::span<host_run const> runs, std::size_t block_bytes)
{
  if (block_bytes == 0 || block_bytes % sizeof(uint4) != 0) { return std::nullopt; }
  scoped_device_noexcept guard{device};
  if (guard.status() != cudaSuccess) {
    (void)cudaGetLastError();
    return std::nullopt;
  }
  std::vector<mapped_host_run> resolved;
  resolved.reserve(runs.size());
  for (auto const& run : runs) {
    if (run.ptr == nullptr || run.bytes == 0 || run.bytes % sizeof(uint4) != 0) {
      return std::nullopt;
    }
    auto const base = try_resolve_mapped_host_pointer_on_current_device(run.ptr);
    if (!base) { return std::nullopt; }
    if (run.bytes > block_bytes) {
      auto const tail_offset = run.bytes - block_bytes;
      auto const tail_dev =
        try_resolve_mapped_host_pointer_on_current_device(run.ptr + tail_offset);
      if (!tail_dev || *tail_dev != *base + tail_offset) { return std::nullopt; }
    }
    resolved.push_back({*base, run.bytes});
  }
  return resolved;
}

bool are_peer_device_ranges_accessible(int accessor_device,
                                       std::span<peer_device_range const> ranges) noexcept
{
  bool any_non_empty = false;
  for (auto const& range : ranges) {
    if (range.bytes == 0) { continue; }
    if (range.ptr == nullptr || reinterpret_cast<std::uintptr_t>(range.ptr) % alignof(uint4) != 0) {
      return false;
    }
    any_non_empty = true;
  }
  if (!any_non_empty) { return true; }

  scoped_device_noexcept guard{accessor_device};
  if (guard.status() != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }

  auto const pointer_accessible = [](void const* ptr) noexcept -> bool {
    cudaPointerAttributes attrs{};
    if (cudaPointerGetAttributes(&attrs, ptr) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    return (attrs.type == cudaMemoryTypeDevice || attrs.type == cudaMemoryTypeManaged) &&
           attrs.devicePointer == ptr;
  };

  for (auto const& range : ranges) {
    if (range.bytes == 0) { continue; }
    if (!pointer_accessible(range.ptr)) { return false; }
    if (range.bytes > 1 && !pointer_accessible(range.ptr + range.bytes - 1)) { return false; }
  }
  return true;
}

}  // namespace sirius::op::detail
