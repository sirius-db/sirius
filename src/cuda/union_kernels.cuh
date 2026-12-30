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
 * @file union_kernels.cuh
 * @brief Host declarations for GPU bitwise-OR kernels and device-mapped host pointer verification
 *        used by @c sirius::op::detail::unite.
 *
 * Kernel definitions live in @c src/cuda/union_kernels.cu so this header defines no non-inline
 * CUDA symbols. Provides host launchers for three 16-byte-vectorized (@c uint4) grid-stride
 * bitwise-OR kernels plus mapped-host verification:
 * - @c enqueue_or_chunk: merges contiguous device scratch slots copied by Stage 1 or Stage 2 into
 *   the chunk owner's destination array.
 * - @c enqueue_or_p2p_read: zero-scratch Stage 1 launcher that directly reads peer GPU arrays
 *   across mutual RMM async pool access (@c sirius::memory::peer_islands) using small by-value
 *   pointer batches (zero device metadata allocation).
 * - @c enqueue_or_zerocopy_host: zero-scratch Stage 2 launcher that directly reads device-mapped
 *   pinned host runs across arbitrary non-contiguous host block boundaries using verified
 *   @c cudaHostGetDevicePointer addresses (zero device scratch and zero device metadata
 *   allocation).
 * - @c try_resolve_mapped_host_pointer_on_current_device, @c try_resolve_mapped_host_pointer, and
 *   @c try_resolve_mapped_host_runs: verify whether host staging blocks are registered pinned host
 *   memory mapped on a GPU and clear any sticky CUDA error on unmapped hosts.
 */

#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace sirius::op::detail {

/**
 * @brief One contiguous host memory run verified within a single registered allocation slab
 */
struct host_run {
  std::byte* ptr    = nullptr;  ///< Starting host address of the run
  std::size_t bytes = 0;        ///< Total contiguous bytes in the run
};

/**
 * @brief One contiguous device-mapped pinned host run resolved for a specific GPU
 */
struct mapped_host_run {
  std::byte const* dev_ptr =
    nullptr;              ///< Device-accessible pointer from @c cudaHostGetDevicePointer
  std::size_t bytes = 0;  ///< Contiguous mapped bytes (multiple of @c sizeof(uint4))
};

/**
 * @brief One contiguous device byte range to probe for direct peer kernel accessibility
 */
struct peer_device_range {
  std::byte const* ptr = nullptr;  ///< Starting device pointer of the range
  std::size_t bytes    = 0;        ///< Byte length of the range
};

/**
 * @brief Launches the scratch-slot bitwise-OR kernel over one chunk of 16-byte words
 *
 * @pre @p bytes and @p slot_bytes are multiples of @c sizeof(uint4) and the owning GPU is current
 *
 * @throw accumulation_cuda_error if a pending CUDA error exists or launching the kernel fails
 *
 * @param[in,out] chunk      The chunk owner's destination chunk, which receives the union
 * @param[in]     scratch    First source slot; slot `i` starts at `i * slot_bytes` bytes
 * @param[in]     slot_bytes Stride between consecutive source slots, in bytes
 * @param[in]     sources    Number of filled source slots
 * @param[in]     bytes      Size of @p chunk in bytes
 * @param[in]     stream     CUDA stream of the chunk owner
 */
void enqueue_or_chunk(std::byte* chunk,
                      std::byte const* scratch,
                      std::size_t slot_bytes,
                      std::size_t sources,
                      std::size_t bytes,
                      cudaStream_t stream);

/**
 * @brief Launches the zero-scratch Stage 1 peer-read bitwise-OR kernel over one or more peer
 *        device chunks in fixed-size by-value pointer batches
 *
 * @pre @p bytes is a multiple of @c sizeof(uint4), every pointer is 16-byte aligned, every peer
 *      buffer is readable from the active GPU via mutual RMM pool access, and the owner GPU is
 *      current
 *
 * @throw accumulation_cuda_error if a pending CUDA error exists or launching the kernel fails
 *
 * @param[in,out] chunk       The chunk owner's destination chunk, which receives the union
 * @param[in]     peer_chunks Peer device chunk pointers to read and OR directly into @p chunk
 * @param[in]     bytes       Size of @p chunk in bytes
 * @param[in]     stream      CUDA stream of the chunk owner
 */
void enqueue_or_p2p_read(std::byte* chunk,
                         std::span<std::byte const* const> peer_chunks,
                         std::size_t bytes,
                         cudaStream_t stream);

/**
 * @brief Launches the zero-scratch Stage 2 mapped-host bitwise-OR kernel over one or more
 *        device-mapped remote host slots
 *
 * Walks aligned sub-spans bounded by the minimum remaining length across the active batch of
 * remote slots' @c mapped_host_run lists. When a slot's blocks coalesced into a single contiguous
 * run, the entire chunk executes in a single kernel launch; fragmented multi-block slots split
 * cleanly along run boundaries with zero device metadata allocation.
 *
 * @pre @p bytes is a multiple of @c sizeof(uint4), each entry in @p remote_slots covers at least
 *      @p bytes across its @c mapped_host_run spans (with each run aligned to @c sizeof(uint4)),
 *      all @c mapped_host_run::dev_ptr pointers were resolved for the active GPU via
 *      @c try_resolve_mapped_host_runs, and the owner GPU is current
 *
 * @throw accumulation_cuda_error if a pending CUDA error exists or launching the kernel fails
 *
 * @param[in,out] chunk        The chunk owner's destination chunk, which receives the union
 * @param[in]     remote_slots One span of @c mapped_host_run entries per remote contributing slot
 * @param[in]     bytes        Size of @p chunk in bytes
 * @param[in]     stream       CUDA stream of the chunk owner
 */
void enqueue_or_zerocopy_host(std::byte* chunk,
                              std::span<std::span<mapped_host_run const> const> remote_slots,
                              std::size_t bytes,
                              cudaStream_t stream);

/**
 * @brief Resolves a host pointer to its device-accessible pointer on the calling thread's current
 *        CUDA device via @c cudaPointerGetAttributes and @c cudaHostGetDevicePointer
 *
 * Verifies registered pinned-host attributes (`attrs.type == cudaMemoryTypeHost`) in addition to
 * @c cudaHostGetDevicePointer because on Blackwell + Linux HMM @c cudaHostGetDevicePointer alone
 * can succeed for unregistered pageable @c malloc memory. Clears any sticky CUDA error via
 * @c cudaGetLastError on failure.
 *
 * @param[in] host_ptr Host memory pointer to probe on the active device
 * @return 16-byte-aligned device pointer on success, or @c std::nullopt if unmapped or misaligned
 */
[[nodiscard]] std::optional<std::byte const*> try_resolve_mapped_host_pointer_on_current_device(
  void* host_ptr) noexcept;

/**
 * @brief Resolves a host pointer to its device-accessible pointer on @p device via
 *        @c cudaPointerGetAttributes and @c cudaHostGetDevicePointer
 *
 * Selects @p device with @c scoped_device_noexcept and delegates to
 * @c try_resolve_mapped_host_pointer_on_current_device. Clears any sticky CUDA error via
 * @c cudaGetLastError if @p host_ptr is not registered pinned host memory mapped on @p device or
 * if selecting @p device fails.
 *
 * @param[in] device   CUDA device ID on which the pointer will be dereferenced
 * @param[in] host_ptr Host memory pointer to probe
 * @return 16-byte-aligned device pointer on success, or @c std::nullopt if unmapped or misaligned
 */
[[nodiscard]] std::optional<std::byte const*> try_resolve_mapped_host_pointer(
  int device, void* host_ptr) noexcept;

/**
 * @brief Resolves every @c host_run in @p runs to a device-accessible @c mapped_host_run on
 *        @p device
 *
 * Verifies pinned-host attributes, device mapping, 16-byte alignment, @c sizeof(uint4)
 * divisibility, and for multi-block coalesced runs verifies that the tail block maps to the
 * expected offset within the same contiguous device mapping. Clears any sticky CUDA error via
 * @c cudaGetLastError on failure.
 *
 * @param[in] device      CUDA device ID on which zero-scratch Stage 2 kernels will execute
 * @param[in] runs        Host staging runs built from pinned window blocks
 * @param[in] block_bytes Size of one pinned host block in bytes
 * @return Parallel vector of @c mapped_host_run entries if all runs are device-mapped on
 *         @p device, or @c std::nullopt otherwise
 */
[[nodiscard]] std::optional<std::vector<mapped_host_run>> try_resolve_mapped_host_runs(
  int device, std::span<host_run const> runs, std::size_t block_bytes);

/**
 * @brief Checks whether every non-empty @p ranges entry is directly readable by kernels executing
 *        on @p accessor_device
 *
 * Selects @p accessor_device via @c scoped_device_noexcept and queries
 * @c cudaPointerGetAttributes for the start and last byte of each non-empty range, verifying that
 * the pointer is 16-byte aligned, has type @c cudaMemoryTypeDevice or @c cudaMemoryTypeManaged,
 * and resolves to a non-null matching @c cudaPointerAttributes::devicePointer on
 * @p accessor_device. This distinguishes mutual RMM async pool allocations (directly readable by
 * peer kernels) from plain @c cudaMalloc allocations without peer access (where
 * @c cudaMemcpyPeerAsync succeeds while @c devicePointer is null on the peer). Clears any sticky
 * CUDA error on failure.
 *
 * @param[in] accessor_device CUDA device ID that would execute @c enqueue_or_p2p_read
 * @param[in] ranges          Peer device byte ranges to verify
 * @return @c true if every non-empty range is directly readable from @p accessor_device, @c false
 *         otherwise
 */
[[nodiscard]] bool are_peer_device_ranges_accessible(
  int accessor_device, std::span<peer_device_range const> ranges) noexcept;

}  // namespace sirius::op::detail
