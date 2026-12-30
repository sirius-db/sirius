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
 * @file union_transfer.hpp
 * @brief Computes the multi-GPU bitwise OR of equally shaped byte arrays via
 *        @c sirius::op::detail::unite.
 *
 * Module interactions:
 * - @c accumulated_bloom_builder::finish is the intended production caller, passing each GPU's
 *   Bloom filter partial arrays in a @c union_request.
 * - @c sirius::memory::peer_islands computes the peer-accessible island identifiers passed via
 *   @c union_request::island_ids.
 * - @c sirius::op::detail::union_plan (declared in @c union_plan.hpp) groups members into
 *   peer-accessible islands, classifies the execution schedule (@c union_schedule), plans
 *   normalized internal chunks via @c plan_union_chunks, assigns chunk ownership and rotated
 *   peer-copy order, and splits islands only if device scratch is refused and zero-scratch GPU
 *   kernels cannot be used (either peer arrays are not directly readable from the chunk owner's
 *   GPU or Stage 2 requires GPU-OR on unmapped host memory).
 * - @c sirius::op::detail::unite (implemented in @c union_transfer.cu) acquires device scratch and
 *   pooled transfer streams/events from each member's @c cucascade::memory::memory_space (or from
 *   @c union_request::root_scratch and @c union_request::root_stream for the root member) and
 *   pinned host staging blocks from @c union_request::host (coalescing same-slab contiguous blocks
 *   into host runs).
 *
 * Execution schedules (using the vocabulary of @c union_plan.hpp and the Sirius glossary):
 * @c sirius::op::detail::unite builds normalized transfer chunks via @c plan_union_chunks (which
 * coalesces tiny caller chunks on large arrays, subdivides oversized chunks, and retries without
 * coalescing if coalesced scratch or the full pinned host window is refused) and executes the
 * schedule selected by @c union_plan::schedule:
 *
 * - @c union_schedule::SOLE_CONTRIBUTOR_BROADCAST (sole global contributor across `K >= 2`
 *   islands): zero Stage 1, zero device scratch, zero OR kernels. The sole contributor streams D2H
 *   into host slot 0 while the first local peer (if the contributing island has `M >= 2` members)
 *   and each remote island leader stream H2D from host slot 0 and chain source-driven P2P fanout
 *   to any remaining peers in their island.
 * - Sequential Stage 1 -> Stage 2 -> Stage 3 (@c union_schedule::SINGLE_ISLAND /
 *   @c union_schedule::MULTI_ISLAND), assigning global chunk `s` inside an island of `M` members
 *   to `members[s % M]`:
 *   1. Stage 1 (intra-island reduce-scatter): inside each island, each contributing member other
 *      than the chunk owner copies chunk `s` device-to-device into the owner's device scratch in
 *      rotated ring order (@c union_plan::island::sources_for), and the owner computes the bitwise
 *      OR of those scratch slots into its chunk on the GPU. When only one member of an island
 *      contributes, the other chunk owners copy directly from that contributor into their
 *      destination chunk without device scratch or an OR kernel. On tiny payloads (`<= 256 KiB`
 *      when peer arrays are verified directly readable from the chunk owner's GPU and, if Stage 2
 *      requires GPU-OR, pinned host blocks are device-mapped) or when a member's device scratch is
 *      refused and its peer arrays are verified directly readable, that member uses zero-scratch
 *      direct peer reads on the GPU instead of device scratch.
 *   2. Stage 2 (cross-island host exchange): across islands, each contributing island's chunk
 *      owner copies chunk `s` into its pinned host slot. When multiple islands contribute, each
 *      island's chunk owner copies the remote contributing slots from pinned host memory into its
 *      device scratch and computes their bitwise OR into its chunk on the GPU, or directly reads
 *      device-mapped pinned host memory via zero-scratch fused GPU kernels on tiny payloads
 *      (`<= 256 KiB`) or when device scratch is refused on a mapped host (provided peer arrays are
 *      also directly readable if Stage 1 OR is needed); when device scratch is refused and either
 *      peer arrays are not directly readable from the chunk owner's GPU or Stage 2 requires GPU-OR
 *      on unmapped pinned host memory, it falls back to @c union_plan::split and calling-thread
 *      host-side OR into an extra host slot. When only one island contributes, the other islands'
 *      chunk owners copy that host slot directly into their chunk.
 *   3. Stage 3 (intra-island all-gather): inside each island, every member other than the chunk
 *      owner (and other than a sole global contributor reported by @c union_plan::sole_contributor,
 *      which already holds the final union) copies the finished chunk device-to-device from the
 *      owner in rotated ring order.
 *
 * Staging the three phases sequentially avoids contending peer-to-peer transfers with host DMA on
 * the same root complexes and lets Stages 1 and 2 share one double-buffered scratch allocation per
 * chunk owner. Any stage with nothing to do is skipped: GPUs in a single peer-accessible island do
 * not touch host memory when device scratch succeeds or when device scratch is refused and all
 * peer arrays are verified directly readable from the chunk owner's GPU (staying intact via
 * zero-scratch peer-read GPU kernels); if device scratch is refused and peer arrays are not
 * directly readable (for example, plain @c cudaMalloc buffers outside the mutually granted memory
 * pool), the island splits via @c union_plan::split and reduces through pinned host memory in
 * Stage 2. GPUs in single-member islands run only Stage 2.
 */

#pragma once

#include "op/dynamic_filter/detail/union_plan.hpp"

#include <cuda/memory_resource>
#include <cuda/stream>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace cucascade::memory {
class fixed_size_host_memory_resource;
class memory_space;
}  // namespace cucascade::memory

namespace sirius::op::detail {

/**
 * @brief One GPU's arrays, stream, memory space, and contribution flag for
 *        @c sirius::op::detail::unite
 */
struct union_member {
  /**
   * @brief Non-null @c cucascade::memory::memory_space for this GPU
   *
   * Supplies the CUDA device ID for every member and allocates device scratch and transfer streams
   * for non-root members.
   */
  cucascade::memory::memory_space* space;

  /**
   * @brief Caller-provided CUDA stream ordering all prior writes, transfers performed by
   *        @c sirius::op::detail::unite, and subsequent frees of @c arrays
   */
  ::cuda::stream_ref stream;

  /**
   * @brief Borrowed span of writable device pointers, one per entry in @c union_request::shapes
   *
   * Each pointer for a non-zero-sized array must be non-null, 16-byte aligned, and point to a
   * writable byte range of `shapes[i].bytes` bytes that is disjoint from every other non-empty
   * array range in the request (both within this member and across members). Entries for
   * zero-sized arrays may be null.
   */
  std::span<std::byte* const> arrays;

  /**
   * @brief Whether this member's original input arrays may hold set bits
   *
   * @c false guarantees that all bytes of this member's original input arrays are zero before the
   * first @c sirius::op::detail::unite attempt. When retrying with the same @c union_request after
   * a joined @c accumulation_cuda_error, a non-contributing member's arrays may already hold bits
   * from the full union written by the earlier failed call, which remains valid for retry.
   */
  bool contributed;
};

/**
 * @brief Input specification for one @c sirius::op::detail::unite call
 *
 * All @c std::span fields are borrowed for the duration of the @c sirius::op::detail::unite call.
 */
struct union_request {
  /**
   * @brief Participating GPUs (between 1 and 255 entries, inclusive), indexed `0` to
   *        `members.size() - 1`
   */
  std::span<union_member const> members;

  /**
   * @brief One island identifier per member (`island_ids.size() == members.size()`)
   *
   * Members sharing an identifier must grant each other direct pool access in both directions (as
   * computed by @c sirius::memory::peer_islands or any finer grouping).
   */
  std::span<std::uint8_t const> island_ids;

  /**
   * @brief Size and chunking specification for each array (`shapes.size() == member.arrays.size()`
   *        for every entry in @c members)
   */
  std::span<union_shape const> shapes;

  /**
   * @brief 0-based index into @c members identifying the member on the calling thread's current GPU
   */
  std::size_t root;

  /**
   * @brief Caller-owned CUDA stream on the root GPU used to synchronize all non-root streams on
   *        completion
   */
  ::cuda::stream_ref root_stream;

  /**
   * @brief Device memory resource used to allocate merge scratch on the root GPU
   */
  ::cuda::mr::device_resource_ref root_scratch;

  /**
   * @brief Pinned fixed-size host memory resource supplying Stage 2 staging blocks
   *
   * May be null only when no Stage 2 host exchange occurs — that is, when all members belong to a
   * single peer-accessible island and either device scratch succeeds or peer arrays are directly
   * readable for zero-scratch GPU-OR. If device scratch is refused on an island whose peer arrays
   * are not directly readable from the chunk owner's GPU, Stage 2 host fallback is required and a
   * null @c host throws @c accumulation_invariant_error.
   */
  cucascade::memory::fixed_size_host_memory_resource* host;
};

/**
 * @brief Execution summary and workspace usage recorded by one @c sirius::op::detail::unite call
 */
struct union_report {
  std::uint8_t islands       = 0;      ///< Island count after any @c union_plan::split
  std::uint8_t host_inputs   = 0;      ///< Contributing islands copied to host; 0 without Stage 2
  std::uint8_t window_chunks = 0;      ///< Chunks in flight per host slot; 0 without Stage 2
  bool degraded              = false;  ///< True if scratch was refused or host window stepped down
  std::size_t host_window_bytes = 0;   ///< Total pinned host bytes held during Stage 2
  double host_or_ms             = 0;   ///< Calling-thread ms in degraded host-side bitwise ORs
  double host_wait_ms           = 0;   ///< Calling-thread ms waiting on transfers for host-side ORs
  std::vector<std::size_t> device_scratch_bytes;  ///< Tracked device scratch bytes per member
};

/**
 * @brief Makes every member's arrays in @p request equal to the bitwise OR of all members' arrays
 *
 * Returns once every member's arrays hold the complete bitwise-OR union.
 *
 * Workspace is acquired before any array transfers or bitwise-OR kernels are submitted, and
 * refused allocations are replaced where possible rather than failing the call. Normalized chunks
 * are planned via @c plan_union_chunks (coalescing tiny caller chunks on large arrays and
 * subdividing oversized chunks); if coalesced scratch or the full pinned host window is refused,
 * preparation retries automatically without coalescing before degrading. Two non-degraded
 * zero-scratch fast paths avoid device scratch altogether: @c
 * union_schedule::SOLE_CONTRIBUTOR_BROADCAST (sole global contributor across `K >= 2` islands,
 * using zero-scratch, zero-kernel pipelined broadcast) and tiny payloads (`<= 256 KiB`, using
 * zero-scratch GPU kernels when peer arrays are verified directly readable from the chunk owner's
 * GPU and, if Stage 2 requires GPU-OR, pinned host blocks are verified device-mapped). When a
 * member's device scratch is refused on an uncoalesced call, @c sirius::op::detail::unite keeps
 * that member's island intact and switches only that member to zero-scratch fused GPU kernels
 * whenever every required zero-scratch input is directly readable from that GPU (verified peer
 * arrays for Stage 1 and device-mapped pinned host memory for Stage 2); if either peer arrays are
 * not directly readable from that GPU or Stage 2 requires GPU-OR and pinned host blocks are not
 * device-mapped, it splits the refused member's multi-member island via @c union_plan::split into
 * single-member islands and combines contributing chunks on the calling thread in Stage 2 into one
 * extra pinned host output slot. The Stage 2 pinned host window starts sized for full-duplex
 * overlap (two chunks in flight per member of the largest island, capped at the total chunk count
 * and at 16) and steps down by one chunk at a time if refused, down to one chunk. Each degradation
 * replacement is logged and sets @c union_report::degraded to @c true. When no member contributed,
 * all arrays are zero-sized, or there is only one member, no data is copied.
 *
 * On normal return, and on every exception except @c unjoined_gpu_work, all array copies and
 * bitwise-OR kernels submitted by the call have completed and all workspace has been returned to
 * its allocators. Asynchronous device allocators (such as @c union_request::root_scratch or a
 * member's default stream-ordered pool) may still have stream-ordered scratch allocations or
 * deallocations pending on @c union_request::root_stream or internal transfer streams after return
 * or unwinding.
 *
 * @pre The GPU of `request.members[request.root]` is the calling thread's current CUDA device;
 *      all non-empty byte ranges referenced by @c union_member::arrays across all entries of
 *      @c union_request::members are writable and pairwise disjoint; every member's
 *      @c union_member::stream already orders all earlier writes to its @c union_member::arrays;
 *      no other thread accesses the arrays or streams during the call; if `request.host` is null,
 *      the request must not require Stage 2 host exchange (either initially or via fallback when
 *      device scratch is refused on an island whose peer arrays are not directly readable)
 *
 * @throw accumulation_invariant_error if @p request violates member, island, shape, or 16-byte
 *                                     alignment constraints, if byte counts overflow
 *                                     @c std::size_t, or if Stage 2 is needed (including after
 *                                     splitting a single island whose device scratch was refused
 *                                     and whose peer arrays are not directly readable) and
 *                                     `request.host` is null or has no fixed-size blocks; no array
 *                                     transfers or kernels were submitted
 * @throw cucascade::cuda_error if a CUDA event cannot be created during workspace preparation; no
 *                              array transfers or kernels were submitted
 * @throw rmm::cuda_error if a CUDA stream cannot be acquired during workspace preparation; no
 *                        array transfers or kernels were submitted
 * @throw accumulation_cuda_error if a CUDA call fails once transfers begin submitting; all
 *                                submitted transfers and kernels are joined before throwing and
 *                                workspace is returned to its allocators. Every array then holds
 *                                at least the bits of its original input (before the first
 *                                attempt) and at most the full bitwise-OR union of all original
 *                                inputs, so retrying with the same @p request completes the exact
 *                                union (an intermediate failed retry may drop bits merged during
 *                                a prior failed attempt, but never original input bits)
 * @throw unjoined_gpu_work if joining submitted GPU work after a failure also fails. The call has
 *                          then abandoned its workspace without freeing it, and the caller must
 *                          keep all @c union_member::arrays allocated
 *
 * @param[in] request Borrowed description of participating GPUs, island IDs, array shapes,
 *                    streams, and staging resources
 * @return Populated @c union_report on success, or @c std::nullopt (with no array transfers or
 *         kernels submitted and all workspace returned to its allocators) if and only if the
 *         pinned host window was refused at one chunk in flight or any other host or device
 *         allocation during preparation threw @c std::bad_alloc. Refused device scratch does not
 *         return @c std::nullopt; it switches the refused GPU to zero-scratch fused GPU kernels
 *         (when required peer arrays are directly readable and, if Stage 2 GPU-OR is needed,
 *         pinned host memory is device-mapped), or falls back to @c union_plan::split and
 *         calling-thread host-side OR otherwise
 */
[[nodiscard]] std::optional<union_report> unite(union_request const& request);

}  // namespace sirius::op::detail
