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
 * @brief Makes equally shaped byte arrays on several GPUs equal to their bitwise OR.
 *
 * `accumulated_bloom_builder::finish` is the only production caller: its arrays are the per-GPU
 * Bloom partials. Using the vocabulary of `union_plan.hpp`, `unite` numbers the chunks across all
 * arrays and runs up to three sequential stages, assigning global chunk `s` inside an island of `M`
 * members to `members[s % M]`:
 *
 * 1. Reduce-scatter: inside an island, each contributing member other than the chunk's owner copies
 *    chunk `s` device to device into the owner's scratch in rotated ring order, and the owner ORs
 *    those slots into its chunk on the GPU. When a single member of an island contributes, the
 *    other chunk owners copy directly from that contributor into their destination chunk without
 *    scratch or an OR kernel.
 * 2. Cross: between islands, each contributing island's chunk owner copies chunk `s` into its
 *    pinned host slot. When several islands contribute, each island's chunk owner copies the remote
 *    contributing slots from pinned host memory into its device scratch and ORs them into its chunk
 *    on the GPU; when a single island contributes, the other islands' chunk owners copy that slot
 *    directly into their chunk.
 * 3. All-gather: inside an island, every member other than the chunk's owner (and other than a sole
 *    global contributor, which already holds the union) copies the finished chunk device to device
 *    from the owner in rotated ring order.
 *
 * Staging the three phases sequentially avoids contending peer-to-peer transfers with host DMA on
 * the same root complexes and lets Stages 1 and 2 share one double-buffered scratch allocation per
 * chunk owner. A stage with nothing to do is skipped: GPUs that all reach each other never touch
 * the host unless device scratch is refused, and GPUs in single-member islands use only the cross
 * stage.
 */

#pragma once

#include <rmm/resource_ref.hpp>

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
 * @brief One GPU's copy of the arrays.
 */
struct union_member {
  cucascade::memory::memory_space* space;  ///< The GPU's space; scratch and streams come from it
  ::cuda::stream_ref stream;  ///< Orders every use and every free of this member's arrays
  /// One 16-byte-aligned pointer per nonzero-sized array; may be null for an array of no bytes
  std::span<std::byte* const> arrays;
  bool contributed;  ///< False promises that the arrays are all zero
};

/**
 * @brief The size of one array, identical on every member, and the size of its transfer chunks.
 */
struct union_shape {
  std::size_t bytes;        ///< A multiple of 16
  std::size_t chunk_bytes;  ///< A nonzero multiple of 16
};

/**
 * @brief Everything one `unite` call works on. All spans are borrowed for the call.
 */
struct union_request {
  std::span<union_member const> members;
  /// One island id per member. Members with equal ids must have pool access to each other
  /// (`sirius::memory::peer_islands`, or any finer grouping).
  std::span<std::uint8_t const> island_ids;
  std::span<union_shape const> shapes;          ///< One per array
  std::size_t root;                             ///< The member on the calling thread's current GPU
  ::cuda::stream_ref root_stream;               ///< A stream of the root GPU owned by the caller
  rmm::device_async_resource_ref root_scratch;  ///< Allocates the root's merge scratch
  /// Pinned fixed-size blocks for the cross stage; may be null when the islands never cross
  cucascade::memory::fixed_size_host_memory_resource* host;
};

/**
 * @brief What one `unite` call did and the workspace it held.
 */
struct union_report {
  std::uint8_t islands          = 0;  ///< Islands after any split
  std::uint8_t host_inputs      = 0;  ///< Islands that copied to the host; 0 without a cross stage
  std::uint8_t window_chunks    = 0;  ///< Chunks in flight per host slot; 0 without a cross stage
  bool degraded                 = false;  ///< Device scratch was refused or the window stepped down
  std::size_t host_window_bytes = 0;      ///< Pinned bytes held
  double host_or_ms             = 0;      ///< Time the calling thread spent in fallback host ORs
  double host_wait_ms           = 0;  ///< Time it waited for the transfers fallback host ORs read
  std::vector<std::size_t> device_scratch_bytes;  ///< Per member: its tracked scratch charge
};

/**
 * @brief Makes every member's arrays equal to the bitwise OR of all members' arrays and returns
 * once every array is complete.
 *
 * Workspace is acquired before anything is submitted, and what is refused is replaced rather than
 * failing the call. When any member's device scratch is refused, its multi-member island is split
 * into single-member islands and the cross stage combines contributing chunks on the calling thread
 * into one extra pinned output slot instead of using device scratch. A pinned window sized for
 * full-duplex overlap (two chunks in flight per member of the largest island, capped at the chunk
 * count and at 16) steps down by one chunk at a time if refused, down to one. Each replacement is
 * logged and reported as `degraded`. When nothing was contributed, or there is one member, nothing
 * is copied.
 *
 * On return, and on every exception but `unjoined_gpu_work`, nothing the call submitted is pending
 * and its workspace is released.
 *
 * @pre The root's GPU is current; every member's stream already orders all earlier writes of its
 * arrays; no other thread uses the arrays or streams
 * @throw accumulation_invariant_error if the request is inconsistent, or the cross stage is needed
 * and @p request.host has no fixed-size blocks; nothing was submitted
 * @throw cucascade::cuda_error if an event cannot be created while the workspace is prepared;
 * nothing was submitted
 * @throw rmm::cuda_error if a stream cannot be acquired while the workspace is prepared; nothing
 * was submitted
 * @throw accumulation_cuda_error if a CUDA call fails once transfers are being submitted; the
 * submitted work is joined first. Every array then holds at least its earlier bits and at most the
 * union, so a later call over the same request completes it
 * @throw unjoined_gpu_work if that join fails. The call has then abandoned its workspace without
 * freeing it, and the caller must keep the arrays allocated
 * @param request The arrays and where they live
 * @return The report, or `std::nullopt`, with nothing submitted and nothing held, iff the pinned
 * window was refused at one chunk in flight or any other allocation of the preparation, on the host
 * or on a device, threw `std::bad_alloc`. Refused device scratch is not such a case: it moves the
 * combine to pinned host memory with zero device scratch on the refused GPU
 */
[[nodiscard]] std::optional<union_report> unite(union_request const& request);

}  // namespace sirius::op::detail
