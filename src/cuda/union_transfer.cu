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
 * @file union_transfer.cu
 * @brief Implements @c sirius::op::detail::unite for multi-GPU array bitwise-OR exchange.
 *
 * Internal structure:
 * - @c validate checks structural, alignment, and size invariants of @c union_request.
 * - @c union_run builds a @c union_plan and normalized @c union_chunk list via
 *   @c plan_union_chunks, acquires per-GPU @c device_workspace allocations, pooled streams
 *   (@c runtime_stream_pool), pooled events (@c runtime_event_pool), and pinned host blocks with
 *   same-slab host run coalescing, and executes either the zero-scratch port-disjoint
 *   @c union_schedule::SOLE_CONTRIBUTOR_BROADCAST fast path or sequential Stage 1
 *   (reduce-scatter), Stage 2 (cross-island host exchange), and Stage 3 (all-gather).
 * - Bitwise OR runs via @c enqueue_or_chunk (device scratch), zero-scratch @c enqueue_or_p2p_read
 *   / @c enqueue_or_zerocopy_host (OOM degradation and tiny `<= 256 KiB` mapped-host payloads), or
 *   calling-thread @c or_host_spans (unmapped-host degraded fallback).
 * - @c join_on_failure_on_devices host-synchronizes every stream touched by @c union_run if
 *   submission or completion fails.
 */

#include "cuda/device_copy_batch.hpp"
#include "cuda/union_kernels.cuh"
#include "memory/held_gpu_memory.hpp"
#include "memory/runtime_event_pool.hpp"
#include "memory/runtime_stream_pool.hpp"

#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>

#include <cuda.h>
#include <cuda/accumulation_cuda.cuh>
#include <cuda/utility>

#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <log/logging.hpp>
#include <op/dynamic_filter/detail/accumulated_bloom_builder.hpp>
#include <op/dynamic_filter/detail/union_plan.hpp>
#include <op/dynamic_filter/detail/union_transfer.hpp>
#include <op/dynamic_filter/dynamic_filter_replica_reservation.hpp>
#include <sirius/exception.hpp>
#include <telemetry/nvtx.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace sirius::op::detail {

namespace {

using sirius::memory::held_gpu_memory;
using event_lease  = sirius::memory::runtime_event_pool::lease;
using stream_lease = sirius::memory::runtime_stream_pool::lease;

/// Maximum total payload size that bypasses device scratch allocation via zero-scratch GPU kernels
/// (when pinned host blocks are verified device-mapped on every uploading chunk owner).
constexpr std::size_t tiny_zero_scratch_bytes = std::size_t{256} << 10;

/**
 * @brief Reports whether @p stream resolves relative to the calling thread's current CUDA device
 *
 * Non-default streams created on a specific GPU carry their owning context in the handle, whereas
 * @c nullptr, @c cudaStreamLegacy, and @c cudaStreamPerThread resolve against the thread's active
 * device and therefore require selecting the owning GPU before submission or synchronization.
 *
 * @param[in] stream CUDA stream handle to classify
 * @return @c true if @p stream is device-relative, @c false otherwise
 */
[[nodiscard]] constexpr bool is_device_relative(cudaStream_t stream) noexcept
{
  return stream == nullptr || stream == cudaStreamLegacy || stream == cudaStreamPerThread;
}

/**
 * @brief Conditional wrapper around @c scoped_device that switches GPUs only when @p condition is
 *        @c true
 */
class scoped_device_if {
 public:
  scoped_device_if(bool condition, int device, char const* call)
  {
    if (condition) { _guard.emplace(device, call); }
  }

  scoped_device_if(scoped_device_if const&)            = delete;
  scoped_device_if& operator=(scoped_device_if const&) = delete;

 private:
  std::optional<scoped_device> _guard;
};

/**
 * @brief Multiplies two sizes with overflow checking
 *
 * @throw accumulation_invariant_error if `left * right` overflows @c std::size_t
 *
 * @param[in] left  First factor
 * @param[in] right Second factor
 * @return Product of @p left and @p right
 */
[[nodiscard]] std::size_t checked_multiply(std::size_t left, std::size_t right)
{
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
    throw accumulation_invariant_error{"array union byte count overflow"};
  }
  return left * right;
}

/**
 * @brief Combines equal-sized host byte spans into @p output via bitwise OR
 *
 * Processes data in 16 KiB L1-resident tiles so every input pass stays in L1 cache and writes
 * @p output once.
 *
 * @pre `!inputs.empty()` and every span in @p inputs has size `output.size()`
 *
 * @param[in]  inputs Equal-sized host input byte spans to combine
 * @param[out] output Destination host byte span receiving the bitwise OR
 */
void or_host_spans(std::span<std::span<std::byte const> const> inputs,
                   std::span<std::byte> output) noexcept
{
  constexpr std::size_t tile_bytes = std::size_t{16} << 10;
  constexpr std::size_t tile_words = tile_bytes / sizeof(std::uint64_t);
  alignas(64) std::array<std::uint64_t, tile_words> tile{};

  auto const total = output.size();
  for (std::size_t offset = 0; offset < total; offset += tile_bytes) {
    auto const count      = std::min(tile_bytes, total - offset);
    auto const words      = count / sizeof(std::uint64_t);
    auto const word_bytes = words * sizeof(std::uint64_t);
    if (word_bytes != 0) {
      std::memcpy(tile.data(), inputs[0].data() + offset, word_bytes);
      for (std::size_t src_idx = 1; src_idx < inputs.size(); ++src_idx) {
        auto const* const src = inputs[src_idx].data() + offset;
        for (std::size_t word = 0; word < words; ++word) {
          std::uint64_t value = 0;
          std::memcpy(&value, src + word * sizeof(std::uint64_t), sizeof(value));
          tile[word] |= value;
        }
      }
      std::memcpy(output.data() + offset, tile.data(), word_bytes);
    }
    for (std::size_t tail = word_bytes; tail < count; ++tail) {
      auto combined = inputs[0][offset + tail];
      for (std::size_t src_idx = 1; src_idx < inputs.size(); ++src_idx) {
        combined |= inputs[src_idx][offset + tail];
      }
      output[offset + tail] = combined;
    }
  }
}

/**
 * @brief Direction of a batched copy between device memory and pinned host blocks
 */
enum class copy_direction : std::uint8_t {
  DEVICE_TO_HOST,  ///< Copy from device memory into pinned host blocks
  HOST_TO_DEVICE   ///< Copy from pinned host blocks into device memory
};

/**
 * @brief Synchronization policy before a Stage 2 download reuses a host window slot
 */
enum class window_reuse_wait : std::uint8_t {
  NONE,           ///< Rely on calling-thread synchronization in the degraded host-OR loop
  REMOTE_UPLOADS  ///< Wait on device events from previous remote uploads before reusing the slot
};

/**
 * @brief Outcome of workspace preparation in @c union_run::prepare
 */
enum class prepare_status : std::uint8_t {
  READY,                     ///< Workspace acquired; ready to submit
  RETRY_WITHOUT_COALESCING,  ///< Coalesced slot size was refused or stepped down; retry uncoalesced
  RETRY_UNMAPPED_HOST,       ///< Window blocks failed mapped-host resolution; retry host-combine
  REFUSED                    ///< Minimum pinned host window was refused
};

/**
 * @brief Outcome of building one island in @c union_run::try_build_island
 */
enum class island_build_status : std::uint8_t {
  BUILT,                     ///< Island workspace built (normal or zero-scratch on refused member)
  RETRY_WITHOUT_COALESCING,  ///< Coalesced scratch refused; retry with caller chunk size
  REFUSED_NEEDS_SPLIT        ///< Scratch refused and zero-scratch kernels unavailable; split island
};

/**
 * @brief Raw and reservation-tracked scratch byte counts for one member
 */
struct scratch_size {
  std::size_t raw_bytes;  ///< Unaligned scratch allocation size in bytes
  std::size_t charge;     ///< Reservation-tracked allocation charge in bytes
};

/**
 * @brief Per-GPU streams and scratch allocation for one @c member_state
 *
 * Pooled streams are held in @c leased_streams in exact acquisition order and released in that
 * same order inside @c ~device_workspace so FIFO pools do not swap stream roles across calls
 * (which can serialize copy engines on Blackwell). @c scratch is freed before @c scratch_lease
 * releases its reservation, with @c device selected via @c scoped_device_noexcept.
 */
struct device_workspace {
  int device;                                ///< CUDA device ID owning these resources
  cudaStream_t ingress  = nullptr;           ///< Carries Stage 1 peer copies into @c scratch
  cudaStream_t download = nullptr;           ///< Owner-to-host transfer stream
  cudaStream_t upload   = nullptr;           ///< Host-to-owner transfer stream
  cudaStream_t s3_peer  = nullptr;           ///< Source-driven P2P fanout stream for broadcast
  std::vector<stream_lease> leased_streams;  ///< Pooled streams in exact FIFO acquisition order
  std::optional<held_gpu_memory::scope> scratch_lease;  ///< Absent for root
  std::unique_ptr<rmm::device_buffer> scratch;          ///< Shared by Stage 1 and Stage 2 GPU-OR

  /**
   * @brief Constructs an empty workspace bound to CUDA device @p gpu
   *
   * @param[in] gpu CUDA device ID that owns all streams and scratch stored in this workspace
   */
  explicit device_workspace(int gpu) noexcept : device{gpu} {}

  device_workspace(device_workspace const&)            = delete;
  device_workspace& operator=(device_workspace const&) = delete;

  /**
   * @brief Transfers ownership of streams and scratch from @p other and disengages @p other
   *
   * Disengages @p other so @c ~device_workspace skips switching CUDA devices for the moved-from
   * instance.
   *
   * @param[in,out] other Source @c device_workspace whose resources are moved out
   */
  device_workspace(device_workspace&& other) noexcept
    : device{other.device},
      ingress{std::exchange(other.ingress, nullptr)},
      download{std::exchange(other.download, nullptr)},
      upload{std::exchange(other.upload, nullptr)},
      s3_peer{std::exchange(other.s3_peer, nullptr)},
      leased_streams{std::move(other.leased_streams)},
      scratch_lease{std::move(other.scratch_lease)},
      scratch{std::move(other.scratch)}
  {
    // Disengage moved-from optionals so ~device_workspace() skips switching CUDA devices.
    other.scratch_lease.reset();
    other.leased_streams.clear();
  }

  device_workspace& operator=(device_workspace&&) noexcept = delete;

  /**
   * @brief Frees @c scratch before detaching @c scratch_lease (with @c device selected via
   *        @c scoped_device_noexcept) and releases pooled streams in exact acquisition order
   */
  ~device_workspace() noexcept
  {
    if (scratch || scratch_lease) {
      scoped_device_noexcept guard{device};
      scratch.reset();
      // The reservation is detached only after the scratch it accounts for is freed.
      scratch_lease.reset();
    }
    // Release pooled transfer streams in acquisition order so FIFO pools do not swap D2H/H2D
    // stream roles on consecutive calls (which can serialize copy engines on Blackwell).
    for (auto& lease : leased_streams) {
      lease.reset();
    }
  }

  /**
   * @brief Acquires a pooled stream from @p space and records its lease in acquisition order
   *
   * @param[in] space GPU memory space whose stream pool supplies the stream
   * @return Raw @c cudaStream_t handle of the newly acquired pooled stream
   */
  [[nodiscard]] cudaStream_t acquire_pooled_stream(cucascade::memory::memory_space const& space)
  {
    leased_streams.push_back(sirius::memory::runtime_stream_pool::acquire(space));
    return leased_streams.back().get().get();
  }

  /**
   * @brief Frees @c scratch and detaches @c scratch_lease with @c device current
   */
  void release_scratch() noexcept
  {
    if (!scratch && !scratch_lease) { return; }
    scoped_device_noexcept guard{device};
    scratch.reset();
    scratch_lease.reset();
  }

  /**
   * @brief Releases one pooled stream matching @p handle from @c leased_streams and clears
   *        @p handle
   *
   * If @p handle is a non-pooled stream (such as the caller's root stream), clears @p handle
   * without modifying @c leased_streams.
   *
   * @param[in,out] handle Raw stream handle to clear and return to its pool if leased
   */
  void release_pooled_stream(cudaStream_t& handle) noexcept
  {
    if (handle == nullptr) { return; }
    auto const target = std::exchange(handle, nullptr);
    auto const it     = std::ranges::find_if(
      leased_streams, [target](stream_lease const& lease) { return lease.get().get() == target; });
    if (it != leased_streams.end()) {
      it->reset();
      leased_streams.erase(it);
    }
  }

  /**
   * @brief Releases speculatively acquired scratch streams when a member switches to zero-scratch
   *
   * Preserves @c download when @c ingress was aliased to @c download.
   *
   * @param[in] drop_ingress Whether to clear @c ingress and release its lease if distinct from
   *                         @c download
   * @param[in] drop_upload  Whether to clear @c upload and release its lease
   */
  void release_unused_scratch_streams(bool drop_ingress, bool drop_upload) noexcept
  {
    if (drop_ingress && ingress != nullptr) {
      if (ingress != download) {
        release_pooled_stream(ingress);
      } else {
        ingress = nullptr;
      }
    }
    if (drop_upload && upload != nullptr) { release_pooled_stream(upload); }
  }

  /**
   * @brief Returns the raw CUDA stream handle for @c download
   *
   * @pre `download != nullptr`
   *
   * @return Raw @c cudaStream_t handle of @c download
   */
  [[nodiscard]] cudaStream_t download_stream() const noexcept
  {
    assert(download != nullptr);
    return download;
  }

  /**
   * @brief Returns the raw CUDA stream handle for @c upload
   *
   * @pre `upload != nullptr`
   *
   * @return Raw @c cudaStream_t handle of @c upload
   */
  [[nodiscard]] cudaStream_t upload_stream() const noexcept
  {
    assert(upload != nullptr);
    return upload;
  }
};

/**
 * @brief One member's workspace inside an @c island_state
 *
 * Holds the member's @c device_workspace, transfer roles, synchronization events, and monotonic
 * turn counters on its own GPU.
 */
struct member_state {
  int device;                                 ///< CUDA device ID for this member
  std::uint8_t member;                        ///< Member index in @c union_request::members
  std::size_t owned_chunks;                   ///< Number of chunks owned by this member
  std::vector<std::uint8_t> sources;          ///< Stage 1 contributing peers ORed through scratch
  std::optional<std::uint8_t> direct_source;  ///< Stage 1 direct peer when this island has 1 input
  std::size_t remote_slots = 0;               ///< Stage 2 remote contributing islands ORed on GPU
  std::size_t charge       = 0;               ///< Tracked device scratch bytes held
  bool zero_scratch_s1     = false;           ///< Stage 1 uses direct @c enqueue_or_p2p_read
  bool zero_scratch_s2     = false;           ///< Stage 2 uses direct @c enqueue_or_zerocopy_host
  std::vector<mapped_host_run>
    mapped_host_runs;  ///< Device-mapped host runs for @c zero_scratch_s2

  device_workspace ws;  ///< Per-GPU streams and scratch allocation

  event_lease ready;                         ///< Caller's writes on this member are complete
  event_lease root_scratch_ready;            ///< Root Stage-2-only scratch allocation landed
  std::vector<event_lease> s1_ingress_done;  ///< Per scratch buffer: Stage 1 peer copies landed
  std::vector<event_lease> s1_merged;        ///< Per scratch buffer: Stage 1 OR read the buffer
  event_lease stage1_done;                   ///< Stage 1 (and caller writes) finished on owner
  std::vector<event_lease> down_done;        ///< Per owner ring slot: chunk landed on host
  std::vector<event_lease> up_done;          ///< Per owner ring slot: host slot(s) landed on GPU
  std::vector<event_lease> s2_merged;        ///< Per scratch buffer: Stage 2 OR read the buffer
  event_lease download_settled;              ///< Stage 2 downloads finished on @c download
  event_lease upload_settled;                ///< Direct Stage 2 uploads finished on @c upload
  event_lease settled;                       ///< Owner's chunks hold final union for Stage 3

  std::size_t s1_count   = 0;  ///< Monotonic Stage 1 turn counter for double-buffered scratch slots
  std::size_t s2_count   = 0;  ///< Monotonic Stage 2 turn counter for double-buffered scratch slots
  std::size_t down_count = 0;  ///< Monotonic download turn counter indexing @c down_done
  std::size_t up_count   = 0;  ///< Monotonic upload turn counter indexing @c up_done

  /**
   * @brief Initializes a @c member_state with its transfer roles and an empty @c device_workspace
   *
   * @param[in] member_device       CUDA device ID owning this member's resources
   * @param[in] member_index        Member index in @c union_request::members
   * @param[in] owned               Number of global chunks owned by this member
   * @param[in] stage1_sources      Stage 1 contributing peers ORed through
   *                                @c device_workspace::scratch
   * @param[in] single_source       Stage 1 direct peer when this island has one contributor, or
   *                                @c std::nullopt
   * @param[in] stage2_remote_slots Number of Stage 2 remote contributing islands ORed on GPU
   */
  member_state(int member_device,
               std::uint8_t member_index,
               std::size_t owned,
               std::vector<std::uint8_t> stage1_sources,
               std::optional<std::uint8_t> single_source,
               std::size_t stage2_remote_slots)
    : device{member_device},
      member{member_index},
      owned_chunks{owned},
      sources{std::move(stage1_sources)},
      direct_source{single_source},
      remote_slots{stage2_remote_slots},
      ws{member_device}
  {
  }

  member_state(member_state const&)                = delete;
  member_state& operator=(member_state const&)     = delete;
  member_state(member_state&&) noexcept            = default;
  member_state& operator=(member_state&&) noexcept = delete;
  ~member_state() noexcept                         = default;
};

/**
 * @brief One island's members and cross-island transfer role
 */
struct island_state {
  std::vector<member_state> members;  ///< Members in @c union_plan::island order
  bool contributes        = false;    ///< Whether any member of this island contributed data
  bool input              = false;  ///< Whether this island copies its chunks to pinned host memory
  bool uploads            = false;  ///< Whether this island receives chunks from pinned host memory
  std::size_t input_index = 0;      ///< Position among islands with @c input set

  island_state()                                   = default;
  island_state(island_state const&)                = delete;
  island_state& operator=(island_state const&)     = delete;
  island_state(island_state&&) noexcept            = default;
  island_state& operator=(island_state&&) noexcept = delete;

  /**
   * @brief Reports whether this island requires Stage 3 intra-island all-gather
   *
   * @param[in] crosses_host Whether Stage 2 exchanges chunks across islands through host memory
   * @return True if this island has at least two members and receives or contributes data
   */
  [[nodiscard]] bool needs_allgather(bool crosses_host) const noexcept
  {
    return members.size() >= 2 && (crosses_host || contributes);
  }

  /**
   * @brief Returns the position within @c members that owns global chunk @p sequence
   *
   * @pre `!members.empty()`
   *
   * @param[in] sequence Global chunk sequence index
   * @return 0-based index into @c members owning @p sequence
   */
  [[nodiscard]] std::size_t owner_position(std::size_t sequence) const noexcept
  {
    return sequence % members.size();
  }

  /**
   * @brief Returns the member that owns global chunk @p sequence
   *
   * @pre `!members.empty()`
   *
   * @param[in] sequence Global chunk sequence index
   * @return Mutable reference to the owning @c member_state
   */
  [[nodiscard]] member_state& owner_of(std::size_t sequence) noexcept
  {
    return members[owner_position(sequence)];
  }
};

/**
 * @brief One island's fused H2D receiver and source-driven intra-island P2P fanout targets for
 *        @c union_schedule::SOLE_CONTRIBUTOR_BROADCAST
 */
struct broadcast_receiver {
  std::size_t island_index = 0;        ///< Island row in @c _last_up tracking H2D completion
  member_state* h2d_leader = nullptr;  ///< Receives host slot 0 via H2D on its upload stream
  std::vector<member_state*>
    p2p_peers;  ///< Receive chunks via source-driven P2P from @c h2d_leader
};

/**
 * @brief A CUDA stream paired with its owning GPU
 *
 * Pairing each stream with @c device allows @c join_on_failure_on_devices to select the owning GPU
 * before synchronizing device-relative streams.
 */
struct device_stream {
  ::cuda::stream_ref stream;  ///< Stream to which work may have been submitted
  int device;                 ///< CUDA device ID owning @c stream
};

/**
 * @brief One non-root stream joined into @c union_request::root_stream by @c union_run::wait
 */
struct completion_target {
  ::cuda::stream_ref stream;  ///< Non-root stream to wait on
  int device;                 ///< CUDA device ID owning @c stream
  std::size_t member;         ///< Member index in @c union_request::members
  event_lease completed;      ///< Event recorded on @c stream during @c union_run::wait
};

/**
 * @brief Execution state and submission schedules for one @c sirius::op::detail::unite call
 *
 * Ordering rules across global chunk index `s`, per-owner turn `k`, `buf = k % 2`, and
 * `win = s % _host_window.chunks`:
 * - @c SOLE_CONTRIBUTOR_BROADCAST (sole global contributor across @c K >= 2 islands): zero Stage 1,
 *   zero device scratch, zero OR kernels. The sole contributor streams D2H into host slot
 *   `(win, 0)` after waiting on every receiver's `_last_up.at(island, win)` from
 *   `s - _host_window.chunks`; the local peer (if the contributing island has `M >= 2`) and each
 *   remote island leader receive H2D from `(win, 0)` and chain source-driven P2P fanout on
 *   @c s3_peer to any remaining peers in their island.
 * - Sequential Stage 1 -> 2 -> 3 (@c SINGLE_ISLAND / @c MULTI_ISLAND):
 * - Stage 1 (intra-island reduce-scatter): owner `u = I[s % |I|]` refills `u.ws.scratch[buf]` on
 *   `u.ws.ingress` only after `u.s1_merged[buf]` from `u`'s previous turn `k - 2`, and `u`'s
 *   stream ORs `u.ws.scratch[buf]` into `u`'s chunk after `u.s1_ingress_done[buf]` (or reads peers
 *   directly via @c enqueue_or_p2p_read when @c zero_scratch_s1 is set).
 * - Stage 2 (cross-island exchange): ordered after Stage 1 (and caller zero-fills/writes) via
 *   `u.stage1_done`, which also ensures `u.ws.scratch` is idle before Stage 2 reuses it.
 *   - Normal GPU-OR path (`!_host_combine`): contributing owner `u_q` refills host slot `(win, q)`
 *     only after `_last_up.at(p, win)` of every uploading island `p != q` from
 *     `s - _host_window.chunks`. Uploading owner `u_p` copies remote slots into
 *     `u_p.ws.scratch[buf]` after `u_p.s2_merged[buf]` and each `_last_down.at(r, win)`, then ORs
 *     them into `u_p`'s chunk on `u_p`'s stream after `_last_up.at(p, win)` and (when `I_p`
 *     contributes) `_last_down.at(p, win)` (or directly reads mapped host runs via
 *     @c enqueue_or_zerocopy_host when @c zero_scratch_s2 is set).
 *   - Degraded unmapped host-OR path (@c _host_combine): the calling thread synchronizes
 *     `_last_down.at(q, win)` and (for `s >= _host_window.chunks`) `_last_up.at(p, win)`, ORs
 *     slots `0 .. _inputs - 1` into slot @c _inputs, and uploads slot @c _inputs into `u_p`'s
 *     chunk on `u_p.ws.upload`.
 * - Stage 3 (intra-island all-gather): every non-owner `v != u` in `I` waits once on `u.settled`
 *   recorded on `u`'s stream, then peer-copies each chunk `s` owned by `u`.
 */
class union_run {
 public:
  /**
   * @brief Constructs a @c union_run bound to @p request
   *
   * @param[in] request Borrowed union request describing members, islands, shapes, and streams
   */
  explicit union_run(union_request const& request) : _request{request}
  {
    _report.device_scratch_bytes.assign(request.members.size(), 0);
  }

  /**
   * @brief Plans transfer roles and acquires all workspace without submitting array transfers or
   *        kernels
   *
   * Uses the non-degraded tiny-payload zero-scratch fast path when total payload bytes are at most
   * @c tiny_zero_scratch_bytes and pinned host blocks are verified device-mapped on uploading
   * owners. Non-root islands (and non-root members of the root's island) acquire scratch before
   * the root so @c union_request::root_scratch is queried at most once even if another GPU
   * triggers degradation. If @p allow_coalesce lifted tiny caller chunks onto a larger slot size
   * and any device scratch or the full pinned host window is refused, returns
   * @c prepare_status::RETRY_WITHOUT_COALESCING so the caller can rebuild with caller chunk sizes.
   *
   * @param[in] allow_coalesce    Whether @c plan_union_chunks may coalesce tiny chunks on large
   *                              arrays
   * @param[in] allow_mapped_host Whether device-mapped pinned host reads (@c zero_scratch_s2) may
   *                              be selected
   * @return @c prepare_status::READY on success, @c prepare_status::RETRY_WITHOUT_COALESCING if
   *         coalescing should be retried uncoalesced, @c prepare_status::RETRY_UNMAPPED_HOST if
   *         mapped-host resolution failed after acquiring the window, or
   *         @c prepare_status::REFUSED if the smallest pinned host window was refused
   */
  [[nodiscard]] prepare_status prepare(bool allow_coalesce, bool allow_mapped_host = true)
  {
    _allow_mapped_host = allow_mapped_host;
    auto const members = _request.members.size();
    auto const contrib = std::make_unique<bool[]>(members);
    std::ranges::transform(_request.members, contrib.get(), &union_member::contributed);
    auto plan = union_plan::make(_request.island_ids, {contrib.get(), members}, _request.root);
    _joined.push_back({_request.root_stream, device_of(_request.root)});
    for (std::size_t member = 0; member < members; ++member) {
      join(_request.members[member].stream, device_of(member), member);
    }
    bool const has_bytes = std::ranges::any_of(
      _request.shapes, [](union_shape const& shape) { return shape.bytes != 0; });
    if (plan.moves_nothing() || !has_bytes) {
      _report.islands = static_cast<std::uint8_t>(plan.islands.size());
      create_completion_events();
      return prepare_status::READY;
    }
    build_chunks(plan, allow_coalesce);

    _inputs           = plan.inputs();
    _crosses_host     = plan.crosses_host();
    _sole_contributor = plan.sole_contributor();
    _schedule         = plan.schedule();

    // Sole-contributor broadcast across K >= 2 islands: zero Stage 1, zero device scratch, zero
    // OR kernels. Streams directly over full-duplex switch uplinks + source-driven remote P2P.
    if (_schedule == union_schedule::SOLE_CONTRIBUTOR_BROADCAST) {
      return prepare_sole_contributor_broadcast(plan);
    }

    // Tiny-payload fast path (<= 256 KiB): skip device scratch allocations by using zero-scratch
    // Stage 1 (enqueue_or_p2p_read) and Stage 2 (enqueue_or_zerocopy_host) whenever pinned host
    // blocks are verified device-mapped on every uploading chunk owner.
    if (auto const tiny_status = try_prepare_tiny_zero_scratch(plan); tiny_status != std::nullopt) {
      return *tiny_status;
    }

    std::vector<island_state> non_root_islands;
    for (std::size_t index = 1; index < plan.islands.size();) {
      auto [status, built] = try_build_island(plan, plan.islands[index]);
      if (status == island_build_status::BUILT) {
        non_root_islands.push_back(std::move(*built));
        ++index;
        continue;
      }
      if (status == island_build_status::RETRY_WITHOUT_COALESCING) {
        return prepare_status::RETRY_WITHOUT_COALESCING;
      }
      _report.degraded = true;
      enable_host_combine(plan, non_root_islands);
      index = non_root_islands.size() + 1;
      if (plan.islands[index].members.size() >= 2) { plan = plan.split(index); }
    }

    if (auto [status, root_built] = try_build_island(plan, plan.islands[0]);
        status == island_build_status::BUILT) {
      _islands.reserve(1 + non_root_islands.size());
      _islands.push_back(std::move(*root_built));
    } else if (status == island_build_status::RETRY_WITHOUT_COALESCING) {
      return prepare_status::RETRY_WITHOUT_COALESCING;
    } else {
      _report.degraded      = true;
      auto const root_count = plan.islands[0].members.size();
      enable_host_combine(plan, non_root_islands);
      if (root_count >= 2) { plan = plan.split(0); }
      _islands.reserve(root_count + non_root_islands.size());
      append_split_islands(plan, 0, root_count, _islands);
    }
    for (auto& entry : non_root_islands) {
      _islands.push_back(std::move(entry));
    }

    for (auto const& entry : _islands) {
      for (auto const& m : entry.members) {
        _report.device_scratch_bytes[m.member] = m.charge;
      }
    }

    _inputs           = plan.inputs();
    _crosses_host     = plan.crosses_host();
    _sole_contributor = plan.sole_contributor();
    _schedule         = plan.schedule();
    if (_crosses_host) {
      if (auto const window_status =
            acquire_window(stage2_host_slots(plan), plan.islands.size(), plan.max_island_members());
          window_status != prepare_status::READY) {
        return window_status;
      }
      if (!resolve_zero_scratch_host_runs(plan, _islands)) {
        return prepare_status::RETRY_UNMAPPED_HOST;
      }
    }
    acquire_streams_and_events(plan);
    create_completion_events();
    _report.islands       = static_cast<std::uint8_t>(_islands.size());
    _report.host_inputs   = static_cast<std::uint8_t>(_crosses_host ? _inputs : 0);
    _report.window_chunks = static_cast<std::uint8_t>(_host_window.chunks);
    return prepare_status::READY;
  }

  /**
   * @brief Returns every stream to which this @c union_run may have submitted work
   *
   * @return Span of @c device_stream entries paired with their owning GPU IDs
   */
  [[nodiscard]] std::span<device_stream const> streams() const noexcept { return _joined; }

  /**
   * @brief Submits the active execution schedule classified by @c union_plan::schedule
   */
  void submit()
  {
    if (_islands.empty()) { return; }
    switch (_schedule) {
      case union_schedule::NO_OP: return;
      case union_schedule::SOLE_CONTRIBUTOR_BROADCAST: submit_sole_contributor_broadcast(); return;
      case union_schedule::SINGLE_ISLAND:
      case union_schedule::MULTI_ISLAND:
        submit_stage1();
        if (_crosses_host) { submit_stage2(); }
        submit_stage3();
        return;
    }
  }

  /**
   * @brief Joins all non-root streams into @c union_request::root_stream and synchronizes it
   *
   * Records a completion event on every stream in @c _completion_targets, makes
   * @c union_request::root_stream wait on each event, and calls @c cudaStreamSynchronize on
   * @c union_request::root_stream. This is the only host-blocking wait unless Stage 2 degrades onto
   * calling-thread host ORs.
   */
  void wait() const
  {
    auto const root_device          = device_of(_request.root);
    bool const root_device_relative = is_device_relative(_request.root_stream.get());
    for (auto const& target : _completion_targets) {
      // Select target.device for device-relative target streams and whenever root_stream is
      // device-relative (also exercised by wait()'s root-device-restore fault tests, which fail the
      // loop guard's restore from a non-root GPU to verify the explicit cudaSetDevice(root_device)
      // recovery below).
      scoped_device_if guard{root_device_relative || is_device_relative(target.stream.get()),
                             target.device,
                             "cudaSetDevice(completed)"};
      check_cuda(cudaEventRecord(target.completed.get(), target.stream.get()),
                 "cudaEventRecord(completed)");
    }
    check_cuda(cudaSetDevice(root_device), "cudaSetDevice(root)");
    for (auto const& target : _completion_targets) {
      check_cuda(cudaStreamWaitEvent(_request.root_stream.get(), target.completed.get(), 0),
                 "cudaStreamWaitEvent(completed)");
    }
    nvtx_scoped_range wait_range{"dynfilter::accum::late_wait"};
    check_cuda(cudaStreamSynchronize(_request.root_stream.get()),
               "cudaStreamSynchronize(array union)");
  }

  /**
   * @brief Restores caller accounting before abandoning an unjoined workspace
   *
   * Live scratch remains charged to each allocator's total after its scope ends.
   */
  void detach_scratch_reservations() noexcept
  {
    for (auto& entry : _islands) {
      for (auto& m : entry.members) {
        m.ws.scratch_lease.reset();
      }
    }
  }

  /**
   * @brief Moves out the completed @c union_report
   *
   * @return Report summarizing islands, workspace sizes, degradation, and host-OR timings
   */
  [[nodiscard]] union_report take_report() noexcept { return std::move(_report); }

 private:
  /**
   * @brief Registers a non-root stream to which this @c union_run submits work
   *
   * Every registered stream is host-synchronized by @c join_on_failure_on_devices if submission or
   * completion fails. When @p await_at_wait is @c true, @c wait also records a completion event on
   * @p stream and joins it into @c union_request::root_stream; pass @c false only when another
   * stream with `await_at_wait = true` is already strictly ordered after every operation on
   * @p stream.
   *
   * @param[in] stream        CUDA stream to track for completion and failure cleanup
   * @param[in] device        CUDA device ID owning @p stream
   * @param[in] member        Member index in @c union_request::members
   * @param[in] await_at_wait Whether @c wait must record and await a completion event on @p stream
   */
  void join(::cuda::stream_ref stream, int device, std::size_t member, bool await_at_wait = true)
  {
    _joined.push_back({stream, device});
    if (await_at_wait) { _completion_targets.push_back({stream, device, member, {}}); }
  }

  /**
   * @brief Acquires a pooled timing-disabled CUDA event for @p member's GPU
   *
   * @param[in] member Member index in @c union_request::members
   * @return RAII @c event_lease bound to @p member's memory space
   */
  [[nodiscard]] event_lease acquire_event(std::size_t member) const
  {
    return sirius::memory::runtime_event_pool::acquire(*_request.members[member].space);
  }

  /**
   * @brief Plans normalized internal transfer chunks via @c plan_union_chunks
   *
   * @throw accumulation_invariant_error if byte counts overflow @c std::size_t
   * @throw std::bad_alloc if the total chunk count overflows @c std::size_t or allocation fails
   *
   * @param[in] plan           Active @c union_plan providing island sizing and host-crossing flags
   * @param[in] allow_coalesce Whether tiny caller chunks on large arrays may be coalesced
   */
  void build_chunks(union_plan const& plan, bool allow_coalesce)
  {
    union_chunk_plan chunk_plan;
    try {
      chunk_plan = plan_union_chunks(
        _request.shapes, plan.max_island_members(), plan.crosses_host(), allow_coalesce);
    } catch (std::overflow_error const&) {
      throw accumulation_invariant_error{"array union byte count overflow"};
    }
    _chunks      = std::move(chunk_plan.chunks);
    _slot_bytes  = chunk_plan.slot_bytes;
    _total_bytes = chunk_plan.total_bytes;
    _coalesced   = chunk_plan.coalesced;
  }

  /**
   * @brief Leases one pooled @c event_lease per entry in @c _completion_targets for @c wait
   */
  void create_completion_events()
  {
    for (auto& target : _completion_targets) {
      target.completed = acquire_event(target.member);
    }
  }

  /**
   * @brief Reports whether chunk owners of @p roles upload data from pinned host memory in Stage 2
   *
   * @param[in] plan  Active @c union_plan
   * @param[in] roles Island descriptor within @p plan
   * @return True if chunk owners of @p roles receive Stage 2 uploads from host memory
   */
  [[nodiscard]] static bool island_uploads(union_plan const& plan,
                                           union_plan::island const& roles) noexcept
  {
    return plan.crosses_host() && (plan.inputs() >= 2 || !roles.contributes());
  }

  /**
   * @brief Computes how many remote contributing islands chunk owners of @p roles OR on GPU
   *
   * @param[in] plan  Active @c union_plan
   * @param[in] roles Island descriptor within @p plan
   * @return Number of Stage 2 remote input slots needed on GPU, or 0 when host-combining or single
   *         input
   */
  [[nodiscard]] std::size_t island_remote_inputs(union_plan const& plan,
                                                 union_plan::island const& roles) const noexcept
  {
    if (_host_combine || !plan.crosses_host()) { return 0; }
    auto const count = plan.inputs();
    if (count < 2) { return 0; }
    return count - (roles.contributes() ? 1 : 0);
  }

  /**
   * @brief Computes the number of pinned host slots held per chunk in flight during Stage 2
   *
   * @param[in] plan Active @c union_plan
   * @return Host slot count per window position (including the output slot when @c _host_combine is
   *         active)
   */
  [[nodiscard]] std::size_t stage2_host_slots(union_plan const& plan) const noexcept
  {
    if (!plan.crosses_host()) { return 0; }
    auto const count = plan.inputs();
    if (count < 2) { return 1; }
    return _host_combine ? count + 1 : count;
  }

  /**
   * @brief Computes raw and reservation-tracked scratch bytes for a member
   *
   * @throw accumulation_invariant_error if aligning the scratch size overflows @c std::size_t
   *
   * @param[in] owned_chunks Number of chunks owned by the member
   * @param[in] slots        Maximum simultaneous scratch slots required per double buffer
   * @return Raw allocation bytes and reservation-tracked charge in a @c scratch_size
   */
  [[nodiscard]] scratch_size scratch_budget(std::size_t owned_chunks, std::size_t slots) const
  {
    auto const buffers = std::min<std::size_t>(2, owned_chunks);
    auto const bytes   = checked_multiply(checked_multiply(buffers, slots), _slot_bytes);
    if (bytes > std::numeric_limits<std::size_t>::max() - (rmm::CUDA_ALLOCATION_ALIGNMENT - 1)) {
      throw accumulation_invariant_error{"array union scratch alignment overflow"};
    }
    return {bytes, tracked_replica_allocation_bytes(bytes)};
  }

  /**
   * @brief Returns the CUDA device ID of @p member
   *
   * @param[in] member Member index in @c union_request::members
   * @return CUDA device ID for @p member
   */
  [[nodiscard]] int device_of(std::size_t member) const
  {
    return _request.members[member].space->get_device_id();
  }

  /**
   * @brief Returns the device pointer to @p piece inside @p member's array
   *
   * @param[in] member Member index in @c union_request::members
   * @param[in] piece  Chunk descriptor giving array index and byte offset
   * @return Pointer to the first byte of @p piece on @p member's GPU
   */
  [[nodiscard]] std::byte* chunk_of(std::size_t member, union_chunk const& piece) const noexcept
  {
    return _request.members[member].arrays[piece.array] + piece.offset;
  }

  /**
   * @brief Returns the caller-provided CUDA stream of @p member
   *
   * @param[in] member Member index in @c union_request::members
   * @return Raw @c cudaStream_t handle of @p member
   */
  [[nodiscard]] cudaStream_t stream_of(std::size_t member) const noexcept
  {
    return _request.members[member].stream.get();
  }

  /**
   * @brief Allocates `min(2, m.owned_chunks) * slots * _slot_bytes` of scratch on @p m's GPU
   *
   * Also acquires @c device_workspace::ingress (reusing @c device_workspace::download when
   * @p will_download is @c true so per-GPU pooled streams stay a divisor of 16) or
   * @c device_workspace::upload (when allocating Stage-2-only scratch for a non-root member).
   * On refusal (@c false), @c m.ws.scratch and @c m.ws.scratch_lease remain empty.
   *
   * @param[in,out] m             Member state receiving the scratch allocation and charge
   * @param[in]     slots         Number of source slots per double buffer
   * @param[in]     will_download Whether this member's island downloads chunks in Stage 2
   * @return False if the reservation or device buffer allocation was refused; true otherwise
   */
  [[nodiscard]] bool allocate_member_scratch(member_state& m, std::size_t slots, bool will_download)
  {
    if (!m.sources.empty() && m.ws.ingress == nullptr) {
      if (m.member == _request.root) {
        m.ws.ingress = _request.root_stream.get();
      } else if (will_download) {
        if (m.ws.download == nullptr) {
          m.ws.download = m.ws.acquire_pooled_stream(*_request.members[m.member].space);
        }
        m.ws.ingress = m.ws.download;
      } else {
        m.ws.ingress = m.ws.acquire_pooled_stream(*_request.members[m.member].space);
      }
    }
    if (slots == 0 || m.owned_chunks == 0) {
      m.charge = 0;
      return true;
    }
    auto const [bytes, charge] = scratch_budget(m.owned_chunks, slots);
    scoped_device guard{m.device, "cudaSetDevice(scratch)"};
    bool refused = false;
    try {
      if (m.member == _request.root) {
        m.ws.scratch =
          std::make_unique<rmm::device_buffer>(bytes, _request.root_stream, _request.root_scratch);
      } else {
        auto& space = *_request.members[m.member].space;
        ::cuda::stream_ref alloc_stream{cudaStream_t{}};
        if (!m.sources.empty()) {
          alloc_stream = ::cuda::stream_ref{m.ws.ingress};
        } else {
          if (m.ws.upload == nullptr) { m.ws.upload = m.ws.acquire_pooled_stream(space); }
          alloc_stream = ::cuda::stream_ref{m.ws.upload};
        }
        auto lease = held_gpu_memory::try_charge_exact(space, charge, alloc_stream);
        if (lease) {
          // Construct the buffer while `lease` holds the override on this thread; commit into
          // `m.ws` only after allocation succeeds so `rmm::out_of_memory` leaves `m.ws` clean.
          auto buf = std::make_unique<rmm::device_buffer>(
            bytes, alloc_stream, space.get_default_allocator());
          m.ws.scratch_lease.emplace(std::move(*lease));
          m.ws.scratch = std::move(buf);
        } else {
          refused = true;
        }
      }
    } catch (rmm::out_of_memory const&) {
      refused = true;
    }
    if (refused) { return false; }
    m.charge = charge;
    return true;
  }

  /**
   * @brief Probes whether @c union_request::host supplies device-mapped pinned blocks on @p device
   *
   * Caches probe outcomes per device for this @c union_run. On the first probe before
   * @c _host_window.blocks is allocated, allocates one temporary block and checks every unique
   * member GPU in one pass so multi-GPU calls pay at most one temporary host block allocation.
   *
   * @param[in] device CUDA device ID to test
   * @return @c true if host blocks are registered pinned host memory, 16-byte-aligned, and
   *         device-mapped on @p device
   */
  [[nodiscard]] bool probe_host_mapped_on(int device)
  {
    if (!_allow_mapped_host) { return false; }
    for (auto const& [cached_dev, mapped] : _host_mapped_cache) {
      if (cached_dev == device) { return mapped; }
    }
    auto* const host = _request.host;
    if (host == nullptr || host->get_block_size() == 0 ||
        host->get_block_size() % sizeof(uint4) != 0) {
      _host_mapped_cache.emplace_back(device, false);
      return false;
    }
    auto const probe_ptr_for_all_devices = [&](void* ptr) {
      for (std::size_t idx = 0; idx < _request.members.size(); ++idx) {
        auto const dev = device_of(idx);
        if (std::ranges::any_of(_host_mapped_cache,
                                [dev](auto const& entry) { return entry.first == dev; })) {
          continue;
        }
        bool const ok = ptr != nullptr && try_resolve_mapped_host_pointer(dev, ptr).has_value();
        _host_mapped_cache.emplace_back(dev, ok);
      }
    };
    if (_host_window.blocks && _host_window.blocks->size() != 0) {
      probe_ptr_for_all_devices(_host_window.blocks->at(0).data());
    } else {
      try {
        auto probe      = host->allocate_multiple_blocks(host->get_block_size());
        void* const ptr = (probe && probe->size() != 0) ? probe->at(0).data() : nullptr;
        probe_ptr_for_all_devices(ptr);
      } catch (std::bad_alloc const&) {
        probe_ptr_for_all_devices(nullptr);
      }
    }
    for (auto const& [cached_dev, mapped] : _host_mapped_cache) {
      if (cached_dev == device) { return mapped; }
    }
    return false;
  }

  /**
   * @brief Probes whether all non-empty arrays of @p source_member are directly readable by
   *        kernels executing on @p accessor_device
   *
   * Caches probe outcomes per `(accessor_device, source_member)` pair for this @c union_run.
   *
   * @param[in] accessor_device CUDA device ID that would execute @c enqueue_or_p2p_read
   * @param[in] source_member   Peer member index whose arrays would be read directly
   * @return @c true if every non-empty array of @p source_member is directly readable from
   *         @p accessor_device, @c false otherwise
   */
  [[nodiscard]] bool probe_peer_arrays_accessible(int accessor_device, std::uint8_t source_member)
  {
    for (auto const& [cached_dev, cached_src, accessible] : _peer_accessible_cache) {
      if (cached_dev == accessor_device && cached_src == source_member) { return accessible; }
    }
    auto const& src_arrays = _request.members[source_member].arrays;
    std::vector<peer_device_range> ranges;
    ranges.reserve(_request.shapes.size());
    for (std::size_t idx = 0; idx < _request.shapes.size(); ++idx) {
      if (_request.shapes[idx].bytes == 0) { continue; }
      ranges.push_back({src_arrays[idx], _request.shapes[idx].bytes});
    }
    bool const ok = are_peer_device_ranges_accessible(accessor_device, ranges);
    _peer_accessible_cache.emplace_back(accessor_device, source_member, ok);
    return ok;
  }

  /**
   * @brief Checks whether every Stage 1 source peer of @p m exposes directly readable device
   *        arrays on @p m's GPU
   *
   * @param[in] m Member state whose Stage 1 @c sources would be read via @c enqueue_or_p2p_read
   * @return @c true if every source peer's arrays are directly accessible from `m.device`,
   *         @c false otherwise
   */
  [[nodiscard]] bool can_read_peers_directly(member_state const& m)
  {
    for (auto const src : m.sources) {
      if (!probe_peer_arrays_accessible(m.device, src)) { return false; }
    }
    return true;
  }

  /**
   * @brief Resolves device-mapped host runs for every member using @c zero_scratch_s2
   *
   * Resolves only the `(win, remote_slot)` entries that each member can actually own and read in
   * @c submit_zerocopy_stage2_chunk, avoiding redundant CUDA pointer queries on own-island slots
   * and window positions owned by other island members while keeping @c mapped_host_runs aligned
   * with @c _host_window.slot_offsets.
   *
   * @param[in]     plan    Active @c union_plan identifying contributing islands
   * @param[in,out] islands Island states whose @c zero_scratch_s2 members receive resolved runs
   * @return @c true if every zero-scratch Stage 2 member resolved all required remote window runs,
   *         @c false otherwise
   */
  [[nodiscard]] bool resolve_zero_scratch_host_runs(union_plan const& plan,
                                                    std::vector<island_state>& islands)
  {
    assert(_host_window.chunks <= std::numeric_limits<std::uint32_t>::digits);
    std::vector<std::optional<std::size_t>> input_index_by_island(plan.islands.size(),
                                                                  std::nullopt);
    std::size_t next_input = 0;
    for (std::size_t idx = 0; idx < plan.islands.size(); ++idx) {
      if (plan.islands[idx].contributes()) { input_index_by_island[idx] = next_input++; }
    }

    std::vector<host_run> remote_runs;
    std::vector<std::size_t> remote_indices;
    for (std::size_t p = 0; p < islands.size(); ++p) {
      auto& entry = islands[p];
      bool const has_zc =
        std::ranges::any_of(entry.members, [](member_state const& m) { return m.zero_scratch_s2; });
      if (!has_zc) { continue; }
      if (!_allow_mapped_host) { return false; }

      auto const period =
        std::min(_chunks.size(), std::lcm(_host_window.chunks, entry.members.size()));
      for (std::size_t pos = 0; pos < entry.members.size(); ++pos) {
        auto& m = entry.members[pos];
        if (!m.zero_scratch_s2) { continue; }

        std::uint32_t win_mask = 0;
        for (std::size_t seq = 0; seq < period; ++seq) {
          if (entry.owner_position(seq) == pos) {
            win_mask |= std::uint32_t{1} << (seq % _host_window.chunks);
          }
        }
        remote_runs.clear();
        remote_indices.clear();
        for (std::size_t win = 0; win < _host_window.chunks; ++win) {
          if ((win_mask & (std::uint32_t{1} << win)) == 0) { continue; }
          for (std::size_t r = 0; r < plan.islands.size(); ++r) {
            if (r == p || !input_index_by_island[r]) { continue; }
            auto const [begin, end] = _host_window.slot_run_range(win, *input_index_by_island[r]);
            for (std::size_t run_i = begin; run_i < end; ++run_i) {
              remote_runs.push_back(_host_window.runs[run_i]);
              remote_indices.push_back(run_i);
            }
          }
        }
        auto resolved =
          try_resolve_mapped_host_runs(m.device, remote_runs, _host_window.block_bytes);
        if (!resolved) { return false; }
        m.mapped_host_runs.assign(_host_window.runs.size(), mapped_host_run{});
        for (std::size_t k = 0; k < remote_indices.size(); ++k) {
          m.mapped_host_runs[remote_indices[k]] = (*resolved)[k];
        }
      }
    }
    return true;
  }

  /**
   * @brief Releases any pre-acquired pinned host window and resets window metadata
   */
  void release_window() noexcept
  {
    _host_window.reset();
    _report.host_window_bytes = 0;
  }

  /**
   * @brief Builds an @c island_state populated with per-member Stage 1 and Stage 2 transfer roles
   *
   * @param[in] plan  Active @c union_plan
   * @param[in] roles Island descriptor within @p plan
   * @return Populated @c island_state with empty @c device_workspace allocations
   */
  [[nodiscard]] island_state make_island_members(union_plan const& plan,
                                                 union_plan::island const& roles) const
  {
    island_state entry;
    entry.members.reserve(roles.members.size());
    auto const remote           = island_remote_inputs(plan, roles);
    bool const direct_broadcast = roles.contributors.size() == 1 && roles.members.size() >= 2;
    for (std::size_t pos = 0; pos < roles.members.size(); ++pos) {
      auto const member = roles.members[pos];
      auto const owned  = roles.owned_chunks(pos, _chunks.size());
      std::optional<std::uint8_t> single_source;
      std::vector<std::uint8_t> stage1_sources;
      if (owned != 0) {
        if (direct_broadcast) {
          if (member != roles.contributors.front()) { single_source = roles.contributors.front(); }
        } else {
          stage1_sources = roles.sources_for(member);
        }
      }
      entry.members.emplace_back(device_of(member),
                                 member,
                                 owned,
                                 std::move(stage1_sources),
                                 single_source,
                                 owned != 0 ? remote : 0);
    }
    return entry;
  }

  /**
   * @brief Prepares the zero-scratch port-disjoint pipelined broadcast for a sole global
   *        contributor across @c K >= 2 islands
   *
   * @param[in] plan Active @c union_plan with `plan.schedule() == SOLE_CONTRIBUTOR_BROADCAST`
   * @return @c prepare_status::READY on success, or the window refusal / retry status
   */
  [[nodiscard]] prepare_status prepare_sole_contributor_broadcast(union_plan const& plan)
  {
    auto const sole = *_sole_contributor;
    _islands.reserve(plan.islands.size());
    for (auto const& roles : plan.islands) {
      island_state entry;
      entry.members.reserve(roles.members.size());
      for (auto const member : roles.members) {
        auto const owned = member == sole ? _chunks.size() : std::size_t{0};
        entry.members.emplace_back(
          device_of(member), member, owned, std::vector<std::uint8_t>{}, std::nullopt, 0);
      }
      _islands.push_back(std::move(entry));
    }
    if (auto const window_status =
          acquire_window(1, plan.islands.size(), plan.max_island_members());
        window_status != prepare_status::READY) {
      return window_status;
    }
    acquire_sole_contributor_broadcast_streams_and_events(plan);
    create_completion_events();
    _report.islands       = static_cast<std::uint8_t>(_islands.size());
    _report.host_inputs   = 1;
    _report.window_chunks = static_cast<std::uint8_t>(_host_window.chunks);
    return prepare_status::READY;
  }

  /**
   * @brief Attempts the tiny-payload (`_total_bytes <= tiny_zero_scratch_bytes`) zero-scratch
   *        preparation path
   *
   * Avoids device scratch allocations on tiny payloads (`<= 256 KiB`) without marking the call
   * degraded whenever pinned host blocks are verified device-mapped on every uploading chunk owner
   * (or Stage 2 does not require GPU-OR). Returns @c std::nullopt to fall through to normal
   * device-scratch preparation if the payload exceeds @c tiny_zero_scratch_bytes or the host pool
   * is unmapped.
   *
   * @param[in] plan Active @c union_plan
   * @return @c prepare_status::READY / @c prepare_status::REFUSED if handled, or @c std::nullopt
   *         to proceed with normal scratch allocation
   */
  [[nodiscard]] std::optional<prepare_status> try_prepare_tiny_zero_scratch(union_plan const& plan)
  {
    if (_total_bytes > tiny_zero_scratch_bytes) { return std::nullopt; }
    bool const needs_stage2_or = _crosses_host && _inputs >= 2;
    if (needs_stage2_or && !_allow_mapped_host) { return std::nullopt; }

    std::vector<island_state> tiny_islands;
    tiny_islands.reserve(plan.islands.size());
    for (auto const& roles : plan.islands) {
      auto entry = make_island_members(plan, roles);
      for (auto& m : entry.members) {
        if (!m.sources.empty() && !can_read_peers_directly(m)) { return std::nullopt; }
        m.zero_scratch_s1 = !m.sources.empty();
        m.zero_scratch_s2 = m.remote_slots != 0;
        m.charge          = 0;
      }
      tiny_islands.push_back(std::move(entry));
    }

    if (_crosses_host) {
      auto const window_status =
        acquire_window(stage2_host_slots(plan), plan.islands.size(), plan.max_island_members());
      if (window_status != prepare_status::READY) { return window_status; }
      if (needs_stage2_or && !resolve_zero_scratch_host_runs(plan, tiny_islands)) {
        // Host blocks are not device-mapped: release the early window and fall through to
        // normal scratch allocation (which can also split/host-combine if scratch is refused).
        release_window();
        _report.degraded = false;
        return std::nullopt;
      }
    }

    _islands = std::move(tiny_islands);
    acquire_streams_and_events(plan);
    create_completion_events();
    _report.islands       = static_cast<std::uint8_t>(_islands.size());
    _report.host_inputs   = static_cast<std::uint8_t>(_crosses_host ? _inputs : 0);
    _report.window_chunks = static_cast<std::uint8_t>(_host_window.chunks);
    return prepare_status::READY;
  }

  /**
   * @brief Builds one @c island_state and acquires device scratch for all of its chunk owners
   *
   * Visits non-root members before the root so @c union_request::root_scratch is not queried if a
   * peer refuses scratch first. When a member refuses device scratch on an uncoalesced call:
   * - If every required zero-scratch input is directly readable from this member's GPU (peer
   *   arrays verified via @c can_read_peers_directly for Stage 1 and pinned host blocks verified
   *   device-mapped for Stage 2 when Stage 2 needs GPU-OR), switches only that member to
   *   zero-scratch fused GPU kernels (@c enqueue_or_p2p_read / @c enqueue_or_zerocopy_host),
   *   keeping the island intact with `m.charge = 0` and `_report.degraded = true`.
   * - Otherwise (peer arrays are not directly readable, or Stage 2 needs GPU-OR and pinned host
   *   blocks are not device-mapped), returns @c island_build_status::REFUSED_NEEDS_SPLIT so the
   *   caller falls back to @c union_plan::split and host-side @c or_host_spans.
   *
   * @param[in] plan  Active @c union_plan
   * @param[in] roles Island descriptor within @p plan
   * @return Status and built @c island_state (populated iff status is
   *         @c island_build_status::BUILT)
   */
  [[nodiscard]] std::pair<island_build_status, std::optional<island_state>> try_build_island(
    union_plan const& plan, union_plan::island const& roles)
  {
    auto entry               = make_island_members(plan, roles);
    auto const will_download = plan.crosses_host() && roles.contributes();
    auto const try_member    = [&](std::size_t pos) -> island_build_status {
      auto& m          = entry.members[pos];
      auto const slots = std::max(m.sources.size(), m.remote_slots);
      if (allocate_member_scratch(m, slots, will_download)) { return island_build_status::BUILT; }
      if (_coalesced) { return island_build_status::RETRY_WITHOUT_COALESCING; }

      bool const needs_s1_or = !m.sources.empty();
      bool const needs_s2_or = plan.crosses_host() && m.remote_slots != 0;
      bool const s1_ok       = !needs_s1_or || can_read_peers_directly(m);
      bool const s2_ok       = !needs_s2_or || probe_host_mapped_on(m.device);
      if (s1_ok && s2_ok) {
        m.ws.release_unused_scratch_streams(/*drop_ingress=*/needs_s1_or,
                                            /*drop_upload=*/needs_s2_or);
        m.zero_scratch_s1 = needs_s1_or;
        m.zero_scratch_s2 = needs_s2_or;
        m.charge          = 0;
        _report.degraded  = true;
        SIRIUS_LOG_INFO(
          "[unite] GPU {} refused {} bytes of device scratch: keeping its island of {} GPU(s) "
             "intact with zero-scratch fused GPU kernels.",
          m.device,
          scratch_budget(m.owned_chunks, slots).charge,
          roles.members.size());
        return island_build_status::BUILT;
      }

      SIRIUS_LOG_INFO(
        "[unite] GPU {} refused {} bytes of device scratch and cannot use zero-scratch GPU "
           "kernels ({}): its island of {} GPU(s) combines through pinned HOST memory instead.",
        m.device,
        scratch_budget(m.owned_chunks, slots).charge,
        !s1_ok ? "peer arrays are not directly readable from this GPU"
                  : "pinned HOST blocks are not device-mapped",
        roles.members.size());
      return island_build_status::REFUSED_NEEDS_SPLIT;
    };

    bool const starts_with_root = roles.members.front() == _request.root;
    for (std::size_t pos = starts_with_root ? 1 : 0; pos < entry.members.size(); ++pos) {
      if (auto const st = try_member(pos); st != island_build_status::BUILT) {
        return {st, std::nullopt};
      }
    }
    if (starts_with_root) {
      if (auto const st = try_member(0); st != island_build_status::BUILT) {
        return {st, std::nullopt};
      }
    }
    return {island_build_status::BUILT, std::move(entry)};
  }

  /**
   * @brief Builds @p count single-member islands starting at @p start in @p plan and appends them
   *        to @p out
   *
   * @throw accumulation_invariant_error if a zero-scratch single-member island unexpectedly refuses
   *        construction
   *
   * @param[in]     plan  Active @c union_plan containing the split single-member islands
   * @param[in]     start First island index in @p plan to build
   * @param[in]     count Number of consecutive single-member islands to build
   * @param[in,out] out   Destination vector receiving the constructed @c island_state entries
   */
  void append_split_islands(union_plan const& plan,
                            std::size_t start,
                            std::size_t count,
                            std::vector<island_state>& out)
  {
    for (std::size_t piece = 0; piece < count; ++piece) {
      auto [status, single] = try_build_island(plan, plan.islands[start + piece]);
      if (status != island_build_status::BUILT || !single) {
        throw accumulation_invariant_error{"zero-scratch single-member island refused"};
      }
      out.push_back(std::move(*single));
    }
  }

  /**
   * @brief Enables @c _host_combine for Stage 2 and shrinks Stage-2-only device scratch
   *
   * Releases Stage-2-only scratch held on already-built non-root islands in @p built_non_root and
   * clears any @c zero_scratch_s2 flags so all islands upload the combined host slot uniformly. If
   * re-acquiring smaller Stage 1 scratch fails under contention, switches that member to
   * zero-scratch Stage 1 (@c enqueue_or_p2p_read) when peer arrays are directly readable, or
   * splits that island in @p plan into zero-scratch single-member islands otherwise.
   *
   * @param[in,out] plan           Active @c union_plan updated if an island must be split
   * @param[in,out] built_non_root Already-built non-root islands whose scratch may be shrunk
   */
  void enable_host_combine(union_plan& plan, std::vector<island_state>& built_non_root)
  {
    if (_host_combine) { return; }
    _host_combine = true;
    std::vector<island_state> updated;
    updated.reserve(built_non_root.size());
    std::size_t plan_index = 1;
    for (auto& entry : built_non_root) {
      bool split_island = false;
      for (auto& m : entry.members) {
        if (m.zero_scratch_s2) {
          m.remote_slots    = 0;
          m.zero_scratch_s2 = false;
          m.mapped_host_runs.clear();
          continue;
        }
        if (m.remote_slots <= m.sources.size()) {
          m.remote_slots = 0;
          continue;
        }
        m.remote_slots = 0;
        m.ws.release_scratch();
        m.charge = 0;
        if (!m.sources.empty() && !m.zero_scratch_s1 &&
            !allocate_member_scratch(m, m.sources.size(), m.ws.download != nullptr)) {
          if (can_read_peers_directly(m)) {
            m.ws.release_unused_scratch_streams(/*drop_ingress=*/true, /*drop_upload=*/false);
            m.zero_scratch_s1 = true;
            m.charge          = 0;
          } else {
            split_island = true;
            break;
          }
        }
      }
      if (split_island) {
        auto const member_count = plan.islands[plan_index].members.size();
        if (member_count >= 2) { plan = plan.split(plan_index); }
        append_split_islands(plan, plan_index, member_count, updated);
        plan_index += member_count;
      } else {
        updated.push_back(std::move(entry));
        ++plan_index;
      }
    }
    built_non_root = std::move(updated);
  }

  /**
   * @brief Acquires the pinned host window for Stage 2 cross-island exchange
   *
   * Requests @p slots chunk slots for each chunk in flight, up to
   * `min(16, 2 * max_island_members, _chunks.size())` chunks in flight, stepping down by one chunk
   * at a time if the host pool refuses, down to one chunk in flight. If coalescing lifted tiny
   * caller chunks onto a larger slot size and the full window is refused, returns
   * @c prepare_status::RETRY_WITHOUT_COALESCING instead of stepping down and degrading.
   *
   * @throw accumulation_invariant_error if @c union_request::host is null, has zero block size, or
   *        returns fewer bytes than requested
   *
   * @param[in] slots              Number of pinned chunk slots required per chunk in flight
   * @param[in] island_count       Number of active islands tracked in @c _last_down / @c _last_up
   * @param[in] max_island_members Largest member count across all active islands
   * @return @c prepare_status::READY on success, @c prepare_status::RETRY_WITHOUT_COALESCING if
   *         coalescing should be retried uncoalesced, or @c prepare_status::REFUSED if even one
   *         chunk in flight was refused
   */
  [[nodiscard]] prepare_status acquire_window(std::size_t slots,
                                              std::size_t island_count,
                                              std::size_t max_island_members)
  {
    auto* const host = _request.host;
    if (host == nullptr || host->get_block_size() == 0) {
      throw accumulation_invariant_error{
        "an array union across islands requires fixed HOST blocks"};
    }
    _host_window.block_bytes = host->get_block_size();
    _host_window.slot_blocks = ::cuda::ceil_div(_slot_bytes, _host_window.block_bytes);
    _host_window.slots       = slots;
    // Give each member of the largest island two window positions so its D2H and H2D streams can
    // overlap full-duplex without waiting on its own earlier chunk's slot.
    constexpr std::size_t k_max_window_chunks = 16;
    static_assert(k_max_window_chunks <= std::numeric_limits<std::uint32_t>::digits);
    auto const wanted = std::min({k_max_window_chunks, 2 * max_island_members, _chunks.size()});
    for (_host_window.chunks = wanted; _host_window.chunks != 0; --_host_window.chunks) {
      auto const bytes = checked_multiply(
        checked_multiply(checked_multiply(_host_window.chunks, slots), _host_window.slot_blocks),
        _host_window.block_bytes);
      try {
        _host_window.blocks = host->allocate_multiple_blocks(bytes);
      } catch (std::bad_alloc const&) {
        if (_coalesced) { return prepare_status::RETRY_WITHOUT_COALESCING; }
        SIRIUS_LOG_INFO(
          "[unite] the pinned HOST pool refused a window of {} bytes ({} chunk(s) in "
          "flight for {} input(s)).",
          bytes,
          _host_window.chunks,
          _inputs);
        continue;
      }
      if (_host_window.blocks->size_bytes() < bytes) {
        throw accumulation_invariant_error{"the array union's HOST window is smaller than asked"};
      }
      _report.host_window_bytes = _host_window.blocks->size_bytes();
      _report.degraded          = _report.degraded || _host_window.chunks != wanted;
      build_host_runs();
      _copies.reserve(_host_window.slot_blocks);
      if (_host_combine && _inputs >= 2) { _or_inputs.resize(_inputs); }
      _last_down.allocate(island_count, _host_window.chunks);
      _last_up.allocate(island_count, _host_window.chunks);
      return prepare_status::READY;
    }
    return prepare_status::REFUSED;
  }

  /**
   * @brief Acquires streams and events for @c union_schedule::SOLE_CONTRIBUTOR_BROADCAST
   *
   * Sole contributor streams D2H into host slot 0; the first local peer (if the contributing
   * island has `>= 2` members) and every remote island leader stream H2D from host slot 0 and
   * chain source-driven P2P on @c device_workspace::s3_peer to any remaining members of their
   * island.
   *
   * @param[in] plan Active @c union_plan
   */
  void acquire_sole_contributor_broadcast_streams_and_events(union_plan const& plan)
  {
    _broadcast_receivers.clear();
    _sole_producer       = nullptr;
    auto const sole      = *_sole_contributor;
    auto const full_ring = std::min(_chunks.size(), _host_window.chunks);

    for (std::size_t idx = 0; idx < _islands.size(); ++idx) {
      auto& entry       = _islands[idx];
      auto const& roles = plan.islands[idx];
      entry.contributes = roles.contributes();
      entry.input       = entry.contributes;
      entry.uploads     = !entry.contributes;
      entry.input_index = 0;

      for (auto& m : entry.members) {
        m.ready = acquire_event(m.member);
      }

      if (entry.contributes) {
        // Local RX peer receives host slot 0 over the contributing switch's idle RX uplink.
        broadcast_receiver local_rx{};
        local_rx.island_index = idx;
        for (auto& m : entry.members) {
          if (m.member == sole) {
            _sole_producer = &m;
            continue;
          }
          if (local_rx.h2d_leader == nullptr) {
            local_rx.h2d_leader = &m;
          } else {
            local_rx.p2p_peers.push_back(&m);
          }
        }
        assert(_sole_producer != nullptr);
        auto& producer       = *_sole_producer;
        auto const& pspace   = *_request.members[producer.member].space;
        producer.ws.download = producer.ws.acquire_pooled_stream(pspace);
        producer.down_done.reserve(full_ring);
        for (std::size_t slot = 0; slot < full_ring; ++slot) {
          producer.down_done.push_back(acquire_event(producer.member));
        }
        join(::cuda::stream_ref{producer.ws.download},
             producer.device,
             producer.member,
             /*await_at_wait=*/false);
        if (local_rx.h2d_leader != nullptr) { _broadcast_receivers.push_back(std::move(local_rx)); }
      } else {
        broadcast_receiver remote_rx{};
        remote_rx.island_index = idx;
        remote_rx.h2d_leader   = &entry.members.front();
        for (std::size_t pos = 1; pos < entry.members.size(); ++pos) {
          remote_rx.p2p_peers.push_back(&entry.members[pos]);
        }
        _broadcast_receivers.push_back(std::move(remote_rx));
      }
    }

    for (auto const& rx : _broadcast_receivers) {
      auto& leader       = *rx.h2d_leader;
      auto const& space  = *_request.members[leader.member].space;
      leader.ws.upload   = leader.ws.acquire_pooled_stream(space);
      bool const has_p2p = !rx.p2p_peers.empty();
      if (has_p2p) { leader.ws.s3_peer = leader.ws.acquire_pooled_stream(space); }
      leader.up_done.reserve(full_ring);
      for (std::size_t slot = 0; slot < full_ring; ++slot) {
        leader.up_done.push_back(acquire_event(leader.member));
      }
      join(::cuda::stream_ref{leader.ws.upload},
           leader.device,
           leader.member,
           /*await_at_wait=*/!has_p2p);
      if (has_p2p) {
        join(::cuda::stream_ref{leader.ws.s3_peer},
             leader.device,
             leader.member,
             /*await_at_wait=*/true);
      }
    }
  }

  /**
   * @brief Assigns island Stage 2 roles and acquires all remaining streams and CUDA events
   *
   * @param[in] plan Active @c union_plan after any scratch-refusal splits
   */
  void acquire_streams_and_events(union_plan const& plan)
  {
    auto const member_count = _request.members.size();
    std::vector<bool> needs_ready(member_count, false);
    for (auto const& entry : _islands) {
      for (auto const& m : entry.members) {
        for (auto const src : m.sources) {
          needs_ready[src] = true;
        }
        if (m.direct_source) { needs_ready[*m.direct_source] = true; }
      }
    }

    _ready_by_member.assign(member_count, nullptr);
    std::size_t inputs                      = 0;
    std::size_t max_zero_scratch_s1_sources = 0;
    std::size_t max_zero_scratch_s2_slots   = 0;
    for (std::size_t idx = 0; idx < _islands.size(); ++idx) {
      auto& entry       = _islands[idx];
      auto const& roles = plan.islands[idx];
      entry.contributes = roles.contributes();
      entry.input       = _crosses_host && entry.contributes;
      entry.uploads     = island_uploads(plan, roles);
      if (entry.input) { entry.input_index = inputs++; }
      bool const has_allgather = entry.needs_allgather(_crosses_host);

      for (auto& m : entry.members) {
        if (m.zero_scratch_s1) {
          max_zero_scratch_s1_sources = std::max(max_zero_scratch_s1_sources, m.sources.size());
        }
        if (m.zero_scratch_s2) {
          max_zero_scratch_s2_slots = std::max(max_zero_scratch_s2_slots, m.remote_slots);
        }
        auto const& space  = *_request.members[m.member].space;
        auto const buffers = std::min<std::size_t>(2, m.owned_chunks);
        if (m.ws.ingress != nullptr && m.member != _request.root && m.ws.ingress != m.ws.download) {
          join(::cuda::stream_ref{m.ws.ingress}, m.device, m.member);
        }
        if (needs_ready[m.member]) {
          m.ready                    = acquire_event(m.member);
          _ready_by_member[m.member] = m.ready.get();
        }
        if (m.member == _request.root && m.ws.scratch != nullptr && m.sources.empty() &&
            m.remote_slots != 0) {
          m.root_scratch_ready = acquire_event(m.member);
        }
        if (!m.sources.empty() && !m.zero_scratch_s1) {
          m.s1_ingress_done.reserve(buffers);
          m.s1_merged.reserve(buffers);
          for (std::size_t buf = 0; buf < buffers; ++buf) {
            m.s1_ingress_done.push_back(acquire_event(m.member));
            m.s1_merged.push_back(acquire_event(m.member));
          }
        }
        if ((entry.input || entry.uploads) && m.owned_chunks != 0) {
          m.stage1_done = acquire_event(m.member);
        }
        if (entry.input && m.owned_chunks != 0) {
          if (m.ws.download == nullptr) { m.ws.download = m.ws.acquire_pooled_stream(space); }
          join(::cuda::stream_ref{m.ws.download}, m.device, m.member);
          auto const ring =
            std::min(m.owned_chunks, ::cuda::ceil_div(_host_window.chunks, entry.members.size()));
          m.down_done.reserve(ring);
          for (std::size_t buf = 0; buf < ring; ++buf) {
            m.down_done.push_back(acquire_event(m.member));
          }
          if (has_allgather && m.remote_slots == 0) {
            m.download_settled = acquire_event(m.member);
          }
        }
        if (entry.uploads && m.owned_chunks != 0) {
          auto const ring =
            std::min(m.owned_chunks, ::cuda::ceil_div(_host_window.chunks, entry.members.size()));
          m.up_done.reserve(ring);
          for (std::size_t buf = 0; buf < ring; ++buf) {
            m.up_done.push_back(acquire_event(m.member));
          }
          if (!m.zero_scratch_s2) {
            if (m.ws.upload == nullptr) { m.ws.upload = m.ws.acquire_pooled_stream(space); }
            join(::cuda::stream_ref{m.ws.upload}, m.device, m.member);
            if (m.remote_slots != 0) {
              m.s2_merged.reserve(buffers);
              for (std::size_t buf = 0; buf < buffers; ++buf) {
                m.s2_merged.push_back(acquire_event(m.member));
              }
            } else {
              m.upload_settled = acquire_event(m.member);
            }
          }
        }
        if (has_allgather && m.owned_chunks != 0) { m.settled = acquire_event(m.member); }
      }
    }
    // Pre-reserve reusable submission scratch vectors during preparation so submit() never
    // performs host allocations after GPU work has started.
    _p2p_peer_ptrs.reserve(max_zero_scratch_s1_sources);
    _zc_remote_slots.reserve(max_zero_scratch_s2_slots);
  }

  /**
   * @brief Records one-time caller-ready and root-scratch-ready events across all active members
   */
  void record_member_ready_events()
  {
    for (auto& entry : _islands) {
      for (auto& m : entry.members) {
        if (m.ready) {
          auto const stream = stream_of(m.member);
          scoped_device_if guard{
            is_device_relative(stream), m.device, "cudaSetDevice(member ready)"};
          check_cuda(cudaEventRecord(m.ready.get(), stream), "cudaEventRecord(member ready)");
        }
        if (m.root_scratch_ready) {
          auto const rstream = _request.root_stream.get();
          scoped_device_if guard{
            is_device_relative(rstream), m.device, "cudaSetDevice(root scratch ready)"};
          check_cuda(cudaEventRecord(m.root_scratch_ready.get(), rstream),
                     "cudaEventRecord(root scratch ready)");
        }
      }
    }
  }

  /**
   * @brief Submits Stage 1: intra-island reduce-scatter onto each chunk's owner `members[s % M]`
   */
  void submit_stage1()
  {
    record_member_ready_events();
    for (auto& entry : _islands) {
      for (auto& m : entry.members) {
        if (m.direct_source) {
          auto const stream = stream_of(m.member);
          scoped_device_if guard{
            is_device_relative(stream), m.device, "cudaSetDevice(direct source ready)"};
          check_cuda(cudaStreamWaitEvent(stream, _ready_by_member[*m.direct_source], 0),
                     "cudaStreamWaitEvent(direct source ready)");
          continue;
        }
        if (m.sources.empty()) { continue; }
        auto const wait_stream = m.zero_scratch_s1 ? stream_of(m.member) : m.ws.ingress;
        scoped_device_if guard{
          is_device_relative(wait_stream), m.device, "cudaSetDevice(source ready)"};
        for (auto const src : m.sources) {
          check_cuda(cudaStreamWaitEvent(wait_stream, _ready_by_member[src], 0),
                     "cudaStreamWaitEvent(source ready)");
        }
      }
    }

    for (std::size_t sequence = 0; sequence < _chunks.size(); ++sequence) {
      auto const& piece = _chunks[sequence];
      for (auto& entry : _islands) {
        auto& owner = entry.owner_of(sequence);
        if (owner.direct_source) {
          auto const owner_stream = stream_of(owner.member);
          scoped_device_if guard{
            is_device_relative(owner_stream), owner.device, "cudaSetDevice(reduce-scatter direct)"};
          auto const source = *owner.direct_source;
          check_cuda(cudaMemcpyPeerAsync(chunk_of(owner.member, piece),
                                         owner.device,
                                         chunk_of(source, piece),
                                         device_of(source),
                                         piece.bytes,
                                         owner_stream),
                     "cudaMemcpyPeerAsync(reduce-scatter direct)");
          continue;
        }
        if (owner.sources.empty()) { continue; }
        if (owner.zero_scratch_s1) {
          scoped_device guard{owner.device, "cudaSetDevice(reduce-scatter zero-scratch)"};
          assert(_p2p_peer_ptrs.capacity() >= owner.sources.size());
          _p2p_peer_ptrs.clear();
          for (auto const source : owner.sources) {
            _p2p_peer_ptrs.push_back(chunk_of(source, piece));
          }
          enqueue_or_p2p_read(
            chunk_of(owner.member, piece), _p2p_peer_ptrs, piece.bytes, stream_of(owner.member));
          continue;
        }
        scoped_device guard{owner.device, "cudaSetDevice(reduce-scatter)"};
        auto const turn   = owner.s1_count++;
        auto const buffer = turn % owner.s1_merged.size();
        if (turn >= 2) {
          check_cuda(cudaStreamWaitEvent(owner.ws.ingress, owner.s1_merged[buffer].get(), 0),
                     "cudaStreamWaitEvent(stage1 scratch reuse)");
        }
        auto* const slots = static_cast<std::byte*>(owner.ws.scratch->data()) +
                            buffer * owner.sources.size() * _slot_bytes;
        for (std::size_t idx = 0; idx < owner.sources.size(); ++idx) {
          auto const source = owner.sources[idx];
          check_cuda(cudaMemcpyPeerAsync(slots + idx * _slot_bytes,
                                         owner.device,
                                         chunk_of(source, piece),
                                         device_of(source),
                                         piece.bytes,
                                         owner.ws.ingress),
                     "cudaMemcpyPeerAsync(reduce-scatter)");
        }
        check_cuda(cudaEventRecord(owner.s1_ingress_done[buffer].get(), owner.ws.ingress),
                   "cudaEventRecord(reduce-scatter ingress)");
        auto const owner_stream = stream_of(owner.member);
        check_cuda(cudaStreamWaitEvent(owner_stream, owner.s1_ingress_done[buffer].get(), 0),
                   "cudaStreamWaitEvent(reduce-scatter ingress)");
        enqueue_or_chunk(chunk_of(owner.member, piece),
                         slots,
                         _slot_bytes,
                         owner.sources.size(),
                         piece.bytes,
                         owner_stream);
        check_cuda(cudaEventRecord(owner.s1_merged[buffer].get(), owner_stream),
                   "cudaEventRecord(reduce-scatter merged)");
      }
    }
  }

  /**
   * @brief Sorts each host slot's block pointers and coalesces adjacent blocks verified via
   *        @c try_resolve_mapped_host_pointer_on_current_device and @c cuMemGetAddressRange to
   *        belong to the same registered allocation slab
   */
  void build_host_runs()
  {
    auto const total_slots = _host_window.chunks * _host_window.slots;
    _host_window.slot_offsets.clear();
    _host_window.slot_offsets.reserve(total_slots + 1);
    _host_window.runs.clear();
    _host_window.runs.reserve(total_slots);

    std::span<std::byte*> const all_blocks = _host_window.blocks->get_blocks();
    CUdeviceptr cached_base                = 0;
    std::size_t cached_size                = 0;

    auto const within_range = [&](CUdeviceptr base,
                                  std::size_t size,
                                  CUdeviceptr prev_addr,
                                  CUdeviceptr next_addr) noexcept -> bool {
      return size != 0 && prev_addr >= base && next_addr >= base && next_addr - base <= size &&
             _host_window.block_bytes <= size - (next_addr - base);
    };

    auto const same_slab_contiguous = [&](std::byte* prev_end,
                                          std::byte* next_ptr) noexcept -> bool {
      if (next_ptr != prev_end) { return false; }
      auto* const prev_block = prev_end - _host_window.block_bytes;
      auto const addr_prev   = reinterpret_cast<CUdeviceptr>(prev_block);
      auto const addr_next   = reinterpret_cast<CUdeviceptr>(next_ptr);
      if (within_range(cached_base, cached_size, addr_prev, addr_next)) { return true; }
      auto const dev_prev = try_resolve_mapped_host_pointer_on_current_device(prev_block);
      auto const dev_next = try_resolve_mapped_host_pointer_on_current_device(next_ptr);
      if (!dev_prev || !dev_next) { return false; }
      if (*dev_prev != prev_block || *dev_next != next_ptr) { return false; }
      CUdeviceptr base_prev = 0;
      std::size_t size_prev = 0;
      if (cuMemGetAddressRange(&base_prev, &size_prev, reinterpret_cast<CUdeviceptr>(*dev_prev)) !=
          CUDA_SUCCESS) {
        return false;
      }
      cached_base = base_prev;
      cached_size = size_prev;
      return within_range(base_prev, size_prev, addr_prev, addr_next);
    };

    for (std::size_t slot_idx = 0; slot_idx < total_slots; ++slot_idx) {
      _host_window.slot_offsets.push_back(_host_window.runs.size());
      // Sort each slot's block pointers in-place inside `_host_window.blocks` so that
      // `combine_on_host` (which indexes `_host_window.blocks->at(...)` directly) observes the
      // exact same block order as the coalesced `_host_window.runs` used by D2H/H2D transfers.
      auto slot_blocks =
        all_blocks.subspan(slot_idx * _host_window.slot_blocks, _host_window.slot_blocks);
      if (slot_blocks.size() > 1) { std::ranges::sort(slot_blocks); }
      std::byte* run_start  = slot_blocks[0];
      std::size_t run_bytes = _host_window.block_bytes;
      for (std::size_t b = 1; b < slot_blocks.size(); ++b) {
        if (same_slab_contiguous(run_start + run_bytes, slot_blocks[b])) {
          run_bytes += _host_window.block_bytes;
        } else {
          _host_window.runs.push_back({run_start, run_bytes});
          run_start = slot_blocks[b];
          run_bytes = _host_window.block_bytes;
        }
      }
      _host_window.runs.push_back({run_start, run_bytes});
    }
    _host_window.slot_offsets.push_back(_host_window.runs.size());
  }

  /**
   * @brief Submits one batched copy between device memory and the pinned runs of a host slot
   *
   * Always routes through @c device_copy_batch::enqueue (never raw @c cudaMemcpyAsync) so
   * fault-injection instrumentation observes every Stage 2 host copy.
   *
   * @param[in]     stream       CUDA stream on which to enqueue the batched copy
   * @param[in,out] device_bytes Base device pointer (source for @c copy_direction::DEVICE_TO_HOST,
   *                             destination for @c copy_direction::HOST_TO_DEVICE)
   * @param[in]     bytes        Number of bytes to copy
   * @param[in]     position     Window position in `[0, _host_window.chunks)`
   * @param[in]     slot         Host slot index in `[0, _host_window.slots)`
   * @param[in]     direction    Transfer direction between device and host memory
   */
  void submit_host_copy(cudaStream_t stream,
                        std::byte* device_bytes,
                        std::size_t bytes,
                        std::size_t position,
                        std::size_t slot,
                        copy_direction direction)
  {
    auto const [begin, end] = _host_window.slot_run_range(position, slot);
    _copies.clear();
    std::size_t offset = 0;
    for (std::size_t idx = begin; idx < end && offset < bytes; ++idx) {
      auto const& run  = _host_window.runs[idx];
      auto const count = std::min(run.bytes, bytes - offset);
      if (direction == copy_direction::DEVICE_TO_HOST) {
        _copies.add(run.ptr, device_bytes + offset, count);
      } else {
        _copies.add(device_bytes + offset, run.ptr, count);
      }
      offset += count;
    }
    check_cuda(_copies.enqueue(::cuda::stream_ref{stream}),
               "device_copy_batch::enqueue(array union)");
  }

  /**
   * @brief Two-dimensional lookup table of most-recent Stage 2 transfer events per `(island, win)`
   */
  class window_events {
   public:
    /**
     * @brief Allocates storage for @p islands rows by @p window columns, initialized to null
     *
     * @param[in] islands Number of islands
     * @param[in] window  Number of chunks in flight in the pinned host window
     */
    void allocate(std::size_t islands, std::size_t window)
    {
      _slots.assign(checked_multiply(islands, window), nullptr);
      _width = window;
    }

    /**
     * @brief Returns a mutable reference to the event handle for (@p island, @p win)
     *
     * @pre `win < _width` and `island * _width + win < _slots.size()`
     *
     * @param[in] island Island index
     * @param[in] win    Window position index
     * @return Reference to the stored @c cudaEvent_t handle
     */
    [[nodiscard]] cudaEvent_t& at(std::size_t island, std::size_t win) noexcept
    {
      assert(win < _width);
      auto const index = island * _width + win;
      assert(index < _slots.size());
      return _slots[index];
    }

   private:
    std::vector<cudaEvent_t> _slots;  ///< Row-major `[island * _width + win]` event table
    std::size_t _width = 0;           ///< Number of window positions per island
  };

  /**
   * @brief Enqueues downloads of chunk @p sequence from every contributing island's chunk owner
   *
   * Records each download completion event into @c _last_down. When @p reuse_wait is
   * @c window_reuse_wait::REMOTE_UPLOADS, waits on prior remote upload events in @c _last_up before
   * reusing the window slot.
   *
   * @param[in] sequence   Global chunk sequence index to download
   * @param[in] reuse_wait Whether each download waits on remote upload events before reusing the
   *                       window slot
   */
  void submit_download_step(std::size_t sequence, window_reuse_wait reuse_wait)
  {
    auto const& piece = _chunks[sequence];
    auto const win    = sequence % _host_window.chunks;
    for (std::size_t q = 0; q < _islands.size(); ++q) {
      auto& island_q = _islands[q];
      if (!island_q.input) { continue; }
      auto& owner_q      = island_q.owner_of(sequence);
      auto const dstream = owner_q.ws.download_stream();
      scoped_device_if guard{
        is_device_relative(dstream), owner_q.device, "cudaSetDevice(download)"};
      if (reuse_wait == window_reuse_wait::REMOTE_UPLOADS && sequence >= _host_window.chunks) {
        for (std::size_t p = 0; p < _islands.size(); ++p) {
          if (p != q && _islands[p].uploads) {
            check_cuda(cudaStreamWaitEvent(dstream, _last_up.at(p, win), 0),
                       "cudaStreamWaitEvent(window reuse)");
          }
        }
      }
      submit_host_copy(dstream,
                       chunk_of(owner_q.member, piece),
                       piece.bytes,
                       win,
                       island_q.input_index,
                       copy_direction::DEVICE_TO_HOST);
      auto const down_ev = owner_q.down_done[owner_q.down_count++ % owner_q.down_done.size()].get();
      check_cuda(cudaEventRecord(down_ev, dstream), "cudaEventRecord(download)");
      _last_down.at(q, win) = down_ev;
    }
  }

  /**
   * @brief Synchronizes chunk @p sequence's downloads on the calling thread and ORs them into host
   *        slot @c _inputs
   *
   * Used only in the degraded host-combine Stage 2 path when device scratch was refused. Also
   * synchronizes prior uploads from `sequence - _host_window.chunks` before overwriting slot
   * @c _inputs.
   *
   * @param[in] sequence Global chunk sequence index to combine on the host
   */
  void combine_on_host(std::size_t sequence)
  {
    using clock        = std::chrono::steady_clock;
    using milliseconds = std::chrono::duration<double, std::milli>;
    auto const win     = sequence % _host_window.chunks;
    auto const arrived = clock::now();
    for (std::size_t idx = 0; idx < _islands.size(); ++idx) {
      auto const& entry = _islands[idx];
      if (entry.input) {
        check_cuda(cudaEventSynchronize(_last_down.at(idx, win)), "cudaEventSynchronize(download)");
      }
      if (entry.uploads && sequence >= _host_window.chunks) {
        check_cuda(cudaEventSynchronize(_last_up.at(idx, win)), "cudaEventSynchronize(upload)");
      }
    }
    auto const started = clock::now();
    {
      nvtx_scoped_range or_range{"dynfilter::accum::host_or"};
      auto const bytes    = _chunks[sequence].bytes;
      auto const out_slot = _host_window.first_block(win, _inputs);
      for (std::size_t offset = 0; offset < bytes;) {
        auto const block = offset / _host_window.block_bytes;
        auto const count = std::min(_host_window.block_bytes, bytes - offset);
        for (std::size_t input = 0; input < _inputs; ++input) {
          _or_inputs[input] =
            _host_window.blocks->at(_host_window.first_block(win, input) + block).first(count);
        }
        or_host_spans(_or_inputs, _host_window.blocks->at(out_slot + block).first(count));
        offset += count;
      }
    }
    _report.host_wait_ms += milliseconds{started - arrived}.count();
    _report.host_or_ms += milliseconds{clock::now() - started}.count();
  }

  /**
   * @brief Records completion of an upload turn on @p ustream into `_last_up.at(island, win)`
   *
   * @param[in,out] owner   Chunk owner whose @c member_state::up_done ring provides the event
   * @param[in]     ustream Upload stream on which to record the event
   * @param[in]     island  Island index in @c _islands
   * @param[in]     win     Window position in `[0, _host_window.chunks)`
   * @return Recorded @c cudaEvent_t handle
   */
  cudaEvent_t record_upload_done(member_state& owner,
                                 cudaStream_t ustream,
                                 std::size_t island,
                                 std::size_t win)
  {
    auto const up_ev = owner.up_done[owner.up_count++ % owner.up_done.size()].get();
    check_cuda(cudaEventRecord(up_ev, ustream), "cudaEventRecord(upload)");
    _last_up.at(island, win) = up_ev;
    return up_ev;
  }

  /**
   * @brief Waits on remote (and own) download events, launches @c enqueue_or_zerocopy_host for
   *        chunk @p piece on @p owner's caller stream, and records upload completion
   *
   * @pre @p owner's GPU is the calling thread's current CUDA device
   *
   * @param[in]     island_idx Island index of @p owner in @c _islands
   * @param[in,out] owner      Chunk owner executing the zero-scratch Stage 2 kernel
   * @param[in]     piece      Chunk descriptor
   * @param[in]     win        Window position in `[0, _host_window.chunks)`
   */
  void submit_zerocopy_stage2_chunk(std::size_t island_idx,
                                    member_state& owner,
                                    union_chunk const& piece,
                                    std::size_t win)
  {
    auto const mstream = stream_of(owner.member);
    assert(_zc_remote_slots.capacity() >= owner.remote_slots);
    _zc_remote_slots.clear();
    for (std::size_t r = 0; r < _islands.size(); ++r) {
      if (r == island_idx || !_islands[r].input) { continue; }
      check_cuda(cudaStreamWaitEvent(mstream, _last_down.at(r, win), 0),
                 "cudaStreamWaitEvent(stage2 zerocopy download)");
      auto const [begin, end] = _host_window.slot_run_range(win, _islands[r].input_index);
      _zc_remote_slots.push_back(
        std::span<mapped_host_run const>{owner.mapped_host_runs}.subspan(begin, end - begin));
    }
    if (_islands[island_idx].input) {
      check_cuda(cudaStreamWaitEvent(mstream, _last_down.at(island_idx, win), 0),
                 "cudaStreamWaitEvent(stage2 zerocopy own download)");
    }
    enqueue_or_zerocopy_host(chunk_of(owner.member, piece), _zc_remote_slots, piece.bytes, mstream);
    (void)record_upload_done(owner, mstream, island_idx, win);
  }

  /**
   * @brief Runs the degraded Stage 2 loop using calling-thread host ORs
   *
   * Keeps up to @c _host_window.chunks chunks downloading ahead, synchronizes and ORs each chunk
   * into host slot @c _inputs via @c combine_on_host, and uploads the combined slot directly into
   * each uploading island's chunk.
   */
  void submit_stage2_host_combine()
  {
    auto const count       = _chunks.size();
    std::size_t downloaded = 0;
    for (std::size_t sequence = 0; sequence < count; ++sequence) {
      for (; downloaded < std::min(sequence + _host_window.chunks, count); ++downloaded) {
        submit_download_step(downloaded, window_reuse_wait::NONE);
      }
      combine_on_host(sequence);
      auto const& piece = _chunks[sequence];
      auto const win    = sequence % _host_window.chunks;
      for (std::size_t p = 0; p < _islands.size(); ++p) {
        auto& island_p = _islands[p];
        if (!island_p.uploads) { continue; }
        auto& owner_p      = island_p.owner_of(sequence);
        auto const ustream = owner_p.ws.upload_stream();
        scoped_device_if guard{
          is_device_relative(ustream), owner_p.device, "cudaSetDevice(host combine upload)"};
        submit_host_copy(ustream,
                         chunk_of(owner_p.member, piece),
                         piece.bytes,
                         win,
                         _inputs,
                         copy_direction::HOST_TO_DEVICE);
        (void)record_upload_done(owner_p, ustream, p, win);
      }
    }
  }

  /**
   * @brief Runs the normal Stage 2 loop using asynchronous device events and GPU ORs
   *
   * Streams downloads and uploads through device events without host blocking, merging remote
   * contributing islands via @c enqueue_or_chunk (or copying directly when `_inputs == 1`).
   */
  void submit_stage2_gpu_combine()
  {
    auto const count = _chunks.size();
    auto const single_src =
      _inputs == 1 ? static_cast<std::size_t>(std::ranges::find_if(_islands, &island_state::input) -
                                              _islands.begin())
                   : 0;
    for (std::size_t sequence = 0; sequence < count; ++sequence) {
      submit_download_step(sequence, window_reuse_wait::REMOTE_UPLOADS);
      auto const& piece = _chunks[sequence];
      auto const win    = sequence % _host_window.chunks;
      for (std::size_t p = 0; p < _islands.size(); ++p) {
        auto& island_p = _islands[p];
        if (!island_p.uploads) { continue; }
        auto& owner_p = island_p.owner_of(sequence);
        if (_inputs == 1) {
          auto const ustream = owner_p.ws.upload_stream();
          scoped_device_if guard{
            is_device_relative(ustream), owner_p.device, "cudaSetDevice(stage2 gpu combine)"};
          check_cuda(cudaStreamWaitEvent(ustream, _last_down.at(single_src, win), 0),
                     "cudaStreamWaitEvent(download)");
          submit_host_copy(ustream,
                           chunk_of(owner_p.member, piece),
                           piece.bytes,
                           win,
                           0,
                           copy_direction::HOST_TO_DEVICE);
          (void)record_upload_done(owner_p, ustream, p, win);
          continue;
        }
        if (owner_p.zero_scratch_s2) {
          scoped_device merge_guard{owner_p.device, "cudaSetDevice(stage2 zerocopy host)"};
          submit_zerocopy_stage2_chunk(p, owner_p, piece, win);
          continue;
        }
        auto const ustream = owner_p.ws.upload_stream();
        auto const turn    = owner_p.s2_count++;
        auto const buf     = turn % owner_p.s2_merged.size();
        auto* const slots  = static_cast<std::byte*>(owner_p.ws.scratch->data()) +
                            buf * owner_p.remote_slots * _slot_bytes;
        cudaEvent_t up_ev = nullptr;
        {
          scoped_device_if guard{
            is_device_relative(ustream), owner_p.device, "cudaSetDevice(stage2 gpu upload)"};
          if (turn >= 2) {
            check_cuda(cudaStreamWaitEvent(ustream, owner_p.s2_merged[buf].get(), 0),
                       "cudaStreamWaitEvent(stage2 scratch reuse)");
          }
          std::size_t slot_idx = 0;
          for (std::size_t r = 0; r < _islands.size(); ++r) {
            if (r == p || !_islands[r].input) { continue; }
            check_cuda(cudaStreamWaitEvent(ustream, _last_down.at(r, win), 0),
                       "cudaStreamWaitEvent(download)");
            submit_host_copy(ustream,
                             slots + slot_idx * _slot_bytes,
                             piece.bytes,
                             win,
                             _islands[r].input_index,
                             copy_direction::HOST_TO_DEVICE);
            ++slot_idx;
          }
          up_ev = record_upload_done(owner_p, ustream, p, win);
        }
        scoped_device merge_guard{owner_p.device, "cudaSetDevice(stage2 gpu merge)"};
        auto const mstream = stream_of(owner_p.member);
        check_cuda(cudaStreamWaitEvent(mstream, up_ev, 0), "cudaStreamWaitEvent(upload)");
        if (island_p.input) {
          check_cuda(cudaStreamWaitEvent(mstream, _last_down.at(p, win), 0),
                     "cudaStreamWaitEvent(own download)");
        }
        enqueue_or_chunk(chunk_of(owner_p.member, piece),
                         slots,
                         _slot_bytes,
                         owner_p.remote_slots,
                         piece.bytes,
                         mstream);
        check_cuda(cudaEventRecord(owner_p.s2_merged[buf].get(), mstream),
                   "cudaEventRecord(stage2 merged)");
      }
    }
  }

  /**
   * @brief Submits Stage 2: cross-island exchange through pinned host memory
   *
   * Enforces an island-wide Stage 1 barrier via @c member_state::stage1_done, dispatches to
   * @c submit_stage2_host_combine or @c submit_stage2_gpu_combine, and bridges
   * @c member_state::download_settled and @c member_state::upload_settled back onto each member's
   * caller stream.
   */
  void submit_stage2()
  {
    for (auto& entry : _islands) {
      for (auto& m : entry.members) {
        if (!m.stage1_done) { continue; }
        auto const stream = stream_of(m.member);
        scoped_device_if guard{is_device_relative(stream), m.device, "cudaSetDevice(stage1 done)"};
        check_cuda(cudaEventRecord(m.stage1_done.get(), stream), "cudaEventRecord(stage1 done)");
      }
      // Island-wide Stage 1 -> Stage 2 barrier so no GPU starts PCIe Host DMA or zero-copy OR
      // while an island peer is still copying from it over P2P.
      for (auto& m : entry.members) {
        bool const has_d  = m.ws.download != nullptr;
        bool const has_u  = m.ws.upload != nullptr;
        bool const has_zc = m.zero_scratch_s2 && m.owned_chunks != 0;
        if (!has_d && !has_u && !has_zc) { continue; }
        auto const mstream    = stream_of(m.member);
        bool const need_guard = (has_d && is_device_relative(m.ws.download)) ||
                                (has_u && is_device_relative(m.ws.upload)) ||
                                (has_zc && is_device_relative(mstream));
        scoped_device_if guard{need_guard, m.device, "cudaSetDevice(stage2 barrier)"};
        for (auto const& peer : entry.members) {
          if (!peer.stage1_done) { continue; }
          if (has_d) {
            check_cuda(cudaStreamWaitEvent(m.ws.download_stream(), peer.stage1_done.get(), 0),
                       "cudaStreamWaitEvent(stage1 done)");
          }
          if (has_u) {
            check_cuda(cudaStreamWaitEvent(m.ws.upload_stream(), peer.stage1_done.get(), 0),
                       "cudaStreamWaitEvent(stage1 done)");
          }
          if (has_zc && peer.member != m.member) {
            check_cuda(cudaStreamWaitEvent(mstream, peer.stage1_done.get(), 0),
                       "cudaStreamWaitEvent(stage1 done)");
          }
        }
        if (has_u && m.root_scratch_ready) {
          check_cuda(cudaStreamWaitEvent(m.ws.upload_stream(), m.root_scratch_ready.get(), 0),
                     "cudaStreamWaitEvent(root scratch ready)");
        }
      }
    }

    if (_host_combine && _inputs >= 2) {
      submit_stage2_host_combine();
    } else {
      submit_stage2_gpu_combine();
    }

    for (auto& entry : _islands) {
      for (auto& m : entry.members) {
        if (!m.download_settled && !m.upload_settled) { continue; }
        auto const member_stream = stream_of(m.member);
        if (m.download_settled) {
          auto const dstream = m.ws.download_stream();
          {
            scoped_device_if guard{
              is_device_relative(dstream), m.device, "cudaSetDevice(download settled)"};
            check_cuda(cudaEventRecord(m.download_settled.get(), dstream),
                       "cudaEventRecord(download settled)");
          }
          scoped_device_if guard{
            is_device_relative(member_stream), m.device, "cudaSetDevice(stage2 settled)"};
          check_cuda(cudaStreamWaitEvent(member_stream, m.download_settled.get(), 0),
                     "cudaStreamWaitEvent(download settled)");
        }
        if (m.upload_settled) {
          auto const ustream = m.ws.upload_stream();
          {
            scoped_device_if guard{
              is_device_relative(ustream), m.device, "cudaSetDevice(upload settled)"};
            check_cuda(cudaEventRecord(m.upload_settled.get(), ustream),
                       "cudaEventRecord(upload settled)");
          }
          scoped_device_if guard{
            is_device_relative(member_stream), m.device, "cudaSetDevice(stage2 settled)"};
          check_cuda(cudaStreamWaitEvent(member_stream, m.upload_settled.get(), 0),
                     "cudaStreamWaitEvent(upload settled)");
        }
      }
    }
  }

  /**
   * @brief Submits Stage 3: intra-island all-gather from each chunk's owner to its island peers
   *
   * Records @c member_state::settled on each chunk owner before peer copies and skips copying into
   * @c _sole_contributor, which already holds the completed union.
   */
  void submit_stage3()
  {
    for (auto& entry : _islands) {
      if (!entry.needs_allgather(_crosses_host)) { continue; }
      for (auto& owner : entry.members) {
        if (!owner.settled) { continue; }
        {
          auto const owner_stream = stream_of(owner.member);
          scoped_device_if guard{
            is_device_relative(owner_stream), owner.device, "cudaSetDevice(owner settled)"};
          check_cuda(cudaEventRecord(owner.settled.get(), owner_stream),
                     "cudaEventRecord(owner settled)");
        }
        for (auto const& peer : entry.members) {
          if (peer.member == owner.member) { continue; }
          if (_sole_contributor && peer.member == *_sole_contributor) { continue; }
          auto const peer_stream = stream_of(peer.member);
          scoped_device_if guard{
            is_device_relative(peer_stream), peer.device, "cudaSetDevice(all-gather wait)"};
          check_cuda(cudaStreamWaitEvent(peer_stream, owner.settled.get(), 0),
                     "cudaStreamWaitEvent(all-gather)");
        }
      }
    }

    // Group chunks in strides of M and rotate peers by step so every wave sends at most once from
    // each owner and receives at most once on each peer (conflict-free ring schedule).
    for (auto const& entry : _islands) {
      if (!entry.needs_allgather(_crosses_host)) { continue; }
      auto const count = entry.members.size();
      for (std::size_t base = 0; base < _chunks.size(); base += count) {
        for (std::size_t step = 1; step < count; ++step) {
          for (std::size_t pos = 0; pos < count && base + pos < _chunks.size(); ++pos) {
            auto const& piece = _chunks[base + pos];
            auto const& owner = entry.members[pos];
            auto const& peer  = entry.members[(pos + step) % count];
            if (_sole_contributor && peer.member == *_sole_contributor) { continue; }
            auto const peer_stream = stream_of(peer.member);
            scoped_device_if guard{
              is_device_relative(peer_stream), peer.device, "cudaSetDevice(all-gather copy)"};
            check_cuda(cudaMemcpyPeerAsync(chunk_of(peer.member, piece),
                                           peer.device,
                                           chunk_of(owner.member, piece),
                                           owner.device,
                                           piece.bytes,
                                           peer_stream),
                       "cudaMemcpyPeerAsync(all-gather)");
          }
        }
      }
    }
  }

  /**
   * @brief Submits one island's fused H2D upload from host slot 0 and optional source-driven P2P
   *        fanout to remaining island peers for chunk @p piece
   *
   * @param[in]     piece        Chunk descriptor
   * @param[in]     win          Window position in `[0, _host_window.chunks)`
   * @param[in]     d2h_ev       Download completion event for host slot `(win, 0)`
   * @param[in]     island_index Row in @c _last_up recording H2D completion for slot reuse
   * @param[in,out] leader       Member receiving host slot 0 via H2D
   * @param[in]     p2p_peers    Additional members of @p leader's island receiving via P2P
   */
  void submit_broadcast_fanout_one(union_chunk const& piece,
                                   std::size_t win,
                                   cudaEvent_t d2h_ev,
                                   std::size_t island_index,
                                   member_state& leader,
                                   std::span<member_state* const> p2p_peers)
  {
    auto const ustream = leader.ws.upload_stream();
    check_cuda(cudaStreamWaitEvent(ustream, d2h_ev, 0), "cudaStreamWaitEvent(broadcast download)");
    submit_host_copy(
      ustream, chunk_of(leader.member, piece), piece.bytes, win, 0, copy_direction::HOST_TO_DEVICE);
    auto const h2d_ev = record_upload_done(leader, ustream, island_index, win);
    if (p2p_peers.empty()) { return; }
    check_cuda(cudaStreamWaitEvent(leader.ws.s3_peer, h2d_ev, 0),
               "cudaStreamWaitEvent(broadcast p2p fanout)");
    for (auto const* peer : p2p_peers) {
      check_cuda(cudaMemcpyPeerAsync(chunk_of(peer->member, piece),
                                     peer->device,
                                     chunk_of(leader.member, piece),
                                     leader.device,
                                     piece.bytes,
                                     leader.ws.s3_peer),
                 "cudaMemcpyPeerAsync(broadcast p2p fanout)");
    }
  }

  /**
   * @brief Runs @c union_schedule::SOLE_CONTRIBUTOR_BROADCAST (zero Stage 1, zero scratch, zero OR)
   *
   * Sole contributor streams D2H into host slot 0 while the first local peer (over the
   * contributing switch's idle RX uplink) and every remote island leader receive H2D and chain
   * source-driven P2P to remaining island peers.
   */
  void submit_sole_contributor_broadcast()
  {
    record_member_ready_events();

    assert(_sole_producer != nullptr);
    auto& producer     = *_sole_producer;
    auto const dstream = producer.ws.download_stream();
    check_cuda(cudaStreamWaitEvent(dstream, producer.ready.get(), 0),
               "cudaStreamWaitEvent(sole download ready)");
    for (auto const& rx : _broadcast_receivers) {
      auto& leader = *rx.h2d_leader;
      check_cuda(cudaStreamWaitEvent(leader.ws.upload_stream(), leader.ready.get(), 0),
                 "cudaStreamWaitEvent(broadcast upload ready)");
      for (auto const* peer : rx.p2p_peers) {
        check_cuda(cudaStreamWaitEvent(leader.ws.s3_peer, peer->ready.get(), 0),
                   "cudaStreamWaitEvent(broadcast p2p peer ready)");
      }
    }

    for (std::size_t sequence = 0; sequence < _chunks.size(); ++sequence) {
      auto const& piece = _chunks[sequence];
      auto const win    = sequence % _host_window.chunks;
      if (sequence >= _host_window.chunks) {
        for (auto const& rx : _broadcast_receivers) {
          check_cuda(cudaStreamWaitEvent(dstream, _last_up.at(rx.island_index, win), 0),
                     "cudaStreamWaitEvent(sole window reuse)");
        }
      }
      submit_host_copy(dstream,
                       chunk_of(producer.member, piece),
                       piece.bytes,
                       win,
                       0,
                       copy_direction::DEVICE_TO_HOST);
      auto const d2h_ev =
        producer.down_done[producer.down_count++ % producer.down_done.size()].get();
      check_cuda(cudaEventRecord(d2h_ev, dstream), "cudaEventRecord(sole download)");
      for (auto const& rx : _broadcast_receivers) {
        submit_broadcast_fanout_one(
          piece, win, d2h_ev, rx.island_index, *rx.h2d_leader, rx.p2p_peers);
      }
    }
  }

  /**
   * @brief Pinned host staging window blocks and coalesced run metadata for Stage 2
   *
   * Declared before @c _islands so island streams finish and release before host blocks are freed.
   */
  struct host_staging_window {
    cucascade::memory::fixed_multiple_blocks_allocation blocks;  ///< Pinned host window blocks
    std::size_t chunks      = 0;                                 ///< Chunks in flight per host slot
    std::size_t slots       = 0;                                 ///< Host slots per chunk in flight
    std::size_t block_bytes = 0;            ///< Size of one pinned host block in bytes
    std::size_t slot_blocks = 0;            ///< Number of pinned blocks per host slot
    std::vector<host_run> runs;             ///< Same-slab coalesced host runs per slot
    std::vector<std::size_t> slot_offsets;  ///< Start/end indices into @c runs

    /**
     * @brief Releases pinned host blocks and resets all window metadata to empty
     */
    void reset() noexcept
    {
      blocks.reset();
      chunks      = 0;
      slots       = 0;
      block_bytes = 0;
      slot_blocks = 0;
      runs.clear();
      slot_offsets.clear();
    }

    /**
     * @brief Returns the first pinned block index for @p slot at window @p position
     */
    [[nodiscard]] std::size_t first_block(std::size_t position, std::size_t slot) const noexcept
    {
      return (position * slots + slot) * slot_blocks;
    }

    /**
     * @brief Returns the half-open @c runs index range `[begin, end)` for `(position, slot)`
     */
    [[nodiscard]] std::pair<std::size_t, std::size_t> slot_run_range(
      std::size_t position, std::size_t slot) const noexcept
    {
      auto const slot_idx = position * slots + slot;
      return {slot_offsets[slot_idx], slot_offsets[slot_idx + 1]};
    }
  };

  union_request const& _request;                         ///< Borrowed caller request
  union_report _report;                                  ///< Accumulated execution report
  std::vector<union_chunk> _chunks;                      ///< Every chunk in submit order
  std::size_t _slot_bytes  = 0;                          ///< Largest chunk size: one slot
  std::size_t _total_bytes = 0;                          ///< Sum of @c union_shape::bytes
  bool _coalesced          = false;                      ///< True if chunks were coalesced
  std::size_t _inputs      = 0;                          ///< Number of contributing islands
  bool _crosses_host       = false;                      ///< Whether Stage 2 crosses host
  union_schedule _schedule = union_schedule::NO_OP;      ///< Active execution schedule
  bool _host_combine       = false;                      ///< Degraded unmapped host-OR mode
  bool _allow_mapped_host  = true;                       ///< Whether mapped-host S2 is allowed
  std::optional<std::uint8_t> _sole_contributor;         ///< Sole global contributor, if any
  std::vector<std::pair<int, bool>> _host_mapped_cache;  ///< Cached mapped-host probes per GPU
  std::vector<std::tuple<int, std::uint8_t, bool>>
    _peer_accessible_cache;                      ///< Cached peer-array accessibility per (dev, src)
  std::vector<std::byte const*> _p2p_peer_ptrs;  ///< Reusable Stage 1 direct peer list
  std::vector<std::span<mapped_host_run const>> _zc_remote_slots;  ///< Reusable Stage 2 run table
  std::vector<std::span<std::byte const>> _or_inputs;  ///< Scratch span table for @c or_host_spans
  std::vector<cudaEvent_t> _ready_by_member;           ///< Stage 1 source-ready event per member
  sirius::cuda::device_copy_batch _copies;             ///< Reusable host/device copy batch builder
  window_events _last_down;            ///< Latest download event per `(island, win)`
  window_events _last_up;              ///< Latest upload event per `(island, win)`
  std::vector<device_stream> _joined;  ///< Root stream followed by all used streams
  std::vector<completion_target> _completion_targets;  ///< Non-root streams joined in @c wait
  host_staging_window _host_window;        ///< Pinned host window (destroyed after @c _islands)
  std::vector<island_state> _islands;      ///< Island workspaces, with the root's island first
  member_state* _sole_producer = nullptr;  ///< Sole contributor for broadcast
  std::vector<broadcast_receiver> _broadcast_receivers;  ///< Fused H2D + P2P broadcast targets
};

/**
 * @brief Runs @p body and host-synchronizes every stream in @p streams on failure
 *
 * If @p body throws, selects each stream's owning GPU before calling @c cudaStreamSynchronize so
 * device-relative streams (the default or per-thread default stream) synchronize on the member's
 * GPU rather than the root GPU.
 *
 * @throw unjoined_gpu_work nested around the original exception if any stream could not be joined
 * @throw accumulation_cuda_error nested around the original exception if synchronization returned
 *        a CUDA error after all streams drained
 *
 * @tparam Body Invocable callable type
 *
 * @param[in] streams Streams paired with their owning GPU IDs to synchronize on failure
 * @param[in] body    Callable to execute
 * @return Return value of invoking @p body
 */
template <std::invocable Body>
decltype(auto) join_on_failure_on_devices(std::span<device_stream const> streams, Body&& body)
{
  try {
    return std::invoke(std::forward<Body>(body));
  } catch (...) {
    bool unjoined           = false;
    cudaError_t failed_join = cudaSuccess;
    for (auto const& [stream, device] : streams) {
      scoped_device_noexcept guard{device};
      if (guard.status() != cudaSuccess) {
        failed_join = guard.status();
        (void)cudaGetLastError();
        unjoined = true;
        sirius::log::log_noexcept([&] {
          SIRIUS_LOG_ERROR(
            "[join_on_failure] failed to select GPU {} for host join after a failure: {}",
            device,
            cudaGetErrorString(guard.status()));
        });
        continue;
      }
      auto const synced = cudaStreamSynchronize(stream.get());
      if (synced == cudaSuccess) { continue; }
      failed_join = synced;
      (void)cudaGetLastError();
      // A query can also report an asynchronous error without establishing completion.
      if (cudaStreamQuery(stream.get()) != cudaSuccess) { unjoined = true; }
      (void)cudaGetLastError();
      sirius::log::log_noexcept([&] {
        SIRIUS_LOG_ERROR("[join_on_failure] host join after a failure failed on GPU {}: {}",
                         device,
                         cudaGetErrorString(synced));
      });
    }
    if (unjoined) { std::throw_with_nested(unjoined_gpu_work{}); }
    if (!streams.empty()) {
      int current = -1;
      if (cudaGetDevice(&current) == cudaSuccess && current != streams.front().device) {
        (void)cudaSetDevice(streams.front().device);
      }
    }
    if (failed_join != cudaSuccess) {
      std::throw_with_nested(accumulation_cuda_error{
        failed_join, false, "cudaStreamSynchronize during accumulation failure cleanup"});
    }
    throw;
  }
}

/**
 * @brief Validates structural, size, and alignment preconditions of @p request
 *
 * @throw accumulation_invariant_error if member counts, island IDs, shapes, or array pointers are
 *        inconsistent or not 16-byte aligned
 *
 * @param[in] request Union request to validate
 */
void validate(union_request const& request)
{
  auto const members = request.members.size();
  bool valid = members != 0 && members == request.island_ids.size() && request.root < members &&
               members <= std::numeric_limits<std::uint8_t>::max();
  for (auto const& shape : request.shapes) {
    valid = valid && shape.chunk_bytes != 0 && shape.chunk_bytes % sizeof(uint4) == 0 &&
            shape.bytes % sizeof(uint4) == 0;
  }
  for (auto const& member : request.members) {
    valid = valid && member.space != nullptr && member.arrays.size() == request.shapes.size();
    if (!valid) { break; }
    for (std::size_t idx = 0; idx < request.shapes.size(); ++idx) {
      if (request.shapes[idx].bytes == 0) { continue; }
      auto* const ptr = member.arrays[idx];
      valid =
        valid && ptr != nullptr && reinterpret_cast<std::uintptr_t>(ptr) % alignof(uint4) == 0;
    }
  }
  if (!valid) { throw accumulation_invariant_error{"inconsistent array union request"}; }
}

}  // namespace

std::optional<union_report> unite(union_request const& request)
{
  validate(request);
  std::unique_ptr<union_run> run;
  try {
    bool allow_coalesce    = true;
    bool allow_mapped_host = true;
    prepare_status status  = prepare_status::REFUSED;
    for (;;) {
      run.reset();
      run    = std::make_unique<union_run>(request);
      status = run->prepare(allow_coalesce, allow_mapped_host);
      if (status == prepare_status::RETRY_WITHOUT_COALESCING && allow_coalesce) {
        allow_coalesce = false;
        continue;
      }
      if (status == prepare_status::RETRY_UNMAPPED_HOST && allow_mapped_host) {
        allow_mapped_host = false;
        continue;
      }
      break;
    }
    if (status != prepare_status::READY) { return std::nullopt; }
  } catch (std::bad_alloc const&) {
    // No array transfers or kernels were submitted: a refused host allocation only refuses the
    // call.
    return std::nullopt;
  }
  try {
    join_on_failure_on_devices(run->streams(), [&] {
      run->submit();
      run->wait();
    });
  } catch (unjoined_gpu_work const&) {
    // Unfinished work may still touch the workspace: never free it or reuse its streams.
    run->detach_scratch_reservations();
    (void)run.release();
    throw;
  }
  return run->take_report();
}

}  // namespace sirius::op::detail
