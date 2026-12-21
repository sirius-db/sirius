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
 * - @c union_run builds a @c union_plan, acquires per-GPU @c device_workspace allocations and
 *   pinned host blocks, and submits Stage 1 (reduce-scatter), Stage 2 (cross-island host
 *   exchange), and Stage 3 (all-gather) using @c or_chunk_slots on the GPU and @c or_host_spans
 *   on the degraded host-combine path.
 * - @c join_on_failure_on_devices host-synchronizes every stream touched by @c union_run if
 *   submission or completion fails.
 */

#include "cuda/device_copy_batch.hpp"
#include "memory/held_gpu_memory.hpp"
#include "memory/runtime_stream_pool.hpp"

#include <rmm/cuda_device.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>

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
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace sirius::op::detail {

namespace {

using sirius::memory::held_gpu_memory;
using stream_lease = sirius::memory::runtime_stream_pool::lease;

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
                               int source_count,
                               std::size_t word_count)
{
  auto const stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (auto index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < word_count;
       index += stride) {
    uint4 value = destination[index];
    for (int source = 0; source < source_count; ++source) {
      uint4 const slot = scratch[static_cast<std::size_t>(source) * slot_stride + index];
      value.x |= slot.x;
      value.y |= slot.y;
      value.z |= slot.z;
      value.w |= slot.w;
    }
    destination[index] = value;
  }
}

/**
 * @brief Launches @c or_chunk_slots over one chunk of 16-byte words
 *
 * @pre @p bytes and @p slot_bytes are multiples of `sizeof(uint4)`
 *
 * @throw accumulation_cuda_error if a pending CUDA error exists or launching @c or_chunk_slots
 *                                fails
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
                      cudaStream_t stream)
{
  constexpr unsigned threads = 256;
  auto const words           = bytes / sizeof(uint4);
  auto const blocks =
    static_cast<unsigned>(std::min<std::size_t>(::cuda::ceil_div(words, threads), 4096));
  check_cuda(cudaGetLastError(), "pending CUDA error before or_chunk_slots");
  or_chunk_slots<<<blocks, threads, 0, stream>>>(reinterpret_cast<uint4*>(chunk),
                                                 reinterpret_cast<uint4 const*>(scratch),
                                                 slot_bytes / sizeof(uint4),
                                                 static_cast<int>(sources),
                                                 words);
  check_cuda(cudaGetLastError(), "or_chunk_slots", /*kernel_launch=*/true);
}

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
 * @brief One contiguous chunk of one input array
 */
struct chunk {
  std::size_t array;   ///< Index into @c union_request::shapes and each member's array span
  std::size_t offset;  ///< Byte offset of this chunk within @c array
  std::size_t bytes;   ///< Size of this chunk in bytes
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
 * Destroyed with @c device selected as the current CUDA device and in buffer-before-reservation
 * order so @c scratch is freed before @c scratch_lease releases its reservation.
 */
struct device_workspace {
  int device;                                 ///< CUDA device ID owning these resources
  std::optional<stream_lease> ingress_lease;  ///< Absent for root, which uses the caller's stream
  cudaStream_t ingress = nullptr;             ///< Carries Stage 1 peer copies into @c scratch
  std::optional<stream_lease> download;       ///< Owner-to-host transfer stream
  std::optional<stream_lease> upload;         ///< Host-to-owner transfer stream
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
   * Resets all optionals in @p other so @c ~device_workspace skips switching CUDA devices for the
   * moved-from instance.
   *
   * @param[in,out] other Source @c device_workspace whose resources are moved out
   */
  device_workspace(device_workspace&& other) noexcept
    : device{other.device},
      ingress_lease{std::move(other.ingress_lease)},
      ingress{std::exchange(other.ingress, nullptr)},
      download{std::move(other.download)},
      upload{std::move(other.upload)},
      scratch_lease{std::move(other.scratch_lease)},
      scratch{std::move(other.scratch)}
  {
    // Disengage moved-from optionals so ~device_workspace() skips switching CUDA devices.
    other.scratch_lease.reset();
    other.upload.reset();
    other.download.reset();
    other.ingress_lease.reset();
  }

  device_workspace& operator=(device_workspace&&) noexcept = delete;

  /**
   * @brief Frees @c scratch before detaching @c scratch_lease and releasing streams with @c device
   *        selected via @c scoped_device_noexcept
   */
  ~device_workspace() noexcept
  {
    if (!scratch && !scratch_lease && !upload && !download && !ingress_lease) { return; }
    scoped_device_noexcept guard{device};
    scratch.reset();
    // The reservation is detached only after the scratch it accounts for is freed.
    scratch_lease.reset();
    upload.reset();
    download.reset();
    ingress_lease.reset();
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
   * @brief Returns the raw CUDA stream handle for @c download
   *
   * @pre `download.has_value()`
   *
   * @return Raw @c cudaStream_t handle of @c download
   */
  [[nodiscard]] cudaStream_t download_stream() const noexcept
  {
    assert(download.has_value());
    return download->get().get();
  }

  /**
   * @brief Returns the raw CUDA stream handle for @c upload
   *
   * @pre `upload.has_value()`
   *
   * @return Raw @c cudaStream_t handle of @c upload
   */
  [[nodiscard]] cudaStream_t upload_stream() const noexcept
  {
    assert(upload.has_value());
    return upload->get().get();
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

  device_workspace ws;  ///< Per-GPU streams and scratch allocation

  std::optional<device_event> ready;               ///< Caller's writes on this member are complete
  std::optional<device_event> root_scratch_ready;  ///< Root Stage-2-only scratch allocation landed
  std::vector<device_event> s1_ingress_done;  ///< Per scratch buffer: Stage 1 peer copies landed
  std::vector<device_event> s1_merged;        ///< Per scratch buffer: Stage 1 OR read the buffer
  std::optional<device_event> stage1_done;    ///< Stage 1 (and caller writes) finished on owner
  std::vector<device_event> down_done;        ///< Per owner ring slot: chunk landed on host
  std::vector<device_event> up_done;          ///< Per owner ring slot: host slot(s) landed on GPU
  std::vector<device_event> s2_merged;        ///< Per scratch buffer: Stage 2 OR read the buffer
  std::optional<device_event> download_settled;  ///< Stage 2 downloads finished on @c download
  std::optional<device_event> upload_settled;    ///< Direct Stage 2 uploads finished on @c upload
  std::optional<device_event> settled;           ///< Owner's chunks hold final union for Stage 3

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
   * @brief Returns the member that owns global chunk @p sequence
   *
   * @pre `!members.empty()`
   *
   * @param[in] sequence Global chunk sequence index
   * @return Mutable reference to the owning @c member_state
   */
  [[nodiscard]] member_state& owner_of(std::size_t sequence) noexcept
  {
    return members[sequence % members.size()];
  }

  /**
   * @brief Returns the member that owns global chunk @p sequence
   *
   * @pre `!members.empty()`
   *
   * @param[in] sequence Global chunk sequence index
   * @return Const reference to the owning @c member_state
   */
  [[nodiscard]] member_state const& owner_of(std::size_t sequence) const noexcept
  {
    return members[sequence % members.size()];
  }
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
  ::cuda::stream_ref stream;              ///< Non-root stream to wait on
  int device;                             ///< CUDA device ID owning @c stream
  std::optional<device_event> completed;  ///< Event recorded on @c stream during @c union_run::wait
};

/**
 * @brief Execution state and three-stage submission sequence for one @c sirius::op::detail::unite
 *        call
 *
 * Ordering rules across global chunk index `s`, per-owner turn `k`, `buf = k % 2`, and
 * `win = s % _window`:
 * - Stage 1 (intra-island reduce-scatter): owner `u = I[s % |I|]` refills `u.ws.scratch[buf]` on
 *   `u.ws.ingress` only after `u.s1_merged[buf]` from `u`'s previous turn `k - 2`, and `u`'s
 *   stream ORs `u.ws.scratch[buf]` into `u`'s chunk after `u.s1_ingress_done[buf]`.
 * - Stage 2 (cross-island exchange): ordered after Stage 1 (and caller zero-fills/writes) via
 *   `u.stage1_done`, which also ensures `u.ws.scratch` is idle before Stage 2 reuses it.
 *   - Normal GPU-OR path (`!_host_combine`): contributing owner `u_q` refills host slot `(win, q)`
 *     only after `_last_up.at(p, win)` of every uploading island `p != q` from `s - _window`.
 *     Uploading owner `u_p` copies remote slots into `u_p.ws.scratch[buf]` after
 *     `u_p.s2_merged[buf]` and each `_last_down.at(r, win)`, then ORs them into `u_p`'s chunk on
 *     `u_p`'s stream after `_last_up.at(p, win)` and (when `I_p` contributes)
 *     `_last_down.at(p, win)`.
 *   - Degraded host-OR path (@c _host_combine): the calling thread synchronizes
 *     `_last_down.at(q, win)` and (for `s >= _window`) `_last_up.at(p, win)`, ORs slots
 *     `0 .. _inputs - 1` into slot @c _inputs, and uploads slot @c _inputs into `u_p`'s chunk on
 *     `u_p.ws.upload`.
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
   * Non-root islands (and non-root members of the root's island) acquire scratch before the root so
   * @c union_request::root_scratch is queried at most once even if another GPU triggers
   * degradation.
   *
   * @return False if the smallest pinned host window was refused; true otherwise
   */
  [[nodiscard]] bool prepare()
  {
    auto const members = _request.members.size();
    auto const contrib = std::make_unique<bool[]>(members);
    std::ranges::transform(_request.members, contrib.get(), &union_member::contributed);
    auto plan = union_plan::make(_request.island_ids, {contrib.get(), members}, _request.root);
    _joined.push_back({_request.root_stream, device_of(_request.root)});
    for (std::size_t member = 0; member < members; ++member) {
      join(_request.members[member].stream, device_of(member));
    }
    bool const has_bytes = std::ranges::any_of(
      _request.shapes, [](union_shape const& shape) { return shape.bytes != 0; });
    if (plan.moves_nothing() || !has_bytes) {
      _report.islands = static_cast<std::uint8_t>(plan.islands.size());
      create_completion_events();
      return true;
    }
    build_chunks();

    std::vector<island_state> non_root_islands;
    for (std::size_t index = 1; index < plan.islands.size();) {
      if (auto built = try_build_island(plan, plan.islands[index]); built) {
        non_root_islands.push_back(std::move(*built));
        ++index;
        continue;
      }
      _report.degraded = true;
      enable_host_combine(plan, non_root_islands);
      index = non_root_islands.size() + 1;
      if (plan.islands[index].members.size() >= 2) { plan = plan.split(index); }
    }

    if (auto root_built = try_build_island(plan, plan.islands[0]); root_built) {
      _islands.reserve(1 + non_root_islands.size());
      _islands.push_back(std::move(*root_built));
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
    if (_crosses_host && !acquire_window(stage2_host_slots(plan))) { return false; }
    acquire_streams_and_events(plan);
    create_completion_events();
    _report.islands       = static_cast<std::uint8_t>(_islands.size());
    _report.host_inputs   = static_cast<std::uint8_t>(_crosses_host ? _inputs : 0);
    _report.window_chunks = static_cast<std::uint8_t>(_window);
    return true;
  }

  /**
   * @brief Returns every stream to which this @c union_run may have submitted work
   *
   * @return Span of @c device_stream entries paired with their owning GPU IDs
   */
  [[nodiscard]] std::span<device_stream const> streams() const noexcept { return _joined; }

  /**
   * @brief Submits @c submit_stage1, @c submit_stage2 (when @c _crosses_host is @c true), and
   *        @c submit_stage3
   */
  void submit()
  {
    if (_islands.empty()) { return; }
    submit_stage1();
    if (_crosses_host) { submit_stage2(); }
    submit_stage3();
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
    auto const root_device = device_of(_request.root);
    for (auto const& target : _completion_targets) {
      scoped_device_noexcept guard{target.device};
      check_cuda(guard.status(), "cudaSetDevice(completed)");
      check_cuda(cudaEventRecord(target.completed->get(), target.stream.get()),
                 "cudaEventRecord(completed)");
    }
    check_cuda(cudaSetDevice(root_device), "cudaSetDevice(root)");
    for (auto const& target : _completion_targets) {
      check_cuda(cudaStreamWaitEvent(_request.root_stream.get(), target.completed->get(), 0),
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
   * @param[in] stream CUDA stream to track for completion and failure cleanup
   * @param[in] device CUDA device ID owning @p stream
   */
  void join(::cuda::stream_ref stream, int device)
  {
    _joined.push_back({stream, device});
    _completion_targets.push_back({stream, device, std::nullopt});
  }

  /**
   * @brief Enumerates every non-empty array's chunks and computes @c _slot_bytes
   *
   * @throw std::bad_alloc if the total chunk count overflows @c std::size_t
   */
  void build_chunks()
  {
    std::size_t total_chunks = 0;
    for (auto const& shape : _request.shapes) {
      if (shape.bytes == 0) { continue; }
      _slot_bytes      = std::max(_slot_bytes, std::min(shape.bytes, shape.chunk_bytes));
      auto const count = ::cuda::ceil_div(shape.bytes, shape.chunk_bytes);
      if (count > std::numeric_limits<std::size_t>::max() - total_chunks) {
        throw std::bad_alloc{};
      }
      total_chunks += count;
    }
    _chunks.reserve(total_chunks);
    for (std::size_t array = 0; array < _request.shapes.size(); ++array) {
      auto const& shape = _request.shapes[array];
      for (std::size_t offset = 0; offset < shape.bytes;) {
        auto const piece_bytes = std::min(shape.chunk_bytes, shape.bytes - offset);
        _chunks.push_back({array, offset, piece_bytes});
        offset += piece_bytes;
      }
    }
  }

  /**
   * @brief Allocates one @c device_event per entry in @c _completion_targets for @c wait
   */
  void create_completion_events()
  {
    for (auto& target : _completion_targets) {
      target.completed.emplace(target.device);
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
  [[nodiscard]] std::byte* chunk_of(std::size_t member, chunk const& piece) const noexcept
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
   * Also acquires @c device_workspace::ingress (when @p m has Stage 1 sources) or
   * @c device_workspace::upload (when allocating Stage-2-only scratch for a non-root member).
   *
   * @param[in,out] m     Member state receiving the scratch allocation and charge
   * @param[in]     slots Number of source slots per double buffer
   * @return False if the reservation or device buffer allocation was refused; true otherwise
   */
  [[nodiscard]] bool allocate_member_scratch(member_state& m, std::size_t slots)
  {
    if (!m.sources.empty() && m.ws.ingress == nullptr) {
      if (m.member == _request.root) {
        m.ws.ingress = _request.root_stream.get();
      } else {
        m.ws.ingress_lease.emplace(
          sirius::memory::runtime_stream_pool::acquire(*_request.members[m.member].space));
        m.ws.ingress = m.ws.ingress_lease->get().get();
      }
    }
    if (slots == 0 || m.owned_chunks == 0) {
      m.charge = 0;
      return true;
    }
    auto const [bytes, charge] = scratch_budget(m.owned_chunks, slots);
    rmm::cuda_set_device_raii guard{rmm::cuda_device_id{m.device}};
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
          if (!m.ws.upload) {
            m.ws.upload.emplace(sirius::memory::runtime_stream_pool::acquire(space));
          }
          alloc_stream = m.ws.upload->get();
        }
        auto lease = held_gpu_memory::try_charge_exact(space, charge, alloc_stream);
        if (lease) {
          m.ws.scratch_lease.emplace(std::move(*lease));
          m.ws.scratch = std::make_unique<rmm::device_buffer>(
            bytes, alloc_stream, space.get_default_allocator());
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
   * @brief Builds one @c island_state and acquires device scratch for all of its chunk owners
   *
   * Visits non-root members before the root so @c union_request::root_scratch is not queried if a
   * peer refuses scratch first.
   *
   * @param[in] plan  Active @c union_plan
   * @param[in] roles Island descriptor within @p plan
   * @return Built @c island_state, or @c std::nullopt (releasing any partial scratch) if any member
   *         refused scratch
   */
  [[nodiscard]] std::optional<island_state> try_build_island(union_plan const& plan,
                                                             union_plan::island const& roles)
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

    auto const try_member = [&](std::size_t pos) {
      auto& m          = entry.members[pos];
      auto const slots = std::max(m.sources.size(), m.remote_slots);
      if (allocate_member_scratch(m, slots)) { return true; }
      SIRIUS_LOG_INFO(
        "[unite] GPU {} refused {} bytes of device scratch: its island of {} GPU(s) combines "
        "through pinned HOST memory instead.",
        m.device,
        scratch_budget(m.owned_chunks, slots).charge,
        roles.members.size());
      return false;
    };

    bool const starts_with_root = roles.members.front() == _request.root;
    for (std::size_t pos = starts_with_root ? 1 : 0; pos < entry.members.size(); ++pos) {
      if (!try_member(pos)) { return std::nullopt; }
    }
    if (starts_with_root && !try_member(0)) { return std::nullopt; }
    return entry;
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
      auto single = try_build_island(plan, plan.islands[start + piece]);
      if (!single) {
        throw accumulation_invariant_error{"zero-scratch single-member island refused"};
      }
      out.push_back(std::move(*single));
    }
  }

  /**
   * @brief Enables @c _host_combine for Stage 2 and shrinks Stage-2-only device scratch
   *
   * Releases Stage-2-only scratch held on already-built non-root islands in @p built_non_root. If
   * re-acquiring smaller Stage 1 scratch fails under contention, splits the affected island in
   * @p plan via @c union_plan::split into zero-scratch single-member islands.
   *
   * @param[in,out] plan           Active @c union_plan, updated if an already-built island splits
   * @param[in,out] built_non_root Already-built non-root islands whose scratch may be shrunk
   */
  void enable_host_combine(union_plan& plan, std::vector<island_state>& built_non_root)
  {
    if (_host_combine) { return; }
    _host_combine = true;
    for (std::size_t idx = 0; idx < built_non_root.size();) {
      auto& entry    = built_non_root[idx];
      bool shrunk_ok = true;
      for (auto& m : entry.members) {
        if (m.remote_slots <= m.sources.size()) {
          m.remote_slots = 0;
          continue;
        }
        m.remote_slots = 0;
        m.ws.release_scratch();
        m.charge = 0;
        if (!m.sources.empty() && !allocate_member_scratch(m, m.sources.size())) {
          shrunk_ok = false;
          break;
        }
      }
      if (shrunk_ok) {
        ++idx;
        continue;
      }
      // In the unlikely race where another thread exhausted this GPU while shrinking, split this
      // island into zero-scratch single-member islands as well.
      auto const plan_idx = idx + 1;
      auto const count    = plan.islands[plan_idx].members.size();
      plan                = plan.split(plan_idx);
      std::vector<island_state> updated;
      updated.reserve(built_non_root.size() + count - 1);
      for (std::size_t before = 0; before < idx; ++before) {
        updated.push_back(std::move(built_non_root[before]));
      }
      append_split_islands(plan, plan_idx, count, updated);
      for (std::size_t after = idx + 1; after < built_non_root.size(); ++after) {
        updated.push_back(std::move(built_non_root[after]));
      }
      built_non_root = std::move(updated);
      idx += count;
    }
  }

  /**
   * @brief Acquires the pinned host window for Stage 2 cross-island exchange
   *
   * Requests @p slots chunk slots for each chunk in flight, up to
   * `min(16, 2 * max_island_members, _chunks.size())` chunks in flight, stepping down by one chunk
   * at a time if the host pool refuses, down to one chunk in flight.
   *
   * @throw accumulation_invariant_error if @c union_request::host is null, has zero block size, or
   *        returns fewer bytes than requested
   *
   * @param[in] slots Number of pinned chunk slots required per chunk in flight
   * @return False if even one chunk in flight was refused by the host pool; true otherwise
   */
  [[nodiscard]] bool acquire_window(std::size_t slots)
  {
    auto* const host = _request.host;
    if (host == nullptr || host->get_block_size() == 0) {
      throw accumulation_invariant_error{
        "an array union across islands requires fixed HOST blocks"};
    }
    _block_bytes  = host->get_block_size();
    _slot_blocks  = ::cuda::ceil_div(_slot_bytes, _block_bytes);
    _window_slots = slots;
    // Give each member of the largest island two window positions so its D2H and H2D streams can
    // overlap full-duplex without waiting on its own earlier chunk's slot.
    constexpr std::size_t k_max_window_chunks = 16;
    std::size_t max_island_members            = 1;
    for (auto const& entry : _islands) {
      max_island_members = std::max(max_island_members, entry.members.size());
    }
    auto const wanted = std::min({k_max_window_chunks, 2 * max_island_members, _chunks.size()});
    for (_window = wanted; _window != 0; --_window) {
      auto const bytes = checked_multiply(
        checked_multiply(checked_multiply(_window, slots), _slot_blocks), _block_bytes);
      try {
        _window_blocks = host->allocate_multiple_blocks(bytes);
      } catch (std::bad_alloc const&) {
        SIRIUS_LOG_INFO(
          "[unite] the pinned HOST pool refused a window of {} bytes ({} chunk(s) in "
          "flight for {} input(s)).",
          bytes,
          _window,
          _inputs);
        continue;
      }
      if (_window_blocks->size_bytes() < bytes) {
        throw accumulation_invariant_error{"the array union's HOST window is smaller than asked"};
      }
      _report.host_window_bytes = _window_blocks->size_bytes();
      _report.degraded          = _report.degraded || _window != wanted;
      _copies.reserve(_slot_blocks);
      if (_host_combine && _inputs >= 2) { _or_inputs.resize(_inputs); }
      _last_down.allocate(_islands.size(), _window);
      _last_up.allocate(_islands.size(), _window);
      return true;
    }
    return false;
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
    std::size_t inputs = 0;
    for (std::size_t idx = 0; idx < _islands.size(); ++idx) {
      auto& entry       = _islands[idx];
      auto const& roles = plan.islands[idx];
      entry.contributes = roles.contributes();
      entry.input       = _crosses_host && entry.contributes;
      entry.uploads     = island_uploads(plan, roles);
      if (entry.input) { entry.input_index = inputs++; }
      bool const has_allgather = entry.needs_allgather(_crosses_host);

      for (auto& m : entry.members) {
        rmm::cuda_set_device_raii guard{rmm::cuda_device_id{m.device}};
        auto const& space  = *_request.members[m.member].space;
        auto const buffers = std::min<std::size_t>(2, m.owned_chunks);
        if (m.ws.ingress_lease) { join(m.ws.ingress_lease->get(), m.device); }
        if (needs_ready[m.member]) {
          m.ready.emplace(m.device);
          _ready_by_member[m.member] = &*m.ready;
        }
        if (m.member == _request.root && m.sources.empty() && m.remote_slots != 0) {
          m.root_scratch_ready.emplace(m.device);
        }
        if (!m.sources.empty()) {
          m.s1_ingress_done.reserve(buffers);
          m.s1_merged.reserve(buffers);
          for (std::size_t buf = 0; buf < buffers; ++buf) {
            m.s1_ingress_done.emplace_back(m.device);
            m.s1_merged.emplace_back(m.device);
          }
        }
        if ((entry.input || entry.uploads) && m.owned_chunks != 0) {
          m.stage1_done.emplace(m.device);
        }
        if (entry.input && m.owned_chunks != 0) {
          m.ws.download.emplace(sirius::memory::runtime_stream_pool::acquire(space));
          join(m.ws.download->get(), m.device);
          auto const ring =
            std::min(m.owned_chunks, ::cuda::ceil_div(_window, entry.members.size()));
          m.down_done.reserve(ring);
          for (std::size_t buf = 0; buf < ring; ++buf) {
            m.down_done.emplace_back(m.device);
          }
          if (has_allgather && m.remote_slots == 0) { m.download_settled.emplace(m.device); }
        }
        if (entry.uploads && m.owned_chunks != 0) {
          if (!m.ws.upload) {
            m.ws.upload.emplace(sirius::memory::runtime_stream_pool::acquire(space));
          }
          join(m.ws.upload->get(), m.device);
          auto const ring =
            std::min(m.owned_chunks, ::cuda::ceil_div(_window, entry.members.size()));
          m.up_done.reserve(ring);
          for (std::size_t buf = 0; buf < ring; ++buf) {
            m.up_done.emplace_back(m.device);
          }
          if (m.remote_slots != 0) {
            m.s2_merged.reserve(buffers);
            for (std::size_t buf = 0; buf < buffers; ++buf) {
              m.s2_merged.emplace_back(m.device);
            }
          } else {
            m.upload_settled.emplace(m.device);
          }
        }
        if (has_allgather && m.owned_chunks != 0) { m.settled.emplace(m.device); }
      }
    }
  }

  /**
   * @brief Submits Stage 1: intra-island reduce-scatter onto each chunk's owner `members[s % M]`
   */
  void submit_stage1()
  {
    for (auto& entry : _islands) {
      for (auto& m : entry.members) {
        if (m.ready) {
          rmm::cuda_set_device_raii guard{rmm::cuda_device_id{m.device}};
          check_cuda(cudaEventRecord(m.ready->get(), stream_of(m.member)),
                     "cudaEventRecord(source ready)");
        }
        if (m.root_scratch_ready) {
          rmm::cuda_set_device_raii guard{rmm::cuda_device_id{m.device}};
          check_cuda(cudaEventRecord(m.root_scratch_ready->get(), _request.root_stream.get()),
                     "cudaEventRecord(root scratch ready)");
        }
      }
      for (auto& m : entry.members) {
        if (m.direct_source) {
          rmm::cuda_set_device_raii guard{rmm::cuda_device_id{m.device}};
          check_cuda(
            cudaStreamWaitEvent(stream_of(m.member), _ready_by_member[*m.direct_source]->get(), 0),
            "cudaStreamWaitEvent(direct source ready)");
          continue;
        }
        if (m.sources.empty()) { continue; }
        rmm::cuda_set_device_raii guard{rmm::cuda_device_id{m.device}};
        for (auto const src : m.sources) {
          check_cuda(cudaStreamWaitEvent(m.ws.ingress, _ready_by_member[src]->get(), 0),
                     "cudaStreamWaitEvent(source ready)");
        }
      }
    }

    for (std::size_t sequence = 0; sequence < _chunks.size(); ++sequence) {
      auto const& piece = _chunks[sequence];
      for (auto& entry : _islands) {
        auto& owner = entry.owner_of(sequence);
        if (owner.direct_source) {
          rmm::cuda_set_device_raii guard{rmm::cuda_device_id{owner.device}};
          auto const source = *owner.direct_source;
          check_cuda(cudaMemcpyPeerAsync(chunk_of(owner.member, piece),
                                         owner.device,
                                         chunk_of(source, piece),
                                         device_of(source),
                                         piece.bytes,
                                         stream_of(owner.member)),
                     "cudaMemcpyPeerAsync(reduce-scatter direct)");
          continue;
        }
        if (owner.sources.empty()) { continue; }
        rmm::cuda_set_device_raii guard{rmm::cuda_device_id{owner.device}};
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
   * @brief Returns the first pinned block index for @p slot at window @p position
   *
   * @param[in] position Window position in `[0, _window)`
   * @param[in] slot     Host slot index in `[0, _window_slots)`
   * @return Index of the first pinned block in @c _window_blocks for (@p position, @p slot)
   */
  [[nodiscard]] std::size_t first_block(std::size_t position, std::size_t slot) const noexcept
  {
    return (position * _window_slots + slot) * _slot_blocks;
  }

  /**
   * @brief Submits one batched copy between device memory and the pinned blocks of a host slot
   *
   * @param[in]     stream       CUDA stream on which to enqueue the batched copy
   * @param[in,out] device_bytes Base device pointer (source for @c copy_direction::DEVICE_TO_HOST,
   *                             destination for @c copy_direction::HOST_TO_DEVICE)
   * @param[in]     bytes        Number of bytes to copy
   * @param[in]     block        Index of the first pinned block in @c _window_blocks
   * @param[in]     direction    Transfer direction between device and host memory
   */
  void submit_host_copy(cudaStream_t stream,
                        std::byte* device_bytes,
                        std::size_t bytes,
                        std::size_t block,
                        copy_direction direction)
  {
    _copies.clear();
    for (std::size_t offset = 0; offset < bytes; ++block) {
      auto* const host_bytes = _window_blocks->at(block).data();
      auto const count       = std::min(_block_bytes, bytes - offset);
      if (direction == copy_direction::DEVICE_TO_HOST) {
        _copies.add(host_bytes, device_bytes + offset, count);
      } else {
        _copies.add(device_bytes + offset, host_bytes, count);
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
     * @brief Returns a mutable reference to the event pointer for (@p island, @p win)
     *
     * @pre `win < _width` and `island * _width + win < _slots.size()`
     *
     * @param[in] island Island index
     * @param[in] win    Window position index
     * @return Reference to the stored @c device_event pointer
     */
    [[nodiscard]] device_event const*& at(std::size_t island, std::size_t win) noexcept
    {
      assert(win < _width);
      auto const index = island * _width + win;
      assert(index < _slots.size());
      return _slots[index];
    }

   private:
    std::vector<device_event const*> _slots;  ///< Row-major `[island * _width + win]` event table
    std::size_t _width = 0;                   ///< Number of window positions per island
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
    auto const win    = sequence % _window;
    for (std::size_t q = 0; q < _islands.size(); ++q) {
      auto& island_q = _islands[q];
      if (!island_q.input) { continue; }
      auto& owner_q = island_q.owner_of(sequence);
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{owner_q.device}};
      auto const dstream = owner_q.ws.download_stream();
      if (reuse_wait == window_reuse_wait::REMOTE_UPLOADS && sequence >= _window) {
        for (std::size_t p = 0; p < _islands.size(); ++p) {
          if (p != q && _islands[p].uploads) {
            check_cuda(cudaStreamWaitEvent(dstream, _last_up.at(p, win)->get(), 0),
                       "cudaStreamWaitEvent(window reuse)");
          }
        }
      }
      submit_host_copy(dstream,
                       chunk_of(owner_q.member, piece),
                       piece.bytes,
                       first_block(win, island_q.input_index),
                       copy_direction::DEVICE_TO_HOST);
      auto const& down_ev = owner_q.down_done[owner_q.down_count++ % owner_q.down_done.size()];
      check_cuda(cudaEventRecord(down_ev.get(), dstream), "cudaEventRecord(download)");
      _last_down.at(q, win) = &down_ev;
    }
  }

  /**
   * @brief Synchronizes chunk @p sequence's downloads on the calling thread and ORs them into host
   *        slot @c _inputs
   *
   * Used only in the degraded host-combine Stage 2 path when device scratch was refused. Also
   * synchronizes prior uploads from `sequence - _window` before overwriting slot @c _inputs.
   *
   * @param[in] sequence Global chunk sequence index to combine on the host
   */
  void combine_on_host(std::size_t sequence)
  {
    using clock        = std::chrono::steady_clock;
    using milliseconds = std::chrono::duration<double, std::milli>;
    auto const win     = sequence % _window;
    auto const arrived = clock::now();
    for (std::size_t idx = 0; idx < _islands.size(); ++idx) {
      auto const& entry = _islands[idx];
      if (entry.input) {
        auto const& owner = entry.owner_of(sequence);
        rmm::cuda_set_device_raii guard{rmm::cuda_device_id{owner.device}};
        check_cuda(cudaEventSynchronize(_last_down.at(idx, win)->get()),
                   "cudaEventSynchronize(download)");
      }
      if (entry.uploads && sequence >= _window) {
        auto const& prev_owner = entry.owner_of(sequence - _window);
        rmm::cuda_set_device_raii guard{rmm::cuda_device_id{prev_owner.device}};
        check_cuda(cudaEventSynchronize(_last_up.at(idx, win)->get()),
                   "cudaEventSynchronize(upload)");
      }
    }
    auto const started = clock::now();
    {
      nvtx_scoped_range or_range{"dynfilter::accum::host_or"};
      auto const bytes    = _chunks[sequence].bytes;
      auto const out_slot = first_block(win, _inputs);
      for (std::size_t offset = 0; offset < bytes;) {
        auto const block = offset / _block_bytes;
        auto const count = std::min(_block_bytes, bytes - offset);
        for (std::size_t input = 0; input < _inputs; ++input) {
          _or_inputs[input] = _window_blocks->at(first_block(win, input) + block).first(count);
        }
        or_host_spans(_or_inputs, _window_blocks->at(out_slot + block).first(count));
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
   * @param[in]     win     Window position in `[0, _window)`
   * @return Const reference to the recorded @c device_event
   */
  device_event const& record_upload_done(member_state& owner,
                                         cudaStream_t ustream,
                                         std::size_t island,
                                         std::size_t win)
  {
    auto const& up_ev = owner.up_done[owner.up_count++ % owner.up_done.size()];
    check_cuda(cudaEventRecord(up_ev.get(), ustream), "cudaEventRecord(upload)");
    _last_up.at(island, win) = &up_ev;
    return up_ev;
  }

  /**
   * @brief Runs the degraded Stage 2 loop using calling-thread host ORs
   *
   * Keeps up to @c _window chunks downloading ahead, synchronizes and ORs each chunk into host slot
   * @c _inputs via @c combine_on_host, and uploads the combined slot directly into each uploading
   * island's chunk.
   */
  void submit_stage2_host_combine()
  {
    auto const count       = _chunks.size();
    std::size_t downloaded = 0;
    for (std::size_t sequence = 0; sequence < count; ++sequence) {
      for (; downloaded < std::min(sequence + _window, count); ++downloaded) {
        submit_download_step(downloaded, window_reuse_wait::NONE);
      }
      combine_on_host(sequence);
      auto const& piece = _chunks[sequence];
      auto const win    = sequence % _window;
      for (std::size_t p = 0; p < _islands.size(); ++p) {
        auto& island_p = _islands[p];
        if (!island_p.uploads) { continue; }
        auto& owner_p = island_p.owner_of(sequence);
        rmm::cuda_set_device_raii guard{rmm::cuda_device_id{owner_p.device}};
        auto const ustream = owner_p.ws.upload_stream();
        submit_host_copy(ustream,
                         chunk_of(owner_p.member, piece),
                         piece.bytes,
                         first_block(win, _inputs),
                         copy_direction::HOST_TO_DEVICE);
        record_upload_done(owner_p, ustream, p, win);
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
      auto const win    = sequence % _window;
      for (std::size_t p = 0; p < _islands.size(); ++p) {
        auto& island_p = _islands[p];
        if (!island_p.uploads) { continue; }
        auto& owner_p = island_p.owner_of(sequence);
        rmm::cuda_set_device_raii guard{rmm::cuda_device_id{owner_p.device}};
        auto const ustream = owner_p.ws.upload_stream();
        if (_inputs == 1) {
          check_cuda(cudaStreamWaitEvent(ustream, _last_down.at(single_src, win)->get(), 0),
                     "cudaStreamWaitEvent(download)");
          submit_host_copy(ustream,
                           chunk_of(owner_p.member, piece),
                           piece.bytes,
                           first_block(win, 0),
                           copy_direction::HOST_TO_DEVICE);
          record_upload_done(owner_p, ustream, p, win);
          continue;
        }
        auto const turn = owner_p.s2_count++;
        auto const buf  = turn % owner_p.s2_merged.size();
        if (turn >= 2) {
          check_cuda(cudaStreamWaitEvent(ustream, owner_p.s2_merged[buf].get(), 0),
                     "cudaStreamWaitEvent(stage2 scratch reuse)");
        }
        auto* const slots = static_cast<std::byte*>(owner_p.ws.scratch->data()) +
                            buf * owner_p.remote_slots * _slot_bytes;
        std::size_t slot_idx = 0;
        for (std::size_t r = 0; r < _islands.size(); ++r) {
          if (r == p || !_islands[r].input) { continue; }
          check_cuda(cudaStreamWaitEvent(ustream, _last_down.at(r, win)->get(), 0),
                     "cudaStreamWaitEvent(download)");
          submit_host_copy(ustream,
                           slots + slot_idx * _slot_bytes,
                           piece.bytes,
                           first_block(win, _islands[r].input_index),
                           copy_direction::HOST_TO_DEVICE);
          ++slot_idx;
        }
        auto const& up_ev  = record_upload_done(owner_p, ustream, p, win);
        auto const mstream = stream_of(owner_p.member);
        check_cuda(cudaStreamWaitEvent(mstream, up_ev.get(), 0), "cudaStreamWaitEvent(upload)");
        if (island_p.input) {
          check_cuda(cudaStreamWaitEvent(mstream, _last_down.at(p, win)->get(), 0),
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
        rmm::cuda_set_device_raii guard{rmm::cuda_device_id{m.device}};
        check_cuda(cudaEventRecord(m.stage1_done->get(), stream_of(m.member)),
                   "cudaEventRecord(stage1 done)");
      }
      // Island-wide Stage 1 -> Stage 2 barrier so no GPU starts PCIe Host DMA while an island peer
      // is still copying from it over P2P.
      for (auto& m : entry.members) {
        if (!m.ws.download && !m.ws.upload) { continue; }
        rmm::cuda_set_device_raii guard{rmm::cuda_device_id{m.device}};
        for (auto const& peer : entry.members) {
          if (!peer.stage1_done) { continue; }
          if (m.ws.download) {
            check_cuda(cudaStreamWaitEvent(m.ws.download_stream(), peer.stage1_done->get(), 0),
                       "cudaStreamWaitEvent(stage1 done)");
          }
          if (m.ws.upload) {
            check_cuda(cudaStreamWaitEvent(m.ws.upload_stream(), peer.stage1_done->get(), 0),
                       "cudaStreamWaitEvent(stage1 done)");
          }
        }
        if (m.ws.upload && m.root_scratch_ready) {
          check_cuda(cudaStreamWaitEvent(m.ws.upload_stream(), m.root_scratch_ready->get(), 0),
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
        rmm::cuda_set_device_raii guard{rmm::cuda_device_id{m.device}};
        if (m.download_settled) {
          check_cuda(cudaEventRecord(m.download_settled->get(), m.ws.download_stream()),
                     "cudaEventRecord(download settled)");
          check_cuda(cudaStreamWaitEvent(stream_of(m.member), m.download_settled->get(), 0),
                     "cudaStreamWaitEvent(download settled)");
        }
        if (m.upload_settled) {
          check_cuda(cudaEventRecord(m.upload_settled->get(), m.ws.upload_stream()),
                     "cudaEventRecord(upload settled)");
          check_cuda(cudaStreamWaitEvent(stream_of(m.member), m.upload_settled->get(), 0),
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
          rmm::cuda_set_device_raii guard{rmm::cuda_device_id{owner.device}};
          check_cuda(cudaEventRecord(owner.settled->get(), stream_of(owner.member)),
                     "cudaEventRecord(owner settled)");
        }
        for (auto const& peer : entry.members) {
          if (peer.member == owner.member) { continue; }
          if (_sole_contributor && peer.member == *_sole_contributor) { continue; }
          rmm::cuda_set_device_raii guard{rmm::cuda_device_id{peer.device}};
          check_cuda(cudaStreamWaitEvent(stream_of(peer.member), owner.settled->get(), 0),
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
            rmm::cuda_set_device_raii guard{rmm::cuda_device_id{peer.device}};
            check_cuda(cudaMemcpyPeerAsync(chunk_of(peer.member, piece),
                                           peer.device,
                                           chunk_of(owner.member, piece),
                                           owner.device,
                                           piece.bytes,
                                           stream_of(peer.member)),
                       "cudaMemcpyPeerAsync(all-gather)");
          }
        }
      }
    }
  }

  union_request const& _request;                  ///< Borrowed caller request
  union_report _report;                           ///< Accumulated execution report
  std::vector<chunk> _chunks;                     ///< Every chunk of every array in submit order
  std::size_t _slot_bytes = 0;                    ///< Largest chunk size: one scratch/host slot
  std::size_t _inputs     = 0;                    ///< Number of contributing islands
  bool _crosses_host      = false;                ///< Whether Stage 2 crosses pinned host memory
  bool _host_combine      = false;                ///< Degraded OOM mode: Stage 2 combines on host
  std::optional<std::uint8_t> _sole_contributor;  ///< Sole global contributor, if any
  std::size_t _window       = 0;                  ///< Chunks in flight per host slot
  std::size_t _window_slots = 0;                  ///< Host slots per chunk in flight
  std::size_t _block_bytes  = 0;                  ///< Size of one pinned host block in bytes
  std::size_t _slot_blocks  = 0;                  ///< Number of pinned blocks per host slot
  std::vector<std::span<std::byte const>> _or_inputs;  ///< Scratch span table for @c or_host_spans
  std::vector<device_event const*> _ready_by_member;   ///< Stage 1 source-ready event per member
  sirius::cuda::device_copy_batch _copies;             ///< Reusable host/device copy batch builder
  window_events _last_down;            ///< Latest download event per `(island, win)`
  window_events _last_up;              ///< Latest upload event per `(island, win)`
  std::vector<device_stream> _joined;  ///< Root stream followed by all used streams
  std::vector<completion_target> _completion_targets;  ///< Non-root streams joined in @c wait
  /**
   * @brief Pinned host window blocks
   *
   * Declared before @c _islands so island streams finish and release before host blocks are freed.
   */
  cucascade::memory::fixed_multiple_blocks_allocation _window_blocks;
  std::vector<island_state> _islands;  ///< Island workspaces, with the root's island first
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
    run = std::make_unique<union_run>(request);
    if (!run->prepare()) { return std::nullopt; }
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
