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

#include "cuda/device_copy_batch.hpp"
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
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace sirius::op::detail {

namespace {

using stream_lease = sirius::memory::runtime_stream_pool::lease;

// ORs the scratch slot of every source into the chunk owner's destination chunk. Slot i of the
// scratch holds source i's copy of the chunk.
__global__ void or_chunk_slots(uint4* destination,
                               uint4 const* scratch,
                               std::size_t slot_stride,
                               int source_count,
                               std::size_t count)
{
  auto const stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (auto index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < count;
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
 * @brief Launches `or_chunk_slots` over one chunk of @p bytes, a whole number of 16-byte words.
 *
 * @param chunk The chunk owner's destination chunk, which receives the union
 * @param scratch The first source slot; slot i starts at `i * slot_bytes`
 * @param slot_bytes Distance between source slots
 * @param sources Number of filled source slots
 * @param bytes Bytes of the chunk
 * @param stream The chunk owner's stream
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
  check_cuda(cudaGetLastError(), "or_chunk_slots", true);
}

[[nodiscard]] std::size_t checked_multiply(std::size_t left, std::size_t right)
{
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
    throw accumulation_invariant_error{"array union byte count overflow"};
  }
  return left * right;
}

/**
 * @brief Combines @p inputs equal-sized host byte spans into @p output using 16 KiB L1-resident
 * tiles so every pass stays in L1 cache and writes @p output once.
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

/// Direction of a batched copy between device memory and pinned host blocks.
enum class copy_direction : std::uint8_t { device_to_host, host_to_device };

/// Whether Stage 2 downloads wait on device events from previous remote uploads before reusing a
/// window slot, or rely on host-side synchronization in the degraded host-OR loop.
enum class window_reuse_wait : std::uint8_t { none, remote_uploads };

/// One chunk of one array.
struct chunk {
  std::size_t array;
  std::size_t offset;
  std::size_t bytes;
};

/**
 * @brief One member's workspace inside an island: its scratch, streams, and events on its own GPU.
 */
struct member_state {
  int device;
  std::uint8_t member;
  std::size_t owned_chunks;
  std::vector<std::uint8_t> sources;          // Stage 1 contributing peers ORed through scratch
  std::optional<std::uint8_t> direct_source;  // Single-contributor K=1 direct peer source
  std::size_t remote_slots = 0;               // Stage 2 remote contributing islands ORed on GPU
  std::size_t charge       = 0;               // Tracked device scratch bytes held

  std::optional<stream_lease> ingress_lease;  // Absent for root, which uses the caller's stream
  cudaStream_t ingress = nullptr;             // Carries Stage 1 peer copies into scratch
  std::optional<stream_lease> download;       // Owner to host
  std::optional<stream_lease> upload;         // Host to owner
  std::optional<scoped_replica_reservation> scratch_lease;  // Absent for root
  std::unique_ptr<rmm::device_buffer> scratch;              // Shared by Stage 1 and Stage 2 GPU-OR

  std::optional<device_event> ready;               // Caller's writes on this member are complete
  std::optional<device_event> root_scratch_ready;  // Root's Stage-2-only scratch allocation landed
  std::vector<device_event> s1_ingress_done;       // Per scratch buffer: Stage 1 peer copies landed
  std::vector<device_event> s1_merged;             // Per scratch buffer: Stage 1 OR read the buffer
  std::optional<device_event> stage1_done;  // Stage 1 (and caller writes) finished on this owner
  std::vector<device_event> down_done;      // Per owner ring slot: chunk landed on the host
  std::vector<device_event> up_done;        // Per owner ring slot: host slot(s) landed on GPU
  std::vector<device_event> s2_merged;      // Per scratch buffer: Stage 2 OR read the buffer
  std::optional<device_event> download_settled;  // Stage 2 downloads finished on `download`
  std::optional<device_event> upload_settled;    // Direct Stage 2 uploads finished on `upload`
  std::optional<device_event> settled;           // Owner's chunks hold the final union for Stage 3

  std::size_t s1_count   = 0;
  std::size_t s2_count   = 0;
  std::size_t down_count = 0;
  std::size_t up_count   = 0;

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
      remote_slots{stage2_remote_slots}
  {
  }

  member_state(member_state const&)            = delete;
  member_state& operator=(member_state const&) = delete;

  member_state(member_state&& other) noexcept
    : device{other.device},
      member{other.member},
      owned_chunks{other.owned_chunks},
      sources{std::move(other.sources)},
      direct_source{other.direct_source},
      remote_slots{other.remote_slots},
      charge{std::exchange(other.charge, 0)},
      ingress_lease{std::move(other.ingress_lease)},
      ingress{std::exchange(other.ingress, nullptr)},
      download{std::move(other.download)},
      upload{std::move(other.upload)},
      scratch_lease{std::move(other.scratch_lease)},
      scratch{std::move(other.scratch)},
      ready{std::move(other.ready)},
      root_scratch_ready{std::move(other.root_scratch_ready)},
      s1_ingress_done{std::move(other.s1_ingress_done)},
      s1_merged{std::move(other.s1_merged)},
      stage1_done{std::move(other.stage1_done)},
      down_done{std::move(other.down_done)},
      up_done{std::move(other.up_done)},
      s2_merged{std::move(other.s2_merged)},
      download_settled{std::move(other.download_settled)},
      upload_settled{std::move(other.upload_settled)},
      settled{std::move(other.settled)},
      s1_count{other.s1_count},
      s2_count{other.s2_count},
      down_count{other.down_count},
      up_count{other.up_count}
  {
    // Disengage moved-from optionals so ~member_state() skips switching CUDA devices.
    other.scratch_lease.reset();
    other.upload.reset();
    other.download.reset();
    other.ingress_lease.reset();
  }

  member_state& operator=(member_state&&) noexcept = delete;

  ~member_state() noexcept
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
};

/**
 * @brief One island's members and cross-island transfer role.
 */
struct island_state {
  std::vector<member_state> members;
  bool contributes        = false;
  bool input              = false;  // Copies its chunks to the host
  bool uploads            = false;  // Receives chunks from the host
  std::size_t input_index = 0;      // Position among contributing islands

  island_state()                                   = default;
  island_state(island_state const&)                = delete;
  island_state& operator=(island_state const&)     = delete;
  island_state(island_state&&) noexcept            = default;
  island_state& operator=(island_state&&) noexcept = delete;

  [[nodiscard]] bool needs_allgather(bool crosses_host) const noexcept
  {
    return members.size() >= 2 && (crosses_host || contributes);
  }

  [[nodiscard]] member_state& owner_of(std::size_t sequence) noexcept
  {
    return members[sequence % members.size()];
  }

  [[nodiscard]] member_state const& owner_of(std::size_t sequence) const noexcept
  {
    return members[sequence % members.size()];
  }
};

/// One non-root stream that `wait()` joins back into the caller's stream via a completion event.
struct completion_target {
  ::cuda::stream_ref stream;
  int device;
  std::optional<device_event> completed;
};

/**
 * @brief One `unite` call: its plan, its workspace, and the three-stage submission sequence.
 *
 * Ordering rules across global chunk index `s`, per-owner turn `k`, `buf = k % 2`, and
 * `win = s % window`:
 * - Stage 1 (intra-island reduce-scatter): owner `u = I[s % |I|]` refills `u.scratch[buf]` on
 *   `u.ingress` only after `u.s1_merged[buf]` from `u`'s previous turn `k - 2`, and `u`'s stream
 *   ORs `u.scratch[buf]` into `u`'s chunk after `u.s1_ingress_done[buf]`.
 * - Stage 2 (cross-island exchange): ordered after Stage 1 (and caller zero-fills/writes) via
 *   `u.stage1_done`, which also ensures `u.scratch` is idle before Stage 2 reuses it.
 *   - Normal GPU-OR path (`!_host_combine`): contributing owner `u_q` refills host slot `(win, q)`
 *     only after `last_up[p][win]` of every uploading island `p != q` from `s - window`. Uploading
 *     owner `u_p` copies remote slots into `u_p.scratch[buf]` after `u_p.s2_merged[buf]` and each
 *     `last_down[r][win]`, then ORs them into `u_p`'s chunk on `u_p`'s stream after
 * `last_up[p][win]` and (when `I_p` contributes) `last_down[p][win]`.
 *   - Degraded host-OR path (`_host_combine`): the calling thread synchronizes `last_down[q][win]`
 *     and (for `s >= window`) `last_up[p][win]`, ORs slots `0 .. inputs - 1` into slot `inputs`,
 *     and uploads slot `inputs` into `u_p`'s chunk on `u_p.upload`.
 * - Stage 3 (intra-island all-gather): every non-owner `v != u` in `I` waits once on `u.settled`
 *   recorded on `u`'s stream, then peer-copies each chunk `s` owned by `u`.
 */
class union_run {
 public:
  explicit union_run(union_request const& request) : _request{request}
  {
    _report.device_scratch_bytes.assign(request.members.size(), 0);
    for (std::size_t array = 0; array < request.shapes.size(); ++array) {
      auto const& shape = request.shapes[array];
      for (std::size_t offset = 0; offset < shape.bytes;) {
        auto const piece_bytes = std::min(shape.chunk_bytes, shape.bytes - offset);
        _chunks.push_back({array, offset, piece_bytes});
        offset += piece_bytes;
      }
      if (shape.bytes != 0) { _slot_bytes = std::max(_slot_bytes, shape.chunk_bytes); }
    }
  }

  /**
   * @brief Plans the roles and acquires all workspace; submits nothing.
   *
   * Non-root islands (and non-root members of the root's island) acquire scratch before the root so
   * `request.root_scratch` is queried at most once even if another GPU triggers degradation.
   *
   * @return false iff the smallest pinned window was refused
   */
  [[nodiscard]] bool prepare()
  {
    auto const members = _request.members.size();
    auto const contrib = std::make_unique<bool[]>(members);
    std::ranges::transform(_request.members, contrib.get(), &union_member::contributed);
    auto plan = union_plan::make(_request.island_ids, {contrib.get(), members}, _request.root);
    _joined.push_back(_request.root_stream);
    for (std::size_t member = 0; member < members; ++member) {
      join(_request.members[member].stream, device_of(member));
    }
    if (plan.moves_nothing() || _chunks.empty()) {
      _report.islands = static_cast<std::uint8_t>(plan.islands.size());
      create_completion_events();
      return true;
    }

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

    _inputs       = plan.inputs();
    _crosses_host = plan.crosses_host();
    if (_crosses_host && !acquire_window(stage2_host_slots(plan))) { return false; }
    acquire_streams_and_events(plan);
    create_completion_events();
    _report.islands       = static_cast<std::uint8_t>(_islands.size());
    _report.host_inputs   = static_cast<std::uint8_t>(_crosses_host ? _inputs : 0);
    _report.window_chunks = static_cast<std::uint8_t>(_window);
    return true;
  }

  /// Every stream the call may have submitted work to.
  [[nodiscard]] std::span<::cuda::stream_ref const> streams() const noexcept { return _joined; }

  /// Submits Stage 1 (reduce-scatter), Stage 2 (cross-island exchange), and Stage 3 (all-gather).
  void submit()
  {
    if (_islands.empty()) { return; }
    submit_stage1();
    if (_crosses_host) { submit_stage2(); }
    submit_stage3();
  }

  /**
   * @brief Makes the caller's stream wait for every other stream of `streams()` and waits for it on
   * the host: the call's only blocking wait unless degraded onto host ORs.
   */
  void wait() const
  {
    for (auto const& target : _completion_targets) {
      {
        rmm::cuda_set_device_raii guard{rmm::cuda_device_id{target.device}};
        check_cuda(cudaEventRecord(target.completed->get(), target.stream.get()),
                   "cudaEventRecord(completed)");
      }
      check_cuda(cudaStreamWaitEvent(_request.root_stream.get(), target.completed->get(), 0),
                 "cudaStreamWaitEvent(completed)");
    }
    nvtx_scoped_range wait_range{"dynfilter::accum::late_wait"};
    check_cuda(cudaStreamSynchronize(_request.root_stream.get()),
               "cudaStreamSynchronize(array union)");
  }

  [[nodiscard]] union_report take_report() noexcept { return std::move(_report); }

 private:
  /// Registers a stream the call submits work to.
  void join(::cuda::stream_ref stream, int device)
  {
    _joined.push_back(stream);
    _completion_targets.push_back({stream, device, std::nullopt});
  }

  /// One event per registered stream after the caller's, for the final wait.
  void create_completion_events()
  {
    for (auto& target : _completion_targets) {
      target.completed.emplace(target.device);
    }
  }

  /// Whether chunk owners of @p roles upload data from the host during Stage 2.
  [[nodiscard]] static bool island_uploads(union_plan const& plan,
                                           union_plan::island const& roles) noexcept
  {
    return plan.crosses_host() && (plan.inputs() >= 2 || !roles.contributes());
  }

  /// Remote contributing islands ORed on GPU during Stage 2 by chunk owners of @p roles.
  [[nodiscard]] std::size_t island_remote_inputs(union_plan const& plan,
                                                 union_plan::island const& roles) const noexcept
  {
    if (_host_combine || !plan.crosses_host()) { return 0; }
    auto const count = plan.inputs();
    if (count < 2) { return 0; }
    return count - (roles.contributes() ? 1 : 0);
  }

  /// Pinned chunk slots held per chunk in flight during Stage 2.
  [[nodiscard]] std::size_t stage2_host_slots(union_plan const& plan) const noexcept
  {
    if (!plan.crosses_host()) { return 0; }
    auto const count = plan.inputs();
    if (count < 2) { return 1; }
    return _host_combine ? count + 1 : count;
  }

  /// Raw and reservation-tracked scratch bytes for a member owning @p owned_chunks with @p slots.
  [[nodiscard]] std::pair<std::size_t, std::size_t> scratch_budget(std::size_t owned_chunks,
                                                                   std::size_t slots) const
  {
    auto const buffers = std::min<std::size_t>(2, owned_chunks);
    auto const bytes   = checked_multiply(checked_multiply(buffers, slots), _slot_bytes);
    if (bytes > std::numeric_limits<std::size_t>::max() - (rmm::CUDA_ALLOCATION_ALIGNMENT - 1)) {
      throw accumulation_invariant_error{"array union scratch alignment overflow"};
    }
    return {bytes, tracked_replica_allocation_bytes(bytes)};
  }

  [[nodiscard]] int device_of(std::size_t member) const
  {
    return _request.members[member].space->get_device_id();
  }

  [[nodiscard]] std::byte* chunk_of(std::size_t member, chunk const& piece) const noexcept
  {
    return _request.members[member].arrays[piece.array] + piece.offset;
  }

  [[nodiscard]] cudaStream_t stream_of(std::size_t member) const noexcept
  {
    return _request.members[member].stream.get();
  }

  /**
   * @brief Allocates `buffers * slots * _slot_bytes` on @p m's GPU.
   *
   * @return false iff the reservation or buffer allocation was refused
   */
  [[nodiscard]] bool allocate_member_scratch(member_state& m, std::size_t slots)
  {
    if (!m.sources.empty() && m.ingress == nullptr) {
      if (m.member == _request.root) {
        m.ingress = _request.root_stream.get();
      } else {
        m.ingress_lease.emplace(
          sirius::memory::runtime_stream_pool::acquire(*_request.members[m.member].space));
        m.ingress = m.ingress_lease->get().get();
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
        m.scratch =
          std::make_unique<rmm::device_buffer>(bytes, _request.root_stream, _request.root_scratch);
      } else {
        auto& space = *_request.members[m.member].space;
        ::cuda::stream_ref alloc_stream{cudaStream_t{}};
        if (!m.sources.empty()) {
          alloc_stream = ::cuda::stream_ref{m.ingress};
        } else {
          if (!m.upload) { m.upload.emplace(sirius::memory::runtime_stream_pool::acquire(space)); }
          alloc_stream = m.upload->get();
        }
        auto lease = scoped_replica_reservation::try_acquire(space, charge, alloc_stream);
        if (lease) {
          m.scratch_lease.emplace(std::move(*lease));
          m.scratch =
            std::make_unique<rmm::device_buffer>(bytes, alloc_stream, m.scratch_lease->allocator());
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
   * @brief Builds one island and acquires scratch for all of its chunk owners, visiting non-root
   * members before the root.
   *
   * @return The built island, or `std::nullopt` (releasing any partial scratch) if a member refused
   */
  [[nodiscard]] std::optional<island_state> try_build_island(union_plan const& plan,
                                                             union_plan::island const& roles)
  {
    island_state entry;
    entry.members.reserve(roles.members.size());
    auto const remote = island_remote_inputs(plan, roles);
    bool const direct_broadcast =
      !plan.crosses_host() && roles.contributors.size() == 1 && roles.members.size() >= 2;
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
      auto const [raw_bytes, charge] = scratch_budget(m.owned_chunks, slots);
      (void)raw_bytes;
      SIRIUS_LOG_INFO(
        "[unite] GPU {} refused {} bytes of device scratch: its island of {} GPU(s) combines "
        "through pinned HOST memory instead.",
        m.device,
        charge,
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

  /// Builds @p count already-split single-member islands starting at @p start in @p plan.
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
   * @brief Switches Stage 2 onto calling-thread host ORs and releases any Stage-2-only scratch
   * held on already-built non-root islands.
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
        {
          rmm::cuda_set_device_raii guard{rmm::cuda_device_id{m.device}};
          m.scratch.reset();
          m.scratch_lease.reset();
          m.charge = 0;
        }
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
   * @brief Takes the pinned window: @p slots chunk slots for each chunk in flight, two chunks in
   * flight when the pool allows it, else one.
   *
   * @return false iff one chunk in flight was refused too
   */
  [[nodiscard]] bool acquire_window(std::size_t slots)
  {
    auto* const host = _request.host;
    if (host == nullptr || host->get_block_size() == 0) {
      throw accumulation_invariant_error{
        "an array union across islands requires fixed HOST blocks"};
    }
    _block_bytes      = host->get_block_size();
    _slot_blocks      = ::cuda::ceil_div(_slot_bytes, _block_bytes);
    _window_slots     = slots;
    auto const wanted = std::min<std::size_t>(2, _chunks.size());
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
      return true;
    }
    return false;
  }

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
        if (m.ingress_lease) { join(m.ingress_lease->get(), m.device); }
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
          m.download.emplace(sirius::memory::runtime_stream_pool::acquire(space));
          join(m.download->get(), m.device);
          m.down_done.reserve(buffers);
          for (std::size_t buf = 0; buf < buffers; ++buf) {
            m.down_done.emplace_back(m.device);
          }
          if (has_allgather && m.remote_slots == 0) { m.download_settled.emplace(m.device); }
        }
        if (entry.uploads && m.owned_chunks != 0) {
          if (!m.upload) { m.upload.emplace(sirius::memory::runtime_stream_pool::acquire(space)); }
          join(m.upload->get(), m.device);
          m.up_done.reserve(buffers);
          for (std::size_t buf = 0; buf < buffers; ++buf) {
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

  /// Stage 1: intra-island reduce-scatter onto each chunk's owner `members[s % M]`.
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
          check_cuda(cudaStreamWaitEvent(m.ingress, _ready_by_member[src]->get(), 0),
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
          check_cuda(cudaStreamWaitEvent(owner.ingress, owner.s1_merged[buffer].get(), 0),
                     "cudaStreamWaitEvent(stage1 scratch reuse)");
        }
        auto* const slots = static_cast<std::byte*>(owner.scratch->data()) +
                            buffer * owner.sources.size() * _slot_bytes;
        for (std::size_t idx = 0; idx < owner.sources.size(); ++idx) {
          auto const source = owner.sources[idx];
          check_cuda(cudaMemcpyPeerAsync(slots + idx * _slot_bytes,
                                         owner.device,
                                         chunk_of(source, piece),
                                         device_of(source),
                                         piece.bytes,
                                         owner.ingress),
                     "cudaMemcpyPeerAsync(reduce-scatter)");
        }
        check_cuda(cudaEventRecord(owner.s1_ingress_done[buffer].get(), owner.ingress),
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

  /// The first pinned block of host slot @p slot at window parity @p position.
  [[nodiscard]] std::size_t first_block(std::size_t position, std::size_t slot) const noexcept
  {
    return (position * _window_slots + slot) * _slot_blocks;
  }

  /// Submits one batch of copies between device memory and the blocks of a host slot.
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
      if (direction == copy_direction::device_to_host) {
        _copies.add(host_bytes, device_bytes + offset, count);
      } else {
        _copies.add(device_bytes + offset, host_bytes, count);
      }
      offset += count;
    }
    check_cuda(_copies.enqueue(::cuda::stream_ref{stream}),
               "device_copy_batch::enqueue(array union)");
  }

  using window_events = std::vector<std::array<device_event const*, 2>>;

  /// Enqueues downloads of chunk @p sequence from every contributing island's chunk owner.
  void submit_download_step(std::size_t sequence,
                            window_events& last_down,
                            window_events const& last_up,
                            window_reuse_wait reuse_wait)
  {
    auto const& piece = _chunks[sequence];
    auto const win    = sequence % _window;
    for (std::size_t q = 0; q < _islands.size(); ++q) {
      auto& island_q = _islands[q];
      if (!island_q.input) { continue; }
      auto& owner_q = island_q.owner_of(sequence);
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{owner_q.device}};
      auto const dstream = owner_q.download->get().get();
      if (reuse_wait == window_reuse_wait::remote_uploads && sequence >= _window) {
        for (std::size_t p = 0; p < _islands.size(); ++p) {
          if (p != q && _islands[p].uploads) {
            check_cuda(cudaStreamWaitEvent(dstream, last_up[p][win]->get(), 0),
                       "cudaStreamWaitEvent(window reuse)");
          }
        }
      }
      submit_host_copy(dstream,
                       chunk_of(owner_q.member, piece),
                       piece.bytes,
                       first_block(win, island_q.input_index),
                       copy_direction::device_to_host);
      auto const& down_ev = owner_q.down_done[owner_q.down_count++ % owner_q.down_done.size()];
      check_cuda(cudaEventRecord(down_ev.get(), dstream), "cudaEventRecord(download)");
      last_down[q][win] = &down_ev;
    }
  }

  /// Degraded fallback: synchronizes chunk @p sequence's downloads and ORs them into slot
  /// `_inputs`.
  void combine_on_host(std::size_t sequence,
                       window_events const& last_down,
                       window_events const& last_up)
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
        check_cuda(cudaEventSynchronize(last_down[idx][win]->get()),
                   "cudaEventSynchronize(download)");
      }
      if (entry.uploads && sequence >= _window) {
        auto const& prev_owner = entry.owner_of(sequence - _window);
        rmm::cuda_set_device_raii guard{rmm::cuda_device_id{prev_owner.device}};
        check_cuda(cudaEventSynchronize(last_up[idx][win]->get()), "cudaEventSynchronize(upload)");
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

  /// Records completion of an upload turn on @p owner's upload stream into `last_up[island][win]`.
  [[nodiscard]] device_event const& record_upload_done(member_state& owner,
                                                       cudaStream_t ustream,
                                                       window_events& last_up,
                                                       std::size_t island,
                                                       std::size_t win)
  {
    auto const& up_ev = owner.up_done[owner.up_count++ % owner.up_done.size()];
    check_cuda(cudaEventRecord(up_ev.get(), ustream), "cudaEventRecord(upload)");
    last_up[island][win] = &up_ev;
    return up_ev;
  }

  /// Stage 2: cross-island exchange through pinned host memory.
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
        if (!m.download && !m.upload) { continue; }
        rmm::cuda_set_device_raii guard{rmm::cuda_device_id{m.device}};
        for (auto const& peer : entry.members) {
          if (!peer.stage1_done) { continue; }
          if (m.download) {
            check_cuda(cudaStreamWaitEvent(m.download->get().get(), peer.stage1_done->get(), 0),
                       "cudaStreamWaitEvent(stage1 done)");
          }
          if (m.upload) {
            check_cuda(cudaStreamWaitEvent(m.upload->get().get(), peer.stage1_done->get(), 0),
                       "cudaStreamWaitEvent(stage1 done)");
          }
        }
        if (m.upload && m.root_scratch_ready) {
          check_cuda(cudaStreamWaitEvent(m.upload->get().get(), m.root_scratch_ready->get(), 0),
                     "cudaStreamWaitEvent(root scratch ready)");
        }
      }
    }

    window_events last_down(_islands.size(), {nullptr, nullptr});
    window_events last_up(_islands.size(), {nullptr, nullptr});
    auto const count = _chunks.size();

    if (_host_combine && _inputs >= 2) {
      std::size_t downloaded = 0;
      for (std::size_t sequence = 0; sequence < count; ++sequence) {
        for (; downloaded < std::min(sequence + _window, count); ++downloaded) {
          submit_download_step(downloaded, last_down, last_up, window_reuse_wait::none);
        }
        combine_on_host(sequence, last_down, last_up);
        auto const& piece = _chunks[sequence];
        auto const win    = sequence % _window;
        for (std::size_t p = 0; p < _islands.size(); ++p) {
          auto& island_p = _islands[p];
          if (!island_p.uploads) { continue; }
          auto& owner_p = island_p.owner_of(sequence);
          rmm::cuda_set_device_raii guard{rmm::cuda_device_id{owner_p.device}};
          auto const ustream = owner_p.upload->get().get();
          submit_host_copy(ustream,
                           chunk_of(owner_p.member, piece),
                           piece.bytes,
                           first_block(win, _inputs),
                           copy_direction::host_to_device);
          (void)record_upload_done(owner_p, ustream, last_up, p, win);
        }
      }
    } else {
      auto const single_src =
        _inputs == 1 ? static_cast<std::size_t>(
                         std::ranges::find_if(_islands, &island_state::input) - _islands.begin())
                     : 0;
      for (std::size_t sequence = 0; sequence < count; ++sequence) {
        submit_download_step(sequence, last_down, last_up, window_reuse_wait::remote_uploads);
        auto const& piece = _chunks[sequence];
        auto const win    = sequence % _window;
        for (std::size_t p = 0; p < _islands.size(); ++p) {
          auto& island_p = _islands[p];
          if (!island_p.uploads) { continue; }
          auto& owner_p = island_p.owner_of(sequence);
          rmm::cuda_set_device_raii guard{rmm::cuda_device_id{owner_p.device}};
          auto const ustream = owner_p.upload->get().get();
          if (_inputs == 1) {
            check_cuda(cudaStreamWaitEvent(ustream, last_down[single_src][win]->get(), 0),
                       "cudaStreamWaitEvent(download)");
            submit_host_copy(ustream,
                             chunk_of(owner_p.member, piece),
                             piece.bytes,
                             first_block(win, 0),
                             copy_direction::host_to_device);
            (void)record_upload_done(owner_p, ustream, last_up, p, win);
            continue;
          }
          auto const turn = owner_p.s2_count++;
          auto const buf  = turn % owner_p.s2_merged.size();
          if (turn >= 2) {
            check_cuda(cudaStreamWaitEvent(ustream, owner_p.s2_merged[buf].get(), 0),
                       "cudaStreamWaitEvent(stage2 scratch reuse)");
          }
          auto* const slots = static_cast<std::byte*>(owner_p.scratch->data()) +
                              buf * owner_p.remote_slots * _slot_bytes;
          std::size_t slot_idx = 0;
          for (std::size_t r = 0; r < _islands.size(); ++r) {
            if (r == p || !_islands[r].input) { continue; }
            check_cuda(cudaStreamWaitEvent(ustream, last_down[r][win]->get(), 0),
                       "cudaStreamWaitEvent(download)");
            submit_host_copy(ustream,
                             slots + slot_idx * _slot_bytes,
                             piece.bytes,
                             first_block(win, _islands[r].input_index),
                             copy_direction::host_to_device);
            ++slot_idx;
          }
          auto const& up_ev  = record_upload_done(owner_p, ustream, last_up, p, win);
          auto const mstream = stream_of(owner_p.member);
          check_cuda(cudaStreamWaitEvent(mstream, up_ev.get(), 0), "cudaStreamWaitEvent(upload)");
          if (island_p.input) {
            check_cuda(cudaStreamWaitEvent(mstream, last_down[p][win]->get(), 0),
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

    for (auto& entry : _islands) {
      for (auto& m : entry.members) {
        if (!m.download_settled && !m.upload_settled) { continue; }
        rmm::cuda_set_device_raii guard{rmm::cuda_device_id{m.device}};
        if (m.download_settled) {
          check_cuda(cudaEventRecord(m.download_settled->get(), m.download->get().get()),
                     "cudaEventRecord(download settled)");
          check_cuda(cudaStreamWaitEvent(stream_of(m.member), m.download_settled->get(), 0),
                     "cudaStreamWaitEvent(download settled)");
        }
        if (m.upload_settled) {
          check_cuda(cudaEventRecord(m.upload_settled->get(), m.upload->get().get()),
                     "cudaEventRecord(upload settled)");
          check_cuda(cudaStreamWaitEvent(stream_of(m.member), m.upload_settled->get(), 0),
                     "cudaStreamWaitEvent(upload settled)");
        }
      }
    }
  }

  /// Stage 3: intra-island all-gather from each chunk's owner to its island peers.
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
          rmm::cuda_set_device_raii guard{rmm::cuda_device_id{peer.device}};
          check_cuda(cudaStreamWaitEvent(stream_of(peer.member), owner.settled->get(), 0),
                     "cudaStreamWaitEvent(all-gather)");
        }
      }
    }

    for (std::size_t sequence = 0; sequence < _chunks.size(); ++sequence) {
      auto const& piece = _chunks[sequence];
      for (auto const& entry : _islands) {
        if (!entry.needs_allgather(_crosses_host)) { continue; }
        auto const& owner = entry.owner_of(sequence);
        for (auto const& peer : entry.members) {
          if (peer.member == owner.member) { continue; }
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

  union_request const& _request;
  union_report _report;
  std::vector<chunk> _chunks;     // Every chunk of every array, in submission order
  std::size_t _slot_bytes   = 0;  // The largest chunk: the size of one scratch or host slot
  std::size_t _inputs       = 0;  // Contributing islands
  bool _crosses_host        = false;
  bool _host_combine        = false;  // Degraded OOM mode: Stage 2 combines on the host
  std::size_t _window       = 0;      // Chunks in flight per host slot
  std::size_t _window_slots = 0;      // Host slots per chunk in flight
  std::size_t _block_bytes  = 0;      // Size of one pinned block
  std::size_t _slot_blocks  = 0;      // Pinned blocks per host slot
  std::vector<std::span<std::byte const>> _or_inputs;
  std::vector<device_event const*> _ready_by_member;
  sirius::cuda::device_copy_batch _copies;
  std::vector<::cuda::stream_ref> _joined;  // The caller's stream, then every other stream used
  std::vector<completion_target> _completion_targets;  // Non-root streams joined in wait()
  // Released after the islands, whose streams read and write it.
  cucascade::memory::fixed_multiple_blocks_allocation _window_blocks;
  std::vector<island_state> _islands;  // The root's island first
};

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
    // Nothing was submitted: a refused host allocation only refuses the call.
    return std::nullopt;
  }
  try {
    join_on_failure(run->streams(), [&] {
      run->submit();
      run->wait();
    });
  } catch (unjoined_gpu_work const&) {
    // Unfinished work may still touch the workspace: never free it or reuse its streams.
    (void)run.release();
    throw;
  }
  return run->take_report();
}

}  // namespace sirius::op::detail
