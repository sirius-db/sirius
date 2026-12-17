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
#include "memory/held_gpu_memory.hpp"
#include "memory/pool_peer_access.hpp"
#include "memory/runtime_stream_pool.hpp"

#include <cudf/table/table_view.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>
#include <rmm/resource_ref.hpp>

#include <cuco/bloom_filter.cuh>
#include <cuco/bloom_filter_policy.cuh>
#include <cuco/bloom_filter_ref.cuh>
#include <cuda/dynamic_filter_fused_probe.cuh>
#include <cuda/sirius_rmm_cuco_allocator.cuh>
#include <cuda/std/cstddef>
#include <cuda/stream>
#include <cuda/utility>
#include <thrust/iterator/counting_iterator.h>

#include <cucascade/cuda/event.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>
#include <log/logging.hpp>
#include <op/dynamic_filter/bloom_sizing.hpp>
#include <op/dynamic_filter/detail/accumulated_bloom_builder.hpp>
#include <op/dynamic_filter/dynamic_filter_device.hpp>
#include <op/dynamic_filter/dynamic_filter_replica_reservation.hpp>
#include <op/dynamic_filter/dynamic_filter_replica_transfer.hpp>
#include <op/dynamic_filter/sirius_dynamic_filter.hpp>
#include <sirius/exception.hpp>
#include <telemetry/nvtx.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace sirius::op {

namespace {
using detail::bloom_alloc;
using detail::sirius_bloom;

template <class Filter>
using bloom_owner = std::unique_ptr<Filter>;

// One alternative per membership_key_rep.
using bloom_storage = std::variant<bloom_owner<sirius_bloom<std::int32_t>>,
                                   bloom_owner<sirius_bloom<std::int64_t>>,
                                   bloom_owner<sirius_bloom<std::uint32_t>>,
                                   bloom_owner<sirius_bloom<std::uint64_t>>>;

template <class Filter>
bloom_owner<Filter> make_bloom(std::size_t num_blocks,
                               rmm::device_async_resource_ref mr,
                               ::cuda::stream_ref stream)
{
  return bloom_owner<Filter>(
    new Filter{cuco::extent<std::size_t>{num_blocks}, {}, {}, bloom_alloc{mr}, stream});
}

template <class Filter>
void copy_filter_storage(Filter const& source,
                         cucascade::memory::memory_space const& source_space,
                         Filter& destination,
                         rmm::cuda_device_id destination_device,
                         ::cuda::stream_ref stream,
                         cucascade::memory::memory_space const& host_staging_space,
                         std::size_t& bytes)
{
  auto const source_blocks = source.block_extent();
  if (destination.block_extent() != source_blocks) {
    throw std::runtime_error("destination Bloom block extent changed during replication");
  }
  bytes = source_blocks * Filter::words_per_block * sizeof(typename Filter::word_type);
  detail::enqueue_replica_copy(destination.data(),
                               destination_device,
                               source.data(),
                               source_space,
                               bytes,
                               stream,
                               host_staging_space);
}

template <class Filter>
bloom_owner<Filter> build_bloom(membership_key_domain const& domain,
                                cudf::column_view const& keys,
                                std::size_t num_blocks,
                                rmm::device_async_resource_ref mr,
                                ::cuda::stream_ref stream)
{
  using key_type = typename Filter::key_type;
  auto result    = make_bloom<Filter>(num_blocks, mr, stream);
  if (keys.size() > 0) {
    // The build column may sit at a same-family carrier other than the rep; the iterator converts
    // per element instead of materializing a rep-typed copy.
    bool const added = detail::with_build_key_iterator<key_type>(
      domain, keys, stream, mr, [&](auto first, auto last) {
        result->add_async(first, last, stream);
      });
    if (!added) {
      throw std::logic_error("[sirius_dynamic_bloom_filter] build carrier does not fit its rep.");
    }
  }
  return result;
}

}  // namespace

struct bloom_replica {
  int device_id = -1;
  bloom_storage bloom;

  template <class Filter>
  bloom_replica(int device_id, bloom_owner<Filter> owner)
    : device_id{device_id}, bloom{std::in_place_type<bloom_owner<Filter>>, std::move(owner)}
  {
  }

  ~bloom_replica() noexcept
  {
    if (device_id < 0) { return; }
    rmm::cuda_set_device_raii guard{rmm::cuda_device_id{device_id}};
    std::visit([](auto& owner) { owner.reset(); }, bloom);
  }

  [[nodiscard]] bool has_bloom() const noexcept
  {
    return std::visit([](auto const& owner) { return owner != nullptr; }, bloom);
  }
};

namespace {
template <class KeyT>
std::unique_ptr<bloom_replica> build_bloom_replica(int device_id,
                                                   membership_key_domain const& domain,
                                                   cudf::column_view const& keys,
                                                   std::size_t num_blocks,
                                                   rmm::device_async_resource_ref mr,
                                                   ::cuda::stream_ref stream)
{
  return std::make_unique<bloom_replica>(
    device_id, build_bloom<sirius_bloom<KeyT>>(domain, keys, num_blocks, mr, stream));
}
}  // namespace

namespace {

template <class Key>
using raw_bloom_ref = cuco::bloom_filter_ref<Key,
                                             cuco::extent<std::size_t>,
                                             ::cuda::thread_scope_device,
                                             cuco::bloom_filter_policy<Key>>;

/**
 * @brief Throws `detail::accumulation_cuda_error` for a failed CUDA call after clearing the error.
 *
 * @param status The result of the CUDA call
 * @param call The name of the CUDA call, used in the error message
 * @param kernel_launch Whether @p status comes from a kernel launch
 * @throws detail::accumulation_cuda_error if @p status is not `cudaSuccess`
 */
void check_cuda(cudaError_t status, char const* call, bool kernel_launch = false)
{
  if (status == cudaSuccess) { return; }
  (void)cudaGetLastError();
  throw detail::accumulation_cuda_error{status, kernel_launch, call};
}

using cucascade::cuda::cuda_event;

/**
 * @brief Creates a timing-free event on @p device, restoring the current device afterwards.
 *
 * @param device The GPU the event belongs to
 */
[[nodiscard]] cuda_event make_event_on(int device)
{
  rmm::cuda_set_device_raii guard{rmm::cuda_device_id{device}};
  return cuda_event{};
}

/**
 * @brief One published replica of an accumulated key: the array and the partial stream that frees
 * it.
 *
 * The replica and the builder's partial share the stream, and whichever releases it last destroys
 * it, so both destructors make their own GPU current first.
 */
struct accumulated_bloom_replica {
  int device_id;
  std::size_t blocks;
  std::shared_ptr<rmm::cuda_stream>
    stream;  // Declared before bits: outlives the stream-ordered free.
  std::unique_ptr<rmm::device_buffer> bits;

  accumulated_bloom_replica(int device,
                            std::size_t num_blocks,
                            std::shared_ptr<rmm::cuda_stream> owner_stream,
                            std::unique_ptr<rmm::device_buffer> storage) noexcept
    : device_id{device},
      blocks{num_blocks},
      stream{std::move(owner_stream)},
      bits{std::move(storage)}
  {
  }

  ~accumulated_bloom_replica() noexcept
  {
    rmm::cuda_set_device_raii guard{rmm::cuda_device_id{device_id}};
    bits.reset();
    stream.reset();
  }

  accumulated_bloom_replica(accumulated_bloom_replica const&)            = delete;
  accumulated_bloom_replica& operator=(accumulated_bloom_replica const&) = delete;
  accumulated_bloom_replica(accumulated_bloom_replica&&)                 = delete;
  accumulated_bloom_replica& operator=(accumulated_bloom_replica&&)      = delete;
};

template <class Key>
[[nodiscard]] raw_bloom_ref<Key> accumulated_ref(void* bits, std::size_t blocks)
{
  using block = typename raw_bloom_ref<Key>::filter_block_type;
  static_assert(sizeof(block) == bloom_bytes_per_block);
  return raw_bloom_ref<Key>{static_cast<block*>(bits), cuco::extent<std::size_t>{blocks}, {}, {}};
}

template <class Key>
void add_accumulated_keys(rmm::device_buffer& bits,
                          std::size_t blocks,
                          cudf::column_view const& keys,
                          ::cuda::stream_ref stream)
{
  if (keys.size() == 0) { return; }
  auto const* begin = keys.data<Key>();
  // A pending error belongs to earlier work; it must not be read below as this launch's.
  check_cuda(cudaGetLastError(), "pending CUDA error before Bloom add_if_async");
  // Null build keys match nothing under the join's null_equality::UNEQUAL, so they are not added.
  accumulated_ref<Key>(bits.data(), blocks)
    .add_if_async(begin,
                  begin + keys.size(),
                  thrust::counting_iterator<cudf::size_type>{0},
                  detail::probe_validity_of(keys),
                  stream);
  check_cuda(cudaGetLastError(), "Bloom add_if_async", true);
}

// ORs the scratch slot of every source into the root chunk. Slot i of the buffer holds source i's
// copy of the chunk.
__global__ void or_bloom_chunk(uint4* destination,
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
 * @brief Launches `or_bloom_chunk` over one chunk of @p bytes, a whole number of 16-byte words.
 *
 * @param root_chunk The chunk of the root's array that receives the union
 * @param scratch The first source slot; slot i starts at `i * slot_bytes`
 * @param slot_bytes Distance between source slots
 * @param sources Number of filled source slots
 * @param bytes Bytes of the chunk to reduce
 * @param stream The root partial's stream
 */
void enqueue_or_chunk(std::byte* root_chunk,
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
  check_cuda(cudaGetLastError(), "pending CUDA error before or_bloom_chunk");
  or_bloom_chunk<<<blocks, threads, 0, stream>>>(reinterpret_cast<uint4*>(root_chunk),
                                                 reinterpret_cast<uint4 const*>(scratch),
                                                 slot_bytes / sizeof(uint4),
                                                 static_cast<int>(sources),
                                                 words);
  check_cuda(cudaGetLastError(), "or_bloom_chunk", true);
}

}  // namespace

//===----------------------------------------------------------------------===//
// sirius_dynamic_bloom_filter::impl
//===----------------------------------------------------------------------===//
struct sirius_dynamic_bloom_filter::impl {
  int source_device = -1;
  std::vector<std::unique_ptr<bloom_replica>> replicas;
  std::vector<std::unique_ptr<accumulated_bloom_replica>> accumulated_replicas;

  [[nodiscard]] accumulated_bloom_replica const* find_accumulated(int device_id) const noexcept
  {
    auto const it = std::find_if(
      accumulated_replicas.begin(), accumulated_replicas.end(), [device_id](auto const& replica) {
        return replica->device_id == device_id;
      });
    return it == accumulated_replicas.end() ? nullptr : it->get();
  }

  [[nodiscard]] bloom_replica const* find(int device_id) const noexcept
  {
    auto const it =
      std::find_if(replicas.begin(), replicas.end(), [device_id](auto const& replica) {
        return replica->device_id == device_id;
      });
    return it == replicas.end() ? nullptr : it->get();
  }

  /// The `Store` interface of detail::compute_membership_mask; an accumulated replica wins.
  template <class Fn>
  void with_lookup(membership_key_domain const& domain, int device_id, Fn&& fn) const
  {
    if (auto const* accumulated = find_accumulated(device_id)) {
      detail::dispatch_key_rep(domain.rep, [&]<class Key>(Key) {
        auto ref = accumulated_ref<Key>(accumulated->bits->data(), accumulated->blocks);
        static_assert(std::is_same_v<decltype(ref), detail::bloom_ref<Key>>);
        fn(detail::bloom_lookup<decltype(ref)>{ref});
      });
      return;
    }
    auto const* replica = find(device_id);
    if (!replica || !replica->has_bloom()) { return; }
    std::visit(
      [&](auto const& bloom) {
        auto ref = bloom->ref();
        fn(detail::bloom_lookup<decltype(ref)>{ref});
      },
      replica->bloom);
  }
};

//===----------------------------------------------------------------------===//
// sirius_dynamic_bloom_filter
//===----------------------------------------------------------------------===//
bool sirius_dynamic_bloom_filter::supports(cudf::data_type t) noexcept
{
  return membership_key_supported(t);
}

std::size_t sirius_dynamic_bloom_filter::estimated_bytes(std::size_t num_keys) noexcept
{
  return bloom_blocks_for(num_keys) * bloom_bytes_per_block;
}

sirius_dynamic_bloom_filter::sirius_dynamic_bloom_filter(cudf::column_view const& keys,
                                                         ::cuda::stream_ref stream,
                                                         rmm::device_async_resource_ref mr)
  : sirius_dynamic_bloom_filter(keys, 0, stream, mr)
{
}

sirius_dynamic_bloom_filter::sirius_dynamic_bloom_filter(cudf::column_view const& keys,
                                                         std::size_t capacity_keys,
                                                         ::cuda::stream_ref stream,
                                                         rmm::device_async_resource_ref mr)
{
  // Classifies, checks the DECIMAL128 fit, compacts null build keys out, and names the source
  // device; `build.compacted` stays alive until add_async is queued on `stream`.
  auto const build = prepare_membership_build("[sirius_dynamic_bloom_filter]", keys, stream, mr);
  _domain          = build.domain;
  auto const n     = build.keys.size();
  _built_from_keys = n > 0;
  ::cuda::stream_ref const s{stream.get()};
  auto const num_blocks = bloom_blocks_for(capacity_keys > 0 ? capacity_keys : n);
  _impl                 = std::make_unique<impl>();
  _impl->source_device  = build.source_device;

  auto source = detail::dispatch_key_rep(_domain.rep, [&](auto key_tag) {
    using key_type = decltype(key_tag);
    return build_bloom_replica<key_type>(
      _impl->source_device, _domain, build.keys, num_blocks, mr, s);
  });
  _impl->replicas.push_back(std::move(source));
}

sirius_dynamic_bloom_filter::~sirius_dynamic_bloom_filter() = default;

sirius_dynamic_bloom_filter::sirius_dynamic_bloom_filter(membership_key_domain domain,
                                                         std::unique_ptr<impl> completed)
  : _domain{domain}, _impl{std::move(completed)}
{
}

std::shared_ptr<sirius_dynamic_bloom_filter> sirius_dynamic_bloom_filter::make_accumulated(
  membership_key_domain domain, std::unique_ptr<impl> completed)
{
  // The constructor is private, so std::make_shared cannot reach it; ownership is taken at once.
  return std::shared_ptr<sirius_dynamic_bloom_filter>{
    new sirius_dynamic_bloom_filter{domain, std::move(completed)}};
}

namespace {

constexpr std::size_t words_per_bloom_block = bloom_bytes_per_block / sizeof(std::uint32_t);

/// ORs into word w of block b the same word of blocks [b * fold, (b + 1) * fold) of @p from.
__global__ void or_folded_words(std::uint32_t* into,
                                std::uint32_t const* from,
                                std::size_t count,
                                std::size_t fold)
{
  auto const i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) { return; }
  auto const block   = i / words_per_bloom_block;
  auto const word    = i % words_per_bloom_block;
  auto const* run    = from + block * fold * words_per_bloom_block + word;
  std::uint32_t bits = 0;
  for (std::size_t j = 0; j < fold; ++j) {
    bits |= run[j * words_per_bloom_block];
  }
  into[i] |= bits;
}

}  // namespace

void const* sirius_dynamic_bloom_filter::storage() const
{
  if (auto const* accumulated = _impl->find_accumulated(_impl->source_device)) {
    return accumulated->bits->data();
  }
  auto const* source = _impl->find(_impl->source_device);
  return std::visit([](auto const& bloom) -> void const* { return bloom->data(); }, source->bloom);
}

std::size_t sirius_dynamic_bloom_filter::storage_bytes() const
{
  if (auto const* accumulated = _impl->find_accumulated(_impl->source_device)) {
    return accumulated->blocks * bloom_bytes_per_block;
  }
  auto const* source = _impl->find(_impl->source_device);
  return std::visit(
    [](auto const& bloom) {
      using filter_type = typename std::decay_t<decltype(bloom)>::element_type;
      return bloom->block_extent() * filter_type::words_per_block *
             sizeof(typename filter_type::word_type);
    },
    source->bloom);
}

void sirius_dynamic_bloom_filter::merge_from(void const* words,
                                             std::size_t bytes,
                                             ::cuda::stream_ref stream)
{
  auto const own = storage_bytes();
  if (own == 0 || bytes == 0 || bytes % own != 0 || own % bloom_bytes_per_block != 0) {
    throw std::invalid_argument("[sirius_dynamic_bloom_filter] merging a filter of another size");
  }
  auto const fold = bytes / own;
  // Distributed workers run on one GPU each, so a merged filter has no other replica to update.
  if (replica_count() > 1) {
    throw std::logic_error("[sirius_dynamic_bloom_filter] merge_from on a filter on several GPUs");
  }
  cudaPointerAttributes attributes{};
  CUDF_CUDA_TRY(cudaPointerGetAttributes(&attributes, words));
  if (attributes.type == cudaMemoryTypeDevice && attributes.device != _impl->source_device) {
    throw std::invalid_argument("[sirius_dynamic_bloom_filter] merging a filter on another GPU");
  }
  rmm::cuda_set_device_raii guard{rmm::cuda_device_id{_impl->source_device}};
  auto* into                 = static_cast<std::uint32_t*>(const_cast<void*>(storage()));
  auto const count           = own / sizeof(std::uint32_t);
  constexpr unsigned threads = 256;
  auto const blocks          = static_cast<unsigned>(::cuda::ceil_div(count, std::size_t{threads}));
  or_folded_words<<<blocks, threads, 0, stream.get()>>>(
    into, static_cast<std::uint32_t const*>(words), count, fold);
  CUDF_CUDA_TRY(cudaGetLastError());
}

std::shared_ptr<sirius_dynamic_bloom_filter> sirius_dynamic_bloom_filter::folded_to(
  std::size_t bytes, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) const
{
  auto const own = storage_bytes();
  if (bytes == 0 || bytes % bloom_bytes_per_block != 0 || own % bytes != 0) {
    throw std::invalid_argument(
      "[sirius_dynamic_bloom_filter] folding to a size that does not fold");
  }
  // The same keys: the selectivity estimate empty_of() copies holds for the folded filter.
  auto folded              = empty_of(bytes, stream, mr);
  folded->_built_from_keys = _built_from_keys;
  folded->merge_from(storage(), own, stream);
  return folded;
}

std::shared_ptr<sirius_dynamic_bloom_filter> sirius_dynamic_bloom_filter::empty_of(
  std::size_t bytes, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) const
{
  if (bytes == 0 || bytes % bloom_bytes_per_block != 0) {
    throw std::invalid_argument(
      "[sirius_dynamic_bloom_filter] a filter is a whole number of blocks");
  }
  rmm::cuda_set_device_raii guard{rmm::cuda_device_id{_impl->source_device}};
  auto empty           = std::make_unique<impl>();
  empty->source_device = _impl->source_device;
  detail::dispatch_key_rep(_domain.rep, [&]<class Key>(Key) {
    empty->replicas.push_back(std::make_unique<bloom_replica>(
      empty->source_device,
      make_bloom<sirius_bloom<Key>>(bytes / bloom_bytes_per_block, mr, stream)));
  });
  std::shared_ptr<sirius_dynamic_bloom_filter> filter{
    new sirius_dynamic_bloom_filter{_domain, std::move(empty)}};
  filter->_built_from_keys = false;
  if (auto const selectivity = estimated_selectivity()) {
    filter->set_estimated_selectivity(*selectivity);
  }
  return filter;
}

void sirius_dynamic_bloom_filter::replicate_to_devices(
  std::span<dynamic_filter_replica_space const> spaces)
{
  if (!_impl || _impl->replicas.empty()) { return; }
  auto const* source = _impl->find(_impl->source_device);
  if (!source) { return; }
  auto const source_target = std::find_if(spaces.begin(), spaces.end(), [this](auto const& target) {
    return target.get_gpu_space().get_device_id() == _impl->source_device;
  });
  if (source_target == spaces.end()) {
    SIRIUS_LOG_WARN(
      "[sirius_dynamic_bloom_filter] source GPU {} has no replica memory space; remote GPUs "
      "will skip this optional filter.",
      _impl->source_device);
    return;
  }
  auto const& source_space = source_target->get_gpu_space();

  // Keep copies and streams alive until all peer transfers are queued and synchronized.
  std::vector<std::pair<std::unique_ptr<bloom_replica>, sirius::memory::runtime_stream_pool::lease>>
    pending;
  pending.reserve(spaces.size());
  _impl->replicas.reserve(_impl->replicas.size() + spaces.size());
  detail::replica_fanout_failures failures;
  for (auto const& target : spaces) {
    auto const& target_space = target.get_gpu_space();
    auto const device_id     = target_space.get_device_id();
    if (device_id == _impl->source_device || _impl->find(device_id)) { continue; }
    std::size_t bytes = 0;
    try {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{device_id}};
      auto stream_lease = sirius::memory::runtime_stream_pool::acquire(target_space);
      auto const stream = stream_lease.get();

      auto replica = std::visit(
        [&](auto const& source_bloom) {
          if (!source_bloom) {
            throw std::logic_error(
              "[sirius_dynamic_bloom_filter] source replica has no Bloom filter.");
          }
          using owner_type  = std::decay_t<decltype(source_bloom)>;
          using filter_type = typename owner_type::element_type;

          bytes = source_bloom->block_extent() * filter_type::words_per_block *
                  sizeof(typename filter_type::word_type);
          auto& destination_space = target.get_gpu_space();
          auto const lease        = sirius::memory::held_gpu_memory::try_charge_exact(
            destination_space, detail::tracked_replica_allocation_bytes(bytes), stream);
          if (!lease) { return std::unique_ptr<bloom_replica>{}; }

          auto destination_bloom =
            make_bloom<filter_type>(source_bloom->block_extent(),
                                    destination_space.get_default_allocator(),
                                    ::cuda::stream_ref{stream.get()});
          auto result = std::make_unique<bloom_replica>(device_id, std::move(destination_bloom));
          auto& destination = *std::get<bloom_owner<filter_type>>(result->bloom);
          copy_filter_storage(*source_bloom,
                              source_space,
                              destination,
                              rmm::cuda_device_id{device_id},
                              stream,
                              target.get_host_staging_space(),
                              bytes);
          return result;
        },
        source->bloom);
      if (!replica) {
        SIRIUS_LOG_WARN(
          "[sirius_dynamic_bloom_filter] replica GPU {} -> GPU {} skipped: destination "
          "reservation for {} bytes unavailable.",
          _impl->source_device,
          device_id,
          bytes);
        continue;
      }
      pending.emplace_back(std::move(replica), std::move(stream_lease));
    } catch (...) {
      if (failures.skip_if_recoverable(
            "[sirius_dynamic_bloom_filter]", _impl->source_device, device_id)) {
        continue;
      }
      // Earlier destinations still own asynchronous copies; drain them before propagating.
      break;
    }
    SIRIUS_LOG_DEBUG("[sirius_dynamic_bloom_filter] queued {}-byte replica GPU {} -> GPU {}.",
                     bytes,
                     _impl->source_device,
                     device_id);
  }

  for (auto& [replica, stream_lease] : pending) {
    auto const stream    = stream_lease.get();
    auto const device_id = replica->device_id;
    try {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{device_id}};
      CUCASCADE_CUDA_TRY(cudaStreamSynchronize(stream.get()));
    } catch (...) {
      failures.record_fatal("[sirius_dynamic_bloom_filter]", _impl->source_device, device_id);
    }
  }
  failures.rethrow_if_fatal();
  for (auto& [replica, stream_lease] : pending) {
    _impl->replicas.push_back(std::move(replica));
  }
}

bool sirius_dynamic_bloom_filter::is_available_on_device(int device_id) const noexcept
{
  auto const resolved = detail::resolve_dynamic_filter_device_id(device_id);
  return _impl &&
         (_impl->find(resolved) != nullptr || _impl->find_accumulated(resolved) != nullptr);
}

std::size_t sirius_dynamic_bloom_filter::replica_count() const noexcept
{
  return _impl ? _impl->replicas.size() + _impl->accumulated_replicas.size() : 0;
}

std::unique_ptr<cudf::column> sirius_dynamic_bloom_filter::compute_mask(
  cudf::column_view const& probe,
  std::uint32_t const* prior_mask_words,
  int device_id,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr) const
{
  return compute_mask_impl(probe, prior_mask_words, nullptr, device_id, stream, mr);
}

std::unique_ptr<cudf::column> sirius_dynamic_bloom_filter::compute_mask_if(
  cudf::column_view const& probe,
  cudf::column_view const& prior_keep,
  int device_id,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr) const
{
  return compute_mask_impl(
    probe, nullptr, detail::checked_prior_keep(probe, prior_keep), device_id, stream, mr);
}

std::unique_ptr<cudf::column> sirius_dynamic_bloom_filter::compute_mask_impl(
  cudf::column_view const& probe,
  std::uint32_t const* prior_mask_words,
  bool const* prior_keep,
  int device_id,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr) const
{
  return detail::compute_membership_mask(_impl.get(),
                                         _domain,
                                         probe,
                                         prior_mask_words,
                                         prior_keep,
                                         device_id,
                                         stream,
                                         mr,
                                         preserves_nulls());
}

bool sirius_dynamic_bloom_filter::prepare_fused_probe(cudf::column_view const& probe,
                                                      int device_id,
                                                      detail::fused_probe& out) const
{
  return detail::prepare_fused_membership_probe(
    _impl.get(), _domain, probe, device_id, out, preserves_nulls());
}

namespace detail {

//===----------------------------------------------------------------------===//
// accumulated_bloom_builder::impl
//===----------------------------------------------------------------------===//
struct accumulated_bloom_builder::impl {
  /**
   * @brief One GPU's private arrays and the exclusive stream that orders their use and release.
   */
  struct partial {
    cucascade::memory::memory_space* space;
    cucascade::memory::memory_space const* host_space;
    int device_id;
    std::shared_ptr<rmm::cuda_stream> stream;
    std::vector<std::unique_ptr<rmm::device_buffer>> arrays;
    std::optional<cuda_event> init;  // Recorded after the zero fill; every insert waits on it.
    std::atomic<bool> contributed{false};
    std::atomic<bool> const* leak_storage;

    partial(cucascade::memory::memory_space& owner,
            cucascade::memory::memory_space const& host,
            std::atomic<bool> const& leak)
      : space{&owner},
        host_space{&host},
        device_id{owner.get_device_id()},
        stream{std::make_shared<rmm::cuda_stream>(rmm::cuda_stream::flags::non_blocking)},
        leak_storage{&leak}
    {
    }

    ~partial()
    {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{device_id}};
      if (leak_storage->load()) {
        // A failed host join left work that may still touch these arrays: never free them.
        for (auto& array : arrays) {
          (void)array.release();
        }
      }
      init.reset();
      if (!arrays.empty()) {
        // The lease that paid for the arrays has ended, and this thread may be running a task that
        // never held them: credit their frees to no reservation. A thread with no reservation
        // attached credits none as it is, and the scope is not taken there: it would add the
        // thread's tracker entry, a host allocation this destructor could not survive failing.
        auto const* const allocator = space->get_memory_resource_of<cucascade::memory::Tier::GPU>();
        auto const release =
          allocator != nullptr && allocator->is_stream_tracked(stream_ref())
            ? std::optional{sirius::memory::held_gpu_memory::uncharged(*space, stream_ref())}
            : std::nullopt;
        arrays.clear();
      }
      stream.reset();
    }

    partial(partial const&)            = delete;
    partial& operator=(partial const&) = delete;
    partial(partial&&)                 = delete;
    partial& operator=(partial&&)      = delete;

    [[nodiscard]] ::cuda::stream_ref stream_ref() const noexcept
    {
      return ::cuda::stream_ref{stream->value()};
    }
  };

  impl(std::vector<key> active_keys, accumulated_bloom_geometry shape)
    : keys{std::move(active_keys)}, has_keys(keys.size()), geometry{shape}
  {
  }

  [[nodiscard]] partial* find(int device_id) const noexcept
  {
    auto const found =
      std::ranges::find(partials, device_id, [](auto const& entry) { return entry->device_id; });
    return found == partials.end() ? nullptr : found->get();
  }

  std::vector<key> keys;
  // Batches on different streams and GPUs can contribute concurrently. A valid value
  // in any batch sets the flag for that key until publication.
  std::vector<std::atomic<bool>> has_keys;
  accumulated_bloom_geometry geometry;
  std::atomic<bool> leak_storage{false};
  std::vector<std::unique_ptr<partial>> partials;  // Destroyed before leak_storage.
  std::vector<std::shared_ptr<sirius_dynamic_bloom_filter>> filters;

  class chunk_pipeline;
};

/**
 * @brief Enqueues the reduction and replication of one publication, then waits for it once.
 *
 * Sources are the non-root partials with at least one contribution; targets are every non-root
 * partial. Each chunk is copied from every source into one of two scratch buffers on the
 * publication stream, ORed into the root's array on the root partial's stream (merge), and copied
 * from the root into every target on the target's stream (egress). Without sources the root's array
 * is already the union and only egress runs.
 */
class accumulated_bloom_builder::impl::chunk_pipeline final {
 public:
  /**
   * @brief Creates the pipeline's events; enqueues nothing.
   *
   * @param owner The builder state whose arrays are published
   * @param root The reducing partial; its GPU is the current device
   * @param sources The non-root partials that received contributions; must outlive the pipeline
   * @param targets Every non-root partial; must outlive the pipeline
   * @param stream The publication stream of the root GPU
   * @param scratch One buffer per chunk parity in use (at most two), each of `sources.size()` chunk
   * slots; null when there are no sources
   */
  chunk_pipeline(impl const& owner,
                 partial& root,
                 std::span<partial* const> sources,
                 std::span<partial* const> targets,
                 ::cuda::stream_ref stream,
                 std::byte* scratch)
    : _geometry{owner.geometry},
      _root{root},
      _sources{sources},
      _targets{targets},
      _stream{stream},
      _scratch{scratch},
      _slot_bytes{_sources.size() * owner.geometry.chunk_bytes},
      _ingress_done{make_event_on(root.device_id), make_event_on(root.device_id)},
      _merged{make_event_on(root.device_id), make_event_on(root.device_id)},
      _root_done{make_event_on(root.device_id)}
  {
    _source_ready.reserve(sources.size());
    _target_done.reserve(targets.size());
    for (auto* source : sources) {
      _source_ready.push_back(make_event_on(source->device_id));
    }
    for (auto* target : targets) {
      _target_done.push_back(make_event_on(target->device_id));
    }
  }

  /**
   * @brief Orders the first reads of every partial after all of its inserts.
   *
   * Every contribution is folded into its partial's stream. The publication stream waits for each
   * source's stream before ingress; without sources, every target waits for the root's stream
   * before egress. With sources, the merge on the root's stream already follows the root's inserts.
   */
  void order_after_inserts()
  {
    for (std::size_t index = 0; index < _sources.size(); ++index) {
      auto const& ready = _source_ready[index];
      record(ready, *_sources[index]);
      check_cuda(cudaStreamWaitEvent(_stream.get(), ready.get(), 0),
                 "cudaStreamWaitEvent(source ready)");
    }
    if (!_sources.empty()) { return; }
    record(_root_done, _root);
    for (auto* target : _targets) {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{target->device_id}};
      check_cuda(cudaStreamWaitEvent(target->stream->value(), _root_done.get(), 0),
                 "cudaStreamWaitEvent(root ready)");
    }
  }

  /**
   * @brief Enqueues ingress, merge and egress of one chunk.
   *
   * @param key_index The key whose array the chunk belongs to
   * @param offset The chunk's byte offset in that array, a multiple of the chunk size
   */
  void enqueue_chunk(std::size_t key_index, std::size_t offset)
  {
    auto const bytes       = std::min(_geometry.chunk_bytes, _geometry.raw_bytes - offset);
    auto const buffer      = _sequence % 2;
    auto* const root_chunk = static_cast<std::byte*>(_root.arrays[key_index]->data()) + offset;
    if (!_sources.empty()) {
      enqueue_ingress(key_index, offset, bytes, buffer);
      enqueue_merge(root_chunk, bytes, buffer);
    }
    enqueue_egress(key_index, offset, bytes, buffer, root_chunk);
    ++_sequence;
  }

  /**
   * @brief Makes the publication stream wait for every replica and waits for it on the host.
   *
   * This is the publication's only host wait; filters become visible only after it.
   */
  void wait_until_replicas_ready()
  {
    for (std::size_t index = 0; index < _targets.size(); ++index) {
      auto const& ready = _target_done[index];
      record(ready, *_targets[index]);
      check_cuda(cudaStreamWaitEvent(_stream.get(), ready.get(), 0),
                 "cudaStreamWaitEvent(replica ready)");
    }
    record(_root_done, _root);
    check_cuda(cudaStreamWaitEvent(_stream.get(), _root_done.get(), 0),
               "cudaStreamWaitEvent(root done)");
    nvtx_scoped_range wait_range{"dynfilter::accum::late_wait"};
    check_cuda(cudaStreamSynchronize(_stream.get()), "cudaStreamSynchronize(publication)");
  }

 private:
  /**
   * @brief Records @p event, created on @p owner's GPU, on @p owner's stream.
   */
  static void record(cuda_event const& event, partial const& owner)
  {
    rmm::cuda_set_device_raii guard{rmm::cuda_device_id{owner.device_id}};
    check_cuda(cudaEventRecord(event.get(), owner.stream->value()), "cudaEventRecord(partial)");
  }

  void enqueue_ingress(std::size_t key_index,
                       std::size_t offset,
                       std::size_t bytes,
                       std::size_t buffer)
  {
    if (_sequence >= 2) {
      // The merge of chunk (sequence - 2) read this buffer.
      check_cuda(cudaStreamWaitEvent(_stream.get(), _merged[buffer].get(), 0),
                 "cudaStreamWaitEvent(scratch reuse)");
    }
    auto* const slots = _scratch + buffer * _slot_bytes;
    for (std::size_t index = 0; index < _sources.size(); ++index) {
      auto const* source = _sources[index];
      auto const status  = cudaMemcpyPeerAsync(
        slots + index * _geometry.chunk_bytes,
        _root.device_id,
        static_cast<std::byte const*>(source->arrays[key_index]->data()) + offset,
        source->device_id,
        bytes,
        _stream.get());
      check_cuda(status, "cudaMemcpyPeerAsync(ingress)");
    }
    check_cuda(cudaEventRecord(_ingress_done[buffer].get(), _stream.get()),
               "cudaEventRecord(ingress)");
  }

  void enqueue_merge(std::byte* root_chunk, std::size_t bytes, std::size_t buffer)
  {
    auto const root_stream = _root.stream->value();
    check_cuda(cudaStreamWaitEvent(root_stream, _ingress_done[buffer].get(), 0),
               "cudaStreamWaitEvent(ingress)");
    enqueue_or_chunk(root_chunk,
                     _scratch + buffer * _slot_bytes,
                     _geometry.chunk_bytes,
                     _sources.size(),
                     bytes,
                     root_stream);
    check_cuda(cudaEventRecord(_merged[buffer].get(), root_stream), "cudaEventRecord(merged)");
  }

  void enqueue_egress(std::size_t key_index,
                      std::size_t offset,
                      std::size_t bytes,
                      std::size_t buffer,
                      std::byte const* root_chunk)
  {
    for (auto* target : _targets) {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{target->device_id}};
      if (!_sources.empty()) {
        check_cuda(cudaStreamWaitEvent(target->stream->value(), _merged[buffer].get(), 0),
                   "cudaStreamWaitEvent(egress)");
      }
      auto const status =
        cudaMemcpyPeerAsync(static_cast<std::byte*>(target->arrays[key_index]->data()) + offset,
                            target->device_id,
                            root_chunk,
                            _root.device_id,
                            bytes,
                            target->stream->value());
      check_cuda(status, "cudaMemcpyPeerAsync(egress)");
    }
  }

  accumulated_bloom_geometry const& _geometry;
  partial& _root;
  std::span<partial* const> _sources;
  std::span<partial* const> _targets;
  ::cuda::stream_ref _stream;
  std::byte* _scratch;
  std::size_t _slot_bytes;
  std::array<cuda_event, 2> _ingress_done;  // Per scratch buffer: its ingress landed
  std::array<cuda_event, 2> _merged;        // Per scratch buffer: its merge finished
  cuda_event _root_done;                    // The root partial's work is complete
  std::vector<cuda_event> _source_ready;    // Per source: its inserts are complete
  std::vector<cuda_event> _target_done;     // Per target: its egress landed
  std::size_t _sequence = 0;                // Global chunk index over (key, offset)
};

namespace {

template <class Fn>
void dispatch_key_type(cudf::data_type type, Fn&& fn)
{
  switch (type.id()) {
    case cudf::type_id::INT32: std::forward<Fn>(fn).template operator()<std::int32_t>(); break;
    case cudf::type_id::INT64: std::forward<Fn>(fn).template operator()<std::int64_t>(); break;
    default:
      throw accumulation_invariant_error(
        "[accumulated_bloom_builder] unsupported accumulated key type");
  }
}

}  // namespace

//===----------------------------------------------------------------------===//
// accumulated_bloom_builder
//===----------------------------------------------------------------------===//
accumulated_bloom_builder::accumulated_bloom_builder(std::unique_ptr<impl> state) noexcept
  : _impl{std::move(state)}
{
}

accumulated_bloom_builder::~accumulated_bloom_builder() = default;
accumulated_bloom_builder::accumulated_bloom_builder(accumulated_bloom_builder&&) noexcept =
  default;
accumulated_bloom_builder& accumulated_bloom_builder::operator=(
  accumulated_bloom_builder&&) noexcept = default;

std::optional<accumulated_bloom_builder> accumulated_bloom_builder::try_create(
  std::vector<key> keys,
  accumulated_bloom_geometry geometry,
  std::span<dynamic_filter_replica_space const> targets)
{
  auto constexpr maximum = std::numeric_limits<std::size_t>::max();
  // clang-format off
  if (keys.empty() ||
      geometry.raw_bytes == 0 ||
      geometry.blocks != geometry.raw_bytes / bloom_bytes_per_block ||
      geometry.raw_bytes % bloom_bytes_per_block != 0 ||
      geometry.raw_bytes > maximum - (rmm::CUDA_ALLOCATION_ALIGNMENT - 1) ||
      geometry.chunk_bytes == 0 ||
      geometry.chunk_bytes % rmm::CUDA_ALLOCATION_ALIGNMENT != 0 ||
      geometry.chunk_bytes > tracked_replica_allocation_bytes(geometry.raw_bytes) ||
      geometry.chunk_bytes > accumulated_bloom_geometry::k_max_transfer_chunk_bytes ||
      keys.size() > maximum / tracked_replica_allocation_bytes(geometry.raw_bytes) ||
      geometry.arrays_bytes != keys.size() * tracked_replica_allocation_bytes(geometry.raw_bytes)) {
    throw accumulation_invariant_error{"invalid accumulated Bloom geometry"};
  }
  // clang-format on
  for (auto const& active : keys) {
    if (!supports(active.type)) {
      throw accumulation_invariant_error(
        "[accumulated_bloom_builder] unsupported accumulated key type");
    }
  }
  auto state = std::make_unique<impl>(std::move(keys), geometry);
  auto const lease_bytes =
    state->keys.size() * tracked_replica_allocation_bytes(geometry.raw_bytes);
  for (auto const& target : targets) {
    auto& space = target.get_gpu_space();
    if (state->find(space.get_device_id()) != nullptr) { continue; }
    rmm::cuda_set_device_raii guard{rmm::cuda_device_id{space.get_device_id()}};
    auto owned =
      std::make_unique<impl::partial>(space, target.get_host_staging_space(), state->leak_storage);
    {
      // End the lease before `owned` can be destroyed, so its frees cannot be credited to it.
      auto const lease =
        sirius::memory::held_gpu_memory::try_charge_exact(space, lease_bytes, owned->stream_ref());
      if (!lease) { return std::nullopt; }
      owned->arrays.reserve(state->keys.size());
      for (std::size_t index = 0; index < state->keys.size(); ++index) {
        owned->arrays.push_back(std::make_unique<rmm::device_buffer>(
          geometry.raw_bytes, owned->stream_ref(), space.get_default_allocator()));
        check_cuda(cudaMemsetAsync(
                     owned->arrays.back()->data(), 0, geometry.raw_bytes, owned->stream->value()),
                   "cudaMemsetAsync(accumulated Bloom)");
      }
    }
    owned->init.emplace();
    check_cuda(cudaEventRecord(owned->init->get(), owned->stream->value()),
               "cudaEventRecord(accumulated Bloom init)");
    state->partials.push_back(std::move(owned));
  }
  return accumulated_bloom_builder{std::move(state)};
}

namespace {

/**
 * @brief Throws `accumulation_invariant_error` with @p mismatch unless @p stream belongs to
 *        `device`.
 */
void require_stream_on(::cuda::stream_ref stream, rmm::cuda_device_id device, char const* mismatch)
{
  int stream_device = -1;
  check_cuda(cudaStreamGetDevice(stream.get(), &stream_device), "cudaStreamGetDevice");
  if (stream_device != device.value()) { throw accumulation_invariant_error(mismatch); }
}

}  // namespace

bool accumulated_bloom_builder::enqueue_add(cudf::table_view const& input,
                                            rmm::cuda_device_id device,
                                            ::cuda::stream_ref stream)
{
  nvtx_scoped_range range{"dynfilter::accum::contribute"};
  check_cuda(cudaGetLastError(), "pending CUDA error before accumulated contribution");
  auto* target = _impl->find(device.value());
  if (target == nullptr) { return false; }
  require_stream_on(
    stream,
    device,
    "[accumulated_bloom_builder::enqueue_add] the contribution stream belongs to another GPU");
  rmm::cuda_set_device_raii guard{device};
  cuda_event done;
  std::array const joined{stream};
  try {
    join_on_failure(joined, [&] {
      check_cuda(cudaStreamWaitEvent(stream.get(), target->init->get(), 0),
                 "cudaStreamWaitEvent(init)");
      for (std::size_t index = 0; index < _impl->keys.size(); ++index) {
        auto const& active = _impl->keys[index];
        auto const& column = input.column(active.ordinal);
        if (column.null_count() == column.size()) { continue; }
        dispatch_key_type(active.type, [&]<class Key>() {
          add_accumulated_keys<Key>(*target->arrays[index], _impl->geometry.blocks, column, stream);
        });
        _impl->has_keys[index].store(true, std::memory_order_relaxed);
      }
      check_cuda(cudaEventRecord(done.get(), stream.get()), "cudaEventRecord(contribution)");
      // Fold the contribution into the partial stream: every later egress or free follows it.
      check_cuda(cudaStreamWaitEvent(target->stream->value(), done.get(), 0),
                 "cudaStreamWaitEvent(fold contribution)");
    });
  } catch (unjoined_gpu_work const&) {
    _impl->leak_storage.store(true);
    throw;
  }
  target->contributed.store(true, std::memory_order_relaxed);
  return true;
}

std::optional<accumulated_bloom_builder::publication> accumulated_bloom_builder::finish(
  rmm::cuda_device_id root_device,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref scratch_mr)
{
  return finish_impl(root_device, stream, scratch_mr, false, nullptr);
}

std::optional<accumulated_bloom_builder::publication> accumulated_bloom_builder::finish_impl(
  rmm::cuda_device_id root_device,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref scratch_mr,
  bool force_host,
  workspace_observation* observation)
{
  nvtx_scoped_range range{"dynfilter::accum::finish"};
  if (observation) { *observation = {}; }
  auto const multiply = [](std::size_t left, std::size_t right) {
    if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
      throw accumulation_invariant_error{"accumulated publication byte count overflow"};
    }
    return left * right;
  };
  check_cuda(cudaGetLastError(), "pending CUDA error before accumulated publication");
  int current_device = -1;
  check_cuda(cudaGetDevice(&current_device), "cudaGetDevice(publication)");
  if (current_device != root_device.value()) {
    throw accumulation_invariant_error(
      "[accumulated_bloom_builder::finish] the root GPU is not the current device");
  }
  require_stream_on(
    stream,
    root_device,
    "[accumulated_bloom_builder::finish] the publication stream belongs to another GPU");
  auto* root = _impl->find(root_device.value());
  if (root == nullptr) { return std::nullopt; }
  std::vector<impl::partial*> sources;
  std::vector<impl::partial*> targets;
  std::vector<cucascade::memory::memory_space const*> spaces;
  std::vector<::cuda::stream_ref> joined;
  sources.reserve(_impl->partials.size());
  targets.reserve(_impl->partials.size());
  spaces.reserve(_impl->partials.size());
  joined.reserve(1 + _impl->partials.size());
  joined.push_back(stream);
  for (auto const& entry : _impl->partials) {
    spaces.push_back(entry->space);
    joined.push_back(entry->stream_ref());
    if (entry.get() == root) { continue; }
    targets.push_back(entry.get());
    if (entry->contributed.load(std::memory_order_relaxed)) { sources.push_back(entry.get()); }
  }
  auto const& geometry = _impl->geometry;
  rmm::cuda_set_device_raii root_guard{root_device};
  std::unique_ptr<rmm::device_buffer> scratch;
  cucascade::memory::fixed_multiple_blocks_allocation staging;
  std::unique_ptr<impl::chunk_pipeline> pipeline;
  sirius::cuda::device_copy_batch copies;
  bool prepared  = false;
  auto transport = publication_transport::HOST_STAGED;
  try {
    auto const execute = [&] {
      bool direct = !force_host && !sirius::memory::find_pair_without_pool_access(spaces);
      auto const allocate_scratch = [&](std::size_t bytes) {
        if (bytes >
            std::numeric_limits<std::size_t>::max() - (rmm::CUDA_ALLOCATION_ALIGNMENT - 1)) {
          throw accumulation_invariant_error{"accumulated publication scratch alignment overflow"};
        }
        if (bytes != 0) {
          scratch = std::make_unique<rmm::device_buffer>(bytes, stream, scratch_mr);
          if (observation) {
            observation->device_scratch_bytes = tracked_replica_allocation_bytes(bytes);
          }
        }
      };
      if (direct) {
        auto const total_chunks  = multiply(_impl->keys.size(), geometry.chunks_per_key());
        auto const scratch_bytes = multiply(
          multiply(std::min<std::size_t>(2, total_chunks), sources.size()), geometry.chunk_bytes);
        try {
          allocate_scratch(scratch_bytes);
        } catch (rmm::out_of_memory const&) {
          // Only preparation can switch transports; retire any allocation-stream work first.
          check_cuda(cudaStreamSynchronize(stream.get()),
                     "cudaStreamSynchronize(direct preparation)");
          direct = false;
        }
      }
      if (!direct) {
        allocate_scratch(sources.empty() ? 0 : geometry.chunk_bytes);
        if (!targets.empty()) {
          auto* host = root->host_space->get_memory_resource_of<cucascade::memory::Tier::HOST>();
          if (host == nullptr || host->get_block_size() == 0) {
            throw accumulation_invariant_error{
              "accumulated publication requires fixed HOST blocks"};
          }
          auto const block_size = host->get_block_size();
          auto const blocks =
            geometry.chunk_bytes / block_size + (geometry.chunk_bytes % block_size != 0);
          staging = host->allocate_multiple_blocks(geometry.chunk_bytes);
          if (observation) { observation->host_staging_bytes = staging->size_bytes(); }
          // The HOST copy loop walks `chunk_bytes` of this window.
          if (staging->size_bytes() < geometry.chunk_bytes) {
            throw accumulation_invariant_error{
              "accumulated publication HOST window is smaller than a chunk"};
          }
          copies.reserve(blocks);
        }
      } else {
        pipeline = std::make_unique<impl::chunk_pipeline>(
          *_impl,
          *root,
          sources,
          targets,
          stream,
          scratch ? static_cast<std::byte*>(scratch->data()) : nullptr);
      }
      prepared = true;
      if (direct) {
        transport = publication_transport::PEER_COPY;
        pipeline->order_after_inserts();
        for (std::size_t key_index = 0; key_index < _impl->keys.size(); ++key_index) {
          for (std::size_t offset = 0; offset < geometry.raw_bytes;
               offset += geometry.chunk_bytes) {
            pipeline->enqueue_chunk(key_index, offset);
          }
        }
        pipeline->wait_until_replicas_ready();
      } else {
        // The root's task stream owns scratch allocation; all other root work follows this join.
        check_cuda(cudaStreamSynchronize(stream.get()), "cudaStreamSynchronize(staged allocation)");
        auto const submit =
          [&](impl::partial& owner, std::byte* device_bytes, std::size_t bytes, bool to_host) {
            rmm::cuda_set_device_raii guard{rmm::cuda_device_id{owner.device_id}};
            copies.clear();
            std::size_t offset = 0;
            for (std::size_t index = 0; offset < bytes; ++index) {
              auto block       = staging->at(index);
              auto const count = std::min(block.size(), bytes - offset);
              if (to_host) {
                copies.add(block.data(), device_bytes + offset, count);
              } else {
                copies.add(device_bytes + offset, block.data(), count);
              }
              offset += count;
            }
            auto const status = copies.enqueue(owner.stream_ref());
            check_cuda(status, "device_copy_batch::enqueue(accumulated staging)");
          };
        auto const wait = [](impl::partial const& owner) {
          check_cuda(cudaStreamSynchronize(owner.stream->value()),
                     "cudaStreamSynchronize(accumulated staging)");
        };
        auto const stage =
          [&](impl::partial& owner, std::byte* device_bytes, std::size_t bytes, bool to_host) {
            submit(owner, device_bytes, bytes, to_host);
            wait(owner);
          };
        for (std::size_t key_index = 0; key_index < _impl->keys.size(); ++key_index) {
          for (std::size_t offset = 0; offset < geometry.raw_bytes;
               offset += geometry.chunk_bytes) {
            auto const bytes = std::min(geometry.chunk_bytes, geometry.raw_bytes - offset);
            auto* root_chunk = static_cast<std::byte*>(root->arrays[key_index]->data()) + offset;
            for (auto* source : sources) {
              stage(*source,
                    static_cast<std::byte*>(source->arrays[key_index]->data()) + offset,
                    bytes,
                    true);
              stage(*root, static_cast<std::byte*>(scratch->data()), bytes, false);
              // No wait follows the merge: the next write to scratch and the copy out of
              // `root_chunk` run after it on the root stream.
              enqueue_or_chunk(root_chunk,
                               static_cast<std::byte const*>(scratch->data()),
                               geometry.chunk_bytes,
                               1,
                               bytes,
                               root->stream->value());
            }
            if (!targets.empty()) {
              stage(*root, root_chunk, bytes, true);
              // Every upload only reads the merged chunk in the window, so all of them run
              // together; the window is refilled only after the last one retires.
              for (auto* target : targets) {
                submit(*target,
                       static_cast<std::byte*>(target->arrays[key_index]->data()) + offset,
                       bytes,
                       false);
              }
              for (auto const* target : targets) {
                wait(*target);
              }
            }
          }
        }
        for (auto const partial_stream : joined) {
          check_cuda(cudaStreamSynchronize(partial_stream.get()),
                     "cudaStreamSynchronize(staged publication)");
        }
      }
    };
    execute();
  } catch (...) {
    try {
      join_on_failure(joined, [] { throw; });
    } catch (unjoined_gpu_work const&) {
      // As in `enqueue_add`: never free storage that unfinished GPU work may still touch. Task
      // teardown detaches its tracker without freeing the scratch.
      _impl->leak_storage.store(true);
      (void)staging.release();
      (void)scratch.release();
      throw;
    } catch (std::bad_alloc const&) {
      if (prepared) { throw; }
      return std::nullopt;
    }
  }
  scratch.reset();
  staging.reset();
  SIRIUS_LOG_DEBUG(
    "[accumulated_bloom_builder::finish] root GPU {} reduced and replicated {} key(s) of {} bytes "
    "through {}: {} contributing source(s), {} target(s).",
    root->device_id,
    _impl->keys.size(),
    geometry.raw_bytes,
    transport == publication_transport::PEER_COPY ? "peer copies" : "HOST staging",
    sources.size(),
    targets.size());
  make_filters(root->device_id);
  return publication{{_impl->filters}, transport};
}

void accumulated_bloom_builder::make_filters(int root_device)
{
  std::vector<std::shared_ptr<sirius_dynamic_bloom_filter>> filters;
  filters.reserve(_impl->keys.size());
  for (auto const& key : _impl->keys) {
    auto const domain = classify_membership_key(key.type);
    if (!domain) {
      throw accumulation_invariant_error(
        "[accumulated_bloom_builder] accumulated key type has no key domain");
    }
    auto filter           = std::make_unique<sirius_dynamic_bloom_filter::impl>();
    filter->source_device = root_device;
    filter->accumulated_replicas.reserve(_impl->partials.size());
    for (auto const& entry : _impl->partials) {
      filter->accumulated_replicas.push_back(std::make_unique<accumulated_bloom_replica>(
        entry->device_id, _impl->geometry.blocks, entry->stream, nullptr));
    }
    filters.push_back(sirius_dynamic_bloom_filter::make_accumulated(*domain, std::move(filter)));
  }
  // Allocate every host shell before transferring leased arrays. From this point, only nonthrowing
  // ownership moves run, and the builder keeps an owner even when no channel accepts a key.
  _impl->filters = std::move(filters);
  for (std::size_t key_index = 0; key_index < _impl->keys.size(); ++key_index) {
    auto& filter            = *_impl->filters[key_index];
    filter._built_from_keys = _impl->has_keys[key_index].load(std::memory_order_relaxed);
    auto& replicas          = filter._impl->accumulated_replicas;
    for (std::size_t gpu_index = 0; gpu_index < _impl->partials.size(); ++gpu_index) {
      replicas[gpu_index]->bits = std::move(_impl->partials[gpu_index]->arrays[key_index]);
    }
  }
}

std::optional<accumulated_bloom_builder::replica_contents>
accumulated_bloom_builder::inspect_partial(std::size_t key_index, rmm::cuda_device_id device) const
{
  auto const* partial = _impl ? _impl->find(device.value()) : nullptr;
  if (partial == nullptr || key_index >= partial->arrays.size() || !partial->arrays[key_index]) {
    return std::nullopt;
  }
  rmm::cuda_set_device_raii guard{device};
  auto const pending = cudaStreamQuery(partial->stream->value());
  if (pending != cudaErrorNotReady) { check_cuda(pending, "cudaStreamQuery(partial)"); }
  auto const& bits = *partial->arrays[key_index];
  replica_contents contents{std::vector<std::byte>(bits.size()), pending == cudaSuccess};
  check_cuda(cudaMemcpyAsync(contents.bytes.data(),
                             bits.data(),
                             bits.size(),
                             cudaMemcpyDeviceToHost,
                             partial->stream->value()),
             "cudaMemcpyAsync(partial snapshot)");
  check_cuda(cudaStreamSynchronize(partial->stream->value()),
             "cudaStreamSynchronize(partial snapshot)");
  return contents;
}

std::optional<accumulated_bloom_builder::replica_contents>
accumulated_bloom_builder::inspect_replica(sirius_dynamic_bloom_filter const& filter,
                                           rmm::cuda_device_id device)
{
  auto const* replica = filter._impl ? filter._impl->find_accumulated(device.value()) : nullptr;
  if (replica == nullptr || !replica->bits) { return std::nullopt; }
  rmm::cuda_set_device_raii guard{device};
  auto const pending = cudaStreamQuery(replica->stream->value());
  if (pending != cudaErrorNotReady) { check_cuda(pending, "cudaStreamQuery(replica)"); }
  replica_contents contents{std::vector<std::byte>(replica->bits->size()), pending == cudaSuccess};
  check_cuda(cudaMemcpyAsync(contents.bytes.data(),
                             replica->bits->data(),
                             contents.bytes.size(),
                             cudaMemcpyDeviceToHost,
                             replica->stream->value()),
             "cudaMemcpyAsync(replica)");
  check_cuda(cudaStreamSynchronize(replica->stream->value()), "cudaStreamSynchronize(replica)");
  return contents;
}

bool accumulated_bloom_builder::releasable_here() const noexcept
{
  if (!_impl) { return true; }
  try {
    return std::ranges::none_of(_impl->partials, [](auto const& entry) {
      auto const* allocator =
        entry->space->template get_memory_resource_of<cucascade::memory::Tier::GPU>();
      return allocator != nullptr && allocator->is_stream_tracked(entry->stream_ref());
    });
  } catch (...) {
    return false;
  }
}

}  // namespace detail

}  // namespace sirius::op
