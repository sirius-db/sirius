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

// clang-format off
#include <helper/utils.hpp>
#include <op/aggregate/dense_count_join_impl.hpp>
#include <sirius/exception.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/filling.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/exec_policy.hpp>

#include <cub/block/block_reduce.cuh>

#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/iterator/counting_iterator.h>

#include <cuda/atomic>
#include <cuda/memory_resource>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>
// clang-format on

namespace sirius::op {

namespace {

constexpr int k_block_size      = 256;
constexpr uint64_t k_bigint_max = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
// Largest histogram, in bytes, that accumulate_impl privatizes into shared memory. 48 KiB is the
// default per-block dynamic-shared limit, so no cudaFuncSetAttribute opt-in is required.
constexpr std::size_t k_max_privatized_smem_bytes = 48 * 1024;
// Rows per slot at which the histogram is contended enough to be atomic-latency bound. Below it,
// accumulation is a scatter with no contention to hide, which changes both whether privatization
// pays for itself and how the grid should be sized.
constexpr int64_t k_contended_rows_per_slot = 8;
// Most L2-sized windows worth a pass over the keys each; a histogram needing more takes one pass.
// Every pass rereads the keys, so the gain shrinks with each one: over 1.48B rows into a 600 MB
// histogram on a GB300, 5 passes took 34.3 ms, 8 took 43.3 ms and 10 took 52.0 ms against 59.8 ms
// in one pass. A GPU with less HBM bandwidth per L2 byte breaks even sooner.
constexpr std::size_t k_max_accumulation_windows = 8;
// Distance between adjacent keys within which the second add lands on the 128-byte L2 line the
// first one brought in, or the next one, for either slot width.
constexpr uint64_t k_near_key_distance = 16;

// Attribute of the current device, cached per thread; 0 when the query fails.
template <cudaDeviceAttr Attr>
[[nodiscard]] int device_attribute()
{
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) { return 0; }
  thread_local int cached_device = -1;
  thread_local int cached_value  = 0;
  if (cached_device != device) {
    int value = 0;
    if (cudaDeviceGetAttribute(&value, Attr, device) != cudaSuccess) { return 0; }
    cached_value  = value;
    cached_device = device;
  }
  return cached_value;
}

// Dynamic shared memory a privatized histogram may occupy; 0 disables privatization.
[[nodiscard]] std::size_t smem_histogram_budget()
{
  return std::min(k_max_privatized_smem_bytes,
                  static_cast<std::size_t>(device_attribute<cudaDevAttrMaxSharedMemoryPerBlock>()));
}

// Every kernel here is grid-stride and so correct at any positive grid, but the two sizing policies
// below are not interchangeable: which one wins depends on what bounds the kernel. Both were
// measured on SF1000, and the gap either way is far larger than the launch overhead that usually
// motivates capping a grid.

/** @brief One block per k_block_size rows, uncapped.
 *
 * For a kernel bound by scattered-atomic latency rather than occupancy, blocks queued behind the
 * resident set are what hides that latency and smooths tail imbalance. accumulate_kernel measured
 * monotonically faster with more blocks: 60.2 ms uncapped against 65.8 ms at resident capacity,
 * accumulating 1.5B rows into a 150M-slot histogram.
 */
[[nodiscard]] unsigned full_grid_for(int64_t n)
{
  return static_cast<unsigned>(
    std::max<int64_t>(sirius::utils::ceil_div<int64_t>(n, k_block_size), 1));
}

/** @brief Capped at what the kernel can keep resident; falls back to @ref full_grid_for.
 *
 * For a kernel that pays a fixed per-block cost, extra blocks buy nothing and cost that price
 * again. accumulate_privatized_kernel zeroes and flushes `slots` shared slots per block, so an
 * uncapped grid reintroduces the very contention privatization removes: 266 us resident against
 * 1329 us uncapped over 150M rows into 25 slots. emit_kernel is bandwidth bound and prefers
 * resident sizing for the same reason, 615 us against 877 us over 150M output rows.
 */
template <typename KernelT>
[[nodiscard]] unsigned resident_grid_for(int64_t n,
                                         KernelT kernel,
                                         std::size_t dynamic_smem_bytes = 0)
{
  auto const blocks   = full_grid_for(n);
  auto const sm_count = device_attribute<cudaDevAttrMultiProcessorCount>();
  int blocks_per_sm   = 0;
  if (sm_count > 0 &&
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, kernel, k_block_size, dynamic_smem_bytes) == cudaSuccess &&
      blocks_per_sm > 0) {
    return static_cast<unsigned>(
      std::min<int64_t>(blocks, static_cast<int64_t>(sm_count) * blocks_per_sm));
  }
  return blocks;
}

// Invokes fn with an INT32 or INT64 tag; what names the column in the diagnostic message.
template <typename Fn>
  requires std::invocable<Fn, int32_t> && std::invocable<Fn, int64_t>
decltype(auto) dispatch_key_type(cudf::type_id id, std::string_view what, Fn&& fn)
{
  switch (id) {
    case cudf::type_id::INT32: return std::forward<Fn>(fn)(int32_t{});
    case cudf::type_id::INT64: return std::forward<Fn>(fn)(int64_t{});
    default:
      throw sirius::internal_exception(
        "dense_count_join: unsupported {} type {} (expected INT32/INT64)",
        what,
        static_cast<int32_t>(id));
  }
}

[[nodiscard]] cudf::size_type checked_output_rows(int64_t num_groups, bool append_null_group)
{
  auto const max   = static_cast<int64_t>(std::numeric_limits<cudf::size_type>::max());
  auto const extra = append_null_group ? int64_t{1} : int64_t{0};
  if (num_groups < 0 || num_groups > max - extra) {
    throw sirius::invalid_input_exception(
      "dense_count_join: output row count {} plus NULL-group row {} exceeds "
      "cudf::size_type max {}",
      num_groups,
      extra,
      max);
  }
  return static_cast<cudf::size_type>(num_groups + extra);
}

// The scope is explicit because cudf::detail::atomic_add leaves cuda::atomic_ref at its default
// thread_scope_system, which would emit system-scoped atomics on this file's hottest instruction.
//
// A device-scope add is an atomicAdd whose result is unused, which ptxas lowers to a
// fire-and-forget RED, but only without -rdc=true (sirius_whole_program_cuda_objects).
// cuda::atomic_ref::fetch_add stays an ATOM that waits on the old value either way. That costs
// nothing while every add misses to HBM, but once the adds hit in L2 it does: 50.3 ms against
// 36.8 ms over 1.48B rows into 120 MB windows of a 150M-slot histogram on a GB300.
template <cuda::thread_scope Scope, typename T>
  requires std::same_as<T, uint32_t> || std::same_as<T, uint64_t>
__device__ __forceinline__ void bin_add(T* slot, T delta)
{
  if constexpr (Scope == cuda::thread_scope_device) {
    using word = std::conditional_t<std::same_as<T, uint32_t>, unsigned int, unsigned long long>;
    atomicAdd(reinterpret_cast<word*>(slot), static_cast<word>(delta));
  } else {
    cuda::atomic_ref<T, Scope>{*slot}.fetch_add(delta, cuda::memory_order_relaxed);
  }
}

// Both strategies emit the same product and so share its overflow test; a zero right operand
// cannot overflow and must not divide.
__device__ __forceinline__ bool product_exceeds_bigint(uint64_t lhs, uint64_t rhs)
{
  return rhs != 0 && lhs > k_bigint_max / rhs;
}

// Per-row validity filter and domain offset, shared by both accumulate kernels.
template <typename KeyT>
__device__ __forceinline__ bool key_bin_offset(KeyT const* __restrict__ keys,
                                               cudf::bitmask_type const* __restrict__ key_mask,
                                               cudf::size_type key_mask_offset,
                                               cudf::bitmask_type const* __restrict__ value_mask,
                                               cudf::size_type value_mask_offset,
                                               int64_t i,
                                               int64_t min_key,
                                               int64_t slots,
                                               bool bounds_check,
                                               uint64_t& offset)
{
  if (key_mask != nullptr &&
      !cudf::bit_is_set(key_mask, key_mask_offset + static_cast<cudf::size_type>(i))) {
    return false;
  }
  if (value_mask != nullptr &&
      !cudf::bit_is_set(value_mask, value_mask_offset + static_cast<cudf::size_type>(i))) {
    return false;
  }
  // Unsigned subtraction avoids signed overflow; offset < slots exactly for in-domain keys.
  offset = static_cast<uint64_t>(static_cast<int64_t>(keys[i])) - static_cast<uint64_t>(min_key);
  return !bounds_check || offset < static_cast<uint64_t>(slots);
}

/** @brief The histogram slots one accumulation pass may touch; the default admits every slot. */
struct slot_window {
  uint64_t lo    = 0;
  uint64_t slots = std::numeric_limits<uint64_t>::max();

  [[nodiscard]] bool whole() const noexcept
  {
    return slots == std::numeric_limits<uint64_t>::max();
  }
};

template <typename KeyT, typename CountT>
__global__ void accumulate_kernel(KeyT const* __restrict__ keys,
                                  cudf::bitmask_type const* __restrict__ key_mask,
                                  cudf::size_type key_mask_offset,
                                  cudf::bitmask_type const* __restrict__ value_mask,
                                  cudf::size_type value_mask_offset,
                                  int64_t n,
                                  int64_t min_key,
                                  int64_t slots,
                                  bool bounds_check,
                                  slot_window window,
                                  CountT* __restrict__ bins)
{
  auto const stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    uint64_t offset = 0;
    if (key_bin_offset(keys,
                       key_mask,
                       key_mask_offset,
                       value_mask,
                       value_mask_offset,
                       i,
                       min_key,
                       slots,
                       bounds_check,
                       offset) &&
        offset - window.lo < window.slots) {
      bin_add<cuda::thread_scope_device>(&bins[offset], CountT{1});
    }
  }
}

// accumulate_kernel with a per-block histogram, flushed to `bins` once at the end, so that a small
// domain does not serialize every row on a handful of global addresses. Shared slots are uint32 for
// both CountT widths: a per-block partial is bounded by the block's share of the rows, itself
// bounded by cudf::size_type max. The launch gate guarantees `slots * sizeof(uint32_t)` dynamic
// shared bytes are available and that `slots` fits int32_t.
template <typename KeyT, typename CountT>
__global__ void accumulate_privatized_kernel(KeyT const* __restrict__ keys,
                                             cudf::bitmask_type const* __restrict__ key_mask,
                                             cudf::size_type key_mask_offset,
                                             cudf::bitmask_type const* __restrict__ value_mask,
                                             cudf::size_type value_mask_offset,
                                             int64_t n,
                                             int64_t min_key,
                                             int32_t slots,
                                             bool bounds_check,
                                             CountT* __restrict__ bins)
{
  // A typed extern __shared__ array would collide across this kernel's CountT instantiations.
  extern __shared__ __align__(alignof(uint32_t)) unsigned char smem_raw[];
  auto* const block_bins = reinterpret_cast<uint32_t*>(smem_raw);

  auto const slot_stride = static_cast<int32_t>(blockDim.x);
  for (int32_t j = static_cast<int32_t>(threadIdx.x); j < slots; j += slot_stride) {
    block_bins[j] = 0;
  }
  __syncthreads();

  auto const stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    uint64_t offset = 0;
    if (key_bin_offset(keys,
                       key_mask,
                       key_mask_offset,
                       value_mask,
                       value_mask_offset,
                       i,
                       min_key,
                       slots,
                       bounds_check,
                       offset)) {
      bin_add<cuda::thread_scope_block>(&block_bins[offset], uint32_t{1});
    }
  }
  __syncthreads();

  for (int32_t j = static_cast<int32_t>(threadIdx.x); j < slots; j += slot_stride) {
    auto const partial = block_bins[j];
    if (partial != 0) {
      bin_add<cuda::thread_scope_device>(&bins[j], static_cast<CountT>(partial));
    }
  }
}

template <typename CountT>
struct presence_positive {
  CountT const* presence;
  __device__ bool operator()(int64_t k) const { return presence[k] != CountT{0}; }
};

// A null @p selected is the identity permutation: group i is slot i, so no gather map has to be
// materialized and the presence/counts reads stream instead of gathering.
template <typename KeyT, typename CountT>
__global__ void emit_kernel(int64_t const* __restrict__ selected,
                            int64_t num_selected,
                            CountT const* __restrict__ presence,
                            CountT const* __restrict__ counts,
                            int64_t min_key,
                            int64_t unmatched_fill,
                            KeyT* __restrict__ out_keys,
                            int64_t* __restrict__ out_values,
                            int32_t* __restrict__ overflow_flag)
{
  auto const stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_selected;
       i += stride) {
    auto const k = selected != nullptr ? selected[i] : i;
    auto const p = static_cast<uint64_t>(presence[k]);
    auto matched = static_cast<uint64_t>(counts[k]);
    if (matched == 0) { matched = static_cast<uint64_t>(unmatched_fill); }
    out_keys[i] = static_cast<KeyT>(min_key + k);
    // An overflowing product wraps in uint64_t, which is defined and discarded: the host throws.
    out_values[i] = static_cast<int64_t>(p * matched);
    if (overflow_flag != nullptr && product_exceeds_bigint(p, matched)) {
      cuda::atomic_ref<int32_t, cuda::thread_scope_device>{*overflow_flag}.store(
        1, cuda::memory_order_relaxed);
    }
  }
}

__global__ void validate_product_kernel(int64_t const* __restrict__ lhs,
                                        int64_t const* __restrict__ rhs,
                                        int64_t n,
                                        int32_t* __restrict__ status)
{
  auto const stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    // Both operands are COUNT results, so nonnegative; a negative would widen to a huge unsigned
    // value and trip the check anyway.
    auto const left_u  = static_cast<uint64_t>(lhs[i]);
    auto const right_u = static_cast<uint64_t>(rhs[i]);
    if (product_exceeds_bigint(left_u, right_u)) {
      cuda::atomic_ref<int32_t, cuda::thread_scope_device>{*status}.store(
        1, cuda::memory_order_relaxed);
    }
  }
}

template <typename CountT>
void accumulate_impl(cudf::column_view const& keys,
                     std::optional<cudf::column_view> const& count_argument,
                     dense_count_layout const& layout,
                     bool bounds_check,
                     slot_window window,
                     CountT* bins,
                     ::cuda::stream_ref stream)
{
  auto const n = static_cast<int64_t>(keys.size());
  if (n == 0) { return; }

  cudf::bitmask_type const* key_mask = keys.null_count() > 0 ? keys.null_mask() : nullptr;
  cudf::bitmask_type const* val_mask = nullptr;
  cudf::size_type val_mask_offset    = 0;
  if (count_argument && count_argument->null_count() > 0) {
    val_mask        = count_argument->null_mask();
    val_mask_offset = count_argument->offset();
  }

  auto const min_key = layout.min_key();
  auto const slots   = static_cast<int64_t>(layout.slots());
  // Rows per slot is what makes the histogram contended, and both decisions below turn on it.
  auto const contended = n >= k_contended_rows_per_slot * slots;
  // Privatize whenever the domain fits in shared memory, except when the batch is too short for
  // the zeroing and flush passes to pay for the contention they remove.
  auto const budget_slots = static_cast<int64_t>(smem_histogram_budget() / sizeof(uint32_t));
  auto const privatize    = window.whole() && slots <= budget_slots && contended;
  auto const smem_bytes =
    privatize ? static_cast<std::size_t>(slots) * sizeof(uint32_t) : std::size_t{0};

  auto launch = [&](auto key_tag) {
    using KeyT = decltype(key_tag);
    if (privatize) {
      auto const grid =
        resident_grid_for(n, accumulate_privatized_kernel<KeyT, CountT>, smem_bytes);
      accumulate_privatized_kernel<KeyT, CountT>
        <<<grid, k_block_size, smem_bytes, stream.get()>>>(keys.template data<KeyT>(),
                                                           key_mask,
                                                           keys.offset(),
                                                           val_mask,
                                                           val_mask_offset,
                                                           n,
                                                           min_key,
                                                           static_cast<int32_t>(slots),
                                                           bounds_check,
                                                           bins);
      return;
    }
    // Only a contended histogram is atomic-latency bound. One row per slot is a pure scatter, and
    // there the queued blocks are overhead: 807 us uncapped against 420 us resident over 150M rows
    // into 150M slots. A windowed pass is only taken for a contended histogram, whatever this
    // batch's share of its rows.
    auto const grid = contended || !window.whole()
                        ? full_grid_for(n)
                        : resident_grid_for(n, accumulate_kernel<KeyT, CountT>);
    accumulate_kernel<KeyT, CountT>
      <<<grid, k_block_size, 0, stream.get()>>>(keys.template data<KeyT>(),
                                                key_mask,
                                                keys.offset(),
                                                val_mask,
                                                val_mask_offset,
                                                n,
                                                min_key,
                                                slots,
                                                bounds_check,
                                                window,
                                                bins);
  };
  dispatch_key_type(keys.type().id(), "key column", launch);
  CUDF_CUDA_TRY(cudaGetLastError());
}

/// Where a batch's contributing rows lie, as histogram slots, and how ordered they are; see
/// key_locality_kernel.
struct key_locality {
  unsigned long long lo;
  unsigned long long hi;
  /// Rows with a non-NULL key and COUNT argument whose key lies in the domain.
  unsigned long long rows;
  /// Pairs of consecutive contributing rows the kernel compared.
  unsigned long long pairs;
  /// Of those, the pairs at most k_near_key_distance slots apart.
  unsigned long long near_pairs;
};

/** @brief Fold one batch's contributing rows into @p out, which starts at the identity.
 *
 * Each thread compares a contributing row with the previous contributing row of its run, so NULLs
 * and out-of-domain keys between two keys do not hide their order. When most compared pairs are
 * near, one pass over the whole histogram already hits in L2.
 */
template <typename KeyT>
__global__ void key_locality_kernel(KeyT const* __restrict__ keys,
                                    cudf::bitmask_type const* __restrict__ key_mask,
                                    cudf::size_type key_mask_offset,
                                    cudf::bitmask_type const* __restrict__ value_mask,
                                    cudf::size_type value_mask_offset,
                                    int64_t n,
                                    int64_t min_key,
                                    int64_t slots,
                                    bool bounds_check,
                                    key_locality* __restrict__ out)
{
  unsigned long long lo    = std::numeric_limits<unsigned long long>::max();
  unsigned long long hi    = 0;
  unsigned long long rows  = 0;
  unsigned long long pairs = 0;
  unsigned long long near  = 0;
  // A run of consecutive rows per thread keeps more loads in flight than a single row does.
  constexpr int64_t run = 8;
  auto const stride     = static_cast<int64_t>(gridDim.x) * blockDim.x * run;
  for (int64_t first = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * run;
       first < n;
       first += stride) {
    bool has_previous = false;
    uint64_t previous = 0;
#pragma unroll
    for (int64_t i = first; i < first + run; ++i) {
      uint64_t offset = 0;
      if (i >= n || !key_bin_offset(keys,
                                    key_mask,
                                    key_mask_offset,
                                    value_mask,
                                    value_mask_offset,
                                    i,
                                    min_key,
                                    slots,
                                    bounds_check,
                                    offset)) {
        continue;
      }
      lo = min(lo, static_cast<unsigned long long>(offset));
      hi = max(hi, static_cast<unsigned long long>(offset));
      ++rows;
      if (has_previous) {
        ++pairs;
        auto const distance = offset >= previous ? offset - previous : previous - offset;
        if (distance <= k_near_key_distance) { ++near; }
      }
      previous     = offset;
      has_previous = true;
    }
  }
  using reduce = cub::BlockReduce<unsigned long long, k_block_size>;
  __shared__ typename reduce::TempStorage temp;
  auto const block_lo =
    reduce(temp).Reduce(lo, [](unsigned long long a, unsigned long long b) { return min(a, b); });
  __syncthreads();
  auto const block_hi =
    reduce(temp).Reduce(hi, [](unsigned long long a, unsigned long long b) { return max(a, b); });
  __syncthreads();
  auto const block_rows = reduce(temp).Sum(rows);
  __syncthreads();
  auto const block_pairs = reduce(temp).Sum(pairs);
  __syncthreads();
  auto const block_near = reduce(temp).Sum(near);
  if (threadIdx.x == 0 && block_rows != 0) {
    atomicMin(&out->lo, block_lo);
    atomicMax(&out->hi, block_hi);
    atomicAdd(&out->rows, block_rows);
    atomicAdd(&out->pairs, block_pairs);
    atomicAdd(&out->near_pairs, block_near);
  }
}

/// The key_locality of each of @p batches, in @p layout's slots. Synchronizes @p stream.
template <typename ArgumentFn>
[[nodiscard]] std::vector<key_locality> batch_locality(std::vector<cudf::column_view> const& keys,
                                                       ArgumentFn const& argument,
                                                       std::vector<std::size_t> const& batches,
                                                       dense_count_layout const& layout,
                                                       bool bounds_check,
                                                       ::cuda::stream_ref stream,
                                                       ::cuda::mr::device_resource_ref mr)
{
  std::vector<key_locality> host(
    batches.size(), key_locality{std::numeric_limits<unsigned long long>::max(), 0, 0, 0, 0});
  rmm::device_uvector<key_locality> device(host.size(), stream, mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(device.data(),
                                host.data(),
                                host.size() * sizeof(key_locality),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  for (std::size_t k = 0; k < batches.size(); ++k) {
    auto const& col      = keys[batches[k]];
    auto const& arg      = argument(batches[k]);
    auto const* val_mask = arg && arg->null_count() > 0 ? arg->null_mask() : nullptr;
    auto launch          = [&](auto key_tag) {
      using KeyT       = decltype(key_tag);
      auto const n     = static_cast<int64_t>(col.size());
      auto const grid  = resident_grid_for(n, key_locality_kernel<KeyT>);
      auto const* mask = col.null_count() > 0 ? col.null_mask() : nullptr;
      key_locality_kernel<KeyT>
        <<<grid, k_block_size, 0, stream.get()>>>(col.template data<KeyT>(),
                                                  mask,
                                                  col.offset(),
                                                  val_mask,
                                                  val_mask != nullptr ? arg->offset() : 0,
                                                  n,
                                                  layout.min_key(),
                                                  static_cast<int64_t>(layout.slots()),
                                                  bounds_check,
                                                  device.data() + k);
    };
    dispatch_key_type(col.type().id(), "key column", launch);
    CUDF_CUDA_TRY(cudaGetLastError());
  }
  CUDF_CUDA_TRY(cudaMemcpyAsync(host.data(),
                                device.data(),
                                host.size() * sizeof(key_locality),
                                cudaMemcpyDeviceToHost,
                                stream.get()));
  stream.sync();
  return host;
}

/// L2-sized windows accumulating @p rows contributing rows into @p layout's histogram takes; 1
/// when the histogram fits a window, is not contended, or would need more than the cap.
[[nodiscard]] std::size_t window_count(dense_count_layout const& layout,
                                       std::size_t window_bytes,
                                       int64_t rows) noexcept
{
  auto const slots        = layout.slots();
  auto const window_slots = window_bytes / layout.slot_bytes();
  auto const contended    = rows >= k_contended_rows_per_slot * static_cast<int64_t>(slots);
  if (!contended || window_slots == 0 || slots <= window_slots) { return 1; }
  auto const windows = sirius::utils::ceil_div<std::size_t>(slots, window_slots);
  return windows <= k_max_accumulation_windows ? windows : 1;
}

/** @brief Accumulate every batch of one side, one pass per L2-sized window where that pays.
 *
 * A histogram larger than L2 spends its atomics on HBM round trips. Restricting each pass to a
 * window of slots that fits in L2 lets the atomics hit in L2 at the cost of rereading the keys
 * once per pass, which wins only when each slot sees many rows. The window loop must enclose the
 * batch loop: a 125M-row batch puts under one row on each slot of a 150M-slot histogram, so a
 * window warmed by one batch is evicted before it is reused. TPC-H Q13 at SF1000 accumulates
 * 1.48B rows into 150M uint32 slots: on a GB300 (121 MB L2) its five windowed passes took 36.7 ms
 * against 63.5 ms in one pass.
 *
 * Only rows with a non-NULL key and COUNT argument whose key lies in the domain count towards
 * contention, and a batch with none is skipped. The null counts bound those rows; when the bound
 * admits windows, one scan per batch counts them exactly, and contention is rechecked. Windows
 * only pay for scattered keys: a batch whose keys already hit in L2 in one pass, because they span
 * no more than a window or mostly sit next to a near key (sorted or clustered input), takes one
 * pass, and any other batch only takes the windows its keys reach.
 * On an RTX PRO 6000, windowing every batch made sorted keys 9 -> 47 ms and batches of disjoint
 * key ranges 4.9 -> 43 ms.
 *
 * @return The launches made, in order.
 */
template <typename CountT>
std::vector<dense_count_launch> accumulate_batches(
  std::vector<cudf::column_view> const& keys,
  std::vector<std::optional<cudf::column_view>> const& count_arguments,
  dense_count_layout const& layout,
  std::size_t window_bytes,
  bool bounds_check,
  CountT* bins,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr)
{
  if (!count_arguments.empty() && count_arguments.size() != keys.size()) {
    throw sirius::internal_exception(
      "dense_count_join: {} COUNT argument batches for {} key batches",
      count_arguments.size(),
      keys.size());
  }
  auto argument = [&](std::size_t batch) {
    return count_arguments.empty() ? std::nullopt : count_arguments[batch];
  };

  std::vector<std::size_t> batches;
  int64_t rows = 0;
  for (std::size_t i = 0; i < keys.size(); ++i) {
    auto nulls = keys[i].null_count();
    if (auto const& arg = argument(i)) {
      if (arg->size() != keys[i].size()) {
        throw sirius::internal_exception(
          "dense_count_join: COUNT argument has {} rows but its key column has {}",
          arg->size(),
          keys[i].size());
      }
      nulls = std::max(nulls, arg->null_count());
    }
    auto const contributing = static_cast<int64_t>(keys[i].size() - nulls);
    if (contributing == 0) { continue; }
    batches.push_back(i);
    rows += contributing;
  }

  std::vector<dense_count_launch> launches;
  auto windows = window_count(layout, window_bytes, rows);
  std::vector<key_locality> locality;
  if (windows != 1) {
    locality = batch_locality(keys, argument, batches, layout, bounds_check, stream, mr);
    // The null counts only bound the contributing rows: the masks may not overlap, and keys may
    // lie outside the domain.
    int64_t contributing = 0;
    for (auto const& l : locality) {
      contributing += static_cast<int64_t>(l.rows);
    }
    windows = window_count(layout, window_bytes, contributing);
  }
  if (windows == 1) {
    for (std::size_t k = 0; k < batches.size(); ++k) {
      if (locality.empty() || locality[k].rows != 0) { launches.push_back({batches[k]}); }
    }
  } else {
    auto const window_slots =
      static_cast<int64_t>(sirius::utils::ceil_div<std::size_t>(layout.slots(), windows));
    struct reach {
      std::size_t batch;
      int64_t first_window;
      int64_t last_window;
    };
    std::vector<reach> windowed;
    for (std::size_t k = 0; k < batches.size(); ++k) {
      auto const& l = locality[k];
      if (l.rows == 0) { continue; }
      auto const span = static_cast<int64_t>(l.hi - l.lo) + 1;
      // Too few compared pairs to judge the order, as when most rows are NULL, is taken as
      // ordered: an extra pass over such a batch costs more than a scattered pass does.
      auto const ordered = 4 * l.pairs < l.rows || 2 * l.near_pairs >= l.pairs;
      if (span <= window_slots || ordered) {
        launches.push_back({batches[k]});
      } else {
        windowed.push_back({batches[k],
                            static_cast<int64_t>(l.lo) / window_slots,
                            static_cast<int64_t>(l.hi) / window_slots});
      }
    }
    for (int64_t w = 0; w < static_cast<int64_t>(windows); ++w) {
      for (auto const& r : windowed) {
        if (r.first_window <= w && w <= r.last_window) {
          launches.push_back({r.batch,
                              static_cast<uint64_t>(w * window_slots),
                              static_cast<uint64_t>(window_slots)});
        }
      }
    }
  }

  for (auto const& launch : launches) {
    accumulate_impl(keys[launch.batch],
                    argument(launch.batch),
                    layout,
                    bounds_check,
                    slot_window{launch.window_lo, launch.window_slots},
                    bins,
                    stream);
  }
  return launches;
}

void write_null_group_row(cudf::column& key_col,
                          cudf::column& value_col,
                          cudf::size_type row_idx,
                          dense_count_semantics semantics,
                          int64_t null_group_rows,
                          ::cuda::stream_ref stream,
                          ::cuda::mr::device_resource_ref mr)
{
  auto key_view        = key_col.mutable_view();
  auto value_view      = value_col.mutable_view();
  auto const key_bytes = cudf::size_of(key_view.type());
  // Zero the key payload so the bytes beneath the NULL are deterministic; head<std::byte>() does
  // not participate in overload resolution, so offset the untyped overload instead.
  CUDF_CUDA_TRY(cudaMemsetAsync(static_cast<std::byte*>(key_view.head()) +
                                  static_cast<std::size_t>(key_view.offset() + row_idx) * key_bytes,
                                0,
                                key_bytes,
                                stream.get()));
  cudf::numeric_scalar<int64_t> const fill_value{
    semantics.null_group_value(null_group_rows), true, stream, mr};
  cudf::fill_in_place(value_view, row_idx, row_idx + 1, fill_value, stream);

  auto mask = cudf::create_null_mask(key_col.size(), cudf::mask_state::ALL_VALID, stream, mr);
  cudf::set_null_mask(
    reinterpret_cast<cudf::bitmask_type*>(mask.data()), row_idx, row_idx + 1, false, stream);
  key_col.set_null_mask(std::move(mask), 1);
}

// Fills output rows [0, group_rows) of a freshly allocated `[key, BIGINT count]` pair.
template <typename Fn>
concept group_row_writer =
  std::invocable<Fn, cudf::mutable_column_view&, cudf::mutable_column_view&, cudf::size_type>;

// Sole owner of the `[key, BIGINT count]` output tail: the NULL-group row contract, the output size
// check, both column factories, the optional NULL-group row and the table assembly. fill_groups
// runs only when there is at least one group row.
template <group_row_writer Fn>
[[nodiscard]] std::unique_ptr<cudf::table> build_output_table(cudf::data_type key_type,
                                                              int64_t num_groups,
                                                              dense_count_semantics semantics,
                                                              int64_t null_group_rows,
                                                              ::cuda::stream_ref stream,
                                                              ::cuda::mr::device_resource_ref mr,
                                                              Fn&& fill_groups)
{
  if (null_group_rows < 0) {
    throw sirius::internal_exception("dense_count_join: negative NULL-group row count");
  }
  auto const append_null_group = null_group_rows > 0;
  auto const total_rows        = checked_output_rows(num_groups, append_null_group);
  auto const group_rows = static_cast<cudf::size_type>(total_rows - (append_null_group ? 1 : 0));

  auto key_col =
    cudf::make_fixed_width_column(key_type, total_rows, cudf::mask_state::UNALLOCATED, stream, mr);
  auto value_col = cudf::make_fixed_width_column(
    cudf::data_type{cudf::type_id::INT64}, total_rows, cudf::mask_state::UNALLOCATED, stream, mr);

  if (group_rows > 0) {
    auto key_view   = key_col->mutable_view();
    auto value_view = value_col->mutable_view();
    std::forward<Fn>(fill_groups)(key_view, value_view, group_rows);
  }
  if (append_null_group) {
    write_null_group_row(*key_col, *value_col, group_rows, semantics, null_group_rows, stream, mr);
  }

  // Assembled locally rather than with sirius::make_table: its header transitively includes DuckDB
  // headers, which do not compile under nvcc.
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(std::move(key_col));
  columns.push_back(std::move(value_col));
  return std::make_unique<cudf::table>(std::move(columns));
}

template <typename CountT>
std::unique_ptr<cudf::table> emit_impl(CountT const* presence,
                                       CountT const* counts,
                                       dense_count_layout const& layout,
                                       cudf::data_type key_type,
                                       dense_count_semantics semantics,
                                       int64_t null_group_rows,
                                       dense_count_bounds bounds,
                                       ::cuda::stream_ref stream,
                                       ::cuda::mr::device_resource_ref mr)
{
  auto const slots = static_cast<int64_t>(layout.slots());
  // Use this memory space's resource for Thrust/CUB temporaries so reservations account for them.
  auto const policy = rmm::exec_policy(stream, mr);
  auto const begin  = thrust::make_counting_iterator<int64_t>(0);
  auto const end    = thrust::make_counting_iterator<int64_t>(slots);

  auto const num_groups = thrust::count_if(policy, begin, end, presence_positive<CountT>{presence});
  std::optional<rmm::device_uvector<int64_t>> selected;
  // A fully occupied domain is the identity permutation, which emit_kernel walks without a gather
  // map. Otherwise the map is sized from the exact group count, never from the domain or the row
  // count: a duplicate-heavy preserved side occupies far fewer slots than either.
  if (num_groups != slots) {
    auto const selected_rows = checked_output_rows(num_groups, /*append_null_group=*/false);
    selected.emplace(static_cast<std::size_t>(selected_rows), stream, mr);
    thrust::copy_if(policy, begin, end, selected->begin(), presence_positive<CountT>{presence});
  }

  auto fill_groups = [&](cudf::mutable_column_view& key_view,
                         cudf::mutable_column_view& value_view,
                         cudf::size_type group_rows) {
    std::optional<cudf::numeric_scalar<int32_t>> overflow_flag;
    if (bounds.may_exceed_bigint()) { overflow_flag.emplace(0, true, stream, mr); }

    auto launch = [&](auto key_tag) {
      using KeyT      = decltype(key_tag);
      auto const grid = resident_grid_for(group_rows, emit_kernel<KeyT, CountT>);
      emit_kernel<KeyT, CountT>
        <<<grid, k_block_size, 0, stream.get()>>>(selected ? selected->data() : nullptr,
                                                  group_rows,
                                                  presence,
                                                  counts,
                                                  layout.min_key(),
                                                  semantics.unmatched_fill,
                                                  key_view.template data<KeyT>(),
                                                  value_view.template data<int64_t>(),
                                                  overflow_flag ? overflow_flag->data() : nullptr);
    };
    dispatch_key_type(key_type.id(), "output key", launch);
    CUDF_CUDA_TRY(cudaGetLastError());
    // The scalar read synchronizes only on the rare path whose coarse host bound was inconclusive.
    if (overflow_flag && overflow_flag->value(stream) != 0) {
      throw sirius::invalid_input_exception("dense_count_join: COUNT result exceeds BIGINT max {}",
                                            k_bigint_max);
    }
  };

  return build_output_table(
    key_type, num_groups, semantics, null_group_rows, stream, mr, fill_groups);
}

}  // namespace

std::optional<dense_count_layout> dense_count_layout::plan(int64_t min_key,
                                                           int64_t max_key,
                                                           int64_t preserved_rows,
                                                           int64_t counted_rows) noexcept
{
  if (max_key < min_key) { return std::nullopt; }
  // A zero unsigned range denotes the full 64-bit domain, which no histogram can represent.
  auto const range_u = static_cast<uint64_t>(max_key) - static_cast<uint64_t>(min_key) + 1;
  auto const slot_bytes =
    (std::cmp_greater_equal(preserved_rows, std::numeric_limits<uint32_t>::max()) ||
     std::cmp_greater_equal(counted_rows, std::numeric_limits<uint32_t>::max()))
      ? sizeof(uint64_t)
      : sizeof(uint32_t);
  constexpr auto size_max = std::numeric_limits<std::size_t>::max();
  if (range_u == 0 || range_u > size_max / (2 * slot_bytes) ||
      range_u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    return std::nullopt;
  }
  return dense_count_layout{min_key, static_cast<std::size_t>(range_u), slot_bytes};
}

std::optional<std::pair<int64_t, int64_t>> dense_count_global_minmax(
  std::vector<cudf::column_view> const& keys,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr)
{
  using scalar_pair = std::pair<std::unique_ptr<cudf::scalar>, std::unique_ptr<cudf::scalar>>;
  std::vector<scalar_pair> batch_extrema;
  batch_extrema.reserve(keys.size());

  for (auto const& column : keys) {
    if (column.size() == 0 || column.size() == column.null_count()) { continue; }
    batch_extrema.push_back(cudf::minmax(column, stream, mr));
  }

  if (batch_extrema.empty()) { return std::nullopt; }

  // Every reduction is enqueued before the first scalar read, so only that read blocks.
  auto low  = std::numeric_limits<int64_t>::max();
  auto high = std::numeric_limits<int64_t>::min();
  for (auto const& extrema : batch_extrema) {
    auto fold = [&](auto key_tag) {
      using KeyT            = decltype(key_tag);
      auto const& batch_min = static_cast<cudf::numeric_scalar<KeyT> const&>(*extrema.first);
      auto const& batch_max = static_cast<cudf::numeric_scalar<KeyT> const&>(*extrema.second);
      low                   = std::min(low, static_cast<int64_t>(batch_min.value(stream)));
      high                  = std::max(high, static_cast<int64_t>(batch_max.value(stream)));
    };
    dispatch_key_type(extrema.first->type().id(), "minmax key", fold);
  }
  return std::pair{low, high};
}

template <typename CountT>
auto dense_count_state::make_bins(std::size_t slots,
                                  ::cuda::stream_ref stream,
                                  ::cuda::mr::device_resource_ref mr) -> histograms<CountT>
{
  // plan() proved 2 * slots * sizeof(CountT) fits size_t.
  histograms<CountT> result{rmm::device_uvector<CountT>(2 * slots, stream, mr)};
  CUDF_CUDA_TRY(cudaMemsetAsync(result.bins.data(), 0, 2 * slots * sizeof(CountT), stream.get()));
  return result;
}

dense_count_state::dense_count_state(dense_count_layout const& layout,
                                     ::cuda::stream_ref stream,
                                     ::cuda::mr::device_resource_ref mr,
                                     std::optional<std::size_t> window_bytes)
  : _layout(layout),
    _bins(layout.slot_bytes() == sizeof(uint64_t)
            ? bins_variant{make_bins<uint64_t>(layout.slots(), stream, mr)}
            : bins_variant{make_bins<uint32_t>(layout.slots(), stream, mr)}),
    _window_bytes(
      window_bytes.value_or(static_cast<std::size_t>(device_attribute<cudaDevAttrL2CacheSize>()))),
    _mr(mr)
{
}

std::vector<dense_count_launch> dense_count_state::accumulate_preserved(
  std::vector<cudf::column_view> const& keys, ::cuda::stream_ref stream)
{
  return std::visit(
    [&](auto& bins) {
      // No bounds check: the histogram is sized from these columns' global min/max.
      return accumulate_batches(keys,
                                {},
                                _layout,
                                _window_bytes,
                                /*bounds_check=*/false,
                                bins.presence(),
                                stream,
                                _mr);
    },
    _bins);
}

std::vector<dense_count_launch> dense_count_state::accumulate_counted(
  std::vector<cudf::column_view> const& keys,
  std::vector<std::optional<cudf::column_view>> const& count_arguments,
  ::cuda::stream_ref stream)
{
  return std::visit(
    [&](auto& bins) {
      return accumulate_batches(keys,
                                count_arguments,
                                _layout,
                                _window_bytes,
                                /*bounds_check=*/true,
                                bins.counts(),
                                stream,
                                _mr);
    },
    _bins);
}

std::unique_ptr<cudf::table> dense_count_state::emit(cudf::data_type key_type,
                                                     dense_count_semantics semantics,
                                                     int64_t null_group_rows,
                                                     dense_count_bounds bounds,
                                                     ::cuda::stream_ref stream,
                                                     ::cuda::mr::device_resource_ref mr) const
{
  return std::visit(
    [&](auto const& bins) {
      return emit_impl(bins.presence(),
                       bins.counts(),
                       _layout,
                       key_type,
                       semantics,
                       null_group_rows,
                       bounds,
                       stream,
                       mr);
    },
    _bins);
}

void throw_if_count_product_overflows(cudf::column_view const& lhs,
                                      cudf::column_view const& rhs,
                                      ::cuda::stream_ref stream,
                                      ::cuda::mr::device_resource_ref mr)
{
  if (lhs.type().id() != cudf::type_id::INT64 || rhs.type().id() != cudf::type_id::INT64) {
    throw sirius::internal_exception(
      "dense_count_join: overflow validation requires two INT64 columns, got {} and {}",
      static_cast<int32_t>(lhs.type().id()),
      static_cast<int32_t>(rhs.type().id()));
  }
  if (lhs.size() != rhs.size()) {
    throw sirius::internal_exception(
      "dense_count_join: overflow validation column sizes differ ({} versus {})",
      lhs.size(),
      rhs.size());
  }
  if (lhs.size() == 0) { return; }

  cudf::numeric_scalar<int32_t> status(0, true, stream, mr);
  validate_product_kernel<<<resident_grid_for(lhs.size(), validate_product_kernel),
                            k_block_size,
                            0,
                            stream.get()>>>(
    lhs.data<int64_t>(), rhs.data<int64_t>(), static_cast<int64_t>(lhs.size()), status.data());
  CUDF_CUDA_TRY(cudaGetLastError());

  // This rare-path validation synchronizes only when the host bound cannot prove safety.
  if (status.value(stream) != 0) {
    throw sirius::invalid_input_exception("dense_count_join: COUNT result exceeds BIGINT max {}",
                                          k_bigint_max);
  }
}

std::unique_ptr<cudf::table> make_null_group_table(cudf::data_type key_type,
                                                   dense_count_semantics semantics,
                                                   int64_t null_group_rows,
                                                   ::cuda::stream_ref stream,
                                                   ::cuda::mr::device_resource_ref mr)
{
  return build_output_table(
    key_type,
    /*num_groups=*/0,
    semantics,
    null_group_rows,
    stream,
    mr,
    [](cudf::mutable_column_view&, cudf::mutable_column_view&, cudf::size_type) {});
}

}  // namespace sirius::op
