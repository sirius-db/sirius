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

#include "compression_converters.hpp"

#include "compressed_disk_representation.hpp"
#include "compressed_representation.hpp"
#include "compressed_scan.hpp"
#include "cuda/device_health.hpp"
#include "cuda/device_scatter_copy.hpp"
#include "device_compressed_blob.hpp"
#include "exec/thread_pool.hpp"
#include "spill_compression.hpp"
#include "spill_io.hpp"
#include "telemetry/nvtx.hpp"

#include <cudf/column/column.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <cuda_runtime.h>

#include <api/compressed_table_io.hpp>
#include <api/simpatico_codegen.hpp>
#include <codegen/util/stream_pool.hpp>
#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/data/representation_converter.hpp>
#include <cucascade/error.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>
#include <log/logging.hpp>
#include <memory/device_transfer.hpp>
#include <memory/sirius_memory_reservation_manager.hpp>
#include <op/scan/decoded_batch_representation.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <latch>
#include <map>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace sirius {

namespace {

std::atomic<std::uint64_t> g_chunks_decoded_on_another_gpu{0};
std::atomic<bool> g_restore_on_workers{true};

// Returned batches may outlive the thread that owns the private decode streams.
std::unique_ptr<cudf::column> rebind_column_stream(std::unique_ptr<cudf::column> col,
                                                   ::cuda::stream_ref s)
{
  if (!col) { return col; }
  const auto type = col->type();
  const auto size = col->size();
  const auto nc   = col->null_count();
  auto contents   = col->release();
  if (contents.data) { contents.data->set_stream(s); }
  auto null_mask = contents.null_mask ? std::move(*contents.null_mask)
                                      : cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED);
  null_mask.set_stream(s);
  std::vector<std::unique_ptr<cudf::column>> children;
  children.reserve(contents.children.size());
  for (auto& ch : contents.children) {
    children.push_back(rebind_column_stream(std::move(ch), s));
  }
  return std::make_unique<cudf::column>(
    type, size, std::move(*contents.data), std::move(null_mask), nc, std::move(children));
}

const cucascade::memory::memory_space& gpu_decode_space(
  const cucascade::memory::memory_space* space, char const* conversion, ::cuda::stream_ref stream)
{
  if (space == nullptr || space->get_tier() != cucascade::memory::Tier::GPU) {
    throw std::invalid_argument(std::string{"[compression_converters] "} + conversion +
                                " needs a GPU target memory space");
  }
  int stream_device = -1;
  CUCASCADE_CUDA_TRY(cudaStreamGetDevice(stream.get(), &stream_device));
  if (stream_device != space->get_device_id()) {
    CUCASCADE_FAIL("decompression stream belongs to a different GPU than the target space");
  }
  return *space;
}

// Caller-stream decoding is safe under either tracking scope when a space is unregistered.
cucascade::memory::reservation_aware_resource_adaptor::AllocationTrackingScope
decode_tracking_scope(const cucascade::memory::memory_space& space)
{
  return memory::sirius_memory_reservation_manager::gpu_allocation_tracking_scope(space).value_or(
    cucascade::memory::reservation_aware_resource_adaptor::AllocationTrackingScope::PER_STREAM);
}

// Wrap a decode's table as a GPU representation, re-pointing its buffers onto
// `stream` so pipeline teardown is ordered. What the decode did is a value on the
// representation when there is anything to report; the plain type is used
// otherwise, so an unfiltered decode is byte-identical to what it always was.
std::unique_ptr<cucascade::idata_representation> to_gpu_representation(
  decompress_result decoded,
  const cucascade::memory::memory_space& space,
  ::cuda::stream_ref stream)
{
  auto cols = decoded.table->release();
  for (auto& c : cols)
    c = rebind_column_stream(std::move(c), stream);
  auto decompressed = std::make_unique<cudf::table>(std::move(cols));

  SIRIUS_LOG_DEBUG("[compression_converters] decompressed cols={} rows={} → GPU device={}",
                   decompressed->num_columns(),
                   decompressed->num_rows(),
                   space.get_device_id());

  auto& target = const_cast<cucascade::memory::memory_space&>(space);
  if (decoded.outcome.any()) {
    return std::make_unique<decompression_pushdown_batch_representation>(
      std::move(decompressed), target, stream, decoded.outcome);
  }
  return cucascade::gpu_table_representation::make_written_on(
    std::move(decompressed), target, stream);
}

/// One device buffer that leaf_slab_resource hands out in allocation order, sized for the leaves
/// of a full read of @p payload_bytes, which take about that many bytes.
struct leaf_slab {
  leaf_slab(std::size_t payload_bytes,
            ::cuda::stream_ref stream,
            rmm::device_async_resource_ref upstream)
    : buffer(payload_bytes + payload_bytes / 32 + (std::size_t{1} << 16), stream, upstream)
  {
  }

  rmm::device_buffer buffer;
  std::atomic<std::size_t> used{0};
};

/// Hands out aligned slices of @c slab, to any number of threads at once, and never reclaims
/// them; an allocation that does not fit comes from the upstream. The slab must outlive every
/// allocation made from it.
class leaf_slab_resource {
 public:
  leaf_slab_resource(leaf_slab& slab, rmm::device_async_resource_ref upstream)
    : slab_{&slab}, upstream_{upstream}
  {
  }

  [[nodiscard]] void* allocate(::cuda::stream_ref stream,
                               std::size_t bytes,
                               std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT)
  {
    if (bytes == 0) { return nullptr; }
    if (auto* const slice = bump(bytes, alignment)) { return slice; }
    return upstream_.allocate(stream, bytes, alignment);
  }

  void deallocate(::cuda::stream_ref stream,
                  void* ptr,
                  std::size_t bytes,
                  std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept
  {
    if (ptr != nullptr && !owns(ptr)) { upstream_.deallocate(stream, ptr, bytes, alignment); }
  }

  [[nodiscard]] void* allocate_sync(std::size_t bytes,
                                    std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT)
  {
    if (bytes == 0) { return nullptr; }
    if (auto* const slice = bump(bytes, alignment)) { return slice; }
    return upstream_.allocate_sync(bytes, alignment);
  }

  void deallocate_sync(void* ptr,
                       std::size_t bytes,
                       std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept
  {
    if (ptr != nullptr && !owns(ptr)) { upstream_.deallocate_sync(ptr, bytes, alignment); }
  }

  [[nodiscard]] bool operator==(leaf_slab_resource const& other) const noexcept
  {
    return slab_ == other.slab_;
  }

  friend void get_property(leaf_slab_resource const&, ::cuda::mr::device_accessible) noexcept {}

 private:
  void* bump(std::size_t bytes, std::size_t alignment)
  {
    alignment          = std::max(alignment, rmm::CUDA_ALLOCATION_ALIGNMENT);
    auto const size    = slab_->buffer.size();
    auto used          = slab_->used.load(std::memory_order_relaxed);
    std::size_t offset = 0;
    do {
      if (used > size || alignment - 1 > size - used) { return nullptr; }
      offset = (used + alignment - 1) / alignment * alignment;
      if (offset > size || bytes > size - offset) { return nullptr; }
    } while (!slab_->used.compare_exchange_weak(used, offset + bytes, std::memory_order_relaxed));
    return static_cast<std::byte*>(slab_->buffer.data()) + offset;
  }

  [[nodiscard]] bool owns(void const* ptr) const noexcept
  {
    auto const* const p    = static_cast<std::byte const*>(ptr);
    auto const* const base = static_cast<std::byte const*>(slab_->buffer.data());
    return p >= base && p < base + slab_->buffer.size();
  }

  leaf_slab* slab_;
  rmm::device_async_resource_ref upstream_;
};

/// Workers a restored batch's columns decode on, shared by every converting thread. A column's
/// decode synchronizes its stream on each size it reads back, so columns overlap only on threads
/// of their own.
constexpr int kColumnDecodeWorkers = 8;

exec::static_thread_pool& column_decode_pool()
{
  static exec::static_thread_pool pool(kColumnDecodeWorkers, "spill_decode");
  return pool;
}

/// Runs the allocations and frees of a converting thread's decode workers on that thread while it
/// waits for them, so that they draw on its reservation as they would if it decoded alone. Handing
/// a job over allocates nothing, so that a free cannot fail on the way.
class caller_allocations {
 public:
  explicit caller_allocations(std::size_t workers) : remaining_{workers} {}

  /// Runs @p fn on the converting thread and returns its exception, if any. Called from a worker.
  template <typename Fn>
  std::exception_ptr run(Fn& fn) noexcept
  {
    job pending{[](void* f) { (*static_cast<Fn*>(f))(); }, &fn};
    {
      std::lock_guard lock(mutex_);
      pending.next = std::exchange(jobs_, &pending);
      wake_.notify_one();
    }
    // An allocation takes the converting thread microseconds, less than waking from a wait, which
    // would slow the restore down by a fifth. So wait only for a converting thread that is slow.
    auto const spin_until = std::chrono::steady_clock::now() + std::chrono::microseconds{200};
    while (!pending.done.load(std::memory_order_acquire)) {
      if (std::chrono::steady_clock::now() > spin_until) {
        std::unique_lock lock(mutex_);
        finished_.wait(lock, [&] { return pending.done.load(std::memory_order_acquire); });
        break;
      }
      std::this_thread::yield();
    }
    return pending.error;
  }

  /// Called from a worker that has no more jobs to run.
  void worker_done()
  {
    std::lock_guard lock(mutex_);
    --remaining_;
    wake_.notify_one();
  }

  /// Runs the workers' jobs until every worker is done. Called from the converting thread.
  void serve()
  {
    std::unique_lock lock(mutex_);
    for (;;) {
      wake_.wait(lock, [&] { return jobs_ != nullptr || remaining_ == 0; });
      if (jobs_ == nullptr) { return; }
      auto* const pending = std::exchange(jobs_, nullptr);
      lock.unlock();
      for (auto* j = pending; j != nullptr; j = j->next) {
        try {
          j->invoke(j->fn);
        } catch (...) {
          j->error = std::current_exception();
        }
      }
      lock.lock();
      // A worker may return, and its job go, once its done is set.
      for (auto* j = pending; j != nullptr;) {
        auto* const next = j->next;
        j->done.store(true, std::memory_order_release);
        j = next;
      }
      finished_.notify_all();
    }
  }

 private:
  struct job {
    void (*invoke)(void*);
    void* fn;
    job* next = nullptr;
    std::exception_ptr error;
    std::atomic<bool> done{false};
  };
  std::mutex mutex_;
  std::condition_variable wake_;
  std::condition_variable finished_;
  job* jobs_ = nullptr;
  std::size_t remaining_;
};

/// The converting thread the calling decode worker allocates on, if any.
thread_local caller_allocations* t_caller_allocations = nullptr;

/// The device resource of decode workers: on a worker allocating for a converting thread, it
/// allocates and frees on that thread; anywhere else it is the adaptor itself. Decoded columns free
/// through it long after their decode, and cuDF's buffers hold resources by reference, so each
/// adaptor's state has one for the process's life: one per GPU memory space ever made.
class decode_worker_resource {
 public:
  static decode_worker_resource& of(
    cucascade::memory::reservation_aware_resource_adaptor const& adaptor)
  {
    static std::mutex mutex;
    static std::map<void const*, std::unique_ptr<decode_worker_resource>> resources;
    std::lock_guard lock(mutex);
    // Keyed by the shared state, which the copy held keeps from being reused.
    auto& resource = resources[&adaptor.get()];
    if (!resource) { resource = std::make_unique<decode_worker_resource>(adaptor); }
    return *resource;
  }

  explicit decode_worker_resource(cucascade::memory::reservation_aware_resource_adaptor adaptor)
    : adaptor_{std::move(adaptor)}, upstream_{adaptor_}
  {
  }

  [[nodiscard]] void* allocate(::cuda::stream_ref stream,
                               std::size_t bytes,
                               std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT)
  {
    void* ptr = nullptr;
    allocate_on_caller([&] { ptr = upstream_.allocate(stream, bytes, alignment); });
    return ptr;
  }

  void deallocate(::cuda::stream_ref stream,
                  void* ptr,
                  std::size_t bytes,
                  std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept
  {
    free_on_caller([&] { upstream_.deallocate(stream, ptr, bytes, alignment); });
  }

  [[nodiscard]] void* allocate_sync(std::size_t bytes,
                                    std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT)
  {
    void* ptr = nullptr;
    allocate_on_caller([&] { ptr = upstream_.allocate_sync(bytes, alignment); });
    return ptr;
  }

  void deallocate_sync(void* ptr,
                       std::size_t bytes,
                       std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept
  {
    free_on_caller([&] { upstream_.deallocate_sync(ptr, bytes, alignment); });
  }

  [[nodiscard]] bool operator==(decode_worker_resource const& other) const noexcept
  {
    return this == &other;
  }

  friend void get_property(decode_worker_resource const&, ::cuda::mr::device_accessible) noexcept {}

 private:
  template <typename Fn>
  static void allocate_on_caller(Fn&& fn)
  {
    if (auto* const caller = t_caller_allocations) {
      if (auto const error = caller->run(fn)) { std::rethrow_exception(error); }
    } else {
      fn();
    }
  }

  template <typename Fn>
  static void free_on_caller(Fn&& fn) noexcept
  {
    std::exception_ptr error;
    if (auto* const caller = t_caller_allocations) {
      error = caller->run(fn);
    } else {
      try {
        fn();
      } catch (...) {
        error = std::current_exception();
      }
    }
    if (!error) { return; }
    try {
      std::rethrow_exception(error);
    } catch (std::exception const& e) {
      SIRIUS_LOG_ERROR("[compression_converters] a decode worker's free failed: {}", e.what());
    } catch (...) {
      SIRIUS_LOG_ERROR("[compression_converters] a decode worker's free failed");
    }
  }

  cucascade::memory::reservation_aware_resource_adaptor adaptor_;
  rmm::device_async_resource_ref upstream_;
};

// Reconstruct + project + decompress a compressed_table into a GPU table
// representation. Shared by the host and device compression converters — only
// the byte transport (how `fetch` pulls the payload) differs between them.
std::unique_ptr<cucascade::idata_representation> reconstruct_and_decompress_to_gpu(
  std::span<const std::uint8_t> header,
  simpatico::payload_fetch_fn const& fetch,
  const std::optional<std::vector<std::size_t>>& selected_indices,
  decompression_pushdown_scan const* scan,
  decode_visibility_mask const& keep_mask,
  const cucascade::memory::memory_space& space,
  ::cuda::stream_ref stream,
  simpatico::payload_flush_fn const& flush = {},
  std::size_t payload_bytes                = 0)
{
  auto* const gpu_mr = space.get_memory_resource_of<cucascade::memory::Tier::GPU>();
  if (!gpu_mr) {
    throw std::logic_error("reconstruct_and_decompress_to_gpu: missing GPU allocator");
  }
  auto const mr = rmm::device_async_resource_ref{*gpu_mr};
  // A full read's leaves, which take about its payload's bytes, share one allocation.
  // Decode borrows the leaves, so none outlives the table, which goes before the slab.
  std::optional<leaf_slab> slab;
  std::optional<leaf_slab_resource> leaf_mr;
  if (payload_bytes > 0 && !selected_indices.has_value()) {
    slab.emplace(payload_bytes, stream, mr);
    leaf_mr.emplace(*slab, mr);
  }
  // Reconstruct only the requested columns. read_compressed_table_subset_from_memory
  // fetches just those columns' payload buffers, so serving a projection of a wide
  // pin does not pull every column's compressed bytes onto the GPU — that over-fetch
  // both wasted device memory and drove concurrent decode workers into the memory
  // adaptor's over-reservation path.
  std::string read_error;
  simpatico::compressed_table subset =
    selected_indices.has_value()
      ? simpatico::read_compressed_table_subset_from_memory(
          header, fetch, *selected_indices, stream, mr, &read_error, flush)
      : simpatico::read_compressed_table_from_memory(
          header,
          fetch,
          stream,
          mr,
          &read_error,
          leaf_mr ? std::optional{rmm::device_async_resource_ref{*leaf_mr}} : std::nullopt,
          flush);
  if (!read_error.empty()) {
    throw std::runtime_error("[compression_converters] reconstruct failed: " + read_error);
  }

  // `subset` already holds only the projected columns, so the scan's request —
  // which is indexed by projected position — lines up with 0..num_columns.
  std::vector<std::size_t> selection(subset.num_columns());
  std::iota(selection.begin(), selection.end(), std::size_t{0});
  // Host plans become available after reconstruction; apply the same dictionary-only predicate
  // narrowing as the device path to preserve fused row filtering.
  auto const narrowed_scan = scan ? scan->for_chunk(subset, selection) : nullptr;
  return to_gpu_representation(decompress_chunk(subset,
                                                selection,
                                                narrowed_scan.get(),
                                                keep_mask,
                                                space,
                                                decode_tracking_scope(space),
                                                stream,
                                                mr),
                               space,
                               stream);
}

/// The pinned payload of @p blob in device memory, copied a pinned block at a time, so that each
/// leaf is then placed by a device-to-device scatter rather than a copy call of its own.
rmm::device_buffer upload_payload(pinned_compressed_blob const& blob,
                                  ::cuda::stream_ref stream,
                                  rmm::device_async_resource_ref mr)
{
  rmm::device_buffer image(blob.payload_bytes, stream, mr);
  cuda::device_copy_batch copies;
  add_pinned_payload_to_device(copies, blob, 0, image.data(), blob.payload_bytes);
  CUDF_CUDA_TRY(copies.enqueue(stream));
  return image;
}

void add_from_payload(cuda::device_scatter_copy& copies,
                      rmm::device_buffer const& image,
                      std::uint64_t offset,
                      void* dst,
                      std::size_t size)
{
  if (offset > image.size() || size > image.size() - offset) {
    throw std::out_of_range("payload has no bytes at offset " + std::to_string(offset));
  }
  copies.add(dst, static_cast<std::byte const*>(image.data()) + offset, size);
}

/// Fetches and decodes every column of the full batch @p rep, each on a decode worker's stream, so
/// that one column's copy overlaps another's decode. With @p reserved, the workers allocate on the
/// calling thread, under the reservation attached to it.
std::unique_ptr<cudf::table> decompress_host_columns_on_workers(
  compressed_host_representation const& rep,
  const cucascade::memory::memory_space& space,
  ::cuda::stream_ref stream,
  cucascade::memory::reservation_aware_resource_adaptor& gpu_mr,
  bool reserved)
{
  auto const n  = rep.column_names().size();
  auto const mr = rmm::device_async_resource_ref{decode_worker_resource::of(gpu_mr)};
  leaf_slab slab(rep.get_size_in_bytes(), stream, rmm::device_async_resource_ref{gpu_mr});
  leaf_slab_resource leaf_mr(slab, mr);
  auto const& blob      = rep.blob();
  auto const image      = upload_payload(blob, stream, rmm::device_async_resource_ref{gpu_mr});
  auto const slab_ready = stream.record_event();
  auto const header     = rep.header();
  std::string parse_error;
  auto parsed = simpatico::parse_compressed_columns(header, &parse_error);
  if (parsed.size() != n) {
    throw std::runtime_error(
      "[compression_converters] reconstruct failed: " +
      (parse_error.empty() ? std::string("column count mismatch") : parse_error));
  }
  std::vector<std::unique_ptr<cudf::column>> columns(n);
  std::vector<std::exception_ptr> errors(n);
  caller_allocations caller(n);
  std::latch done(static_cast<std::ptrdiff_t>(n));
  for (std::size_t i = 0; i < n; ++i) {
    try {
      column_decode_pool().schedule([&, i] {
        std::optional<::cuda::stream_ref> lane;
        if (reserved) { t_caller_allocations = &caller; }
        try {
          rmm::cuda_set_device_raii const on_device{rmm::cuda_device_id{space.get_device_id()}};
          lane = ::cuda::stream_ref{simpatico::thread_device_stream_pool(1).streams.front()};
          lane->wait(slab_ready);
          cuda::device_scatter_copy copies;
          simpatico::payload_fetch_fn const fetch =
            [&](std::uint64_t off, std::size_t sz, void* dst, ::cuda::stream_ref) {
              add_from_payload(copies, image, off, dst, sz);
            };
          simpatico::payload_flush_fn const flush = [&](::cuda::stream_ref s) {
            copies.enqueue(s);
            copies.clear();
          };
          std::string read_error;
          auto const column =
            simpatico::read_parsed_compressed_column(parsed,
                                                     i,
                                                     fetch,
                                                     *lane,
                                                     mr,
                                                     &read_error,
                                                     flush,
                                                     rmm::device_async_resource_ref{leaf_mr});
          if (!read_error.empty()) {
            throw std::runtime_error("[compression_converters] reconstruct failed: " + read_error);
          }
          std::size_t const only = 0;
          // The decode waits for its stream before it returns.
          columns[i] =
            std::move(simpatico::decompress(column, std::span{&only, 1}, std::span{&*lane, 1}, mr)
                        ->release()
                        .front());
        } catch (...) {
          errors[i] = std::current_exception();
          // Copies into the slab may still be queued.
          if (lane) { (void)cudaStreamSynchronize(lane->get()); }
        }
        t_caller_allocations = nullptr;
        caller.worker_done();
        done.count_down();
      });
    } catch (...) {
      // The columns no worker took fail here; the taken ones still run, and allocate through
      // `caller`, before the state they share goes.
      for (std::size_t j = i; j < n; ++j) {
        errors[j] = std::current_exception();
        caller.worker_done();
        done.count_down();
      }
      break;
    }
  }
  caller.serve();
  done.wait();
  for (auto const& error : errors) {
    if (error) { std::rethrow_exception(error); }
  }
  return std::make_unique<cudf::table>(std::move(columns));
}

// compressed_host_representation (pinned host) → GPU.
std::unique_ptr<cucascade::idata_representation> decompress_host_to_gpu(
  const cucascade::idata_representation& source,
  const cucascade::memory::memory_space* target_memory_space,
  ::cuda::stream_ref stream,
  [[maybe_unused]] cucascade::memory::reservation* reservation)
{
  nvtx_scoped_range nvtx_range{"sirius::compression::host_to_gpu"};
  auto& rep         = source.cast<compressed_host_representation>();
  auto const& space = gpu_decode_space(target_memory_space, "host-to-GPU decompression", stream);
  rmm::cuda_set_device_raii const device_guard{rmm::cuda_device_id{space.get_device_id()}};
  auto* const gpu_mr = space.get_memory_resource_of<cucascade::memory::Tier::GPU>();
  // A spilled batch decodes in full, its columns on threads of their own. A reservation tracked
  // per stream covers only allocations on `stream`, so then it decodes on the calling thread.
  bool const reserved = gpu_mr != nullptr && gpu_mr->is_stream_tracked(stream);
  if (g_restore_on_workers.load(std::memory_order_relaxed) && gpu_mr != nullptr &&
      !rep.selected_indices().has_value() && !rep.pushdown_scan() &&
      !rep.visibility_mask().has_mask() && rep.column_names().size() > 1 &&
      (!reserved || decode_tracking_scope(space) ==
                      cucascade::memory::reservation_aware_resource_adaptor::
                        AllocationTrackingScope::PER_THREAD)) {
    decompress_result decoded;
    decoded.table = decompress_host_columns_on_workers(rep, space, stream, *gpu_mr, reserved);
    return to_gpu_representation(std::move(decoded), space, stream);
  }

  // Pull each compressed leaf buffer straight from the pinned host payload into
  // device memory (block-aware, since the payload is a multi-block allocation), as
  // one batch of copies per flush.
  auto const& blob = rep.blob();
  // A full read takes every leaf, so it uploads the whole payload and scatters the leaves from it.
  std::optional<rmm::device_buffer> image;
  if (gpu_mr != nullptr && !rep.selected_indices().has_value()) {
    image.emplace(upload_payload(blob, stream, rmm::device_async_resource_ref{*gpu_mr}));
  }
  cuda::device_copy_batch copies;
  cuda::device_scatter_copy scatter;
  simpatico::payload_fetch_fn fetch =
    [&](std::uint64_t off, std::size_t sz, void* dst, ::cuda::stream_ref) {
      if (image) {
        add_from_payload(scatter, *image, off, dst, sz);
      } else {
        add_pinned_payload_to_device(copies, blob, off, dst, sz);
      }
    };
  simpatico::payload_flush_fn flush = [&](::cuda::stream_ref s) {
    CUDF_CUDA_TRY(copies.enqueue(s));
    copies.clear();
    scatter.enqueue(s);
    scatter.clear();
  };

  return reconstruct_and_decompress_to_gpu(rep.header(),
                                           fetch,
                                           rep.selected_indices(),
                                           rep.pushdown_scan().get(),
                                           rep.visibility_mask(),
                                           space,
                                           stream,
                                           flush,
                                           rep.get_size_in_bytes());
}

// compressed_device_representation held by another GPU → GPU.
// The cached compressed_table is views into the owner GPU's memory, so it cannot be decoded
// from here. Copy the selected columns' compressed buffers to this GPU, rebuild the table from
// the chunk's header and decode it here, as the host converter does from pinned host memory.
// The chunk on the owner GPU is only read.
std::unique_ptr<cucascade::idata_representation> decompress_remote_device_to_gpu(
  const cucascade::idata_representation& source,
  const cucascade::memory::memory_space* target_memory_space,
  ::cuda::stream_ref stream,
  [[maybe_unused]] cucascade::memory::reservation* reservation)
{
  nvtx_scoped_range nvtx_range{"sirius::compression::remote_device_to_gpu"};
  auto& rep = source.cast<compressed_device_representation>();
  auto const& space =
    gpu_decode_space(target_memory_space, "cross-GPU device decompression", stream);
  auto const& owner = rep.get_memory_space();
  // Fail before any copy or kernel: decoding the cached table from this GPU would read the
  // owner's pool, which faults when the two GPUs have no peer access.
  auto const* const blob = rep.blob();
  if (blob == nullptr || blob->header.empty()) {
    throw std::runtime_error("[compression_converters] compressed pinned chunk is stored on GPU " +
                             std::to_string(owner.get_device_id()) +
                             " and carries no layout to copy it to GPU " +
                             std::to_string(space.get_device_id()));
  }
  // The rebuilt leaves are allocated from the current device's resource.
  if (rmm::get_current_cuda_device().value() != space.get_device_id()) {
    throw std::logic_error(
      "decompress_remote_device_to_gpu: the target space is not on the current device");
  }

  auto const owner_device    = rmm::cuda_device_id{owner.get_device_id()};
  auto const target_device   = rmm::cuda_device_id{space.get_device_id()};
  auto const* const staging  = memory::sirius_memory_reservation_manager::host_staging_space(space);
  std::size_t copied_bytes   = 0;
  std::size_t copied_buffers = 0;
  auto route                 = memory::device_transfer_route::none;
  // The pin synchronized its stream after writing the payload, so the source has no pending
  // writer. A peer copy is asynchronous on `stream`; a host-staged copy completes before it
  // returns. A host-staged copy that cannot get its staging throws
  // memory::host_staging_out_of_memory, which retryable_decode passes on unchanged so that the
  // task retries without growing its GPU reservation.
  simpatico::payload_fetch_fn fetch =
    [&](std::uint64_t off, std::size_t sz, void* dst, ::cuda::stream_ref s) {
      auto const* const slice = blob->find_slice(off);
      if (slice == nullptr || sz > slice->size_bytes) {
        throw std::runtime_error(
          "[compression_converters] compressed pinned chunk has no payload buffer of " +
          std::to_string(sz) + " bytes at header offset " + std::to_string(off));
      }
      route = memory::enqueue_device_copy({static_cast<std::byte*>(dst), sz},
                                          target_device,
                                          s,
                                          {slice->data, sz},
                                          owner_device,
                                          &owner,
                                          memory::source_already_complete{},
                                          staging);
      copied_bytes += sz;
      ++copied_buffers;
    };

  // The peer copies read the owner's buffers, so both ways out of here wait for `stream` first:
  // the caller dropping its share of the chunk must not race them. Either wait can see a status
  // that leaves this GPU unusable. The executor latches runtime failure only from an exception
  // that carries the status, and cucascade::cuda_error (thrown by the copy and by
  // CUCASCADE_CUDA_TRY) carries none, so both waits raise such a status as fatal_device_error.
  std::unique_ptr<cucascade::idata_representation> decoded;
  try {
    decoded = reconstruct_and_decompress_to_gpu(blob->header,
                                                fetch,
                                                rep.selected_indices(),
                                                rep.pushdown_scan().get(),
                                                rep.visibility_mask(),
                                                space,
                                                stream);
  } catch (...) {
    // A fatal status stays on the GPU it hit, so this wait also sees one that a copy into this
    // GPU reported without its status. It replaces the original failure, which is nested in it;
    // any other second failure must not replace the first.
    auto const status = cudaStreamSynchronize(stream.get());
    if (status != cudaSuccess) {
      (void)cudaGetLastError();
      if (fatal_cuda_status(status)) { std::throw_with_nested(fatal_device_error{status}); }
    }
    throw;
  }
  auto const status = cudaStreamSynchronize(stream.get());
  check_cuda_health(status);
  CUCASCADE_CUDA_TRY(status);

  g_chunks_decoded_on_another_gpu.fetch_add(1, std::memory_order_relaxed);
  SIRIUS_LOG_DEBUG(
    "[compression_converters] copied {} compressed bytes in {} buffers from GPU {} to GPU {} ({})",
    copied_bytes,
    copied_buffers,
    owner.get_device_id(),
    space.get_device_id(),
    route == memory::device_transfer_route::peer_copy ? "peer copy" : "host staging");
  return decoded;
}

// compressed_device_representation (device memory) → the GPU that holds it.
// The compressed_table is already cached on device; decompress directly with no
// re-fetch. When a column projection is set, only the selected columns are decoded.
std::unique_ptr<cucascade::idata_representation> decompress_local_device_to_gpu(
  const cucascade::idata_representation& source,
  const cucascade::memory::memory_space* target_memory_space,
  ::cuda::stream_ref stream,
  [[maybe_unused]] cucascade::memory::reservation* reservation)
{
  nvtx_scoped_range nvtx_range{"sirius::compression::device_to_gpu"};
  auto& rep         = source.cast<compressed_device_representation>();
  auto const& space = gpu_decode_space(
    target_memory_space != nullptr ? target_memory_space : &source.get_memory_space(),
    "device-to-GPU decompression",
    stream);
  auto const& indices = rep.selected_indices();
  auto const& ct      = rep.table();
  auto* const gpu_mr  = space.get_memory_resource_of<cucascade::memory::Tier::GPU>();
  if (!gpu_mr) { throw std::logic_error("decompress_device_to_gpu: missing GPU allocator"); }
  auto const mr = rmm::device_async_resource_ref{*gpu_mr};

  // Projected column count — what the scan's request is indexed by.
  auto const n_selected =
    indices.has_value() ? indices->size() : static_cast<std::size_t>(ct.num_columns());
  std::vector<std::size_t> identity_selection;
  std::span<const std::size_t> selected;
  if (indices.has_value()) {
    selected = *indices;
  } else {
    identity_selection.resize(n_selected);
    std::iota(identity_selection.begin(), identity_selection.end(), std::size_t{0});
    selected = identity_selection;
  }

  return to_gpu_representation(decompress_chunk(ct,
                                                selected,
                                                rep.pushdown_scan().get(),
                                                rep.visibility_mask(),
                                                space,
                                                decode_tracking_scope(space),
                                                stream,
                                                mr),
                               space,
                               stream);
}

// compressed_disk_representation (.hpln file) → GPU. Spilled batches carry no
// projection, pushdown or visibility mask, so every column decodes in full.
std::unique_ptr<cucascade::idata_representation> decompress_disk_to_gpu(
  const cucascade::idata_representation& source,
  const cucascade::memory::memory_space* target_memory_space,
  ::cuda::stream_ref stream,
  [[maybe_unused]] cucascade::memory::reservation* reservation)
{
  nvtx_scoped_range nvtx_range{"sirius::compression::disk_to_gpu"};
  auto const& rep   = source.cast<compressed_disk_representation>();
  auto const& space = gpu_decode_space(target_memory_space, "disk-to-GPU decompression", stream);
  rmm::cuda_set_device_raii const device_guard{rmm::cuda_device_id{space.get_device_id()}};
  auto ctx = compression::detail::spill_context(rep.get_memory_space());
  if (!ctx->supports_device_read()) {
    throw std::logic_error("compressed spill: DISK context cannot read device memory");
  }
  auto object = ctx->open_io_object(rep.path());
  std::vector<std::uint8_t> header(rep.header_bytes());
  // Cache-unaware primitives: spill files must not populate or be served by a scan cache.
  compression::detail::check_spill_bytes(
    ctx->host_read_io(*object, 0, header.size(), header.data()), header.size());
  // Every fetch drains before reconstruction can release its destination buffer, including
  // failures. Retain the context and the one opened object throughout all decode callbacks.
  simpatico::payload_fetch_fn fetch =
    [ctx, object, header_bytes = rep.header_bytes()](
      std::uint64_t off, std::size_t sz, void* dst, ::cuda::stream_ref s) {
      compression::detail::spill_request request{ctx->device_read_async_io(
        *object, header_bytes + off, sz, static_cast<std::uint8_t*>(dst), s)};
      compression::detail::check_spill_bytes(request.get(), sz);
    };

  return reconstruct_and_decompress_to_gpu(
    header, fetch, std::nullopt, nullptr, decode_visibility_mask{}, space, stream);
}

// Whether a decode failure is the device running out of memory or streams, which
// passes once other work frees them, rather than a defect in the data.
bool is_transient_device_failure(std::exception const& e)
{
  if (dynamic_cast<std::bad_alloc const*>(&e) != nullptr) { return true; }
  std::string_view const what = e.what();
  return what.find("out of memory") != std::string_view::npos ||
         what.find("cudaErrorMemoryAllocation") != std::string_view::npos;
}

// Decoding a compressed batch onto the GPU allocates its full decoded size, so under
// memory pressure it can fail where the executor would succeed by waiting. Report
// such failures as rmm::out_of_memory, which the executor reschedules, instead of
// failing the query. Simpatico surfaces some of them as plan errors carrying the
// CUDA message, hence the message match.
template <auto Decode>
std::unique_ptr<cucascade::idata_representation> retryable_decode(
  const cucascade::idata_representation& source,
  const cucascade::memory::memory_space* target_memory_space,
  ::cuda::stream_ref stream,
  cucascade::memory::reservation* reservation)
{
  try {
    return Decode(source, target_memory_space, stream, reservation);
  } catch (rmm::out_of_memory const&) {
    throw;
  } catch (std::exception const& e) {
    if (!is_transient_device_failure(e)) { throw; }
    // Clear the error so it does not resurface at the next unrelated runtime call.
    (void)cudaGetLastError();
    throw rmm::out_of_memory(std::string("[compression_converters] decode: ") + e.what());
  }
}

// compressed_device_representation → GPU: decoded in place on the GPU that holds the chunk,
// copied over and decoded on any other. A cross-GPU decode allocates the compressed buffers as
// well as the output, so it gets the same out-of-memory reporting as the host and disk decodes.
std::unique_ptr<cucascade::idata_representation> decompress_device_to_gpu(
  const cucascade::idata_representation& source,
  const cucascade::memory::memory_space* target_memory_space,
  ::cuda::stream_ref stream,
  cucascade::memory::reservation* reservation)
{
  if (target_memory_space == nullptr ||
      target_memory_space->get_id() == source.get_memory_space().get_id()) {
    return decompress_local_device_to_gpu(source, target_memory_space, stream, reservation);
  }
  return retryable_decode<decompress_remote_device_to_gpu>(
    source, target_memory_space, stream, reservation);
}

}  // namespace

std::uint64_t compressed_chunks_decoded_on_another_gpu() noexcept
{
  return g_chunks_decoded_on_another_gpu.load(std::memory_order_relaxed);
}

void set_restore_on_workers(bool enabled) noexcept
{
  g_restore_on_workers.store(enabled, std::memory_order_relaxed);
}

void register_compression_converters(cucascade::representation_converter_registry& registry)
{
  // Decompression paths used by prepare_for_processing / convert_to.
  if (!registry
         .has_converter<compressed_host_representation, cucascade::gpu_table_representation>()) {
    registry
      .register_converter<compressed_host_representation, cucascade::gpu_table_representation>(
        retryable_decode<decompress_host_to_gpu>);
  }
  if (!registry
         .has_converter<compressed_device_representation, cucascade::gpu_table_representation>()) {
    registry
      .register_converter<compressed_device_representation, cucascade::gpu_table_representation>(
        decompress_device_to_gpu);
  }
  if (!registry
         .has_converter<compressed_disk_representation, cucascade::gpu_table_representation>()) {
    registry
      .register_converter<compressed_disk_representation, cucascade::gpu_table_representation>(
        retryable_decode<decompress_disk_to_gpu>);
  }

  // Compression paths the downgrade executor uses when spilling.
  register_spill_compression_converters(registry);
}

}  // namespace sirius
