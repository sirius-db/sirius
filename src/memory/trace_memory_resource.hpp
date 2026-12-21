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

#pragma once

#include "telemetry/sim_trace.hpp"

#include <cuda/memory_resource>

#include <cucascade/cuda/stream.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/config.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace sirius::memory {
namespace detail {

class trace_memory_resource_impl {
 public:
  trace_memory_resource_impl(::cuda::mr::any_resource<::cuda::mr::device_accessible> upstream,
                             int device_id)
    : _upstream{std::move(upstream)}, _device_id{device_id}
  {
  }

  trace_memory_resource_impl(trace_memory_resource_impl const&)            = delete;
  trace_memory_resource_impl& operator=(trace_memory_resource_impl const&) = delete;

  void* allocate(::cuda::stream_ref stream,
                 std::size_t bytes,
                 std::size_t alignment = alignof(std::max_align_t))
  {
    void* ptr = _upstream.allocate(stream, bytes, alignment);
    record_allocation(bytes);
    return ptr;
  }

  void deallocate(::cuda::stream_ref stream,
                  void* ptr,
                  std::size_t bytes,
                  std::size_t alignment = alignof(std::max_align_t)) noexcept
  {
    record_deallocation(bytes);
    _upstream.deallocate(stream, ptr, bytes, alignment);
  }

  void* allocate_sync(std::size_t bytes, std::size_t alignment = alignof(std::max_align_t))
  {
    void* ptr = _upstream.allocate_sync(bytes, alignment);
    record_allocation(bytes);
    return ptr;
  }

  void deallocate_sync(void* ptr,
                       std::size_t bytes,
                       std::size_t alignment = alignof(std::max_align_t)) noexcept
  {
    record_deallocation(bytes);
    _upstream.deallocate_sync(ptr, bytes, alignment);
  }

  bool operator==(trace_memory_resource_impl const& other) const noexcept { return this == &other; }

  [[nodiscard]] std::size_t live_bytes() const noexcept
  {
    return _live_bytes.load(std::memory_order_relaxed);
  }

  [[nodiscard]] std::size_t peak_bytes() const noexcept
  {
    return _peak_bytes.load(std::memory_order_relaxed);
  }

  friend void get_property(trace_memory_resource_impl const&,
                           ::cuda::mr::device_accessible) noexcept
  {
  }

 private:
  void record_allocation(std::size_t bytes) noexcept
  {
    auto const live = _live_bytes.fetch_add(bytes, std::memory_order_relaxed) + bytes;
    auto peak       = _peak_bytes.load(std::memory_order_relaxed);
    while (live > peak &&
           !_peak_bytes.compare_exchange_weak(peak, live, std::memory_order_relaxed)) {}
#if SIRIUS_SIM_TRACE
    telemetry::sim::mark<telemetry::sim::alloc_message>(static_cast<std::uint64_t>(bytes),
                                                        static_cast<std::uint32_t>(_device_id));
#endif
  }

  void record_deallocation(std::size_t bytes) noexcept
  {
    _live_bytes.fetch_sub(bytes, std::memory_order_relaxed);
#if SIRIUS_SIM_TRACE
    telemetry::sim::mark<telemetry::sim::free_message>(static_cast<std::uint64_t>(bytes),
                                                       static_cast<std::uint32_t>(_device_id));
#endif
  }

  ::cuda::mr::any_resource<::cuda::mr::device_accessible> _upstream;
  int _device_id;
  std::atomic<std::size_t> _live_bytes{0};
  std::atomic<std::size_t> _peak_bytes{0};
};

}  // namespace detail

/**
 * @brief Device memory resource that forwards to an upstream resource and records every
 * allocation and deallocation as a sim.alloc / sim.free NVTX mark carrying the byte count.
 *
 * The what-if simulator replays these marks to rebuild live VRAM over time. The marks are emitted
 * on the allocating thread at the time of the call, which for a stream-ordered resource is when
 * the allocation is enqueued, not when the stream reaches it.
 *
 * Wrapping hides the concrete upstream type, so code that recovers a cuda_async_memory_resource
 * by resource_cast (the CUDA pool handle used for OOM diagnostics and multi-GPU peer access)
 * sees no pool. Enable it only for profiling runs.
 */
class trace_memory_resource
  : public ::cuda::mr::shared_resource<detail::trace_memory_resource_impl> {
  using shared_base = ::cuda::mr::shared_resource<detail::trace_memory_resource_impl>;

 public:
  trace_memory_resource(::cuda::mr::any_resource<::cuda::mr::device_accessible> upstream,
                        int device_id)
    : shared_base{::cuda::mr::make_shared_resource<detail::trace_memory_resource_impl>(
        std::move(upstream), device_id)}
  {
  }

  [[nodiscard]] std::size_t live_bytes() const noexcept { return get().live_bytes(); }
  [[nodiscard]] std::size_t peak_bytes() const noexcept { return get().peak_bytes(); }

  friend void get_property(trace_memory_resource const&, ::cuda::mr::device_accessible) noexcept {}
};

/// True when SIRIUS_SIM_TRACE_RMM is set to a value other than "0".
[[nodiscard]] inline bool sim_trace_rmm_enabled() noexcept
{
  auto const* value = std::getenv("SIRIUS_SIM_TRACE_RMM");
  return value != nullptr && *value != '\0' && std::string_view{value} != "0";
}

/// Returns a GPU factory that wraps what @p inner (or cuCascade's default) produces.
[[nodiscard]] inline cucascade::memory::DeviceMemoryResourceFactoryFn
wrap_with_trace_memory_resource(cucascade::memory::DeviceMemoryResourceFactoryFn inner)
{
  if (!inner) { inner = cucascade::memory::make_default_gpu_memory_resource; }
  return [inner = std::move(inner)](
           int device_id,
           std::size_t capacity) -> ::cuda::mr::any_resource<::cuda::mr::device_accessible> {
    return trace_memory_resource{inner(device_id, capacity), device_id};
  };
}

/// Wraps the allocator factory of every GPU memory space in @p spaces.
inline void wrap_gpu_spaces_with_trace_memory_resource(
  std::vector<cucascade::memory::memory_space_config>& spaces)
{
  for (auto& space : spaces) {
    if (auto* gpu = std::get_if<cucascade::memory::gpu_memory_space_config>(&space)) {
      gpu->mr_factory_fn = wrap_with_trace_memory_resource(std::move(gpu->mr_factory_fn));
    }
  }
}

}  // namespace sirius::memory
