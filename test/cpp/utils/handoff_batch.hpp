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

#include "data/data_batch_utils.hpp"
#include "data/gpu_batch_handoff.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/error.hpp>

#include <cuda_runtime_api.h>

#include <absl/cleanup/cleanup.h>
#include <catch.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <future>
#include <memory>
#include <optional>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace sirius::test {

// A callback may still be waiting to start when a test assertion unwinds.
struct cuda_delay_gate {
  explicit cuda_delay_gate(rmm::cuda_stream& s) : stream(s)
  {
    auto status = cudaLaunchHostFunc(stream.value(), park, this);
    if (status != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(status)); }
  }
  cuda_delay_gate(cuda_delay_gate const&)            = delete;
  cuda_delay_gate& operator=(cuda_delay_gate const&) = delete;
  ~cuda_delay_gate() { open(); }

  void open() noexcept
  {
    release.store(true, std::memory_order_release);
    stream.synchronize_no_throw();
  }

  rmm::cuda_stream& stream;
  std::atomic<bool> entered{false}, release{false}, timed_out{false};
  static void CUDART_CB park(void* user_data)
  {
    using namespace std::chrono_literals;
    auto& gate = *static_cast<cuda_delay_gate*>(user_data);
    gate.entered.store(true, std::memory_order_release);
    auto const deadline = std::chrono::steady_clock::now() + 10s;
    while (!gate.release.load(std::memory_order_acquire)) {
      if (std::chrono::steady_clock::now() >= deadline) {
        gate.timed_out.store(true, std::memory_order_release);
        break;
      }
      std::this_thread::sleep_for(1ms);
    }
  }
};

// Also used by producer threads. Only the test thread may call Catch assertions.
template <typename T>
std::shared_ptr<cucascade::data_batch> make_handoff_batch(cucascade::memory::memory_space& space,
                                                          std::vector<T> const& values,
                                                          ::cuda::stream_ref stream)
{
  static_assert(std::is_same_v<T, std::int32_t> || std::is_same_v<T, std::int64_t>);
  auto column = cudf::make_numeric_column(
    cudf::data_type{std::is_same_v<T, std::int32_t> ? cudf::type_id::INT32 : cudf::type_id::INT64},
    static_cast<cudf::size_type>(values.size()),
    cudf::mask_state::UNALLOCATED,
    stream,
    space.get_default_allocator());
  if (!values.empty()) {
    auto const status = cudaMemcpyAsync(column->mutable_view().template head<void>(),
                                        values.data(),
                                        values.size() * sizeof(T),
                                        cudaMemcpyHostToDevice,
                                        stream.get());
    if (status != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(status)); }
  }
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(std::move(column));
  return make_data_batch(std::make_unique<cudf::table>(std::move(columns)), space, stream, {});
}

/// Separate allocator so tests can check retained bytes without counting the test runner's pool.
struct handoff_space {
  rmm::cuda_set_device_raii device{rmm::cuda_device_id{0}};
  cucascade::memory::memory_space space{cucascade::memory::gpu_memory_space_config{
    .device_id = 0, .memory_capacity = 64ULL << 20, .per_stream_reservation = false}};
  rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};

  std::size_t bytes() const
  {
    return space.get_memory_resource_of<cucascade::memory::Tier::GPU>()
      ->get_total_allocated_bytes();
  }

  std::shared_ptr<cucascade::data_batch> batch(std::int32_t value = 42)
  {
    return make_handoff_batch<std::int32_t>(space, {value}, stream);
  }

  auto make_int32_batch(std::vector<std::int32_t> const& values, ::cuda::stream_ref writer)
  {
    return make_handoff_batch(space, values, writer);
  }

  auto make_int64_batch(std::vector<std::int64_t> const& values, ::cuda::stream_ref writer)
  {
    return make_handoff_batch(space, values, writer);
  }

  // Deliberately bypass make_data_batch, which would record the missing writer event.
  auto without_writer_event()
  {
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT64},
                                             2,
                                             cudf::mask_state::UNALLOCATED,
                                             stream,
                                             space.get_default_allocator()));
    auto repr = std::make_unique<cucascade::gpu_table_representation>(
      std::make_unique<cudf::table>(std::move(cols)),
      space,
      ::cuda::stream_ref{cudaStream_t{nullptr}});
    return cucascade::data_batch::make(sirius::get_next_batch_id(), std::move(repr));
  }
};

inline std::shared_ptr<cucascade::data_batch> make_thread_bound_view_batch(
  std::shared_ptr<cucascade::data_batch> backing,
  cucascade::memory::memory_space& space,
  ::cuda::stream_ref writer,
  std::atomic<bool>& illegal_destroy,
  bool duplicate_first = false)
{
  struct owner {
    cucascade::read_only_data_batch lock;
    std::thread::id legal_thread;
    std::atomic<bool>& illegal;

    ~owner()
    {
      if (std::this_thread::get_id() != legal_thread) { illegal.store(true); }
    }
  };
  auto state =
    std::make_shared<owner>(backing->to_read_only(), std::this_thread::get_id(), illegal_destroy);
  auto const view = sirius::get_cudf_table_view(state->lock);
  auto const size = state->lock.get_data()->get_size_in_bytes();
  auto projected  = duplicate_first ? cudf::table_view{{view.column(0), view.column(0)}} : view;
  return make_data_batch_from_view(projected, std::move(state), size, space, writer, {});
}

// The task holds the source until stream completion on both normal and exceptional exits.
inline auto producer_copy(std::shared_ptr<cucascade::data_batch> batch,
                          cucascade::memory::memory_space& gpu,
                          ::cuda::stream_ref stream)
{
  gpu_handoff::source_handoff_guard source{batch};
  auto ro = batch->to_read_only();
  try {
    auto result = gpu_handoff::copy_for_exchange(ro, gpu, stream, {});
    RMM_CUDA_TRY(cudaStreamSynchronize(stream.get()));
    source.release();
    return gpu_handoff::prepare_local_handoff(std::move(result));
  } catch (...) {
    if (stream.get()) (void)cudaStreamSynchronize(stream.get());
    throw;
  }
}

enum class writer_layout { single, multiple, nested };

// The last column (or child) is written on a different stream from its allocation.
// The test thread owns the gate; destruction of the last reference may wait for it.
template <typename Operation>
void with_pending_writer(handoff_space& gpu,
                         Operation operation,
                         writer_layout layout = writer_layout::single)
{
  using namespace std::chrono_literals;
  constexpr cudf::size_type rows = 640;
  constexpr auto bytes           = rows * sizeof(std::int64_t);
  auto make_column               = [&]() -> std::unique_ptr<cudf::column> {
    return cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT64},
                                     rows,
                                     cudf::mask_state::UNALLOCATED,
                                     gpu.stream,
                                     gpu.space.get_default_allocator());
  };

  rmm::cuda_stream writer{rmm::cuda_stream::flags::non_blocking};
  std::vector<std::unique_ptr<cudf::column>> columns;
  if (layout != writer_layout::single) {
    columns.push_back(make_column());
    columns.push_back(make_column());
  }
  columns.push_back(make_column());
  void* const target = columns.back()->mutable_view().head<void>();
  if (layout == writer_layout::nested) {
    auto const mr = gpu.space.get_default_allocator();
    // The outer struct must have a non-leaf child to exercise allocating child-view copies.
    for (int depth = 0; depth < 2; ++depth) {
      auto mask = cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, gpu.stream, mr);
      auto parent =
        cudf::make_structs_column(rows, std::move(columns), 0, std::move(mask), gpu.stream, mr);
      columns.clear();
      columns.push_back(std::move(parent));
    }
  }
  gpu.stream.synchronize();
  cuda_delay_gate gate{writer};
  auto const deadline = std::chrono::steady_clock::now() + 5s;
  while (!gate.entered.load() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(1ms);
  }
  REQUIRE(gate.entered.load());
  REQUIRE(cudaMemsetAsync(target, 42, bytes, writer.value()) == cudaSuccess);

  auto backing =
    make_data_batch(std::make_unique<cudf::table>(std::move(columns)), gpu.space, writer, {});
  auto const held    = gpu.bytes();
  auto check_release = [&] {
    REQUIRE(cudaStreamQuery(writer.value()) == cudaErrorNotReady);
    CHECK(gpu.bytes() >= held);
    std::vector<std::unique_ptr<cudf::column>> replacements;
    void* address = nullptr;
    for (int i = 0; i < 8; ++i) {
      replacements.push_back(make_column());
      address = replacements.back()->mutable_view().head<void>();
      if (address == target) { break; }
    }
    CHECK(address != target);
    REQUIRE(cudaMemsetAsync(address, 7, bytes, gpu.stream.value()) == cudaSuccess);
    if (address != target || cudaStreamQuery(gpu.stream.value()) == cudaSuccess) {
      gpu.stream.synchronize();
    }
    gate.open();
    gpu.stream.synchronize();
    std::vector<unsigned char> host(bytes);
    REQUIRE(cudaMemcpy(host.data(), address, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(std::all_of(host.begin(), host.end(), [](unsigned char b) { return b == 7; }));
  };
  operation(std::move(backing), writer, gate, check_release);
  REQUIRE(gate.release.load());
  REQUIRE_FALSE(gate.timed_out.load());
  gpu.stream.synchronize();
  CHECK(gpu.bytes() == 0);
}

// Test-only link wrappers observe actual CUDA waits made by this worker.
extern thread_local std::atomic<bool>* pending_handoff_wait;

// The operation runs on the legal owner thread. Propagate its exception to Catch on the test
// thread.
template <typename Drop>
void check_pending_writer_release(handoff_space& gpu,
                                  Drop drop,
                                  writer_layout layout = writer_layout::single)
{
  using namespace std::chrono_literals;
  std::exception_ptr error;
  with_pending_writer(
    gpu,
    [&](auto batch, auto& writer, auto& gate, auto check_release) {
      std::atomic<bool> illegal{false};
      std::atomic<bool> waiting{false};
      auto worker           = std::async(std::launch::async, [&, b = std::move(batch)]() mutable {
        rmm::cuda_set_device_raii const dev{rmm::cuda_device_id{0}};
        pending_handoff_wait = &waiting;
        absl::Cleanup reset  = [] { pending_handoff_wait = nullptr; };
        if constexpr (std::is_invocable_v<Drop, decltype(b), std::size_t>) {
          auto const bytes = gpu_handoff::estimate_resident_gpu_bytes(*b);
          auto view        = make_thread_bound_view_batch(std::move(b), gpu.space, writer, illegal);
          drop(std::move(view), bytes);
        } else {
          drop(std::move(b));
        }
      });
      absl::Cleanup unblock = [&] { gate.open(); };
      // Rejection and final release drain the writer or a reader fence. A view may
      // reach the copy wait before later allocation ordinals can fire.
      auto const deadline = std::chrono::steady_clock::now() + 5s;
      while (!waiting.load() && worker.wait_for(1ms) != std::future_status::ready &&
             std::chrono::steady_clock::now() < deadline) {}
      REQUIRE(waiting.load());
      check_release();
      REQUIRE(worker.wait_for(5s) == std::future_status::ready);
      CHECK_FALSE(illegal.load());
      try {
        worker.get();
      } catch (...) {
        error = std::current_exception();
      }
    },
    layout);
  if (error) { std::rethrow_exception(error); }
}

}  // namespace sirius::test
