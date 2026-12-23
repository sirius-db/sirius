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

#include "local_exchange_test_utils.hpp"
#include "pipeline/batch_lock_utils.hpp"
#include "utils/handoff_batch.hpp"

#include <absl/cleanup/cleanup.h>
#include <catch.hpp>

#include <atomic>
#include <cstdint>
#include <future>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sirius::exchange::testing {
using sirius::test::cuda_delay_gate;
using sirius::test::make_thread_bound_view_batch;
using isolated_gpu_space = sirius::test::handoff_space;

// Shared only by tests using one ordinary producer stream. Multi-device tests
// and tests of destruction order own their streams explicitly.
struct exchange_gpu_test {
  isolated_gpu_space gpu;
  std::size_t const baseline = gpu.bytes();
  rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};

  auto rows(std::vector<std::int64_t> const& values)
  {
    return gpu.make_int64_batch(values, stream);
  }

  void check_released()
  {
    stream.synchronize();
    CHECK(gpu.bytes() == baseline);
  }
};

inline void check_same_owner(std::shared_ptr<cucascade::data_batch> const& received,
                             std::weak_ptr<cucascade::data_batch> const& original)
{
  REQUIRE(received);
  CHECK(received == original.lock());
  CHECK_FALSE(received.owner_before(original));
  CHECK_FALSE(original.owner_before(received));
}

// Use a real queued owner, independent of the device accounting under test.
// Declare the backing space first so it outlives the blocking runtime.
struct occupied_capacity {
  isolated_gpu_space gpu;
  local_exchange_runtime busy;
  explicit occupied_capacity(local_exchange_runtime::options const& opts) : busy(opts)
  {
    REQUIRE(busy.accept_batch(
              busy.register_attempt({811, 1}).handle, {{811, 1}, 1, 1, 2}, 0, {gpu.batch()}) ==
            ingress_result::accepted);
  }
  void release()
  {
    busy.shutdown();
    REQUIRE(busy.stats().retained_batches == 0);
  }
};

struct stalled_releases {
  std::atomic<unsigned> started{};
  test_gate gate;
  void block_first(local_exchange_runtime::options& opts, unsigned count)
  {
    opts.hooks.on_before_batch_release = [this, count] {
      if (++started <= count) gate.block_release();
    };
  }
};

// Retire a complete generation with unconsumed batches, freeing its ID
// while the previous generation's GPU work may still be running.
inline void retire_batches(local_exchange_runtime& rt,
                           stream_key key,
                           isolated_gpu_space& gpu,
                           unsigned count)
{
  auto reg = rt.register_attempt(key.execution);
  for (unsigned i = 0; i < count; ++i)
    REQUIRE(rt.accept_batch(reg.handle, key, i, {gpu.batch()}) == ingress_result::accepted);
  REQUIRE(rt.forget_if_current(reg.handle));
}

// The stream and its producer must be ready before arming this reader.
struct parked_reader : cuda_delay_gate {
  parked_reader(rmm::cuda_stream& reader, std::shared_ptr<cucascade::data_batch> const& batch)
    : cuda_delay_gate(reader)
  {
    batch->to_read_only().record_reader_event(reader);
    REQUIRE(wait_atomic(entered));
  }
};

// Both ingress paths must publish a stop before a writer completes. Only
// admitted data carries a retirement charge while the GPU still owns it.
template <typename Send>
void check_pending_cancellation(isolated_gpu_space& gpu,
                                local_exchange_runtime& rt,
                                attempt_registration const& reg,
                                Send send,
                                ingress_result expected = ingress_result::accepted)
{
  sirius::test::with_pending_writer(gpu, [&](auto batch, auto&, auto& gate, auto check_release) {
    auto sending          = std::async(std::launch::async, [&, b = std::move(batch)]() mutable {
      auto result = send(std::move(b));
      reg.cancel.request_cancel();
      if (!rt.forget_if_current(reg.handle)) throw std::logic_error("lost pending generation");
      return result;
    });
    absl::Cleanup unblock = [&] { gate.open(); };
    if (expected == ingress_result::failed) {
      REQUIRE(wait_until_ready([&] { return rt.failure(reg.handle.execution()) != nullptr; }, 2s));
      reg.cancel.request_cancel();
      CHECK(rt.stats().resident_gpu_bytes == 0);
    } else {
      REQUIRE(sending.wait_for(2s) == std::future_status::ready);
      CHECK(rt.stats().pending_events == 0);
      CHECK(rt.stats().resident_gpu_bytes > 0);
      CHECK_FALSE(rt.wait_drained(1ms));
    }
    check_release();
    CHECK(sending.get() == expected);
    REQUIRE(rt.wait_drained(5s));
    check_all_counters_zero(rt.stats());
  });
}

// Keep the named input on the producer while another thread closes the gate.
// Check the CUDA wrapper and the result *before* making the writer runnable.
template <class Send>
void check_named_publication(Send send)
{
  bool cancel = GENERATE(false, true);
  isolated_gpu_space gpu;
  test_gate publishing;
  auto opts                          = manual_expiry_options();
  opts.hooks.on_before_inbox_publish = [&](auto const&, auto, bool) {
    publishing.arrive_and_wait();
  };
  local_exchange_runtime rt(opts);
  stream_key key{{901, 42}, 1, 1, 2};
  auto reg     = rt.register_attempt(key.execution);
  auto token   = reg.cancel;
  auto sink    = std::make_shared<event_recorder>();
  auto binding = rt.attach(reg.handle, key.inbox(), {1}, sink);
  sirius::test::with_pending_writer(gpu, [&](auto batch, auto&, auto& gate, auto check) {
    std::weak_ptr<cucascade::data_batch> original = batch;
    std::atomic<bool> waited{};
    prepared_local_batch pending{std::move(batch)};
    auto tx            = std::async(std::launch::async, [&] {
      rmm::cuda_set_device_raii dev{rmm::cuda_device_id{0}};
      sirius::test::pending_handoff_wait = &waited;
      absl::Cleanup reset                = [] { sirius::test::pending_handoff_wait = nullptr; };
      return send(rt, reg, key, pending);
    });
    absl::Cleanup open = [&] {
      publishing.release();
      gate.open();
    };
    REQUIRE(publishing.wait_until_entered());
    if (cancel)
      REQUIRE(token.request_cancel());
    else
      binding.detach();
    publishing.release();
    REQUIRE(tx.wait_for(2s) == std::future_status::ready);
    CHECK(tx.get() == (cancel ? ingress_result::failed : ingress_result::dropped_detached));
    CHECK_FALSE(waited.load());
    REQUIRE(pending.batch);
    check_same_owner(pending.batch, original);
    CHECK(rt.stats().in_flight_deliveries == 0);
    CHECK(rt.stats().retained_batches == 0);
    CHECK(sink->count(event_kind::batch) == 0);
    check();
    rt.shutdown();
    check_all_counters_zero(rt.stats());
  });
}

// The caller parks an ingress callback at `failure` and throws bad_alloc on release.
// Its delivery guard must survive until unwinding has drained the final GPU read.
template <typename Send>
void check_delivery_unwind(local_exchange_runtime& rt,
                           execution_id attempt,
                           test_gate& failure,
                           isolated_gpu_space& gpu,
                           Send send)
{
  auto const baseline                       = gpu.bytes();
  auto batch                                = gpu.batch();
  std::weak_ptr<cucascade::data_batch> weak = batch;
  gpu.stream.synchronize();
  parked_reader reader{gpu.stream, batch};

  auto task             = std::async(std::launch::async, [&] { send(std::move(batch)); });
  absl::Cleanup unblock = [&] {
    failure.release();
    reader.open();
  };
  REQUIRE(failure.wait_until_entered());
  rt.forget(attempt);
  REQUIRE_FALSE(rt.wait_drained(1ms));
  failure.release();
  REQUIRE(wait_until_ready([&] { return weak.expired(); }));
  REQUIRE_FALSE(rt.wait_drained(100ms));
  CHECK(task.wait_for(20ms) == std::future_status::timeout);
  CHECK(rt.stats().in_flight_deliveries == 1);
  CHECK(gpu.bytes() > baseline);
  std::move(unblock).Invoke();
  CHECK_THROWS_AS(task.get(), std::bad_alloc);
  REQUIRE(rt.wait_drained(5s));
  CHECK(weak.expired());
  CHECK_FALSE(reader.timed_out.load());
  check_all_counters_zero(rt.stats());
  CHECK(gpu.bytes() == baseline);
}

inline std::vector<std::int64_t> read_locked_int64_column(cucascade::read_only_data_batch& lock,
                                                          ::cuda::stream_ref consumer_stream)
{
  auto const view = sirius::get_cudf_table_view(lock);
  if (view.num_columns() != 1) { throw std::runtime_error("expected single INT64 column"); }
  auto const col = view.column(0);
  std::vector<std::int64_t> out(static_cast<std::size_t>(col.size()));
  if (!out.empty()) {
    auto const err = cudaMemcpyAsync(out.data(),
                                     col.head<void>(),
                                     out.size() * sizeof(std::int64_t),
                                     cudaMemcpyDeviceToHost,
                                     consumer_stream.get());
    if (err != cudaSuccess) {
      throw std::runtime_error(std::string("cudaMemcpyAsync D2H failed: ") +
                               cudaGetErrorString(err));
    }
  }
  lock.record_reader_event(consumer_stream);
  auto const sync_err = cudaStreamSynchronize(consumer_stream.get());
  if (sync_err != cudaSuccess) {
    throw std::runtime_error(std::string("cudaStreamSynchronize failed: ") +
                             cudaGetErrorString(sync_err));
  }
  return out;
}

/// Thread-safe helper (no Catch2 macros) to read an INT64 GPU column on an independent receiver
/// thread via lock_and_prepare_batch().
inline std::vector<std::int64_t> read_int64_column(
  std::shared_ptr<cucascade::data_batch> const& batch,
  cucascade::memory::memory_space const* space,
  ::cuda::stream_ref consumer_stream)
{
  auto prepared = sirius::pipeline::lock_and_prepare_batch(batch, space, consumer_stream);
  if (!prepared.has_value() ||
      !std::holds_alternative<sirius::pipeline::lock_to_existing_batch>(*prepared)) {
    throw std::runtime_error("lock_and_prepare_batch failed or unexpectedly cloned");
  }
  return read_locked_int64_column(
    std::get<sirius::pipeline::lock_to_existing_batch>(*prepared).ro_lock, consumer_stream);
}

}  // namespace sirius::exchange::testing
