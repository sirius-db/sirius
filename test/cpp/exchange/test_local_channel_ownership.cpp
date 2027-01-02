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

#include "data/sirius_converter_registry.hpp"
#include "exchange/exchange_background.hpp"
#include "exchange/local_channel.hpp"
#include "exchange_gpu_test_utils.hpp"
#include "utils/sirius_test_env.hpp"

#include <absl/cleanup/cleanup.h>
#include <catch.hpp>

#include <array>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using namespace sirius::exchange;
using namespace sirius::exchange::testing;
using namespace std::chrono_literals;

constexpr stream_key key{{901, 1}, 1, 1, 2};

// A single reserved downstream slot. The adapter only borrows this queue.
// No payload is released under its lock, on cancellation or in the adapter destructor.
struct downstream_queue {
  std::mutex mutex;
  bool closed{false};
  std::shared_ptr<cucascade::data_batch> data;

  bool push(batch_offer& offer)
  {
    std::lock_guard lock{mutex};
    return !closed && offer.commit_to(data);
  }

  std::shared_ptr<offer_receiver> receiver()
  {
    auto adapter     = std::make_shared<offer_receiver>();
    adapter->receive = [this](batch_offer& offer) {
      if (!push(offer)) throw std::logic_error("slot unavailable");
    };
    return adapter;
  }

  void close()
  {
    std::lock_guard lock{mutex};
    closed = true;
  }
};

TEST_CASE("Cancellation on either side of commit leaves exactly one owner with a pending writer",
          "[exchange][local_channel][ownership][writer_ordering]")
{
  bool commit_first = false;
  bool detach_only  = false;
  SECTION("stop and forget before commit") {}
  SECTION("detach before commit") { detach_only = true; }
  SECTION("stop and forget after commit") { commit_first = true; }
  isolated_gpu_space gpu;
  downstream_queue queue;
  test_gate paused;
  local_exchange_runtime rt(manual_expiry_options());
  auto adapter     = std::make_shared<offer_receiver>();
  auto reg         = rt.register_attempt(key.execution);
  auto binding     = rt.attach(reg.handle, key.inbox(), {1}, adapter);
  auto sibling     = std::make_shared<event_recorder>();
  auto other       = rt.attach(reg.handle, {key.execution, 2, 2}, {1}, sibling);
  auto channel     = rt.open_local(reg.handle, key);
  bool committed   = false;
  adapter->receive = [&](batch_offer& offer) {
    if (!commit_first) paused.arrive_and_wait();
    committed = queue.push(offer);
    if (commit_first) paused.arrive_and_wait();
  };
  auto status  = adapter->signal();
  auto control = reg.cancel;
  adapter.reset();
  sirius::test::with_pending_writer(gpu, [&](auto batch, auto&, auto& gate, auto check_release) {
    auto sending = std::async(std::launch::async,
                              [&, b = std::move(batch)]() mutable { channel->send(std::move(b)); });
    std::future<void> cancel;
    absl::Cleanup unblock = [&] {
      paused.release();
      gate.open();
    };
    REQUIRE(paused.wait_until_entered());
    REQUIRE(rt.stats().retained_batches == 1);
    std::unique_lock held{queue.mutex};
    cancel = std::async(std::launch::async, [&] {
      if (detach_only) {
        binding.detach();
      } else {
        control.request_cancel();
        rt.forget(key.execution);
      }
    });
    REQUIRE(cancel.wait_for(2s) == std::future_status::ready);
    cancel.get();
    CHECK_FALSE(queue.closed);
    CHECK(bool(sibling->signal().failure()) == !detach_only);
    CHECK(status.failure() == sibling->signal().failure());
    held.unlock();
    if (!detach_only) CHECK_FALSE(rt.wait_drained(1ms));
    paused.release();
    REQUIRE(sending.wait_for(2s) == std::future_status::ready);
    sending.get();
    if (detach_only) rt.forget(key.execution);
    // Downstream has not closed admission. The Exchange gate alone must
    // reject the late offer, even after forgetting this generation.
    CHECK_FALSE(queue.closed);
    if (!detach_only) {
      REQUIRE(status.stopped());
      queue.close();
    }
    CHECK(queue.closed == !detach_only);
    REQUIRE(committed == commit_first);
    REQUIRE(bool(queue.data) == commit_first);
    CHECK(rt.stats().retained_batches == (commit_first ? 0 : 1));
    if (commit_first) {
      REQUIRE(rt.wait_drained(2s));
    } else {
      CHECK_FALSE(rt.wait_drained(1ms));
    }
    check_release();
    queue.data.reset();
    REQUIRE(rt.wait_drained(2s));
    check_all_counters_zero(rt.stats());
  });
}

TEST_CASE("A producer rejects a foreign stream and retries in place without losing capacity",
          "[exchange][local_channel][exchange_producer][multi_gpu]")
{
  if (!sirius::test::has_gpus(2)) SKIP("Needs a second CUDA device");
  isolated_gpu_space gpu;
  auto opts                              = manual_expiry_options();
  opts.max_pending_producers_per_attempt = 1;
  local_exchange_runtime rt(opts);
  auto reg     = rt.register_attempt(key.execution);
  auto sender  = rt.open_local(reg.handle, key);
  auto backing = gpu.batch();
  std::atomic<bool> illegal{};
  auto view = make_thread_bound_view_batch(backing, gpu.space, gpu.stream, illegal);
  {
    rmm::cuda_set_device_raii device{rmm::cuda_device_id{1}};
    rmm::cuda_stream foreign{rmm::cuda_stream::flags::non_blocking};
    REQUIRE_THROWS_AS(
      sender->try_send_from([&] { return sirius::test::producer_copy(view, gpu.space, foreign); }),
      sirius::invalid_input_exception);
  }
  CHECK(rt.stats().inboxes == 0);
  REQUIRE_FALSE(rt.failure(key.execution));
  CHECK(sender->try_send_from([&] {
    return sirius::test::producer_copy(view, gpu.space, gpu.stream);
  }) == ingress_result::accepted);
  view.reset();
  CHECK_FALSE(illegal.load());
  CHECK(backing->get_read_only_count() == 0);
  auto rec     = std::make_shared<event_recorder>();
  auto binding = rt.attach(reg.handle, key.inbox(), {key.sender}, rec);
  CHECK(rec->pop_expected(event_kind::batch).sequence == 0);
  CHECK(rt.stats().retained_batches == 0);
}

TEST_CASE("A foreign GPU reader cannot hold up sibling cancellation or downstream ownership",
          "[exchange][local_channel][ownership][multi_gpu]")
{
  if (!sirius::test::has_gpus(2)) SKIP("Needs a second CUDA device");
  isolated_gpu_space gpu;
  downstream_queue queue;
  local_exchange_runtime rt(manual_expiry_options());
  auto adapter                          = queue.receiver();
  auto reg                              = rt.register_attempt(key.execution);
  auto binding                          = rt.attach(reg.handle, key.inbox(), {1}, adapter);
  auto status                           = adapter->signal();
  auto control                          = reg.cancel;
  std::weak_ptr<local_inbound> observer = adapter;
  adapter.reset();
  auto sibling = std::make_shared<event_recorder>();
  auto other   = rt.attach(reg.handle, {key.execution, 2, 2}, {1}, sibling);
  auto channel = rt.open_local(reg.handle, key);
  auto source  = gpu.batch();
  gpu.stream.synchronize();
  {
    rmm::cuda_set_device_raii device{rmm::cuda_device_id{1}};
    rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
    parked_reader gate{stream, source};
    auto task             = std::async(std::launch::async, [&, b = std::move(source)]() mutable {
      channel->send(std::move(b));
      control.request_cancel();
      rt.forget(key.execution);
    });
    absl::Cleanup unblock = [&] { gate.open(); };
    REQUIRE(task.wait_for(2s) == std::future_status::ready);
    task.get();
    CHECK(sibling->signal().failure());
    REQUIRE(rt.wait_drained(2s));
    CHECK(observer.expired());
    CHECK_FALSE(queue.closed);
    REQUIRE(status.failure() == control.cancellation_error());
    queue.close();
    CHECK(queue.closed);
    CHECK(queue.data);
    CHECK(cudaStreamQuery(stream.value()) == cudaErrorNotReady);
    CHECK_FALSE(gate.timed_out.load());
    check_all_counters_zero(rt.stats());
  }
  queue.data.reset();
  CHECK(gpu.bytes() == 0);
}

TEST_CASE("A shared service isolates a parked foreign reader from a peer reusing the same key",
          "[exchange][local_channel][ownership][multi_gpu]")
{
  if (!sirius::test::has_gpus(2)) SKIP("Needs a second CUDA device");
  isolated_gpu_space gpu;
  downstream_queue queue;
  auto opts                                    = manual_expiry_options();
  opts.background                              = make_exchange_background();
  opts.limits.per_runtime.max_retained_batches = 1;
  local_exchange_runtime parked(opts), peer(opts);
  auto left_reg  = parked.register_attempt(key.execution);
  auto a         = left_reg.cancel;
  auto right_reg = peer.register_attempt(key.execution);
  auto b         = right_reg.cancel;
  auto pending = gpu.batch(), ready = gpu.batch(), next = gpu.batch();
  std::weak_ptr<cucascade::data_batch> source = pending, original = next;
  gpu.stream.synchronize();
  rmm::cuda_set_device_raii device{rmm::cuda_device_id{1}};
  rmm::cuda_stream reader{rmm::cuda_stream::flags::non_blocking};
  parked_reader gate{reader, pending};
  absl::Cleanup unblock = [&] { gate.open(); };
  parked.open_local(left_reg.handle, key)->send(std::move(pending));
  peer.open_local(right_reg.handle, key)->send(std::move(ready));
  REQUIRE(a.request_cancel());
  REQUIRE(wait_until_ready([&] { return parked.stats().pending_events == 0; }, 2s));
  CHECK_FALSE(peer.failure(key.execution));
  REQUIRE(b.request_cancel());
  REQUIRE(wait_until_ready([&] { return peer.stats().retained_batches == 0; }, 2s));
  forget_and_require_empty(peer, key.execution);

  auto adapter   = queue.receiver();
  auto fresh_reg = peer.register_attempt(key.execution);
  auto binding   = peer.attach(fresh_reg.handle, key.inbox(), {1}, adapter);
  REQUIRE_FALSE(b.request_cancel());
  peer.open_local(fresh_reg.handle, key)->send(std::move(next));
  check_same_owner(queue.data, original);
  CHECK(peer.stats().retained_batches == 0);
  peer.shutdown();
  CHECK_FALSE(source.expired());
  CHECK(parked.stats().retained_batches == 1);
  CHECK(cudaStreamQuery(reader.value()) == cudaErrorNotReady);
  REQUIRE_FALSE(gate.timed_out.load());
  std::move(unblock).Invoke();
  forget_and_require_empty(parked, key.execution);
  CHECK(source.expired());
  queue.data.reset();
  CHECK(gpu.bytes() == 0);
}

TEST_CASE("Local replay preserves the source owner before a real cross-device clone",
          "[exchange][local_channel][ownership][multi_gpu]")
{
  if (!sirius::test::has_gpus(2)) SKIP("Needs a second CUDA device");
  isolated_gpu_space gpu;
  auto const installed =
    !sirius::converter_registry::is_initialized() && sirius::converter_registry::initialize();
  absl::Cleanup shutdown = [&] {
    if (installed) sirius::converter_registry::shutdown();
  };
  int devices = 0;
  REQUIRE(cudaGetDeviceCount(&devices) == cudaSuccess);
  REQUIRE(devices >= 2);
  for (int device = 1; device < devices; ++device) {
    CAPTURE(device);
    downstream_queue queue;
    local_exchange_runtime rt(manual_expiry_options());
    auto reg     = rt.register_attempt(key.execution);
    auto channel = rt.open_local(reg.handle, key);
    std::vector<std::int64_t> const expected{41, 42, 43, 44};
    auto data                                     = gpu.make_int64_batch(expected, gpu.stream);
    auto const source_id                          = data->get_batch_id();
    std::weak_ptr<cucascade::data_batch> original = data;
    channel->send(std::move(data));
    REQUIRE(rt.stats().retained_batches == 1);
    auto adapter = queue.receiver();
    auto binding = rt.attach(reg.handle, key.inbox(), {1}, std::move(adapter));
    check_same_owner(queue.data, original);
    CHECK(rt.stats().retained_batches == 0);
    forget_and_require_empty(rt, key.execution);
    {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{device}};
      cucascade::memory::memory_space target{cucascade::memory::gpu_memory_space_config{
        .device_id = device, .memory_capacity = 64ULL << 20, .per_stream_reservation = false}};
      rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
      auto result = sirius::pipeline::lock_and_prepare_batch(queue.data, &target, stream);
      REQUIRE(result.has_value());
      REQUIRE(std::holds_alternative<sirius::pipeline::lock_to_new_batch>(*result));
      auto& ro = std::get<sirius::pipeline::lock_to_new_batch>(*result).ro_lock;
      CHECK(ro.get_batch_id() != source_id);
      CHECK(ro.get_memory_space()->get_device_id() == device);
      CHECK(read_locked_int64_column(ro, stream) == expected);
    }
    queue.data.reset();
    CHECK(gpu.bytes() == 0);
  }
}

// Use a real last-owner deleter. The TLS sentinel runs after the worker
// function returns, so it detects premature reaping even after the queue drains.
struct release_barrier {
  std::promise<void> open;
  std::shared_future<void> resumed = open.get_future().share();
  std::atomic<unsigned> entered{}, started{}, exited{};
  std::array<std::atomic<unsigned>, 3> groups{};
  std::atomic<bool> timeout{};
};

struct blocking_probe final : cucascade::idata_batch_probe {
  release_barrier& barrier;
  unsigned group;
  blocking_probe(release_barrier& state, unsigned index) : barrier(state), group(index) {}
  ~blocking_probe() override
  {
    struct sentinel {
      release_barrier& state;
      explicit sentinel(release_barrier& b) : state(b) { ++state.started; }
      ~sentinel() { ++state.exited; }
    };
    thread_local sentinel exit{barrier};
    ++barrier.groups[group];
    ++barrier.entered;
    if (barrier.resumed.wait_for(10s) != std::future_status::ready) barrier.timeout = true;
  }
};

auto blocking_batch(isolated_gpu_space& gpu, release_barrier& barrier, unsigned group = 0)
{
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT64},
                                              2,
                                              cudf::mask_state::UNALLOCATED,
                                              gpu.stream,
                                              gpu.space.get_default_allocator()));
  auto table = cucascade::gpu_table_representation::make_written_on(
    std::make_unique<cudf::table>(std::move(columns)), gpu.space, gpu.stream);
  return cucascade::data_batch::make(sirius::get_next_batch_id(),
                                     std::move(table),
                                     std::make_unique<blocking_probe>(barrier, group));
}

TEST_CASE("A ready sibling refunds its batch while a same-generation destructor is blocked",
          "[exchange][local_channel][ownership][capacity][retirement_stress]")
{
  isolated_gpu_space gpu;
  release_barrier barrier;
  auto opts                                    = manual_expiry_options();
  opts.limits.per_runtime.max_retained_batches = 2;
  local_exchange_runtime rt(opts);
  absl::Cleanup release                         = [&] { barrier.open.set_value(); };
  auto reg                                      = rt.register_attempt(key.execution);
  auto token                                    = reg.cancel;
  auto ready                                    = gpu.batch();
  std::weak_ptr<cucascade::data_batch> original = ready;
  auto blocked                                  = blocking_batch(gpu, barrier);
  gpu.stream.synchronize();
  auto ch = rt.open_local(reg.handle, key);
  ch->send(std::move(blocked));
  ch->send(std::move(ready));
  REQUIRE(token.request_cancel());
  REQUIRE(
    wait_until_ready([&] { return barrier.entered == 1 && rt.stats().retained_batches == 1; }, 2s));
  CHECK(original.expired());
  CHECK(rt.stats().pending_events == 0);
  stream_key next{{901, 2}, 1, 1, 2};
  REQUIRE(rt.accept_batch(rt.register_attempt(next.execution).handle, next, 0, {gpu.batch()}) ==
          ingress_result::accepted);
  CHECK_FALSE(barrier.timeout.load());
  std::move(release).Invoke();
  rt.shutdown();
  check_all_counters_zero(rt.stats());
  CHECK(gpu.bytes() == 0);
}

TEST_CASE("Blocked telemetry in three generations leaves an admitted peer free to recycle",
          "[exchange][local_channel][ownership][capacity][retirement_stress]")
{
  isolated_gpu_space gpu;
  release_barrier barrier;
  auto opts       = manual_expiry_options();
  opts.background = make_exchange_background(4);
  {
    local_exchange_runtime slow(opts);
    opts.limits.per_runtime.max_retained_batches = 1;
    local_exchange_runtime peer(opts);
    absl::Cleanup release = [&] { barrier.open.set_value(); };
    // Four concurrent turns per queue, four surplus GPU turns overall.
    constexpr std::array<unsigned, 3> expected{4, 2, 1};
    for (unsigned group = 1; group <= expected.size(); ++group) {
      // Same execution ID. Older generations remain pinned by final releases.
      auto slow_registration = slow.register_attempt(key.execution);
      for (unsigned i = 0; i < 24; ++i)
        REQUIRE(slow.accept_batch(
                  slow_registration.handle, key, i, {blocking_batch(gpu, barrier, group - 1)}) ==
                ingress_result::accepted);
      slow.forget(key.execution);
      REQUIRE(
        wait_until_ready([&] { return barrier.groups[group - 1] == expected[group - 1]; }, 2s));
    }
    REQUIRE(slow.stats().draining_attempts == 3);
    CHECK(slow.stats().retained_batches == 72);
    for (int i = 0; i < 12; ++i) {
      auto reg   = peer.register_attempt(key.execution);
      auto token = reg.cancel;
      auto ch    = peer.open_local(reg.handle, key);
      auto data  = gpu.batch();
      REQUIRE(ch->try_send(data) == ingress_result::accepted);
      REQUIRE(token.request_cancel());
      REQUIRE(wait_until_ready([&] { return peer.stats().retained_batches == 0; }, 2s));
      forget_and_require_empty(peer, key.execution);
    }
    CHECK(barrier.entered == 7);
    CHECK(barrier.started == 7);
    CHECK(barrier.exited == 0);
    CHECK(slow.stats().retained_batches == 72);
    std::move(release).Invoke();
    REQUIRE(slow.wait_drained(5s));
    check_all_counters_zero(slow.stats());
    CHECK(barrier.entered == 72);
    for (auto& n : barrier.groups)
      CHECK(n.load() == 24);
    CHECK(barrier.exited == 0);
    CHECK_FALSE(barrier.timeout.load());
  }
  opts.background.reset();
  CHECK(barrier.started <= 10);
  CHECK(barrier.exited.load() == barrier.started.load());
  CHECK(gpu.bytes() == 0);
}

TEST_CASE("All ten execution slots can be busy while maintenance still processes cancellation",
          "[exchange][local_channel][capacity][retirement_stress]")
{
  isolated_gpu_space gpu;
  auto opts       = manual_expiry_options();
  opts.background = make_exchange_background();
  auto& executor  = opts.background->executor;
  REQUIRE(executor.size() == 2);
  test_gate adapter, report, diagnostic;
  stalled_releases batches;
  std::atomic<unsigned> stale{};
  local_exchange_runtime control(opts), errors(opts);
  auto sink = control.attach(control.register_attempt(key.execution).handle,
                             key.inbox(),
                             {1},
                             std::make_shared<slow_receiver>(adapter));
  batches.block_first(opts, 12);
  local_exchange_runtime data(opts);
  opts.host.on_attempt_error = [&](auto const& notice) {
    if (notice.execution == key.execution)
      report.block_release();
    else
      ++stale;
  };
  local_exchange_runtime reports(opts);
  auto const gates     = {&adapter, &report, &diagnostic, &batches.gate};
  absl::Cleanup resume = [&] {
    for (auto* gate : gates)
      gate->release();
  };
  bool gpu_first    = GENERATE(false, true);
  auto saturate_gpu = [&] {
    for (unsigned n = 0; n < 4; ++n) {
      // Saturate seven GPU jobs first, or queue twelve against three running terminal jobs.
      unsigned count = gpu_first ? (n == 3 ? 1 : 2) : 3;
      retire_batches(data, key, gpu, count);
    }
    REQUIRE(wait_until_ready([&] { return batches.started == 7; }, 2s));
  };
  if (gpu_first) saturate_gpu();
  sink.detach();
  REQUIRE(adapter.wait_until_entered());
  auto exception = std::shared_ptr<void>(nullptr, [&](void*) { diagnostic.block_release(); });
  errors.open_local(errors.register_attempt(key.execution).handle, key)
    ->fail(std::make_exception_ptr(std::move(exception)));
  errors.forget(key.execution);
  REQUIRE(diagnostic.wait_until_entered());
  reports.open_local(reports.register_attempt(key.execution).handle, key)
    ->fail(make_error("held report"));
  REQUIRE(report.wait_until_entered());
  if (!gpu_first) saturate_gpu();
  REQUIRE(executor.size() == 10);
  stream_key peer{{999, 7}, 2, 1, 2};
  // No worker can start this notice before forget. Its weak reference must not
  // keep the inbox charged or produce a late callback when the pool recovers.
  auto queued_reg = reports.register_attempt(peer.execution);
  REQUIRE(reports.accept_end(queued_reg.handle, peer) == ingress_result::accepted);
  reports.open_local(queued_reg.handle, peer)->fail(make_error("queued report"));
  reports.forget(peer.execution);
  CHECK(reports.stats().inboxes == 0);
  auto peer_reg = control.register_attempt(peer.execution);
  REQUIRE(control.accept_end(peer_reg.handle, peer) == ingress_result::accepted);
  REQUIRE(peer_reg.cancel.request_cancel());
  REQUIRE(wait_until_ready([&] { return control.stats().pending_events == 0; }, 2s));
  CHECK(executor.size() == 10);
  std::move(resume).Invoke();
  for (auto* rt : {&control, &errors, &data, &reports}) {
    rt->shutdown();
    check_all_counters_zero(rt->stats());
  }
  REQUIRE(wait_until_ready([&] { return executor.size() == 2; }, 3s));
  for (auto* gate : gates)
    CHECK_FALSE(gate->timed_out.load());
  CHECK(stale == 0);
  CHECK(batches.started == (gpu_first ? 7 : 12));
  CHECK(gpu.bytes() == 0);
}

}  // namespace
