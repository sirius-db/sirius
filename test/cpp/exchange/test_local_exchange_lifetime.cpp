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

#include "exchange/local_exchange_runtime.hpp"
#include "exchange_gpu_test_utils.hpp"
#include "sirius/exception.hpp"

#include <absl/cleanup/cleanup.h>
#include <catch.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using namespace sirius::exchange;
using namespace sirius::exchange::testing;
using namespace std::chrono_literals;

constexpr stream_key first{{1, 42}, 5, 1, 0};

TEST_CASE_METHOD(exchange_gpu_test,
                 "L03: full 128-bit execution_id isolates attempts sharing the same low 64 bits",
                 "[exchange][local_runtime]")
{
  local_exchange_runtime rt(manual_expiry_options());

  execution_id const a{0x0000'0000'0000'0001ULL, 42};
  execution_id const b{0x0000'0000'0000'0002ULL, 42};
  auto left  = rt.register_attempt(a);
  auto right = rt.register_attempt(b);
  auto ch_a  = left.handle.stream(1, 2, 10);
  auto ch_b  = right.handle.stream(1, 2, 10);
  recording_endpoint lhs, rhs;
  lhs.attach(rt, left.handle, ch_a);
  rhs.attach(rt, right.handle, ch_b);

  REQUIRE(rt.accept_batch(left.handle, ch_a, 0, {rows({100})}) == ingress_result::accepted);
  REQUIRE(rt.accept_batch(right.handle, ch_b, 0, {rows({200})}) == ingress_result::accepted);

  // Failing attempt A must never affect attempt B even though lo == 42 matches.
  left.cancel.request_cancel();
  CHECK(lhs.sink->signal().failure());
  CHECK(!rhs.sink->signal().failure());

  REQUIRE(rt.accept_batch(right.handle, ch_b, 1, {rows({201})}) == ingress_result::accepted);
  REQUIRE(rt.accept_end(right.handle, ch_b) == ingress_result::accepted);
  auto events_b = rhs.sink->snapshot();
  REQUIRE(events_b.size() == 3);
  CHECK(read_int64_column(events_b[0].data, &gpu.space, stream) == std::vector<std::int64_t>{200});
  CHECK(read_int64_column(events_b[1].data, &gpu.space, stream) == std::vector<std::int64_t>{201});
  CHECK(events_b[2].kind == event_kind::end);

  rt.forget(a);
  forget_and_require_empty(rt, b);
  stream.synchronize();
}

TEST_CASE_METHOD(exchange_gpu_test,
                 "L07: multiple edges and logical receivers in one attempt do not collide",
                 "[exchange][local_runtime]")
{
  local_exchange_runtime rt(manual_expiry_options());

  execution_id const attempt{0x77, 0x07};
  auto handle = rt.register_attempt(attempt).handle;
  struct route {
    stream_key key;
    std::int64_t value;
    recording_endpoint endpoint{};
  };
  route routes[] = {
    {handle.stream(1, 1, 10), 110}, {handle.stream(1, 1, 11), 111}, {handle.stream(2, 1, 10), 210}};
  for (auto& r : routes)
    r.endpoint.attach(rt, handle, r.key);
  for (auto& r : routes)
    REQUIRE(rt.accept_batch(handle, r.key, 0, {rows({r.value})}) == ingress_result::accepted);
  for (auto& r : routes)
    REQUIRE(rt.accept_end(handle, r.key) == ingress_result::accepted);
  for (auto& r : routes) {
    CAPTURE(r.key.edge, r.key.receiver);
    auto events = r.endpoint.sink->snapshot();
    REQUIRE(events.size() == 2);
    REQUIRE(events.front().kind == event_kind::batch);
    CHECK(events.front().sequence == 0);
    CHECK(events.back().kind == event_kind::end);
    CHECK(read_int64_column(events.front().data, &gpu.space, stream) ==
          std::vector<std::int64_t>{r.value});
  }

  forget_and_require_empty(rt, attempt);
  stream.synchronize();
}

TEST_CASE_METHOD(
  exchange_gpu_test,
  "L18: attach is not consumption; Exchange keeps charging until consumer accepts batches",
  "[exchange][local_runtime]")
{
  auto opts                                    = manual_expiry_options();
  opts.limits.per_inbox.max_resident_gpu_bytes = 512;  // fits 2x256B, rejects 3rd while paused
  local_exchange_runtime rt(std::move(opts));

  execution_id const attempt{0x18, 1};
  stream_key const ch1{attempt, 1, 1, 10};
  stream_key const ch2{attempt, 1, 2, 10};
  auto reg = rt.register_attempt(attempt);
  REQUIRE(rt.accept_batch(reg.handle, ch1, 0, {gpu.make_int32_batch({1}, stream)}) ==
          ingress_result::accepted);
  REQUIRE(rt.accept_batch(reg.handle, ch1, 1, {gpu.make_int32_batch({2}, stream)}) ==
          ingress_result::accepted);
  REQUIRE(rt.stats().resident_gpu_bytes == 512);

  test_gate first;
  std::atomic<int> batch_calls{0};
  runtime_stats stats_during_first{};

  auto rec           = std::make_shared<event_recorder>();
  rec->on_batch_hook = [&](worker_t, std::uint64_t, cucascade::data_batch const&) {
    if (batch_calls.fetch_add(1) == 0) {
      stats_during_first = rt.stats();
      first.arrive_and_wait();
    }
  };

  auto attach_fut = std::async(
    std::launch::async, [&] { return rt.attach(reg.handle, {attempt, 1, 10}, {1, 2}, rec); });
  absl::Cleanup unblock = [&] { first.release(); };
  REQUIRE(first.wait_until_entered());

  // Consumer is attached and mid-replay on batch 0: Exchange MUST still account for BOTH batches!
  CHECK(stats_during_first.resident_gpu_bytes == 512);
  CHECK(stats_during_first.pending_events == 2);
  CHECK(stats_during_first.in_flight_callbacks == 1);

  // Release replay; both batches are accepted -> Exchange budget returns to 0.
  std::move(unblock).Invoke();
  auto binding = attach_fut.get();
  require_retired(rt);
  CHECK(rt.stats().pending_events == 0);

  // Now a 3rd batch fits cleanly because consumer took ownership of the first two.
  REQUIRE(rt.accept_batch(reg.handle, ch2, 0, {gpu.make_int32_batch({3}, stream)}) ==
          ingress_result::accepted);
  CHECK(rec->count(event_kind::batch) == 3);

  forget_and_require_empty(rt, attempt);
  stream.synchronize();
}

TEST_CASE_METHOD(
  exchange_gpu_test,
  "L25: replay runs outside locks and stopping mid-replay drops remaining events cleanly",
  "[exchange][local_runtime][lifetime]")
{
  local_exchange_runtime rt(manual_expiry_options());

  execution_id const attempt{0x25, 1};
  stream_key const ch{attempt, 1, 1, 10};
  auto b0                                 = rows({10});
  auto b1                                 = rows({20});
  std::weak_ptr<cucascade::data_batch> w1 = b1;
  auto reg                                = rt.register_attempt(attempt);
  REQUIRE(rt.accept_batch(reg.handle, ch, 0, {std::move(b0)}) == ingress_result::accepted);
  REQUIRE(rt.accept_batch(reg.handle, ch, 1, {std::move(b1)}) == ingress_result::accepted);
  REQUIRE(rt.accept_end(reg.handle, ch) == ingress_result::accepted);

  auto rec           = std::make_shared<event_recorder>();
  rec->on_batch_hook = [&](worker_t, std::uint64_t seq, cucascade::data_batch const&) {
    // Calling stats() and request_cancel() directly from inside replay callback MUST NOT deadlock!
    auto const s = rt.stats();
    CHECK(s.in_flight_callbacks == 1);
    if (seq == 0) { reg.cancel.request_cancel(); }
  };

  auto binding = rt.attach(reg.handle, {attempt, 1, 10}, {1}, rec);
  auto events  = rec->snapshot();
  // Selection is not a transfer. Cancellation inside the callback rejects its
  // offer, and no subsequent batch or EOS can be selected.
  CHECK(rec->selected_batches.load() == 1);
  CHECK(events.empty());
  CHECK(rec->count(event_kind::batch) == 0);
  CHECK(rec->count(event_kind::end) == 0);
  CHECK(rec->signal().failure());
  require_retired(rt);
  CHECK(w1.expired());
  CHECK(rt.stats().pending_events == 0);

  events.clear();
  rec->clear();
  binding.detach();
  forget_and_require_empty(rt, attempt);
  check_released();
  check_all_counters_zero(rt.stats());
}

TEST_CASE_METHOD(exchange_gpu_test,
                 "Consumer callback exceptions keep draining locked until stop",
                 "[exchange][local_runtime][audit]")
{
  SECTION("A throwing batch callback prevents a second delivery")
  {
    bool replay = GENERATE(false, true);
    CAPTURE(replay);
    test_attempt_host host;
    local_exchange_runtime rt(manual_expiry_options(host));
    auto reg   = rt.register_attempt({0x9a, replay ? 2u : 1u});
    auto first = reg.handle.stream(1, 1, 10), peer = reg.handle.stream(1, 2, 10);
    auto b0 = rows({10}), b1 = rows({20});
    std::weak_ptr<cucascade::data_batch> w0 = b0, w1 = b1;
    auto send = [&] { return rt.accept_batch(reg.handle, first, 0, {std::move(b0)}); };
    auto rec  = std::make_shared<event_recorder>();
    test_gate selected;
    auto reason        = replay ? "replay failure" : "consumer exploded on batch 0";
    rec->on_batch_hook = [&](auto, auto, auto const&) {
      if (!replay && rec->selected_batches == 1) selected.arrive_and_wait();
      throw std::runtime_error(reason);
    };
    if (replay) {
      REQUIRE(send() == ingress_result::accepted);
      REQUIRE(rt.accept_batch(reg.handle, first, 1, {std::move(b1)}) == ingress_result::accepted);
      REQUIRE(rt.accept_end(reg.handle, first) == ingress_result::accepted);
      CHECK_THROWS_WITH(rt.attach(reg.handle, first.inbox(), {1}, rec),
                        Catch::Matchers::ContainsSubstring(reason));
    } else {
      auto binding          = rt.attach(reg.handle, first.inbox(), {1, 2}, rec);
      auto live             = std::async(std::launch::async, send);
      absl::Cleanup release = [&] { selected.release(); };
      REQUIRE(selected.wait_until_entered());
      REQUIRE(rt.accept_batch(reg.handle, peer, 0, {std::move(b1)}) == ingress_result::accepted);
      std::move(release).Invoke();
      CHECK(live.get() == ingress_result::accepted);
      CHECK(rt.accept_batch(reg.handle, peer, 1, {rows({3})}) == ingress_result::failed);
      binding.detach();
    }
    CHECK(rec->selected_batches == 1);
    CHECK(rec->snapshot().empty());
    auto cause = rec->signal().failure();
    REQUIRE(cause);
    CHECK_THAT(error_text(cause), Catch::Matchers::ContainsSubstring(reason));
    CHECK(host.require_single_report().error == cause);
    forget_and_require_empty(rt, first.execution);
    CHECK(w0.expired());
    CHECK(w1.expired());
  }

  SECTION("on_end exception fails attempt cleanly without leaking callbacks")
  {
    test_attempt_host host;
    local_exchange_runtime rt(manual_expiry_options(host));

    execution_id const attempt{0x9a, 3};
    auto rec = std::make_shared<event_recorder>();
    std::atomic<int> end_calls{0};
    rec->on_end_hook = [&](worker_t) {
      ++end_calls;
      throw std::runtime_error("on_end boom");
    };

    auto reg     = rt.register_attempt(attempt);
    auto binding = rt.attach(reg.handle, {attempt, 1, 10}, {1}, rec);
    stream_key const ch{attempt, 1, 1, 10};
    REQUIRE(rt.accept_end(reg.handle, ch) == ingress_result::accepted);

    CHECK(end_calls.load() == 1);
    CHECK(rec->count(event_kind::end) == 0);
    CHECK(rec->signal().failure());
    CHECK(host.require_single_report().error == rec->signal().failure());

    binding.detach();
    forget_and_require_empty(rt, attempt);
  }

  check_released();
}

TEST_CASE_METHOD(exchange_gpu_test,
                 "Drain waits for resource destruction and forget() races cleanly",
                 "[exchange][local_runtime][audit]")
{
  SECTION("wait_drained() waits for the last consumer destructor")
  {
    bool detach_first = false;
    SECTION("forget schedules destruction of the consumer") {}
    SECTION("detach schedules destruction before concurrent forget") { detach_first = true; }
    test_gate destructor;
    local_exchange_runtime rt(manual_expiry_options());
    execution_id const attempt{0x9b, 1};
    auto consumer = std::make_shared<slow_receiver>(destructor);
    std::weak_ptr<sirius::exchange::local_inbound> weak_consumer = consumer;

    auto binding = rt.attach(rt.register_attempt(attempt).handle, {attempt, 1, 10}, {1}, consumer);
    consumer.reset();  // Runtime now holds the last strong reference.

    auto cleanup          = std::async(std::launch::async, [&] {
      if (detach_first) {
        binding.detach();
      } else {
        rt.forget(attempt);
      }
    });
    absl::Cleanup unblock = [&] { destructor.release(); };
    REQUIRE(destructor.wait_until_entered());
    CHECK(cleanup.wait_for(2s) == std::future_status::ready);
    if (detach_first) { rt.forget(attempt); }
    CHECK_FALSE(rt.wait_drained(30ms));

    std::move(unblock).Invoke();
    cleanup.get();
    REQUIRE(rt.wait_drained(5s));
    CHECK_FALSE(destructor.timed_out.load());
    CHECK(weak_consumer.expired());
    binding.detach();
    check_all_counters_zero(rt.stats());
  }

  SECTION("attach() to cancelled attempt returns bound()==false consistently with or without inbox")
  {
    local_exchange_runtime rt(manual_expiry_options());

    for (bool existing : {false, true}) {
      CAPTURE(existing);
      auto [handle, cancel] = rt.register_attempt({0x9b, 50});
      auto key              = handle.stream(1, 1, 10);
      if (existing)
        REQUIRE(rt.accept_batch(handle, key, 0, {rows({42})}) == ingress_result::accepted);
      REQUIRE(cancel.request_cancel());
      check_terminal_binding(rt, handle, key.inbox(), cancel.cancellation_error());
      forget_and_require_empty(rt, handle.execution());
    }
  }

  check_released();
}

TEST_CASE("Cancellation never destroys the last receiver on the cancelling thread",
          "[exchange][local_runtime][ownership][writer_ordering]")
{
  isolated_gpu_space gpu;
  local_exchange_runtime rt(manual_expiry_options());
  auto reg     = rt.register_attempt(first.execution);
  auto adapter = std::make_shared<event_recorder>();
  auto binding = rt.attach(reg.handle, first.inbox(), {1}, adapter);
  auto sibling = std::make_shared<event_recorder>();
  auto other   = rt.attach(reg.handle, {first.execution, 6, 0}, {1}, sibling);
  bool stop    = false;
  bool detach  = false;
  SECTION("cancel before forget") { stop = true; }
  SECTION("detach before forget") { detach = true; }
  SECTION("clean forget") {}
  // Defensive case: even a legacy adapter with internal storage must not block
  // sibling notification when Exchange owns its last reference.
  adapter.reset();
  sirius::test::with_pending_writer(gpu, [&](auto batch, auto&, auto& gate, auto check_release) {
    REQUIRE(rt.accept_batch(reg.handle, first, 0, {std::move(batch)}) == ingress_result::accepted);
    CHECK(rt.stats().retained_batches == 0);
    auto cancel           = std::async(std::launch::async, [&] {
      if (stop) reg.cancel.request_cancel();
      if (detach) binding.detach();
      rt.forget(first.execution);
    });
    absl::Cleanup unblock = [&] { gate.open(); };
    REQUIRE(cancel.wait_for(2s) == std::future_status::ready);
    cancel.get();
    CHECK(bool(sibling->signal().failure()) == stop);
    CHECK_FALSE(rt.wait_drained(1ms));
    check_release();
    REQUIRE(rt.wait_drained(5s));
    check_all_counters_zero(rt.stats());
  });
}

TEST_CASE("Direct delivery and failure notification never wait for a parked GPU writer",
          "[exchange][local_runtime][writer_ordering]")
{
  isolated_gpu_space gpu;
  local_exchange_runtime::options opts;
  bool reject  = false;
  bool discard = false;
  SECTION("cancel queued batch") {}
  SECTION("reject over budget")
  {
    opts.limits.per_inbox.max_resident_gpu_bytes = 1;
    reject                                       = true;
  }
  SECTION("consumer immediately discards batch") { discard = true; }
  local_exchange_runtime rt(std::move(opts));
  auto reg = rt.register_attempt(first.execution);
  consumer_binding binding;
  if (discard) {
    binding = rt.attach(reg.handle, first.inbox(), {1}, std::make_shared<noalloc_consumer>());
  }
  check_pending_cancellation(
    gpu,
    rt,
    reg,
    [&](auto batch) { return rt.accept_batch(reg.handle, first, 0, {std::move(batch)}); },
    reject ? ingress_result::failed : ingress_result::accepted);
}

TEST_CASE("Prepared cancellation wakes siblings without entering downstream queues",
          "[exchange][local_runtime][ownership]")
{
  local_exchange_runtime rt(manual_expiry_options());
  auto reg      = rt.register_attempt(first.execution);
  auto handle   = reg.cancel;
  auto consumer = std::make_shared<event_recorder>();
  std::vector<consumer_binding> bindings;
  bindings.push_back(rt.attach(reg.handle, first.inbox(), {1}, consumer));
  auto signal = consumer->signal();
  std::mutex queue;
  std::unique_lock held{queue};
  std::array<test_signal, 9> observing;
  std::array<std::future<std::exception_ptr>, 8> waiters;
  std::future<std::exception_ptr> stalled;
  std::future<bool> task;
  absl::Cleanup unblock = [&] {
    if (held.owns_lock()) held.unlock();
    (void)rt.forget_if_current(reg.handle);
  };
  stalled = std::async(std::launch::async, [&] {
    auto cause = await_failure(signal, observing.back());
    std::lock_guard lock{queue};
    return cause;
  });
  for (std::size_t i = 0; i < waiters.size(); ++i) {
    auto sibling = std::make_shared<event_recorder>();
    bindings.push_back(rt.attach(
      reg.handle, {first.execution, static_cast<edge_id>(bindings.size() + 10), 0}, {1}, sibling));
    waiters[i] =
      std::async(std::launch::async, await_failure, sibling->signal(), std::ref(observing[i]));
  }
  for (auto& observer : observing)
    REQUIRE(observer.wait(2s));
  task = std::async(std::launch::async, [handle] { return handle.request_cancel(); });
  REQUIRE(task.wait_for(2s) == std::future_status::ready);
  REQUIRE(task.get());
  REQUIRE_FALSE(handle.request_cancel());
  for (auto& waiter : waiters) {
    require_observer_ready(waiter, rt, reg.handle);
    CHECK(waiter.get() == handle.cancellation_error());
  }
  CHECK(stalled.wait_for(0ms) != std::future_status::ready);
  held.unlock();
  std::move(unblock).Cancel();
  require_observer_ready(stalled, rt, reg.handle);
  CHECK(stalled.get() == handle.cancellation_error());
  forget_and_require_empty(rt, first.execution);
  CHECK(signal.failure() == handle.cancellation_error());
  CHECK_THROWS_AS(rt.attach(reg.handle, first.inbox(), {1}, consumer),
                  sirius::invalid_input_exception);
  CHECK_FALSE(handle.request_cancel());
  check_all_counters_zero(rt.stats());
}

TEST_CASE("A late terminal attachment does not consult a throwing clock or select a callback",
          "[exchange][local_runtime]")
{
  auto opts = manual_expiry_options();
  opts.now  = []() -> steady_tp { throw std::bad_alloc{}; };
  local_exchange_runtime rt(std::move(opts));
  auto [handle, cancel] = rt.register_attempt(first.execution);
  REQUIRE(cancel.request_cancel());
  check_terminal_binding(rt, handle, first.inbox(), cancel.cancellation_error());
  forget_and_require_empty(rt, first.execution);
}

TEST_CASE("A slow adapter destructor cannot monopolize the runtime batch slot",
          "[exchange][local_runtime][ownership]")
{
  isolated_gpu_space gpu;
  test_gate gate;
  auto opts                                    = manual_expiry_options();
  opts.limits.per_runtime.max_retained_batches = 1;
  local_exchange_runtime rt(std::move(opts));
  auto reg     = rt.register_attempt(first.execution);
  auto binding = rt.attach(reg.handle, first.inbox(), {1}, std::make_shared<slow_receiver>(gate));
  bool const sibling = GENERATE(false, true);
  CAPTURE(sibling);
  if (sibling)
    binding.detach();
  else
    rt.forget(first.execution);
  absl::Cleanup unblock = [&] { gate.release(); };
  REQUIRE(gate.wait_until_entered());
  stream_key key{sibling ? first.execution : execution_id{1, 43}, 1, 1, 2};
  auto active = rt.register_attempt(key.execution);
  REQUIRE(rt.accept_batch(active.handle, key, 0, {gpu.batch()}) == ingress_result::accepted);
  REQUIRE(active.cancel.request_cancel());
  REQUIRE(wait_until_ready([&] { return rt.stats().retained_batches == 0; }, 2s));
  rt.forget(key.execution);
  CHECK_FALSE(rt.wait_drained(0ms));
  REQUIRE(rt.accept_batch(rt.register_attempt(first.execution).handle, first, 0, {gpu.batch()}) ==
          ingress_result::accepted);
  std::move(unblock).Invoke();
  forget_and_require_empty(rt, first.execution);
  CHECK_FALSE(gate.timed_out.load());
}

TEST_CASE("Host end and forget racing attach, data and EOS never report a transport failure",
          "[exchange][local_runtime][lifetime]")
{
  isolated_gpu_space gpu;
  test_attempt_host host;
  auto opts = manual_expiry_options(host);
  local_exchange_runtime rt(std::move(opts));
  for (std::uint64_t round = 0; round < 8; ++round) {
    execution_id const id{0x9b, round};
    stream_key const key{id, 1, 1, 10};
    auto batch                                  = gpu.batch();
    std::weak_ptr<cucascade::data_batch> queued = batch;
    auto reg                                    = rt.register_attempt(id);
    REQUIRE(rt.accept_batch(reg.handle, key, 0, {std::move(batch)}) == ingress_result::accepted);
    auto live = gpu.batch();
    ingress_result data{}, end{};
    run_together(
      [&] {
        host.mark_ended(id);
        rt.forget(id);
      },
      [&] {
        try {
          auto binding =
            rt.attach(reg.handle, key.inbox(), {1, 2, 3}, std::make_shared<event_recorder>());
          binding.detach();
        } catch (sirius::invalid_input_exception const&) {
          // Host retirement won the race.
        }
      },
      [&] { data = rt.accept_batch(reg.handle, {id, 1, 2, 10}, 0, {std::move(live)}); },
      [&] { end = rt.accept_end(reg.handle, {id, 1, 3, 10}); });
    CHECK(data != ingress_result::failed);
    CHECK(end != ingress_result::failed);
    REQUIRE(rt.wait_drained(5s));
    CHECK(queued.expired());
    CHECK_THROWS_AS(rt.attach(reg.handle, key.inbox(), {1}, std::make_shared<event_recorder>()),
                    sirius::invalid_input_exception);
    check_all_counters_zero(rt.stats());
  }
  CHECK(gpu.bytes() == 0);
}

TEST_CASE("Host retirement invalidates concurrent prechecks before any attempt is republished",
          "[exchange][local_runtime][lifetime]")
{
  std::atomic<bool> ended{false}, armed{false};
  std::atomic<std::size_t> calls{0};
  std::array<test_gate, 3> gates;
  auto opts                  = manual_expiry_options();
  opts.host.is_attempt_ended = [&](execution_id) {
    bool const snapshot = ended.load();
    if (armed) {
      auto i = calls.fetch_add(1);
      if (i < gates.size()) { gates[i].arrive_and_wait(); }
    }
    return snapshot;
  };
  local_exchange_runtime rt(std::move(opts));
  auto id       = first.execution;
  auto reg      = rt.register_attempt(id);
  auto original = rt.attach(reg.handle, {id, 3, 1}, {}, std::make_shared<event_recorder>());
  REQUIRE(original.bound());
  auto sink = std::make_shared<event_recorder>();
  std::future<ingress_result> creator, tx;
  std::future<consumer_binding> rx;
  absl::Cleanup unblock = [&] {
    for (auto& gate : gates) {
      gate.release();
    }
  };
  armed = true;
  creator =
    std::async(std::launch::async, [&] { return rt.accept_end(reg.handle, {id, 2, 1, 1}); });
  REQUIRE(gates[0].wait_until_entered());
  rx =
    std::async(std::launch::async, [&] { return rt.attach(reg.handle, first.inbox(), {1}, sink); });
  REQUIRE(gates[1].wait_until_entered());
  tx = std::async(std::launch::async, [&] { return rt.accept_end(reg.handle, first); });
  REQUIRE(gates[2].wait_until_entered());
  ended = true;
  rt.forget(id);
  REQUIRE(rt.wait_drained(2s));
  CHECK(rt.stats().active_attempts == 0);

  // The old lookups never retry into the new generation, even with a live host.
  ended      = false;
  auto fresh = rt.register_attempt(id);
  CHECK(rt.stats().active_attempts == 1);
  gates[0].release();

  gates[1].release();
  CHECK_THROWS_AS(rx.get(), sirius::invalid_input_exception);
  gates[2].release();
  CHECK(tx.get() == ingress_result::dropped_ended);
  CHECK(rt.stats().active_attempts == 1);
  CHECK(sink->snapshot().empty());
  CHECK_THROWS_AS(sink->signal(), std::logic_error);
  CHECK(rt.forget_if_current(fresh.handle));
  CHECK(creator.get() == ingress_result::dropped_ended);
  REQUIRE(rt.wait_drained(2s));
  check_all_counters_zero(rt.stats());
}

TEST_CASE("Blocked host reporting cannot delay failure or retire a replacement",
          "[exchange][local_runtime]")
{
  test_gate gate;
  auto opts                                = manual_expiry_options();
  opts.limits.per_inbox.max_pending_events = 0;
  std::atomic<bool> retired{false};
  local_exchange_runtime* owner = nullptr;
  opts.host.on_attempt_error    = [&](auto const& report) {
    gate.arrive_and_wait();
    retired = owner->forget_if_current(report);
  };
  local_exchange_runtime rt(std::move(opts));
  owner         = &rt;
  auto old      = std::make_shared<event_recorder>();
  auto reg      = rt.register_attempt(first.execution);
  auto original = rt.attach(reg.handle, first.inbox(), {1}, old);
  auto send     = std::async(std::launch::async, [&] { return rt.accept_end(reg.handle, first); });
  absl::Cleanup release = [&] { gate.release(); };
  REQUIRE(gate.wait_until_entered());
  REQUIRE(send.wait_for(2s) == std::future_status::ready);
  REQUIRE(send.get() == ingress_result::failed);
  REQUIRE(old->signal().failure());
  rt.forget(first.execution);
  auto fresh = std::make_shared<event_recorder>();
  auto replacement =
    rt.attach(rt.register_attempt(first.execution).handle, first.inbox(), {1}, fresh);
  REQUIRE(replacement.bound());
  CHECK_FALSE(rt.wait_drained(0ms));
  std::move(release).Invoke();
  REQUIRE(rt.wait_drained(5s));
  CHECK_FALSE(retired.load());
  CHECK_FALSE(fresh->signal().failure());
  CHECK_FALSE(rt.failure(first.execution));
}

TEST_CASE("A delayed host decision retires only the reported generation",
          "[exchange][local_runtime]")
{
  local_exchange_runtime::options opts;
  opts.limits.per_inbox.max_pending_events = 0;
  test_attempt_host host;
  opts.host = host.callbacks();
  local_exchange_runtime rt(std::move(opts));
  REQUIRE(rt.accept_end(rt.register_attempt(first.execution).handle, first) ==
          ingress_result::failed);
  REQUIRE(host.wait_for_reports(1));
  auto reports = host.reports();
  REQUIRE(reports.size() == 1);
  REQUIRE(rt.forget_if_current(reports.front()));
  REQUIRE(rt.accept_end(rt.register_attempt(first.execution).handle, first) ==
          ingress_result::failed);
  REQUIRE(host.wait_for_reports(2));
  reports = host.reports();
  REQUIRE(reports.size() == 2);
  CHECK_FALSE(rt.forget_if_current(reports.front()));
  CHECK(rt.failure(first.execution) == reports.back().error);
  CHECK(rt.forget_if_current(reports.back()));
  CHECK(rt.wait_drained(5s));
}

TEST_CASE("Forget keeps the old ingress pinned while a new generation reuses the same key",
          "[exchange][local_runtime]")
{
  sirius::test::handoff_space gpu;
  test_gate gate;
  local_exchange_runtime::options opts;
  opts.hooks.on_before_inbox_publish = [&](inbox_key const&, worker_t, bool eos) {
    if (!eos) { gate.arrive_and_wait(); }
  };
  local_exchange_runtime rt(std::move(opts));
  auto reg              = rt.register_attempt(first.execution);
  auto pending          = std::async(std::launch::async, [&, batch = gpu.batch()]() mutable {
    return rt.accept_batch(reg.handle, first, 7, {std::move(batch)});
  });
  absl::Cleanup unblock = [&] { gate.release(); };
  REQUIRE(gate.wait_until_entered());
  rt.forget(first.execution);
  CHECK_FALSE(rt.wait_drained(0ms));
  auto sink        = std::make_shared<event_recorder>();
  auto replacement = rt.register_attempt(first.execution);
  CHECK_FALSE(rt.forget_if_current(reg.handle));
  auto binding = rt.attach(replacement.handle, first.inbox(), {1}, sink);
  REQUIRE(rt.accept_end(replacement.handle, first) == ingress_result::accepted);
  std::move(unblock).Invoke();
  CHECK(pending.get() == ingress_result::dropped_ended);
  REQUIRE(rt.wait_drained(5s));
  CHECK(sink->senders() == std::vector<worker_t>{1});
  CHECK(sink->count(event_kind::batch) == 0);
  CHECK(gpu.bytes() == 0);
  CHECK(rt.stats().inboxes == 1);
}

}  // namespace
