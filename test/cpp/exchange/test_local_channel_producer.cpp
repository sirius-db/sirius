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

#include "local_channel_test_utils.hpp"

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
#include <new>
#include <optional>
#include <stdexcept>
#include <utility>

namespace {
using namespace sirius::exchange;
using namespace sirius::exchange::testing;
using namespace std::chrono_literals;

TEST_CASE_METHOD(exchange_gpu_test,
                 "Sequence state across detach and failed publication",
                 "[exchange][local_channel][audit][sequence]")
{
  SECTION("detached inbox does not grow explicit sequence set unboundedly or hit explicit cap")
  {
    auto opts                                      = manual_expiry_options();
    opts.limits.per_inbox.max_explicit_positions   = 2;
    opts.limits.per_attempt.max_explicit_positions = 2;
    local_exchange_runtime rt(std::move(opts));

    execution_id const attempt{0x9c, 3};
    auto reg = rt.register_attempt(attempt);
    live_stream live(rt, reg.handle, {attempt, 1, 1, 10});

    live.sender->send(rows({1}), /*sequence=*/1);
    live.binding.detach();

    // Producer keeps sending many distinct explicit sequence numbers after detach: all drop
    // cleanly.
    for (std::uint64_t seq = 2; seq <= 64; ++seq) {
      REQUIRE_NOTHROW(live.sender->send(rows({static_cast<std::int64_t>(seq)}), seq));
    }
    CHECK(rt.stats().explicit_positions == 1);
    forget_and_require_empty(rt, attempt);
  }

  SECTION("First publication faults preserve the retry position and original deadline")
  {
    enum class fault { deadline, finish_then_clock, publish_retry, publish_expire };
    auto mode = GENERATE(
      fault::deadline, fault::finish_then_clock, fault::publish_retry, fault::publish_expire);
    CAPTURE(mode);
    bool eos     = mode == fault::finish_then_clock;
    bool publish = mode == fault::publish_retry || mode == fault::publish_expire;
    fake_clock clock;
    test_attempt_host host;
    auto opts                           = expiry_options(host, clock, 5s);
    opts.limits.per_attempt.max_inboxes = 1;
    bool fail_deadline = !publish, fail_clock = false, fail_publish = publish;
    opts.host.attempt_deadline = [&](execution_id) -> std::optional<steady_tp> {
      if (std::exchange(fail_deadline, false)) throw std::bad_alloc{};
      return std::nullopt;
    };
    opts.now = [&] {
      if (std::exchange(fail_clock, false)) throw std::bad_alloc{};
      return clock.now();
    };
    opts.hooks.on_before_inbox_publish = [&](inbox_key const&, worker_t, bool) {
      if (std::exchange(fail_publish, false)) throw std::bad_alloc{};
    };
    local_exchange_runtime rt(std::move(opts));
    stream_key key{{0x9e, 40}, 1, 1, 10};
    auto reg  = rt.register_attempt(key.execution);
    auto ch   = rt.open_local(reg.handle, key);
    auto rec  = std::make_shared<event_recorder>();
    auto send = [&] {
      if (eos)
        ch->finish();
      else
        ch->send(rows({11}));
    };
    REQUIRE_THROWS_AS(send(), std::bad_alloc);
    auto stats = rt.stats();
    CHECK(stats.inboxes == static_cast<unsigned>(publish));
    check_no_queued_data(stats);
    REQUIRE_FALSE(rt.failure(key.execution));
    if (eos) {
      fail_clock = true;
      CHECK_THROWS_AS(rt.attach(reg.handle, key.inbox(), {1}, rec), std::bad_alloc);
      CHECK_THROWS_AS(rec->signal(), std::logic_error);
    }
    if (publish) {
      clock.advance(4s);
      rt.expire();
    } else {
      rt.expire(steady_tp::max());
      CHECK(rt.stats().inboxes == 0);
    }
    REQUIRE_FALSE(rt.failure(key.execution));
    if (mode == fault::publish_expire) {
      clock.advance(1s);
      rt.expire();
      REQUIRE(rt.failure(key.execution));
      CHECK_THAT(error_text(rt.failure(key.execution)),
                 Catch::Matchers::ContainsSubstring("timeout"));
      rt.expire();
      CHECK(host.require_single_report().error == rt.failure(key.execution));
      CHECK(rt.stats().inboxes == 1);
    } else {
      REQUIRE_NOTHROW(send());
      auto binding = rt.attach(reg.handle, key.inbox(), {1}, rec);
      REQUIRE(rec->snapshot().size() == 1);
      auto event = rec->pop_expected(eos ? event_kind::end : event_kind::batch);
      if (!eos) CHECK(event.sequence == 0);
      CHECK(host.reports().empty());
    }
    forget_and_require_empty(rt, key.execution);
  }

  SECTION("a late failure of sequence 0 cannot leave a clean stream starting at 1")
  {
    test_attempt_host host;
    auto opts = manual_expiry_options(host);
    test_gate gate;
    std::atomic<bool> armed{false};
    std::exception_ptr cause;
    auto pause_first = [&] {
      if (armed.exchange(false)) {
        gate.arrive_and_wait();
        std::rethrow_exception(cause);
      }
    };
    SECTION("deadline lookup runs out of memory before creating the inbox")
    {
      cause                      = std::make_exception_ptr(std::bad_alloc{});
      opts.host.attempt_deadline = [&](execution_id) -> std::optional<steady_tp> {
        pause_first();
        return std::nullopt;
      };
    }
    SECTION("publication fails after inbox creation")
    {
      cause                              = make_error("original failure");
      opts.hooks.on_before_inbox_publish = [&](auto const&, auto, bool) { pause_first(); };
    }

    local_exchange_runtime rt(std::move(opts));
    execution_id const id{0x9f, 30};
    auto reg     = rt.register_attempt(id);
    auto ch      = rt.open_local(reg.handle, {id, 1, 1, 1});
    auto sibling = std::make_shared<event_recorder>();
    auto bound   = rt.attach(reg.handle, {id, 2, 1}, {1}, sibling);
    auto b0 = gpu.batch(1), b1 = gpu.batch(2);
    armed                 = true;
    auto sender           = std::async(std::launch::async, [&] {
      try {
        ch->send(std::move(b0));
      } catch (...) {
        return std::current_exception();
      }
      return std::exception_ptr{};
    });
    absl::Cleanup unblock = [&] { gate.release(); };
    REQUIRE(gate.wait_until_entered());
    ch->send(std::move(b1));
    REQUIRE(rt.stats().pending_events == 1);
    std::move(unblock).Invoke();
    CHECK(sender.get() == cause);
    CHECK(rt.failure(id) == cause);
    CHECK(host.require_single_report().error == cause);
    REQUIRE(sibling->signal().failure());
    CHECK(sibling->signal().failure() == cause);
    check_terminal_binding(rt, reg.handle, {id, 1, 1}, cause);
    bound.detach();
    forget_and_require_empty(rt, id);
  }

  check_released();
}

TEST_CASE_METHOD(exchange_gpu_test,
                 "Host cancellation committed before enqueue failure governs sender outcome",
                 "[exchange][local_channel]")
{
  test_gate gate;
  bool injected                = false;
  auto opts                    = manual_expiry_options();
  opts.hooks.on_before_enqueue = [&](auto const&, auto, bool) {
    gate.arrive_and_wait();
    injected = true;
    throw std::bad_alloc{};
  };
  local_exchange_runtime rt(std::move(opts));

  stream_key const key{{0x9f, 40}, 1, 1, 10};
  auto reg       = rt.register_attempt(key.execution);
  auto ch        = rt.open_local(reg.handle, key);
  auto rec       = std::make_shared<event_recorder>();
  auto binding   = rt.attach(reg.handle, key.inbox(), {1}, rec);
  auto cancel    = reg.cancel;
  auto const err = cancel.cancellation_error();

  int mode = 0;
  SECTION("finish returns cleanly when host stop commits first") { mode = 0; }
  SECTION("send rethrows canonical host stop when enqueue fails late") { mode = 1; }
  SECTION("producer admission preserves the first host failure") { mode = 2; }
  auto sending = std::async(std::launch::async, [&]() -> std::exception_ptr {
    rmm::cuda_set_device_raii const dev{rmm::cuda_device_id{0}};
    try {
      if (mode == 0) {
        ch->finish();
      } else if (mode == 1) {
        ch->send(rows({11}));
      } else {
        if (ch->try_send_from([&] { return prepare_local_handoff(rows({11})); }) ==
            ingress_result::failed)
          return rt.failure(key.execution);
      }
    } catch (...) {
      return std::current_exception();
    }
    return {};
  });
  // Cancellation must finish before the sender releases the inbox lock.
  // Unblock the hook before either future is joined, including on assertion failure.
  std::future<void> stopping;
  absl::Cleanup release = [&] { gate.release(); };
  REQUIRE(gate.wait_until_entered());
  stopping = std::async(std::launch::async, [&] { cancel.request_cancel(); });
  REQUIRE(stopping.wait_for(2s) == std::future_status::ready);
  REQUIRE(rt.failure(key.execution) == err);
  std::move(release).Invoke();

  auto const caught = sending.get();
  stopping.get();
  REQUIRE(injected);
  REQUIRE(rec->signal().failure());
  CHECK(rec->signal().failure() == err);
  CHECK(rt.failure(key.execution) == err);
  if (mode == 0) {
    CHECK_FALSE(caught);
  } else {
    CHECK(caught == err);
  }

  binding.detach();
  forget_and_require_empty(rt, key.execution);
  check_released();
}

TEST_CASE("Local capacity refusal leaves the producer and automatic sequence untouched",
          "[exchange][local_channel][capacity]")
{
  isolated_gpu_space gpu;
  saturated_background pool;
  local_exchange_runtime rt(pool.opts);
  stream_key second{{112, 92}, 1, 1, 2};
  auto reg                                      = rt.register_attempt(second.execution);
  auto sender                                   = rt.open_local(reg.handle, second);
  auto owner                                    = gpu.batch();
  std::weak_ptr<cucascade::data_batch> original = owner;
  auto sink                                     = std::make_shared<event_recorder>();
  capacity_waiter waiter{reg.handle};
  CHECK(sender->try_send(owner, 18, &waiter) == ingress_result::would_block);
  channel& api = *sender;
  CHECK_THROWS_AS(api.send(std::move(owner)), exchange_would_block);
  check_same_owner(owner, original);
  prepared_local_batch raw{owner};
  CHECK_THROWS_AS(sender->send_prepared(std::move(raw)), exchange_would_block);
  check_same_owner(raw.batch, original);
  auto proof = sirius::gpu_handoff::validated_local_batch::validate(std::move(raw));
  CHECK_THROWS_AS(sender->send_prepared(std::move(proof)), exchange_would_block);
  check_same_owner(proof.view().batch, original);
  CHECK_FALSE(rt.failure(second.execution));
  CHECK(rt.stats().pending_events == 0);
  CHECK(rt.stats().inboxes == 0);
  CHECK(rt.stats().explicit_positions == 0);
  pool.occupied.release();
  auto registration = rt.attach(reg.handle, second.inbox(), {1}, sink);
  REQUIRE(sender->try_send(owner, {}, &waiter) == ingress_result::accepted);
  CHECK_FALSE(owner);
  sender->send_prepared(std::move(proof));
  for (unsigned i = 0; i < 2; ++i) {
    auto event = sink->pop_expected(event_kind::batch);
    CHECK(event.sequence == i);
    check_same_owner(event.data, original);
  }
  forget_and_require_empty(rt, second.execution);
}

TEST_CASE("Capacity refusal protects a temporary writer and never waits on a retained producer",
          "[exchange][local_channel][capacity][writer_ordering]")
{
  isolated_gpu_space gpu;
  auto opts       = manual_expiry_options();
  opts.background = make_exchange_background(1);
  local_exchange_runtime rt(opts);
  occupied_capacity occupied(opts);
  stream_key key{{105, 2}, 1, 1, 2};
  auto sender = rt.open_local(rt.register_attempt(key.execution).handle, key);
  SECTION("owned temporary")
  {
    CHECK_THROWS_AS(sirius::test::check_pending_writer_release(
                      gpu, [&](auto batch) { sender->send(std::move(batch)); }),
                    exchange_would_block);
  }
  SECTION("untrusted temporary")
  {
    CHECK_THROWS_AS(
      sirius::test::check_pending_writer_release(
        gpu, [&](auto batch) { sender->send_prepared(prepared_local_batch{std::move(batch)}); }),
      exchange_would_block);
  }
  SECTION("named source")
  {
    sirius::test::with_pending_writer(gpu, [&](auto batch, auto&, auto& gate, auto check_release) {
      auto task             = std::async(std::launch::async, [&] {
        if (sender->try_send(batch) != ingress_result::would_block) return false;
        try {
          sender->send(std::move(batch));
        } catch (exchange_would_block const&) {
          return bool(batch);
        }
        return false;
      });
      absl::Cleanup unblock = [&] { gate.open(); };
      REQUIRE(task.wait_for(2s) == std::future_status::ready);
      CHECK(task.get());
      check_release();
    });
  }
  CHECK_FALSE(rt.failure(key.execution));
  CHECK(rt.stats().pending_events == 0);
  CHECK(rt.stats().explicit_positions == 0);
}

TEST_CASE("Named channel publication preserves its pending writer on detach or cancellation",
          "[exchange][local_channel][capacity][writer_ordering]")
{
  check_named_publication([](auto& rt, auto const& reg, auto key, auto& input) {
    return rt.open_local(reg.handle, key)->try_send(input.batch);
  });
}

TEST_CASE("Discarding a probe or invalid input leaves capacity for a real subscriber",
          "[exchange][local_channel][capacity]")
{
  bool local   = GENERATE(false, true);
  bool invalid = GENERATE(false, true);
  isolated_gpu_space gpu;
  auto opts       = manual_expiry_options();
  opts.background = make_exchange_background(1);
  local_exchange_runtime rt(opts);
  occupied_capacity occupied(opts);
  stream_key old{{910, 1}, 1, 1, 2}, next{{910, 2}, 1, 1, 2};
  auto old_reg = rt.register_attempt(old.execution);
  prepared_local_batch input{invalid ? nullptr : gpu.batch()};
  if (local) {
    auto ch = rt.open_local(old_reg.handle, old);
    if (invalid)
      CHECK_THROWS_AS(ch->send(std::move(input.batch)), sirius::invalid_input_exception);
    else
      CHECK(ch->try_send(input.batch) == ingress_result::would_block);
  } else if (invalid) {
    CHECK_THROWS_AS(rt.accept_batch(old_reg.handle, old, 0, std::move(input)),
                    sirius::invalid_input_exception);
  } else {
    CHECK(rt.try_accept_batch(old_reg.handle, old, 0, input) == ingress_result::would_block);
  }
  auto next_reg = rt.register_attempt(next.execution);
  capacity_waiter peer{next_reg.handle};
  input.batch = gpu.batch();
  REQUIRE(rt.try_accept_batch(next_reg.handle, next, 0, input, &peer) ==
          ingress_result::would_block);
  occupied.release();
  REQUIRE(rt.try_accept_batch(next_reg.handle, next, 0, input, &peer) == ingress_result::accepted);
  CHECK_FALSE(rt.failure(old.execution));
}

TEST_CASE("Producer retry preserves its source and rechecks sequence and terminal state",
          "[exchange][local_channel][capacity][exchange_producer]")
{
  enum class outcome { probe, accepted, cancelled, detached, competing_direct };
  auto action = GENERATE(outcome::probe,
                         outcome::accepted,
                         outcome::cancelled,
                         outcome::detached,
                         outcome::competing_direct);
  CAPTURE(action);
  isolated_gpu_space gpu;
  saturated_background pool;
  stream_key k{{857, 1}, 1, 1, 2};
  std::optional<attempt_cancel_handle> handle;
  recording_endpoint endpoint;
  std::function<void()> compete;
  pool.opts.hooks.on_before_inbox_publish = [&](auto const&, auto, bool) {
    if (auto publish = std::exchange(compete, {})) publish();
    if (action == outcome::cancelled) handle->request_cancel();
    if (action == outcome::detached) endpoint.binding.detach();
  };
  local_exchange_runtime rt(pool.opts);
  auto reg         = rt.register_attempt(k.execution);
  handle           = reg.cancel;
  bool const probe = action == outcome::probe;
  if (!probe) endpoint.attach(rt, reg.handle, k);
  auto ch = rt.open_local(reg.handle, k);
  std::atomic<bool> illegal{};
  auto view = make_thread_bound_view_batch(gpu.batch(), gpu.space, gpu.stream, illegal);
  std::weak_ptr<cucascade::data_batch> original = view;
  capacity_waiter waiter{reg.handle};
  unsigned calls = 0;
  auto attempt   = [&](std::uint64_t position = 9) {
    auto result = ch->try_send_from(
      [&] {
        ++calls;
        return sirius::test::producer_copy(view, gpu.space, gpu.stream);
      },
      position,
      probe ? nullptr : &waiter);
    if (result == ingress_result::accepted) view.reset();
    return result;
  };
  auto const before = gpu.bytes();
  REQUIRE(attempt() == ingress_result::would_block);
  if (probe) {
    CHECK(rt.stats().inboxes == 0);
    CHECK(attempt() == ingress_result::would_block);
  }
  check_same_owner(view, original);
  CHECK(gpu.bytes() == before);
  CHECK_FALSE(rt.failure(k.execution));
  CHECK(calls == 0);
  pool.occupied.release();
  if (probe) {
    REQUIRE(attempt() == ingress_result::accepted);
    CHECK_FALSE(view);
    CHECK(rt.stats().explicit_positions == 1);
  } else if (action == outcome::competing_direct) {
    // Interleave after production but before the publication lock.
    prepared_local_batch direct{gpu.batch()};
    std::optional<ingress_result> landed;
    compete = [&] { landed = rt.try_accept_batch(reg.handle, k, 9, direct); };
    REQUIRE_THROWS_AS(attempt(), sirius::invalid_input_exception);
    REQUIRE(landed == ingress_result::accepted);
    CHECK_FALSE(direct.batch);
    check_same_owner(view, original);
    CHECK_FALSE(rt.failure(k.execution));
    CHECK(endpoint.sink->pop_expected(event_kind::batch).sequence == 9);
    CHECK(endpoint.sink->count(event_kind::batch) == 0);
    CHECK(rt.stats().explicit_positions == 1);
    CHECK(rt.stats().resident_gpu_bytes == 0);
    REQUIRE(attempt(10) == ingress_result::accepted);
    CHECK_FALSE(view);
    CHECK(endpoint.sink->pop_expected(event_kind::batch).sequence == 10);
  } else {
    auto actual = attempt();
    if (action == outcome::accepted) {
      REQUIRE(actual == ingress_result::accepted);
      CHECK_FALSE(view);
      CHECK(endpoint.sink->pop_expected(event_kind::batch).sequence == 9);
    } else {
      CHECK(actual == (action == outcome::cancelled ? ingress_result::failed
                                                    : ingress_result::dropped_detached));
      check_same_owner(view, original);
      CHECK(endpoint.sink->count(event_kind::batch) == 0);
      view.reset();
    }
    CHECK(rt.stats().retained_batches == 0);
    CHECK(rt.stats().resident_gpu_bytes == 0);
  }
  forget_and_require_empty(rt, k.execution);
  CHECK_FALSE(illegal.load());
  CHECK(gpu.bytes() == 0);
}

TEST_CASE("A cancelled send never starts a producer or waits for its pending writer",
          "[exchange][local_channel][writer_ordering][capacity]")
{
  isolated_gpu_space gpu;
  local_exchange_runtime rt(manual_expiry_options());
  stream_key k{{919, 2}, 1, 1, 2};
  auto reg    = rt.register_attempt(k.execution);
  auto sender = rt.open_local(reg.handle, k);
  REQUIRE(reg.cancel.request_cancel());
  sirius::test::with_pending_writer(gpu, [&](auto batch, auto&, auto& gate, auto check) {
    bool called = false;
    test_signal done;
    auto watchdog         = std::async(std::launch::async, [&] {
      if (done.wait(2s)) return false;
      gate.open();
      return true;
    });
    absl::Cleanup release = [&] {
      done.signal();
      gate.open();
    };
    auto result = sender->try_send_from([&] {
      called = true;
      return prepare_local_handoff(std::move(batch));
    });
    done.signal();
    REQUIRE_FALSE(watchdog.get());
    CHECK(result == ingress_result::failed);
    CHECK_FALSE(called);
    REQUIRE(batch);
    check();
  });
}

TEST_CASE("Producer capacity spans sibling streams and wakes on rollback before publication",
          "[exchange][local_channel][exchange_producer][capacity]")
{
  isolated_gpu_space gpu;
  auto opts                              = manual_expiry_options();
  opts.max_pending_producers_per_attempt = 0;
  REQUIRE_THROWS_AS(local_exchange_runtime{opts}, sirius::invalid_input_exception);
  opts.max_pending_producers_per_attempt = 1;
  local_exchange_runtime rt(opts);
  auto reg    = rt.register_attempt({242, 6});
  auto first  = rt.open_local(reg.handle, reg.handle.stream(1, 0, 0));
  auto second = rt.open_local(reg.handle, reg.handle.stream(2, 0, 0));
  capacity_waiter waiter{reg.handle};
  auto const version = waiter.snapshot();
  test_gate gate;
  auto pending          = std::async(std::launch::async, [&] {
    return first->try_send_from([&]() -> sirius::gpu_handoff::validated_local_batch {
      gate.arrive_and_wait();
      throw std::bad_alloc{};
    });
  });
  absl::Cleanup unblock = [&] { gate.release(); };
  REQUIRE(gate.wait_until_entered());
  unsigned calls = 0;
  auto produce   = [&] {
    ++calls;
    return prepare_local_handoff(gpu.batch());
  };
  REQUIRE(second->try_send_from(produce, 9, &waiter) == ingress_result::would_block);
  CHECK(calls == 0);
  CHECK(rt.stats().inboxes == 0);
  CHECK(waiter.snapshot() == version);
  std::move(unblock).Invoke();
  REQUIRE_THROWS_AS(pending.get(), std::bad_alloc);
  REQUIRE(waiter.snapshot() != version);
  REQUIRE_FALSE(rt.failure(reg.handle.stream(1, 0, 0).execution));
  CHECK(rt.stats().inboxes == 0);
  REQUIRE(second->try_send_from(produce, 9, &waiter) == ingress_result::accepted);
  REQUIRE_THROWS_AS(second->try_send_from(produce, 9), sirius::invalid_input_exception);
  second->finish();
  CHECK(second->try_send_from(produce, 10) == ingress_result::failed);
  CHECK(calls == 1);
  forget_and_require_empty(rt, {242, 6});
}

TEST_CASE("Committed producers release all four slots before synchronous delivery",
          "[exchange][local_channel][capacity][exchange_producer]")
{
  isolated_gpu_space gpu;
  auto opts                   = manual_expiry_options();
  constexpr std::size_t slots = 4;
  REQUIRE(opts.max_pending_producers_per_attempt == slots);
  local_exchange_runtime rt(opts);
  auto reg = rt.register_attempt({242, 7});
  std::array<test_gate, slots> gates;
  std::array<recording_endpoint, slots> receivers;
  std::array<std::future<ingress_result>, slots> deliveries;
  absl::Cleanup unblock = [&] {
    for (auto& gate : gates)
      gate.release();
  };
  for (unsigned i = 0; i < slots; ++i) {
    auto key                         = reg.handle.stream(i + 1, 1, 0);
    receivers[i].sink->on_batch_hook = [&, i](auto, auto, auto const&) {
      gates[i].block_release();
    };
    receivers[i].attach(rt, reg.handle, key);
    auto ch = rt.open_local(reg.handle, key);
    deliveries[i] =
      std::async(std::launch::async, [ch = std::move(ch), batch = gpu.batch()]() mutable {
        return ch->try_send_from([&] { return prepare_local_handoff(std::move(batch)); });
      });
    REQUIRE(gates[i].wait_until_entered());
  }
  // All four callbacks still hold their GPU charges. A fifth stream can
  // supply the data they need without waiting for any callback to finish.
  REQUIRE(rt.stats().retained_batches == slots);
  auto next = rt.open_local(reg.handle, reg.handle.stream(5, 1, 0));
  REQUIRE(next->try_send_from([&] { return prepare_local_handoff(gpu.batch()); }) ==
          ingress_result::accepted);
  REQUIRE(rt.stats().retained_batches == slots + 1);
  std::move(unblock).Invoke();
  for (unsigned i = 0; i < slots; ++i) {
    CHECK(deliveries[i].get() == ingress_result::accepted);
    CHECK_FALSE(gates[i].timed_out.load());
    CHECK(receivers[i].sink->count(event_kind::batch) == 1);
  }
  CHECK(rt.stats().retained_batches == 1);
  forget_and_require_empty(rt, {242, 7});
}

TEST_CASE("A rejected producer retains its turn until the unadopted GPU owner is released",
          "[exchange][local_channel][exchange_producer][capacity]")
{
  constexpr stream_key key{{901, 1}, 1, 1, 2};
  isolated_gpu_space gpu;
  bool const detached = GENERATE(false, true);
  CAPTURE(detached);
  auto opts                              = manual_expiry_options();
  opts.background                        = make_exchange_background(1);
  opts.max_pending_producers_per_attempt = 1;
  if (!detached) opts.limits.per_inbox.max_resident_gpu_bytes = 255;
  local_exchange_runtime rt(opts);
  auto reg = rt.register_attempt(key.execution);
  auto ch  = rt.open_local(reg.handle, key);
  recording_endpoint endpoint;
  if (detached) endpoint.attach(rt, reg.handle, key);
  // Detach leaves the same generation live. A budget failure stops it,
  // so a different generation probes the sole retirement permit instead.
  auto peer  = detached ? reg.handle : rt.register_attempt({906, 1}).handle;
  auto other = rt.open_local(peer, peer.stream(2, 1, 2));
  test_gate gate;
  auto sending          = std::async(std::launch::async, [&] {
    return ch->try_send_from([&] {
      if (detached) endpoint.binding.detach();
      auto owner = gpu.batch();
      gpu.stream.synchronize();
      auto* raw = owner.get();
      return prepare_local_handoff({raw, [&, keep = std::move(owner)](auto*) mutable {
                                      gate.block_release();
                                      keep.reset();
                                    }});
    });
  });
  absl::Cleanup unblock = [&] { gate.release(); };
  REQUIRE(gate.wait_until_entered());
  REQUIRE(bool(rt.failure(key.execution)) == !detached);
  CHECK(rt.stats().resident_gpu_bytes == 0);
  CHECK(gpu.bytes() > 0);
  unsigned calls = 0;
  auto produce   = [&] {
    ++calls;
    return prepare_local_handoff(gpu.batch());
  };
  CHECK(other->try_send_from(produce) == ingress_result::would_block);
  CHECK(calls == 0);
  std::move(unblock).Invoke();
  CHECK(sending.get() == (detached ? ingress_result::dropped_detached : ingress_result::failed));
  REQUIRE_FALSE(gate.timed_out.load());
  CHECK(gpu.bytes() == 0);
  if (detached) {
    REQUIRE(other->try_send_from(produce) == ingress_result::accepted);
    CHECK(calls == 1);
    forget_and_require_empty(rt, key.execution);
    return;
  }
  // A protocol violation on a different stream wins before producing or
  // consulting its byte budget. The slot is available after the release.
  auto binding = rt.attach(peer, other->key().inbox(), {2}, std::make_shared<event_recorder>());
  CHECK(other->try_send_from(produce) == ingress_result::failed);
  CHECK(calls == 0);
  REQUIRE(rt.failure({906, 1}));
  CHECK_THROWS_WITH(std::rethrow_exception(rt.failure({906, 1})),
                    Catch::Matchers::ContainsSubstring("undeclared sender"));
}

TEST_CASE("Only a local send's own capacity refusal permits retry",
          "[exchange][local_channel][capacity][send_error]")
{
  enum class cause { stored, deadline, host_lookup, full };
  enum class api { send, prepared, validated };
  auto const why   = GENERATE(cause::stored, cause::deadline, cause::host_lookup, cause::full);
  auto const entry = GENERATE(api::send, api::prepared, api::validated);
  CAPTURE(why, entry);
  isolated_gpu_space gpu;
  auto opts                  = manual_expiry_options();
  opts.background            = make_exchange_background(1);
  bool armed                 = false;
  opts.host.attempt_deadline = [&](execution_id) -> std::optional<steady_tp> {
    if (why == cause::deadline && std::exchange(armed, false)) throw exchange_would_block{};
    return std::nullopt;
  };
  opts.host.is_attempt_ended = [&](execution_id) {
    if (why == cause::host_lookup && std::exchange(armed, false)) throw exchange_would_block{};
    return false;
  };
  local_exchange_runtime rt(opts);
  auto a      = rt.register_attempt({41, 1});
  auto b      = rt.register_attempt({42, 2});
  auto first  = rt.open_local(a.handle, a.handle.stream(1, 1, 0));
  auto second = rt.open_local(b.handle, b.handle.stream(1, 1, 0));
  auto sink   = std::make_shared<event_recorder>();
  consumer_binding binding;
  auto other = gpu.batch(91);
  std::exception_ptr original;
  if (why == cause::stored) {
    // A still owns the only retirement slot when its receiver sends on B.
    sink->on_batch_hook = [&](auto, auto, auto const&) {
      try {
        second->send(std::move(other), 91);
      } catch (exchange_would_block const&) {
        original = std::current_exception();
        throw;
      }
    };
    binding = rt.attach(a.handle, first->key().inbox(), {1}, sink);
    first->send(gpu.batch(10), 10);
    REQUIRE(original);
    REQUIRE(other);
    REQUIRE(rt.failure(first->key().execution) == original);
  } else if (why == cause::full) {
    second->send(std::move(other), 91);
  }

  auto owner                                    = gpu.batch(11);
  std::weak_ptr<cucascade::data_batch> expected = owner;
  prepared_local_batch prepared{};
  std::optional<sirius::gpu_handoff::validated_local_batch> proof;
  if (entry == api::prepared) prepared.batch = std::move(owner);
  if (entry == api::validated) proof.emplace(prepare_local_handoff(std::move(owner)));
  auto send = [&] {
    if (entry == api::send)
      first->send(std::move(owner), 11);
    else if (entry == api::prepared)
      first->send_prepared(std::move(prepared), 11);
    else
      first->send_prepared(std::move(*proof), 11);
  };
  armed = true;
  if (why == cause::full) {
    REQUIRE_THROWS_AS(send(), exchange_would_block);
    REQUIRE_FALSE(expected.expired());
    auto receiver = std::make_shared<event_recorder>();
    auto attached = rt.attach(b.handle, second->key().inbox(), {1}, receiver);
    REQUIRE(receiver->selected_batches == 1);
    REQUIRE_NOTHROW(send());
  } else {
    bool nested = false;
    try {
      send();
    } catch (sirius::internal_exception const& error) {
      try {
        std::rethrow_if_nested(error);
      } catch (exchange_would_block const&) {
        nested = true;
        if (original) CHECK(std::current_exception() == original);
      }
    }
    REQUIRE(nested);
    CHECK(rt.failure(first->key().execution) == original);
    if (why == cause::stored) {
      CHECK(sink->signal().failure() == original);
      CHECK(sink->selected_batches == 1);
      CHECK(rt.stats().explicit_positions == 1);
      return;
    }
    CHECK(rt.stats().explicit_positions == 0);
    // A throwing host lookup leaves this attempt live and the position available.
    REQUIRE_NOTHROW(first->send(gpu.batch(11), 11));
  }
  binding = rt.attach(a.handle, first->key().inbox(), {1}, sink);
  REQUIRE(sink->selected_batches == 1);
  auto event = sink->pop_expected(event_kind::batch);
  CHECK(event.sequence == 11);
  if (why == cause::full) check_same_owner(event.data, expected);
}

TEST_CASE("An inbox cannot expose an output before returning its production slot",
          "[exchange][local_channel][capacity][exchange_producer]")
{
  bool const already_draining = GENERATE(false, true);
  CAPTURE(already_draining);
  isolated_gpu_space gpu;
  test_gate published, prior;
  test_signal done;
  auto opts                              = manual_expiry_options();
  opts.background                        = make_exchange_background(1);
  opts.max_pending_producers_per_attempt = 1;
  opts.hooks.on_after_batch_enqueue = [&](inbox_key const& key, std::uint64_t sequence) noexcept {
    if (key.edge == 1 && sequence == 10) published.block_release();
  };
  local_exchange_runtime rt(opts);
  auto reg      = rt.register_attempt({43, 1});
  auto x        = rt.open_local(reg.handle, reg.handle.stream(1, 1, 0));
  auto y        = rt.open_local(reg.handle, reg.handle.stream(2, 1, 0));
  auto sink     = std::make_shared<event_recorder>();
  auto previous = gpu.batch(9), current = gpu.batch(10), next = gpu.batch(20);
  unsigned calls        = 0;
  ingress_result result = ingress_result::failed;
  sink->on_batch_hook   = [&](auto, auto sequence, auto const&) {
    if (sequence == 9) {
      prior.arrive_and_wait();
      return;
    }
    result = y->try_send_from(
      [&] {
        ++calls;
        return prepare_local_handoff(std::move(next));
      },
      20);
    done.signal();
  };
  consumer_binding binding;
  std::future<void> draining;
  std::future<ingress_result> sender;
  absl::Cleanup resume = [&] {
    published.release();
    prior.release();
  };
  if (already_draining) {
    binding  = rt.attach(reg.handle, x->key().inbox(), {1}, sink);
    draining = std::async(std::launch::async, [&] { x->send(std::move(previous), 9); });
    REQUIRE(prior.wait_until_entered());
  }
  sender = std::async(std::launch::async, [&] {
    return x->try_send_from([&] { return prepare_local_handoff(std::move(current)); }, 10);
  });
  REQUIRE(published.wait_until_entered());
  if (already_draining)
    prior.release();
  else
    binding = rt.attach(reg.handle, x->key().inbox(), {1}, sink);
  REQUIRE(done.wait(4s));
  if (already_draining) draining.get();
  CHECK(result == ingress_result::accepted);
  CHECK(calls == 1);
  published.release();
  REQUIRE(sender.get() == ingress_result::accepted);
  REQUIRE_FALSE(published.timed_out.load());
  auto dest     = std::make_shared<event_recorder>();
  auto attached = rt.attach(reg.handle, y->key().inbox(), {1}, dest);
  REQUIRE(dest->selected_batches == 1);
  CHECK(dest->pop_expected(event_kind::batch).sequence == 20);
}

}  // namespace
