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

#include <atomic>
#include <chrono>
#include <cstddef>
#include <future>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using namespace sirius::exchange;
using namespace sirius::exchange::testing;
using namespace std::chrono_literals;

constexpr stream_key first{{1, 42}, 5, 1, 0};

TEST_CASE("Only the registered generation admits frames before a receiver window",
          "[exchange][local_runtime][registration]")
{
  static_assert(!std::is_default_constructible_v<attempt_handle>);
  static_assert(!std::is_invocable_v<decltype(&local_exchange_runtime::accept_end),
                                     local_exchange_runtime&,
                                     stream_key>);
  static_assert(!std::is_convertible_v<attempt_handle, attempt_cancel_handle>);
  isolated_gpu_space gpu;
  auto opts                           = manual_expiry_options();
  opts.background                     = make_exchange_background(1);
  opts.limits.per_runtime.max_inboxes = 1;
  local_exchange_runtime rt(opts), foreign(opts);
  REQUIRE_THROWS(rt.register_attempt({}));
  auto [handle, cancel] = rt.register_attempt(first.execution);
  auto old              = handle;
  auto wrong            = first;
  ++wrong.execution.lo;
  REQUIRE_THROWS(foreign.accept_end(handle, first));
  REQUIRE_THROWS(rt.accept_end(handle, wrong));
  check_all_counters_zero(foreign.stats());
  check_empty_registration(rt);
  prepared_local_batch frame{gpu.batch()};
  REQUIRE(rt.try_accept_batch(handle, first, 0, frame) == ingress_result::accepted);
  REQUIRE_FALSE(frame.batch);
  REQUIRE(rt.accept_end(handle, first) == ingress_result::accepted);
  REQUIRE(rt.forget_if_current(handle));
  REQUIRE(rt.wait_drained(3s));
  check_all_counters_zero(rt.stats());
  auto next = rt.register_attempt(first.execution);
  CHECK_FALSE(cancel.request_cancel());
  CHECK_FALSE(rt.forget_if_current(old));
  frame.batch    = gpu.batch();
  auto* original = frame.batch.get();
  CHECK(rt.try_accept_batch(old, first, 0, frame) == ingress_result::dropped_ended);
  CHECK(frame.batch.get() == original);
  CHECK(rt.accept_end(old, first) == ingress_result::dropped_ended);
  auto rec = std::make_shared<event_recorder>();
  CHECK_THROWS(rt.attach(old, first.inbox(), {1}, rec));
  check_empty_registration(rt);
  REQUIRE(rt.try_accept_batch(next.handle, first, 0, frame) == ingress_result::accepted);
  auto binding = rt.attach(next.handle, first.inbox(), {1}, rec);
  CHECK(rec->pop_expected(event_kind::batch).data.get() == original);
  CHECK(rec->snapshot().empty());
  CHECK_FALSE(rec->signal().stopped());
  forget_and_require_empty(rt, first.execution);
}

TEST_CASE("Host lookup failure after registration cannot strand an operation or publish an inbox",
          "[exchange][local_runtime][registration]")
{
  isolated_gpu_space gpu;
  bool error = false, ended = false;
  auto opts                  = manual_expiry_options();
  opts.host.is_attempt_ended = [&](execution_id) {
    if (error) throw std::bad_alloc{};
    return ended;
  };
  local_exchange_runtime rt(opts);
  auto reg = rt.register_attempt(first.execution);
  auto rec = std::make_shared<event_recorder>();
  prepared_local_batch input{gpu.batch()};
  error = true;
  CHECK_THROWS_AS(rt.attach(reg.handle, first.inbox(), {1}, rec), std::bad_alloc);
  CHECK_THROWS_AS(rt.accept_end(reg.handle, first), std::bad_alloc);
  CHECK_THROWS_AS(rt.try_accept_batch(reg.handle, first, 0, input), std::bad_alloc);
  error = false;
  ended = true;
  CHECK(rt.accept_end(reg.handle, first) == ingress_result::dropped_ended);
  CHECK(rt.try_accept_batch(reg.handle, first, 0, input) == ingress_result::dropped_ended);
  CHECK_THROWS(rt.attach(reg.handle, first.inbox(), {1}, rec));
  REQUIRE(input.batch);
  check_empty_registration(rt);
  forget_and_require_empty(rt, first.execution);
}

TEST_CASE("A batch offer transfers the original owner once into an empty downstream slot",
          "[exchange][local_runtime][ownership]")
{
  using batch_ptr = std::shared_ptr<cucascade::data_batch>;
  static_assert(!std::is_move_constructible_v<batch_offer>);
  static_assert(!std::is_copy_constructible_v<batch_offer>);
  isolated_gpu_space gpu;
  batch_ptr accepted;
  auto other = gpu.batch();
  batch_ptr null_alias{other, nullptr};
  bool threw  = false;
  bool commit = true;
  SECTION("normal transfer") {}
  SECTION("throw before commit")
  {
    threw  = true;
    commit = false;
  }
  SECTION("throw after commit") { threw = true; }
  local_exchange_runtime rt(manual_expiry_options());
  auto reg                                      = rt.register_attempt(first.execution);
  auto adapter                                  = std::make_shared<offer_receiver>();
  auto source                                   = gpu.batch();
  std::weak_ptr<cucascade::data_batch> original = source;
  bool occupied = false, alias = false, transferred = false, repeated = false;
  adapter->receive = [&](batch_offer& offer) {
    occupied = offer.commit_to(other);
    alias    = offer.commit_to(null_alias);
    if (commit) {
      transferred = offer.commit_to(accepted);
      batch_ptr again;
      repeated = offer.commit_to(again);
    }
    if (threw) throw std::bad_alloc{};
  };
  auto binding = rt.attach(reg.handle, first.inbox(), {1}, adapter);
  auto result  = rt.accept_batch(reg.handle, first, 0, {std::move(source)});
  CHECK(result == ingress_result::accepted);
  CHECK(bool(rt.failure(first.execution)) == threw);
  CHECK_FALSE(occupied);
  CHECK_FALSE(alias);
  CHECK_FALSE(repeated);
  REQUIRE(transferred == commit);
  REQUIRE(bool(accepted) == commit);
  if (commit) {
    check_same_owner(accepted, original);
    CHECK(accepted == accepted->shared_from_this());
    CHECK(rt.stats().retained_batches == 0);
    CHECK(rt.stats().resident_gpu_bytes == 0);
  }
  forget_and_require_empty(rt, first.execution);
  CHECK(original.expired() == !commit);
}

TEST_CASE("An abandoned first lookup cannot strand or erase an active generation",
          "[exchange][local_runtime]")
{
  test_gate gate;
  auto opts = manual_expiry_options();
  std::atomic<bool> first_lookup{true};
  opts.host.attempt_deadline = [&](execution_id) -> std::optional<steady_tp> {
    if (first_lookup.exchange(false)) {
      gate.arrive_and_wait();
      throw std::bad_alloc{};
    }
    return std::nullopt;
  };
  local_exchange_runtime rt(std::move(opts));
  auto reg     = rt.register_attempt(first.execution);
  auto pending = std::async(std::launch::async, [&] { return rt.accept_end(reg.handle, first); });
  absl::Cleanup unblock = [&] { gate.release(); };
  REQUIRE(gate.wait_until_entered());
  auto sink = std::make_shared<event_recorder>();
  consumer_binding binding;
  SECTION("uncommitted operation leaves only the explicit registration") {}
  SECTION("another operation committed on the same generation")
  {
    binding = rt.attach(reg.handle, first.inbox(), {1}, sink);
    REQUIRE(binding.bound());
  }
  SECTION("a replacement already owns the ID")
  {
    rt.forget(first.execution);
    reg     = rt.register_attempt(first.execution);
    binding = rt.attach(reg.handle, first.inbox(), {1}, sink);
    REQUIRE(binding.bound());
  }
  std::move(unblock).Invoke();
  CHECK_THROWS_AS(pending.get(), std::bad_alloc);
  if (!binding.bound()) {
    check_empty_registration(rt);
    binding = rt.attach(reg.handle, first.inbox(), {1}, sink);
  }
  REQUIRE(rt.accept_end(reg.handle, first) == ingress_result::accepted);
  CHECK(sink->senders() == std::vector<worker_t>{1});
  forget_and_require_empty(rt, first.execution);
}

TEST_CASE("A throwing terminal lookup cannot publish an attempt or strand a guard",
          "[exchange][local_runtime]")
{
  // Exercise initial lookup and revalidation after a racing forget.
  for (bool retry : {false, true}) {
    CAPTURE(retry);
    test_gate lookup;
    auto opts                  = manual_expiry_options();
    opts.host.is_attempt_ended = [&, first = true](execution_id) mutable {
      if (retry && std::exchange(first, false)) {
        lookup.arrive_and_wait();
        return false;
      }
      throw std::bad_alloc{};
    };
    local_exchange_runtime rt(std::move(opts));
    execution_id const id{0x9e, 1};
    if (retry) {
      auto task = std::async(std::launch::async, [&] { (void)rt.register_attempt(id); });
      absl::Cleanup unblock = [&] { lookup.release(); };
      REQUIRE(lookup.wait_until_entered());
      rt.forget(id);
      std::move(unblock).Invoke();
      CHECK_THROWS_AS(task.get(), std::bad_alloc);
    } else {
      CHECK_THROWS_AS(rt.register_attempt(id), std::bad_alloc);
    }
    check_all_counters_zero(rt.stats());
    rt.shutdown();
    check_all_counters_zero(rt.stats());
  }
}

TEST_CASE("Direct ingress protects pending writers when rejecting invalid batches or keys",
          "[exchange][local_runtime]")
{
  sirius::test::handoff_space gpu;
  local_exchange_runtime rt(manual_expiry_options());
  auto reg = rt.register_attempt(first.execution);
  SECTION("owned batch rejected on reserved execution ID")
  {
    CHECK_THROWS_AS(sirius::test::check_pending_writer_release(
                      gpu,
                      [&](auto batch) {
                        (void)rt.accept_batch(
                          reg.handle, {execution_id{0, 0}, 1, 1, 0}, 0, {std::move(batch)});
                      }),
                    sirius::invalid_input_exception);
  }
  SECTION("forged view batch rejected before admission")
  {
    CHECK_THROWS_AS(sirius::test::check_pending_writer_release(
                      gpu,
                      [&](auto view, std::size_t bytes) {
                        (void)rt.accept_batch(reg.handle, first, 0, {std::move(view), 16, bytes});
                      }),
                    sirius::invalid_input_exception);
  }
}

TEST_CASE("A busy cancelled inbox cannot hold another refund hostage",
          "[exchange][local_runtime][ownership]")
{
  isolated_gpu_space gpu;
  stream_key busy{{73, 1}, 1, 1, 2};
  stream_key ready{{73, 2}, 2, 1, 2};
  stream_key next{{73, 3}, 1, 1, 2};
  SECTION("different attempts") {}
  SECTION("a later sibling inbox") { ready.execution = busy.execution; }
  SECTION("an earlier sibling inbox")
  {
    ready.execution = busy.execution;
    busy.edge       = 3;
  }
  test_gate gate;
  auto opts                                    = manual_expiry_options();
  opts.limits.per_runtime.max_retained_batches = 1;
  opts.hooks.on_before_enqueue                 = [&](inbox_key const& k, worker_t, bool) {
    if (k == busy.inbox()) gate.arrive_and_wait();
  };
  local_exchange_runtime rt(std::move(opts));
  auto blocked   = rt.register_attempt(busy.execution);
  auto a         = blocked.cancel;
  auto available = rt.register_attempt(ready.execution);
  auto b         = available.cancel;
  REQUIRE(rt.accept_batch(available.handle, ready, 0, {gpu.batch()}) == ingress_result::accepted);
  auto tx = std::async(std::launch::async, [&] { return rt.accept_end(blocked.handle, busy); });
  absl::Cleanup release = [&] { gate.release(); };
  REQUIRE(gate.wait_until_entered());
  REQUIRE(a.request_cancel());
  CHECK(b.request_cancel() == (ready.execution != busy.execution));
  REQUIRE(wait_until_ready([&] { return rt.stats().retained_batches == 0; }, 2s));
  REQUIRE(rt.accept_batch(rt.register_attempt(next.execution).handle, next, 0, {gpu.batch()}) ==
          ingress_result::accepted);
  std::move(release).Invoke();
  tx.get();
  REQUIRE(wait_until_ready([&] { return rt.stats().pending_events == 1; }, 2s));
  rt.forget(ready.execution);
  rt.forget(busy.execution);
  forget_and_require_empty(rt, next.execution);
}

TEST_CASE("Duplicate owners retire individually without fencing unrelated batches",
          "[exchange][local_runtime][ownership][writer_ordering]")
{
  isolated_gpu_space gpu;
  rmm::cuda_stream reader{rmm::cuda_stream::flags::non_blocking};
  auto opts                                    = manual_expiry_options();
  opts.limits.per_runtime.max_retained_batches = 2;
  local_exchange_runtime rt(std::move(opts));
  stream_key independent{{77, 5}, 1, 1, 2};
  auto data = gpu.batch(), other = gpu.batch();
  std::weak_ptr<cucascade::data_batch> pending = data, ready = other;
  gpu.stream.synchronize();
  parked_reader gate{reader, data};
  absl::Cleanup release = [&] { gate.open(); };
  auto reg              = rt.register_attempt(first.execution);
  REQUIRE(rt.accept_batch(reg.handle, first, 0, {data}) == ingress_result::accepted);
  REQUIRE(rt.accept_batch(reg.handle, first, 1, {std::move(data)}) == ingress_result::accepted);
  REQUIRE(reg.cancel.request_cancel());
  REQUIRE(wait_until_ready([&] { return rt.stats().retained_batches == 1; }, 2s));
  REQUIRE_FALSE(pending.expired());
  auto sibling = rt.register_attempt(independent.execution);
  REQUIRE(rt.accept_batch(sibling.handle, independent, 0, {std::move(other)}) ==
          ingress_result::accepted);
  REQUIRE(sibling.cancel.request_cancel());
  REQUIRE(
    wait_until_ready([&] { return ready.expired() && rt.stats().retained_batches == 1; }, 2s));
  REQUIRE_FALSE(gate.timed_out.load());
  CHECK_FALSE(pending.expired());
  std::move(release).Invoke();
  require_retired(rt);
  CHECK(pending.expired());
  rt.forget(first.execution);
  forget_and_require_empty(rt, independent.execution);
}

TEST_CASE("A failed first registration leaves a reusable adapter", "[exchange][local_runtime]")
{
  auto opts = manual_expiry_options();
  opts.now  = [fault = true]() mutable {
    if (std::exchange(fault, false)) throw std::bad_alloc{};
    return std::chrono::steady_clock::now();
  };
  local_exchange_runtime rt(opts);
  auto reg     = rt.register_attempt(first.execution);
  auto adapter = std::make_shared<event_recorder>();
  REQUIRE_THROWS_AS(rt.attach(reg.handle, first.inbox(), {1}, adapter), std::bad_alloc);
  CHECK_THROWS_AS(adapter->signal(), std::logic_error);
  check_empty_registration(rt);
  auto binding = rt.attach(reg.handle, first.inbox(), {1}, adapter);
  REQUIRE(binding.bound());
  forget_and_require_empty(rt, first.execution);
}

TEST_CASE("Idle adapters release capacity and EOS replay needs none",
          "[exchange][local_runtime][capacity]")
{
  isolated_gpu_space gpu;
  test_attempt_host host;
  fake_clock clock;
  auto opts       = expiry_options(host, clock, 1s);
  opts.background = make_exchange_background(1);
  local_exchange_runtime rt(opts);
  std::vector<consumer_binding> adapters;
  for (unsigned i = 0; i < 8; ++i)
    adapters.push_back(rt.attach(rt.register_attempt({817, i}).handle,
                                 {{817, i}, 1, 1},
                                 {1},
                                 std::make_shared<event_recorder>()));
  REQUIRE(
    rt.accept_batch(rt.register_attempt({817, 0}).handle, {{817, 0}, 1, 1, 1}, 0, {gpu.batch()}) ==
    ingress_result::accepted);
  auto reg = rt.register_attempt(first.execution);
  REQUIRE(rt.accept_end(reg.handle, first) == ingress_result::accepted);
  auto sink    = std::make_shared<event_recorder>();
  auto binding = rt.attach(reg.handle, first.inbox(), {1}, sink);
  REQUIRE(binding.bound());
  CHECK(sink->pop_expected(event_kind::end).from == first.sender);
  clock.advance(1s);
  rt.expire();
  CHECK_FALSE(rt.failure(first.execution));
  rt.shutdown();
  check_all_counters_zero(rt.stats());
}

TEST_CASE("FIFO grants transfer on waiter destruction, expiry, cancellation and replacement",
          "[exchange][local_runtime][capacity]")
{
  isolated_gpu_space gpu;
  auto opts       = manual_expiry_options();
  bool expiry     = GENERATE(false, true);
  opts.background = make_exchange_background(1, expiry ? 200ms : 5s);
  local_exchange_runtime rt(opts);
  stream_key hot{{901, 1}, 1, 1, 2}, old{{901, 2}, 1, 1, 2}, next{{901, 3}, 1, 1, 2};
  auto head_reg = rt.register_attempt(old.execution);
  auto handle   = head_reg.cancel;
  std::optional<capacity_waiter> oldest{head_reg.handle};
  auto next_reg = rt.register_attempt(next.execution);
  capacity_waiter follower{next_reg.handle};
  prepared_local_batch data{gpu.batch()};
  REQUIRE(rt.accept_batch(rt.register_attempt(hot.execution).handle, hot, 0, {gpu.batch()}) ==
          ingress_result::accepted);
  auto before = oldest->snapshot();
  REQUIRE(rt.try_accept_batch(head_reg.handle, old, 0, data, &*oldest) ==
          ingress_result::would_block);
  REQUIRE(rt.try_accept_batch(next_reg.handle, next, 0, data, &follower) ==
          ingress_result::would_block);
  auto later = follower.snapshot();
  rt.forget(hot.execution);
  REQUIRE(rt.wait_drained(2s));
  REQUIRE(oldest->snapshot() != before);
  auto probe = rt.register_attempt(hot.execution);
  for (unsigned i = 0; i < 256; ++i)
    REQUIRE(rt.try_accept_batch(probe.handle, hot, 0, data) == ingress_result::would_block);
  REQUIRE(data.batch);
  std::optional<capacity_waiter> replacement;
  if (!expiry) {
    SECTION("last waiter exits") { oldest.reset(); }
    SECTION("cancel granted generation") { REQUIRE(handle.request_cancel()); }
    SECTION("a stale waiter cannot return a new generation's turn")
    {
      rt.forget(old.execution);
      head_reg = rt.register_attempt(old.execution);
      replacement.emplace(head_reg.handle);
      REQUIRE(rt.try_accept_batch(head_reg.handle, old, 0, data, &*replacement) ==
              ingress_result::would_block);
    }
  }
  REQUIRE(wait_until_ready([&] { return follower.snapshot() != later; }, 2s));
  REQUIRE(rt.try_accept_batch(next_reg.handle, next, 0, data, &follower) ==
          ingress_result::accepted);
  CHECK_FALSE(data.batch);
  if (replacement) {
    rt.forget(next.execution);
    REQUIRE(rt.wait_drained(2s));
    oldest.reset();
    data.batch = gpu.batch();
    REQUIRE(rt.try_accept_batch(probe.handle, hot, 0, data) == ingress_result::would_block);
    REQUIRE(rt.try_accept_batch(head_reg.handle, old, 0, data, &*replacement) ==
            ingress_result::accepted);
  }
  rt.shutdown();
  check_all_counters_zero(rt.stats());
}

TEST_CASE("A hot callback yields to a waiting generation without blocking its own drain",
          "[exchange][local_runtime][capacity]")
{
  isolated_gpu_space gpu;
  auto opts       = manual_expiry_options();
  opts.background = make_exchange_background(1);
  local_exchange_runtime rt(opts);
  stream_key source{{931, 1}, 1, 1, 2}, peer{{931, 2}, 1, 1, 2};
  auto waiting = rt.register_attempt(peer.execution);
  auto active  = rt.register_attempt(source.execution);
  capacity_waiter waiter{waiting.handle};
  prepared_local_batch next{gpu.batch()}, other{gpu.batch()};
  auto sink = std::make_shared<offer_receiver>();
  std::shared_ptr<cucascade::data_batch> out;
  ingress_result theirs{}, mine{};
  sink->receive = [&](batch_offer& offer) {
    if (out) throw std::logic_error("incumbent bypassed the FIFO");
    theirs = rt.try_accept_batch(waiting.handle, peer, 0, other, &waiter);
    mine   = rt.try_accept_batch(active.handle, source, 1, next);
    if (!offer.commit_to(out)) throw std::logic_error("handoff lost");
  };
  auto binding = rt.attach(active.handle, source.inbox(), {1}, sink);
  REQUIRE(rt.accept_batch(active.handle, source, 0, {gpu.batch()}) == ingress_result::accepted);
  CHECK_FALSE(rt.failure(source.execution));
  CHECK(theirs == ingress_result::would_block);
  CHECK(mine == ingress_result::would_block);
  CHECK(next.batch);
  CHECK(out);
  CHECK(rt.stats().retained_batches == 0);
  REQUIRE(rt.try_accept_batch(waiting.handle, peer, 0, other, &waiter) == ingress_result::accepted);
}

TEST_CASE("Named direct publication preserves its pending writer on detach or cancellation",
          "[exchange][local_runtime][capacity][writer_ordering]")
{
  check_named_publication([](auto& rt, auto const& reg, auto key, auto& input) {
    return rt.try_accept_batch(reg.handle, key, 0, input);
  });
}

}  // namespace
