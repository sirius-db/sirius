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
#include <cstdint>
#include <exception>
#include <future>
#include <memory>
#include <new>
#include <optional>
#include <utility>
#include <vector>

namespace {

using namespace sirius::exchange;
using namespace sirius::exchange::testing;
using namespace std::chrono_literals;

constexpr stream_key first{{1, 42}, 5, 1, 0};
constexpr stream_key second{{1, 42}, 5, 2, 0};

TEST_CASE("Binding validates early sender identities and preserves the first failure",
          "[exchange][local_runtime]")
{
  test_attempt_host host;
  auto opts                                 = manual_expiry_options(host);
  opts.limits.per_inbox.max_sender_metadata = 1;
  local_exchange_runtime rt(std::move(opts));
  auto reg  = rt.register_attempt(first.execution);
  auto sink = std::make_shared<event_recorder>();
  SECTION("sender arrived before its invalid declaration")
  {
    REQUIRE(rt.accept_end(reg.handle, second) == ingress_result::accepted);
    CHECK_THROWS_WITH(rt.attach(reg.handle, first.inbox(), {1}, sink),
                      Catch::Matchers::ContainsSubstring("undeclared sender"));
    CHECK(sink->snapshot().empty());
    CHECK(rt.stats().pending_events == 0);
  }
  SECTION("duplicate attach leaves the original consumer live")
  {
    auto binding = rt.attach(reg.handle, first.inbox(), {1}, sink);
    CHECK_THROWS_AS(rt.attach(reg.handle, first.inbox(), {1}, std::make_shared<event_recorder>()),
                    sirius::invalid_input_exception);
    REQUIRE(rt.accept_end(reg.handle, first) == ingress_result::accepted);
    CHECK(sink->senders() == std::vector<worker_t>{1});
    CHECK(host.reports().empty());
    return;
  }
  SECTION("an exhausted sender budget cannot mask a stopped inbox's original error")
  {
    REQUIRE(rt.accept_end(reg.handle, first) == ingress_result::accepted);
    REQUIRE(rt.accept_end(reg.handle, second) == ingress_result::failed);
    auto cause = rt.failure(first.execution);
    REQUIRE(cause);
    CHECK_THAT(error_text(cause), Catch::Matchers::ContainsSubstring("sender_metadata"));
    check_terminal_binding(rt, reg.handle, first.inbox(), cause, {1, 2});
  }
  CHECK(host.require_single_report().error == rt.failure(first.execution));
  forget_and_require_empty(rt, first.execution);
}

TEST_CASE("Direct ingress shares a bounded inbox across early and live senders",
          "[exchange][local_runtime]")
{
  sirius::test::handoff_space gpu;
  local_exchange_runtime rt;
  auto reg   = rt.register_attempt(first.execution);
  auto batch = gpu.batch();
  auto sink  = std::make_shared<event_recorder>();
  REQUIRE(rt.accept_batch(reg.handle, first, 19, {batch}) == ingress_result::accepted);
  REQUIRE(rt.accept_end(reg.handle, second) == ingress_result::accepted);
  CHECK(rt.stats().pending_events == 2);
  CHECK(rt.stats().resident_gpu_bytes >= gpu.bytes());
  auto binding = rt.attach(reg.handle, first.inbox(), {1, 2}, sink);
  REQUIRE(binding.bound());
  auto events = sink->snapshot();
  REQUIRE(events.size() == 2);
  REQUIRE(events.front().data == batch);
  check_same_owner(events.front().data, batch);
  CHECK(events.front().sequence == 19);
  CHECK(rt.stats().pending_events == 0);
  require_retired(rt);
  CHECK(rt.accept_end(reg.handle, first) == ingress_result::accepted);
  CHECK(rt.accept_end(reg.handle, first) == ingress_result::accepted);
  CHECK(sink->senders() == std::vector<worker_t>{1, 2, 1});
  binding.detach();
  CHECK(rt.accept_batch(reg.handle, first, 20, {batch}) == ingress_result::dropped_detached);
  forget_and_require_empty(rt, first.execution);
}

TEST_CASE("Direct inspection retains conservative byte estimates across sparse publication",
          "[exchange][local_runtime][budget]")
{
  isolated_gpu_space gpu;
  local_exchange_runtime rt(manual_expiry_options());
  auto reg = rt.register_attempt(first.execution);
  for (std::uint64_t position : {9, 0, 22, 5}) {
    prepared_local_batch batch{gpu.batch(), 1000, 4096};
    REQUIRE(rt.try_accept_batch(reg.handle, first, position, batch) == ingress_result::accepted);
    CHECK_FALSE(batch.batch);
  }
  CHECK(rt.stats().logical_bytes == 4000);
  CHECK(rt.stats().resident_gpu_bytes == 16384);
  recording_endpoint rx;
  rx.attach(rt, reg.handle, first);
  for (std::uint64_t position : {9, 0, 22, 5})
    CHECK(rx.sink->pop_expected(event_kind::batch).sequence == position);
  CHECK(rt.stats().logical_bytes == 0);
  CHECK(rt.stats().resident_gpu_bytes == 0);
  CHECK(rt.stats().explicit_positions == 4);
  forget_and_require_empty(rt, first.execution);
}

TEST_CASE("Direct positions are unique per sender and remain charged after delivery",
          "[exchange][local_runtime]")
{
  sirius::test::handoff_space gpu;
  local_exchange_runtime::options opts;
  opts.limits.per_runtime.max_explicit_positions = 2;
  local_exchange_runtime rt(std::move(opts));
  auto reg     = rt.register_attempt(first.execution);
  auto sink    = std::make_shared<event_recorder>();
  auto binding = rt.attach(reg.handle, first.inbox(), {1, 2}, sink);
  REQUIRE(rt.accept_batch(reg.handle, first, 99, {gpu.batch()}) == ingress_result::accepted);
  SECTION("duplicate on the same stream")
  {
    CHECK(rt.accept_batch(reg.handle, first, 99, {gpu.batch()}) == ingress_result::failed);
    CHECK(rt.stats().explicit_positions == 1);
    CHECK(sink->snapshot().size() == 1);
  }
  SECTION("different senders can share a position, but not exceed the runtime cap")
  {
    REQUIRE(rt.accept_batch(reg.handle, second, 99, {gpu.batch()}) == ingress_result::accepted);
    CHECK(rt.stats().explicit_positions == 2);
    CHECK(rt.accept_batch(reg.handle, first, 100, {gpu.batch()}) == ingress_result::failed);
    CHECK(sink->snapshot().size() == 2);
  }
  CHECK(sink->signal().failure() == rt.failure(first.execution));
  REQUIRE(sink->signal().failure());
  forget_and_require_empty(rt, first.execution);
}

TEST_CASE("Direct ingress returns charges after rejected admission and reports one error",
          "[exchange][local_runtime]")
{
  sirius::test::handoff_space gpu;
  test_attempt_host host;
  local_exchange_runtime::options opts;
  opts.host = host.callbacks();
  SECTION("inbox") { opts.limits.per_inbox.max_pending_events = 0; }
  SECTION("positions") { opts.limits.per_inbox.max_explicit_positions = 0; }
  SECTION("attempt") { opts.limits.per_attempt.max_resident_gpu_bytes = 1; }
  SECTION("runtime") { opts.limits.per_runtime.max_logical_bytes = 1; }
  SECTION("queue allocation")
  {
    opts.hooks.on_before_enqueue = [](auto const&, auto, bool) { throw std::bad_alloc{}; };
  }
  local_exchange_runtime rt(std::move(opts));
  auto reg = rt.register_attempt(first.execution);
  CHECK(rt.accept_batch(reg.handle, first, 0, {gpu.batch()}) == ingress_result::failed);
  CHECK(rt.accept_end(reg.handle, second) == ingress_result::failed);
  auto report = host.require_single_report();
  check_terminal_binding(rt, reg.handle, first.inbox(), report.error, {1, 2});
  CHECK(rt.stats().resident_gpu_bytes == 0);
  CHECK(rt.stats().pending_events == 0);
  forget_and_require_empty(rt, first.execution);
  CHECK(gpu.bytes() == 0);
}

TEST_CASE("EOS-only admission bounds metadata as well as queued events",
          "[exchange][local_runtime]")
{
  local_exchange_runtime::options opts;
  auto next = second;
  SECTION("pending events") { opts.limits.per_inbox.max_pending_events = 1; }
  SECTION("sender records") { opts.limits.per_attempt.max_sender_metadata = 1; }
  SECTION("inboxes")
  {
    opts.limits.per_runtime.max_inboxes = 1;
    ++next.edge;
  }
  local_exchange_runtime rt(std::move(opts));
  auto reg = rt.register_attempt(first.execution);
  REQUIRE(rt.accept_end(reg.handle, first) == ingress_result::accepted);
  REQUIRE(rt.accept_end(reg.handle, first) == ingress_result::accepted);
  CHECK(rt.stats().pending_events == 1);
  CHECK(rt.stats().explicit_positions == 0);
  REQUIRE(rt.accept_end(reg.handle, next) == ingress_result::failed);
  CHECK(rt.stats().pending_events == 0);
  CHECK(rt.stats().sender_metadata == 1);
  CHECK(rt.stats().inboxes == 1);
  forget_and_require_empty(rt, first.execution);
}

TEST_CASE("L27: cancellation suppresses uncommitted EOS and preserves committed EOS",
          "[exchange][local_runtime]")
{
  enum class point { before_selection, before_commit, after_commit };
  auto stop = GENERATE(point::before_selection, point::before_commit, point::after_commit);
  auto opts = manual_expiry_options();
  std::optional<attempt_cancel_handle> cancel;
  unsigned selected = 0, announced = 0;
  recording_endpoint endpoint;
  opts.hooks.on_before_inbox_publish = [&](auto const&, auto, bool) {
    if (stop == point::before_selection) cancel->request_cancel();
  };
  endpoint.sink->on_end_hook = [&](worker_t) {
    ++selected;
    if (stop == point::before_commit) cancel->request_cancel();
  };
  opts.hooks.on_before_ready = [&] {
    ++announced;
    if (stop == point::after_commit) cancel->request_cancel();
  };
  local_exchange_runtime rt(std::move(opts));
  auto reg = rt.register_attempt(first.execution);
  cancel   = reg.cancel;
  endpoint.attach(rt, reg.handle, first);
  auto result = rt.accept_end(reg.handle, first);
  CHECK(result ==
        (stop == point::before_selection ? ingress_result::failed : ingress_result::accepted));
  CHECK(selected == (stop != point::before_selection));
  CHECK(announced == (stop == point::after_commit));
  CHECK(endpoint.sink->signal().failure() == cancel->cancellation_error());
  CHECK(rt.failure(first.execution) == cancel->cancellation_error());
  CHECK(endpoint.sink->snapshot().size() == announced);
  CHECK(rt.accept_end(reg.handle, first) == ingress_result::failed);
  CHECK(rt.stats().pending_events == 0);
}

TEST_CASE("A live EOS offer must be committed exactly once", "[exchange][local_runtime]")
{
  struct receiver final : event_recorder {
    bool skip{}, first_commit{}, second_commit{};
    void on_end(worker_t, end_offer& offer) override
    {
      if (skip) return;
      first_commit  = offer.commit();
      second_commit = offer.commit();
    }
  };
  local_exchange_runtime rt(manual_expiry_options());
  auto handle  = rt.register_attempt(first.execution).handle;
  auto sink    = std::make_shared<receiver>();
  sink->skip   = GENERATE(false, true);
  auto binding = rt.attach(handle, first.inbox(), {1}, sink);
  REQUIRE(rt.accept_end(handle, first) == ingress_result::accepted);
  CHECK(sink->first_commit == !sink->skip);
  CHECK_FALSE(sink->second_commit);
  CHECK(sink->signal().stopped() == sink->skip);
  if (sink->skip) {
    REQUIRE(rt.failure(first.execution));
    CHECK_THROWS_WITH(std::rethrow_exception(rt.failure(first.execution)),
                      Catch::Matchers::ContainsSubstring("did not commit EOS"));
  }
  forget_and_require_empty(rt, first.execution);
}

TEST_CASE("Replay cancellation returns while EOS is selected and prevents its publication",
          "[exchange][local_runtime]")
{
  auto const key              = first;
  bool const throw_after_stop = GENERATE(false, true);
  CAPTURE(throw_after_stop);
  test_gate selected;
  test_attempt_host host;
  local_exchange_runtime rt(manual_expiry_options(host));
  auto [handle, cancel] = rt.register_attempt(key.execution);
  REQUIRE(rt.accept_end(handle, key) == ingress_result::accepted);
  auto sink         = std::make_shared<event_recorder>();
  bool threw        = false;
  sink->on_end_hook = [&](auto) {
    selected.block_release();
    if (throw_after_stop) {
      threw = true;
      throw std::bad_alloc{};
    }
  };
  auto replay = std::async(std::launch::async,
                           [&] { return rt.attach(handle, key.inbox(), {key.sender}, sink); });
  std::future<bool> stop;
  absl::Cleanup resume = [&] { selected.release(); };
  REQUIRE(selected.wait_until_entered());
  stop = std::async(std::launch::async, [&] { return cancel.request_cancel(); });
  REQUIRE(stop.wait_for(2s) == std::future_status::ready);
  REQUIRE(stop.get());
  auto cause = cancel.cancellation_error();
  CHECK(sink->signal().failure() == cause);
  std::move(resume).Invoke();
  std::exception_ptr error;
  try {
    auto binding = replay.get();
  } catch (...) {
    error = std::current_exception();
  }
  CHECK_FALSE(selected.timed_out.load());
  CHECK(threw == throw_after_stop);
  CHECK(error == (throw_after_stop ? cause : nullptr));
  CHECK(rt.failure(key.execution) == cause);
  CHECK(sink->snapshot().empty());
  CHECK(sink->signal().failure() == cause);
  forget_and_require_empty(rt, key.execution);
  CHECK(host.reports().empty());
}

TEST_CASE("Committed payload and EOS return their slot before publishing readiness",
          "[exchange][local_runtime][ownership]")
{
  isolated_gpu_space gpu;
  auto opts                                  = manual_expiry_options();
  opts.limits.per_runtime.max_pending_events = 1;
  test_gate paused;
  std::atomic<bool> first_ready = true;
  opts.hooks.on_before_ready    = [&] {
    if (first_ready.exchange(false)) paused.arrive_and_wait();
  };
  local_exchange_runtime rt(std::move(opts));
  auto reg     = rt.register_attempt(first.execution);
  auto sink    = std::make_shared<event_recorder>();
  auto binding = rt.attach(reg.handle, first.inbox(), {1, 2}, sink);
  auto status  = sink->signal();
  auto initial = status.snapshot();
  bool eos     = false;
  SECTION("two actual GPU batches") {}
  SECTION("two different senders end") { eos = true; }
  auto send = [&](stream_key key) {
    return eos ? rt.accept_end(reg.handle, key)
               : rt.accept_batch(reg.handle, key, 0, {gpu.batch()});
  };
  auto task             = std::async(std::launch::async, [&] { return send(first); });
  absl::Cleanup release = [&] { paused.release(); };
  REQUIRE(paused.wait_until_entered());
  REQUIRE(status.snapshot() == initial);
  REQUIRE(sink->snapshot().size() == 1);
  auto s = rt.stats();
  REQUIRE(s.pending_events == 0);
  REQUIRE(s.retained_batches == 0);
  REQUIRE(s.resident_gpu_bytes == 0);
  REQUIRE(send(second) == ingress_result::accepted);
  std::move(release).Invoke();
  CHECK(task.get() == ingress_result::accepted);
  CHECK(status.snapshot() != initial);
  CHECK_FALSE(status.stopped());
  CHECK(sink->count(eos ? event_kind::end : event_kind::batch) == 2);
  forget_and_require_empty(rt, first.execution);
}

TEST_CASE("EOS reaches an independent adapter without taking a sibling sender's FIFO grant",
          "[exchange][local_runtime][capacity]")
{
  bool const producer    = GENERATE(false, true);
  bool const grant_first = GENERATE(false, true);
  CAPTURE(producer, grant_first);
  isolated_gpu_space gpu;
  auto opts       = manual_expiry_options();
  opts.background = make_exchange_background(1);
  local_exchange_runtime rt(opts);
  occupied_capacity busy(opts);
  stream_key eos{{812, 1}, 1, 1, 2}, sibling{{812, 1}, 2, 1, 2}, peer{{812, 2}, 1, 1, 2};
  auto active  = rt.register_attempt(eos.execution);
  auto waiting = rt.register_attempt(peer.execution);
  capacity_waiter token{active.handle}, other{waiting.handle};
  auto peer_version = other.snapshot();
  auto sink         = std::make_shared<event_recorder>();
  prepared_local_batch input{gpu.batch()};
  REQUIRE(rt.try_accept_batch(active.handle, sibling, 0, input, producer ? &token : nullptr) ==
          ingress_result::would_block);
  REQUIRE(rt.try_accept_batch(waiting.handle, peer, 0, input, &other) ==
          ingress_result::would_block);
  REQUIRE(rt.accept_end(active.handle, eos) == ingress_result::accepted);
  if (grant_first) busy.release();
  auto binding = rt.attach(active.handle, eos.inbox(), {1}, sink);
  REQUIRE(binding.bound());
  CHECK(sink->pop_expected(event_kind::end).from == 1);
  if (!grant_first) busy.release();
  if (producer) {
    // A new adapter also must not consume a previously granted batch turn.
    auto next = rt.attach(active.handle, sibling.inbox(), {1}, std::make_shared<event_recorder>());
    REQUIRE(rt.try_accept_batch(waiting.handle, peer, 0, input, &other) ==
            ingress_result::would_block);
    REQUIRE(rt.try_accept_batch(active.handle, sibling, 0, input, &token) ==
            ingress_result::accepted);
    input.batch = gpu.batch();
  }
  CHECK(other.snapshot() != peer_version);
  REQUIRE(rt.try_accept_batch(waiting.handle, peer, 0, input, &other) == ingress_result::accepted);
  rt.shutdown();
  check_all_counters_zero(rt.stats());
}

}  // namespace
