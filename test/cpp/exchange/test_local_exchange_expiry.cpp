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
#include <future>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace sirius::exchange;
using namespace sirius::exchange::testing;
using namespace std::chrono_literals;

constexpr stream_key first{{1, 42}, 5, 1, 0};

TEST_CASE_METHOD(
  exchange_gpu_test,
  "L19/L20: attach timeout starts on first batch or EOS and never renews on later arrivals",
  "[exchange][local_runtime]")
{
  fake_clock clock;
  test_attempt_host host;

  local_exchange_runtime rt(expiry_options(host, clock, 10s));

  execution_id const id{0x19, 1};
  stream_key const ch{id, 1, 1, 10};
  auto reg            = rt.register_attempt(id);
  auto check_boundary = [&](auto before) {
    clock.advance(before);
    rt.expire();
    CHECK_FALSE(rt.failure(id));
    clock.advance(1s);
    rt.expire();
    REQUIRE(rt.failure(id));
  };
  SECTION("first batch sets deadline; subsequent batches and EOS do not extend it")
  {
    auto b0                                 = rows({1});
    std::weak_ptr<cucascade::data_batch> w0 = b0;
    REQUIRE(rt.accept_batch(reg.handle, ch, 0, {std::move(b0)}) == ingress_result::accepted);

    clock.advance(6s);  // t = 6s
    REQUIRE(rt.accept_batch(reg.handle, ch, 1, {rows({2})}) == ingress_result::accepted);
    clock.advance(3s);  // t = 9s
    REQUIRE(rt.accept_end(reg.handle, ch) == ingress_result::accepted);
    rt.expire(clock.now());
    CHECK(rt.failure(id) == nullptr);
    CHECK_FALSE(w0.expired());

    clock.advance(1s);  // t = 10s == original deadline
    rt.expire(clock.now());
    REQUIRE(rt.failure(id) != nullptr);
    CHECK_THAT(error_text(rt.failure(id)), Catch::Matchers::ContainsSubstring("timeout"));
    require_retired(rt);
    CHECK(w0.expired());
    CHECK(rt.stats().pending_events == 0);
    host.require_single_report();
  }

  SECTION("later ingress can tighten but never extend an existing deadline")
  {
    REQUIRE(rt.accept_end(reg.handle, {id, 1, 1, 1}) == ingress_result::accepted);
    host.set_deadline(id, clock.now() + 1s);
    SECTION("another sender ends")
    {
      REQUIRE(rt.accept_end(reg.handle, {id, 1, 2, 1}) == ingress_result::accepted);
    }
    SECTION("another sender sends data")
    {
      REQUIRE(rt.accept_batch(reg.handle, {id, 1, 2, 1}, 0, {rows({1})}) ==
              ingress_result::accepted);
    }
    host.set_deadline(id, clock.now() + 20s);
    REQUIRE(rt.accept_end(reg.handle, {id, 1, 3, 1}) == ingress_result::accepted);
    clock.advance(1s);
    rt.expire();
    CHECK(rt.failure(id) != nullptr);
    check_terminal_binding(rt, reg.handle, {id, 1, 1}, rt.failure(id), {1, 2, 3});
  }

  SECTION("first EOS alone starts deadline and expires")
  {
    REQUIRE(rt.accept_end(reg.handle, ch) == ingress_result::accepted);
    check_boundary(9s);
    CHECK(rt.stats().pending_events == 0);
  }

  SECTION("a deadline learned without new traffic applies at expiry and attach")
  {
    bool const prior_deadline = GENERATE(false, true);
    CAPTURE(prior_deadline);
    if (prior_deadline) { host.set_deadline(id, clock.now() + 10s); }
    REQUIRE(rt.accept_end(reg.handle, {id, 1, 1, 1}) == ingress_result::accepted);
    host.set_deadline(id, clock.now() + 1s);
    SECTION("no receiver")
    {
      clock.advance(1s);
      rt.expire();
    }
    SECTION("a later host extension cannot undo tightening learned at expiry")
    {
      rt.expire();
      CHECK_FALSE(rt.failure(id));
      host.set_deadline(id, clock.now() + 30s);
      clock.advance(1s);
      rt.expire();
      CHECK(rt.stats().pending_events == 0);
    }
    SECTION("late attach before background expiry")
    {
      clock.advance(1s);
      auto late = attach_stopped(rt, reg.handle, {id, 1, 1});
      CHECK(late->signal().failure() == rt.failure(id));
    }
    CHECK(rt.failure(id) != nullptr);
    host.require_single_report();
  }

  SECTION(
    "host attempt_deadline tightens deadline via min(attempt_deadline, first + attach_timeout)")
  {
    host.set_deadline(id, clock.now() + 4s);  // tighter than 10s attach_timeout
    REQUIRE(rt.accept_batch(reg.handle, ch, 0, {rows({42})}) == ingress_result::accepted);
    check_boundary(3s);
  }

  forget_and_require_empty(rt, id);
  check_released();
}

TEST_CASE_METHOD(
  exchange_gpu_test,
  "L21/L22/L23: background expiry reclaims absent receiver with no window & isolates siblings",
  "[exchange][local_runtime][lifetime]")
{
  fake_clock clock;
  test_attempt_host host;

  local_exchange_runtime::options opts;
  opts.host                  = host.callbacks();
  opts.now                   = clock.fn();
  opts.expiry_poll_interval  = 5ms;
  opts.limits.attach_timeout = 5s;
  local_exchange_runtime rt(std::move(opts));

  execution_id const orphan{0x21, 1};
  execution_id const healthy{0x21, 2};

  // Healthy sibling has an attached receiver.
  auto rec_healthy  = std::make_shared<event_recorder>();
  auto ready_reg    = rt.register_attempt(healthy);
  auto bind_healthy = rt.attach(ready_reg.handle, {healthy, 1, 10}, {1}, rec_healthy);
  stream_key const ch_healthy{healthy, 1, 1, 10};

  // Orphan attempt has NO local consumer window, NO SiriusContext query window, and NEVER attaches.
  stream_key const ch_orphan{orphan, 1, 1, 10};
  auto b_orphan                                    = rows({1, 2, 3, 4});
  std::weak_ptr<cucascade::data_batch> orphan_weak = b_orphan;
  auto pending_reg                                 = rt.register_attempt(orphan);
  REQUIRE(rt.accept_batch(pending_reg.handle, ch_orphan, 0, {std::move(b_orphan)}) ==
          ingress_result::accepted);
  REQUIRE(rt.accept_end(pending_reg.handle, ch_orphan) == ingress_result::accepted);

  // Advance fake clock past timeout WITHOUT calling expire(), send(), or attach()!
  clock.advance(6s);

  // Background thread must reclaim the orphan inbox automatically and report to host!
  REQUIRE(host.wait_for_reports(1, 5s));
  CHECK(host.reports()[0].execution == orphan);
  require_retired(rt);
  CHECK(orphan_weak.expired());
  CHECK(rt.stats().pending_events == 0);

  // Healthy sibling attempt is completely untouched and finishes normally.
  REQUIRE(rt.accept_batch(ready_reg.handle, ch_healthy, 0, {rows({77, 88})}) ==
          ingress_result::accepted);
  REQUIRE(rt.accept_end(ready_reg.handle, ch_healthy) == ingress_result::accepted);
  REQUIRE(rec_healthy->snapshot().size() == 2);
  CHECK(!rec_healthy->signal().failure());

  rec_healthy->clear();
  bind_healthy.detach();
  rt.forget(orphan);
  forget_and_require_empty(rt, healthy);
  check_released();
  check_all_counters_zero(rt.stats());
}

TEST_CASE_METHOD(exchange_gpu_test,
                 "A host failure callback keeps the expiring attempt alive",
                 "[exchange][local_runtime][audit]")
{
  {
    fake_clock clk;
    test_gate report;

    auto opts                  = manual_expiry_options();
    opts.limits.attach_timeout = 100ms;
    opts.now                   = clk.fn();
    opts.host.on_attempt_error = [&](exchange_error_report const&) { report.block_release(); };
    local_exchange_runtime rt(std::move(opts));

    execution_id const attempt{0x99, 1};
    stream_key const ch{attempt, 1, 1, 10};
    REQUIRE(rt.accept_batch(rt.register_attempt(ch.execution).handle, ch, 0, {rows({1, 2})}) ==
            ingress_result::accepted);
    clk.advance(150ms);

    auto expire_fut       = std::async(std::launch::async, [&] { rt.expire(); });
    absl::Cleanup unblock = [&] { report.release(); };
    REQUIRE(report.wait_until_entered());

    REQUIRE(expire_fut.wait_for(2s) == std::future_status::ready);
    // forget() while expire()'s on_attempt_error is still running must keep attempt draining.
    rt.forget(attempt);
    CHECK(rt.stats().draining_attempts == 1);
    CHECK(rt.stats().in_flight_callbacks == 1);
    CHECK_FALSE(rt.wait_drained(30ms));

    std::move(unblock).Invoke();
    expire_fut.get();
    REQUIRE(rt.wait_drained(5s));
    CHECK_FALSE(report.timed_out.load());
    check_all_counters_zero(rt.stats());
  }

  check_released();
}

TEST_CASE_METHOD(exchange_gpu_test,
                 "Attach timeout, expiry resilience and metadata reclamation",
                 "[exchange][local_runtime][audit][expiry]")
{
  SECTION("attach_timeout = nanoseconds::max() saturates without signed overflow")
  {
    fake_clock clk;
    auto opts                  = manual_expiry_options();
    opts.limits.attach_timeout = std::chrono::nanoseconds::max();
    opts.now                   = clk.fn();
    local_exchange_runtime rt(std::move(opts));

    execution_id const attempt{0x9c, 6};
    stream_key const ch{attempt, 1, 1, 10};
    REQUIRE(rt.accept_batch(rt.register_attempt(ch.execution).handle, ch, 0, {rows({1})}) ==
            ingress_result::accepted);
    clk.advance(1000s);
    rt.expire();
    CHECK(rt.failure(attempt) == nullptr);
    CHECK(rt.stats().pending_events == 1);

    forget_and_require_empty(rt, attempt);
  }

  SECTION("background expiry_loop survives exceptions from host on_attempt_error and now()")
  {
    std::atomic<int> now_calls{0};
    std::atomic<int> err_calls{0};
    test_signal err_fired;

    auto const base = std::chrono::steady_clock::now();
    local_exchange_runtime::options opts;
    opts.expiry_poll_interval  = 5ms;
    opts.limits.attach_timeout = 10ms;
    opts.now                   = [&]() {
      auto const n = now_calls.fetch_add(1);
      if (n == 1) { throw std::runtime_error("transient clock error"); }
      return base + std::chrono::seconds{n};
    };
    opts.host.on_attempt_error = [&](exchange_error_report const&) {
      if (err_calls.fetch_add(1) == 0) { err_fired.signal(); }
      throw std::runtime_error("host callback threw inside expiry thread");
    };
    local_exchange_runtime rt(std::move(opts));

    execution_id const attempt{0x9c, 7};
    stream_key const ch{attempt, 1, 1, 10};
    REQUIRE(rt.accept_batch(rt.register_attempt(ch.execution).handle, ch, 0, {rows({1})}) ==
            ingress_result::accepted);

    REQUIRE(err_fired.wait(5s));
    CHECK(err_calls.load() == 1);
    stream_key next{{0x9c, 8}, 1, 1, 10};
    REQUIRE(rt.accept_end(rt.register_attempt(next.execution).handle, next) ==
            ingress_result::accepted);
    REQUIRE(wait_until_ready([&] { return err_calls.load() == 2; }, 2s));
    CHECK(rt.failure(next.execution));
    rt.shutdown();
    check_all_counters_zero(rt.stats());
  }

  SECTION("attach() after attach_timeout deadline expires atomically even before expire()")
  {
    for (std::uint64_t round = 0; round <= 32; ++round) {
      CAPTURE(round);
      fake_clock clk;
      test_attempt_host host;
      local_exchange_runtime rt(expiry_options(host, clk, 5s));

      execution_id const attempt{0x9e, 200 + round};
      stream_key const ch{attempt, 1, 1, 10};
      auto reg = rt.register_attempt(attempt);
      REQUIRE(rt.accept_end(reg.handle, ch) == ingress_result::accepted);

      clk.advance(6s);
      auto rec = std::make_shared<event_recorder>();
      consumer_binding binding;
      auto attach = [&] { binding = rt.attach(reg.handle, ch.inbox(), {1}, rec); };
      if (round == 0) {
        attach();
      } else {
        run_together(attach, [&] { rt.expire(); });
      }
      CHECK_FALSE(binding.bound());
      CHECK(rec->count(event_kind::end) == 0);
      REQUIRE(rec->signal().failure());
      CHECK(error_text(rec->signal().failure()).find("timeout") != std::string::npos);
      CHECK(rt.failure(attempt) == rec->signal().failure());
      host.require_single_report();

      // Subsequent expire() is idempotent and emits no duplicate error.
      rt.expire();
      CHECK(rec->signal().failure());
      CHECK(host.require_single_report().error == rt.failure(attempt));

      rec->clear();
      binding.detach();
      forget_and_require_empty(rt, attempt);
      CHECK(host.reports().size() == 1);
    }
  }

  SECTION("expire() retires buffered payload independently of inbox quota release on host forget()")
  {
    test_attempt_host host;
    auto opts                           = manual_expiry_options(host);
    opts.limits.per_runtime.max_inboxes = 1;
    local_exchange_runtime rt(std::move(opts));

    execution_id const a{0x9f, 40};
    execution_id const b{0x9f, 41};
    stream_key const ch_a{a, 1, 1, 1};
    auto reg = rt.register_attempt(a);
    REQUIRE(rt.accept_batch(reg.handle, ch_a, 0, {rows({1, 2})}) == ingress_result::accepted);
    REQUIRE(rt.accept_end(reg.handle, ch_a) == ingress_result::accepted);
    REQUIRE(rt.stats().inboxes == 1);
    REQUIRE(rt.stats().resident_gpu_bytes == 256);

    rt.expire(local_exchange_runtime::time_point::max());
    CHECK(host.require_single_report().execution == a);
    CHECK(rt.stats().pending_events == 0);
    require_retired(rt);
    // Failed attempt retains its inbox slot so failure()/late attach observe the timeout error
    // until the host calls forget(a).
    CHECK(rt.stats().inboxes == 1);
    REQUIRE(rt.failure(a) != nullptr);

    stream_key const ch_b{b, 1, 1, 1};
    CHECK(rt.accept_end(rt.register_attempt(ch_b.execution).handle, ch_b) ==
          ingress_result::failed);
    CHECK_THAT(error_text(rt.failure(b)), Catch::Matchers::ContainsSubstring("runtime inboxes"));
    rt.forget(b);
    REQUIRE(rt.wait_drained(5s));

    // Once host forgets expired attempt A, its inbox metadata & quota are reclaimed cleanly.
    rt.forget(a);
    REQUIRE(rt.wait_drained(5s));
    CHECK(rt.stats().inboxes == 0);

    execution_id const c{0x9f, 42};
    stream_key const ch_c{c, 1, 1, 1};
    REQUIRE(rt.accept_end(rt.register_attempt(ch_c.execution).handle, ch_c) ==
            ingress_result::accepted);
    CHECK(rt.stats().inboxes == 1);
    forget_and_require_empty(rt, c);
  }

  check_released();
}

TEST_CASE("A deadline learned during attach gates replay at the updated time",
          "[exchange][local_runtime]")
{
  fake_clock clock;
  auto opts                  = manual_expiry_options();
  opts.now                   = clock.fn();
  bool attaching             = false;
  opts.host.attempt_deadline = [&](execution_id) -> std::optional<steady_tp> {
    if (!attaching) { return std::nullopt; }
    clock.advance(2s);
    return clock.now() - 1s;
  };
  local_exchange_runtime rt(std::move(opts));
  auto reg = rt.register_attempt(first.execution);
  REQUIRE(rt.accept_end(reg.handle, first) == ingress_result::accepted);
  attaching = true;
  auto sink = attach_stopped(rt, reg.handle, first.inbox());
  CHECK(sink->signal().failure() == rt.failure(first.execution));
  forget_and_require_empty(rt, first.execution);
}

TEST_CASE("Timeout reaches the attaching receiver even when the host immediately retires it",
          "[exchange][local_runtime][expiry]")
{
  fake_clock clock;
  test_attempt_host host;
  local_exchange_runtime rt(expiry_options(host, clock, 1s));
  auto reg     = rt.register_attempt(first.execution);
  bool retired = false;
  auto fresh   = std::make_shared<event_recorder>();
  consumer_binding replacement;
  host.set_on_report([&](auto const& report) {
    retired     = rt.forget_if_current(report);
    replacement = rt.attach(rt.register_attempt(first.execution).handle, first.inbox(), {1}, fresh);
  });
  REQUIRE(rt.accept_end(reg.handle, first) == ingress_result::accepted);
  clock.advance(2s);
  auto late   = attach_stopped(rt, reg.handle, first.inbox());
  auto report = host.require_single_report();
  REQUIRE(retired);
  CHECK(late->signal().failure() == report.error);
  REQUIRE(replacement.bound());
  CHECK_FALSE(rt.failure(first.execution));
  REQUIRE(rt.accept_end(rt.register_attempt(first.execution).handle, first) ==
          ingress_result::accepted);
  CHECK(fresh->senders() == std::vector<worker_t>{1});
  forget_and_require_empty(rt, first.execution);
}

TEST_CASE("An expiring inbox and host stop agree on one attempt error",
          "[exchange][local_runtime][expiry]")
{
  fake_clock clock;
  test_attempt_host host;
  local_exchange_runtime rt(expiry_options(host, clock, 1s));
  auto reg = rt.register_attempt(first.execution);
  REQUIRE(rt.accept_end(reg.handle, first) == ingress_result::accepted);
  auto sibling = std::make_shared<event_recorder>();
  auto bound   = rt.attach(reg.handle, {first.execution, 7, 0}, {1}, sibling);
  clock.advance(2s);
  auto late       = std::make_shared<event_recorder>();
  auto handle     = reg.cancel;
  auto stop_error = handle.cancellation_error();
  consumer_binding binding;
  run_together([&] { rt.expire(); },
               [&] { binding = rt.attach(reg.handle, first.inbox(), {1}, late); },
               [&] { handle.request_cancel(); });

  auto const error = rt.failure(first.execution);
  REQUIRE(error);
  CHECK_FALSE(binding.bound());
  for (auto const& rec : {late, sibling}) {
    auto const events = rec->snapshot();
    REQUIRE(events.empty());
    CHECK(rec->signal().failure() == error);
  }
  if (error != stop_error) REQUIRE(host.wait_for_reports(1));
  auto const reports = host.reports();
  if (error == stop_error) {
    CHECK(reports.empty());
  } else {
    REQUIRE(reports.size() == 1);
    CHECK(reports.front().error == error);
    CHECK(error_text(error).find("timeout") != std::string::npos);
  }
  forget_and_require_empty(rt, first.execution);
}

TEST_CASE("Shared maintenance expires only waiting inboxes and survives peer shutdown",
          "[exchange][local_runtime][lifetime]")
{
  auto service = make_exchange_background();
  fake_clock clock;
  auto opts                 = manual_expiry_options();
  opts.background           = service;
  opts.now                  = clock.fn();
  opts.expiry_poll_interval = 2ms;
  std::atomic<int> unrelated{0};
  std::atomic<bool> armed{false};
  opts.host.attempt_deadline = [&](execution_id id) -> std::optional<steady_tp> {
    if (armed && id.hi == 91) ++unrelated;
    return std::nullopt;
  };
  local_exchange_runtime live(opts);
  auto reg    = live.register_attempt(first.execution);
  auto cancel = reg.cancel;
  {
    local_exchange_runtime peer(opts);
    auto token = peer.register_attempt(first.execution).cancel;
    REQUIRE(token.request_cancel());
    peer.shutdown();
    CHECK_FALSE(token.request_cancel());
    CHECK_FALSE(live.failure(first.execution));
  }
  for (unsigned i = 0; i < 1024; ++i)
    (void)live.register_attempt({91, i}).cancel;
  auto sink    = std::make_shared<event_recorder>();
  auto binding = live.attach(live.register_attempt({91, 42}).handle, {{91, 42}, 1, 0}, {1}, sink);
  armed        = true;
  REQUIRE(live.accept_end(reg.handle, first) == ingress_result::accepted);
  clock.advance(1min);
  REQUIRE(wait_until_ready([&] { return bool(live.failure(first.execution)); }, 2s));
  CHECK_FALSE(cancel.request_cancel());
  CHECK(unrelated == 0);
  CHECK(binding.bound());
  live.shutdown();
  check_all_counters_zero(live.stats());
}

}  // namespace
