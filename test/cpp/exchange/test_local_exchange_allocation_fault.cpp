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

#include "exchange/exchange_background.hpp"
#include "exchange_gpu_test_utils.hpp"
#include "local_exchange_fault_utils.hpp"
#include "utils/host_allocation_fault.hpp"

#include <absl/cleanup/cleanup.h>
#include <catch.hpp>

#include <future>
#include <optional>
#include <utility>

namespace {
using namespace sirius::exchange;
using namespace sirius::exchange::testing;
using namespace std::chrono_literals;

constexpr stream_key first_stream{{1, 42}, 5, 1, 0};

TEST_CASE("Explicit registration is atomic at every allocation failure",
          "[.][host_allocation_fault][exchange_allocation_fault][local_runtime_oom]")
{
  sweep_allocations([](auto inject, std::size_t ordinal) {
    local_exchange_runtime rt(manual_expiry_options());
    auto err = inject([&] { (void)rt.register_attempt(first_stream.execution); });
    REQUIRE(bool(err) == (ordinal != 0));
    if (err) {
      CHECK_THROWS_AS(std::rethrow_exception(err), std::bad_alloc);
      check_all_counters_zero(rt.stats());
    }
    auto registration = rt.register_attempt(first_stream.execution);
    check_empty_registration(rt);
    REQUIRE(rt.accept_end(registration.handle, first_stream) == ingress_result::accepted);
    forget_and_require_empty(rt, first_stream.execution);
  });
}

TEST_CASE("First attach cannot strand an unexpiring inbox when reporting a sender limit under OOM",
          "[.][host_allocation_fault][exchange_allocation_fault][local_runtime_oom]")
{
  sweep_allocations([](auto inject, std::size_t ordinal) {
    auto opts                                 = manual_expiry_options();
    opts.limits.per_runtime.max_inboxes       = 1;
    opts.limits.per_inbox.max_sender_metadata = 0;
    local_exchange_runtime rt(std::move(opts));
    auto reg  = rt.register_attempt(first_stream.execution);
    auto sink = std::make_shared<event_recorder>();
    std::set<worker_t> senders{1};
    auto error = inject([&] {
      auto binding = rt.attach(reg.handle, first_stream.inbox(), std::move(senders), sink);
    });
    REQUIRE(error);
    if (!ordinal) { REQUIRE(rt.failure(first_stream.execution) == error); }
    CHECK(rt.stats().sender_metadata == 0);
    if (auto failure = rt.failure(first_stream.execution)) {
      CHECK(error == failure);
      forget_and_require_empty(rt, first_stream.execution);
    }
    REQUIRE(rt.stats().inboxes == 0);
    (void)rt.forget_if_current(reg.handle);
    CHECK(rt.stats().active_attempts == 0);
    auto other = rt.attach(
      rt.register_attempt({2, 42}).handle, {{2, 42}, 5, 0}, {}, std::make_shared<event_recorder>());
    CHECK(other.bound());
  });
}

TEST_CASE(
  "Blocked release and peer cancellation need no worker allocation and retain exact charges",
  "[.][host_allocation_fault][exchange_allocation_fault][local_runtime_oom]")
{
  isolated_gpu_space gpu;
  test_gate gate;
  auto opts       = manual_expiry_options();
  opts.background = make_exchange_background(2);
  local_exchange_runtime peer(opts);
  opts.hooks.on_before_batch_release = [&] { gate.block_release(); };
  local_exchange_runtime slow(opts);
  stream_key key{{73, 91}, 1, 1, 2};
  auto reg    = peer.register_attempt(key.execution);
  auto cancel = reg.cancel;
  REQUIRE(slow.accept_batch(slow.register_attempt(key.execution).handle, key, 0, {gpu.batch()}) ==
          ingress_result::accepted);
  REQUIRE(peer.accept_batch(reg.handle, key, 0, {gpu.batch()}) == ingress_result::accepted);
  auto bytes = slow.stats().resident_gpu_bytes;
  REQUIRE(bytes > 0);
  absl::Cleanup release = [&] { gate.release(); };
  slow.forget(key.execution);
  REQUIRE(gate.wait_until_entered());
  bool cancelled{};
  check_no_allocations([&] { cancelled = cancel.request_cancel(); });
  CHECK(cancelled);
  require_retired(peer);
  CHECK(slow.stats().retained_batches == 1);
  CHECK(slow.stats().resident_gpu_bytes == bytes);
  std::move(release).Invoke();
  REQUIRE(slow.wait_drained(2s));
  CHECK_FALSE(gate.timed_out.load());
  check_all_counters_zero(slow.stats());
  forget_and_require_empty(peer, key.execution);
  CHECK(gpu.bytes() == 0);
}

TEST_CASE_METHOD(
  exchange_gpu_test,
  "Local exchange runtime survives host OOM without terminate, leaks, or lock-held drops",
  "[.][host_allocation_fault][exchange_allocation_fault][local_runtime_oom]")
{
  using fault = sirius::test::scoped_host_allocation_fault;
  REQUIRE(fault::available());

  SECTION("detaching a live binding needs no allocation")
  {
    local_exchange_runtime rt(manual_expiry_options());
    execution_id const id{0x9d, 5};
    auto binding = rt.attach(
      rt.register_attempt(id).handle, {id, 1, 10}, {1}, std::make_shared<noalloc_consumer>());
    REQUIRE(binding.bound());
    check_no_allocations([&] { binding.detach(); });
    CHECK_FALSE(binding.bound());
    forget_and_require_empty(rt, id);
  }

  SECTION("forget(), try_reclaim_attempt(), and wait_drained() allocate zero host bytes")
  {
    local_exchange_runtime rt(manual_expiry_options());

    execution_id const attempt{0x9d, 1};
    stream_key const ch1{attempt, 1, 1, 10};
    stream_key const ch2{attempt, 2, 1, 20};
    auto b1                                  = rows({1, 2});
    auto b2                                  = rows({3, 4});
    std::weak_ptr<cucascade::data_batch> wb1 = b1;
    std::weak_ptr<cucascade::data_batch> wb2 = b2;
    auto reg                                 = rt.register_attempt(attempt);
    REQUIRE(rt.accept_batch(reg.handle, ch1, 0, {std::move(b1)}) == ingress_result::accepted);
    REQUIRE(rt.accept_batch(reg.handle, ch2, 0, {std::move(b2)}) == ingress_result::accepted);

    bool drained{};
    check_no_allocations([&] {
      rt.forget(attempt);
      drained = rt.wait_drained(5s);
    });
    REQUIRE(drained);

    CHECK(wb1.expired());
    CHECK(wb2.expired());
    check_all_counters_zero(rt.stats());
  }

  SECTION(
    "shutdown() with active attempts, attached consumers, and GPU batches allocates zero bytes")
  {
    local_exchange_runtime rt(manual_expiry_options());

    execution_id const a{0x9d, 2};
    execution_id const b{0x9d, 3};
    auto c1    = std::make_shared<noalloc_consumer>();
    auto bind1 = rt.attach(rt.register_attempt(a).handle, {a, 1, 10}, {1}, c1);
    stream_key const ch_b{b, 1, 1, 10};
    auto bb                                  = rows({5, 6});
    std::weak_ptr<cucascade::data_batch> wbb = bb;
    REQUIRE(rt.accept_batch(rt.register_attempt(ch_b.execution).handle, ch_b, 0, {std::move(bb)}) ==
            ingress_result::accepted);

    check_no_allocations([&] { rt.shutdown(); });

    CHECK(c1->signal().failure());
    CHECK(wbb.expired());
    bind1.detach();
    check_all_counters_zero(rt.stats());
  }

  SECTION("Prepared cancellation and retries allocate nothing and wake all observers")
  {
    local_exchange_runtime rt(manual_expiry_options());

    execution_id const attempt{0x9d, 4};
    auto c1    = std::make_shared<noalloc_consumer>();
    auto c2    = std::make_shared<noalloc_consumer>();
    auto reg   = rt.register_attempt(attempt);
    auto bind1 = rt.attach(reg.handle, {attempt, 1, 10}, {1}, c1);
    auto bind2 = rt.attach(reg.handle, {attempt, 2, 20}, {1}, c2);
    stream_key const ch3{attempt, 3, 1, 30};
    auto b3                                  = rows({7, 8});
    std::weak_ptr<cucascade::data_batch> wb3 = b3;
    REQUIRE(rt.accept_batch(reg.handle, ch3, 0, {std::move(b3)}) == ingress_result::accepted);
    auto cancel = reg.cancel;

    bool first{}, again{};
    check_no_allocations([&] {
      first = cancel.request_cancel();
      again = cancel.request_cancel();
    });
    CHECK(first);
    CHECK_FALSE(again);

    CHECK(c1->signal().failure() == cancel.cancellation_error());
    CHECK(c2->signal().failure() == cancel.cancellation_error());
    require_retired(rt);
    CHECK(wb3.expired());
    bind1.detach();
    bind2.detach();
    forget_and_require_empty(rt, attempt);
  }

  check_released();
}

TEST_CASE("First direct EOS rolls back an unpublished inbox or preserves a terminal failure",
          "[.][host_allocation_fault][exchange_allocation_fault][local_runtime_oom]")
{
  check_first_eos_faults([](auto& rt, auto handle, auto key) {
    return [&rt, handle, key] { return rt.accept_end(handle, key); };
  });
}

TEST_CASE("OOM formatting a timeout does not suppress failure or skip sibling attempts",
          "[.][host_allocation_fault][exchange_allocation_fault][local_runtime_oom]")
{
  using fault = sirius::test::scoped_host_allocation_fault;
  REQUIRE(fault::available());
  std::atomic<int> reports{0};
  auto opts        = manual_expiry_options();
  bool late_attach = false;
  std::optional<fault> injection;
  opts.now = [&] {
    // Arm after attach has allocated its binding and before it formats the timeout.
    if (!std::exchange(late_attach, false)) { return steady_tp{}; }
    injection.emplace(fault::every_allocation_scope, 1);
    return steady_tp{} + 2s;
  };
  opts.limits.attach_timeout = 1s;
  opts.host.on_attempt_error = [&](auto const&) { ++reports; };
  local_exchange_runtime rt(std::move(opts));
  stream_key const a{{1, 1}, 1, 1, 1}, b{{1, 2}, 1, 1, 1};
  auto reg = rt.register_attempt(a.execution);
  REQUIRE(rt.accept_end(reg.handle, a) == ingress_result::accepted);
  REQUIRE(rt.accept_end(rt.register_attempt(b.execution).handle, b) == ingress_result::accepted);
  SECTION("expiry scan")
  {
    injection.emplace(fault::every_allocation_scope, 1);
    rt.expire(steady_tp{} + 2s);
    auto const fired = injection->fired();
    injection.reset();
    REQUIRE(fired);
  }
  SECTION("late attach")
  {
    auto sink        = std::make_shared<noalloc_consumer>();
    late_attach      = true;
    auto binding     = rt.attach(reg.handle, a.inbox(), {1}, sink);
    auto const fired = injection && injection->fired();
    injection.reset();
    REQUIRE(fired);
    CHECK_FALSE(binding.bound());
    CHECK(sink->signal().failure());
    REQUIRE(wait_until_ready([&] { return reports.load() == 1; }));
    rt.expire(steady_tp{} + 2s);
  }
  REQUIRE(rt.failure(a.execution));
  CHECK(rt.failure(b.execution));
  CHECK(rt.stats().pending_events == 0);
  rt.expire(steady_tp{} + 3s);
  REQUIRE(wait_until_ready([&] { return reports.load() == 2; }));
  rt.forget(a.execution);
  forget_and_require_empty(rt, b.execution);
}

TEST_CASE("OOM formatting a protocol violation still closes the attempt",
          "[.][host_allocation_fault][exchange_allocation_fault][local_runtime_oom]")
{
  using fault = sirius::test::scoped_host_allocation_fault;
  REQUIRE(fault::available());
  auto opts = manual_expiry_options();
  std::exception_ptr reported;
  std::atomic<int> reports{0};
  opts.host.on_attempt_error = [&](auto const& r) {
    reported = r.error;
    ++reports;
  };
  local_exchange_runtime rt(std::move(opts));
  stream_key const key{{1, 2}, 1, 1, 10};
  auto sink    = std::make_shared<event_recorder>();
  auto reg     = rt.register_attempt(key.execution);
  auto binding = rt.attach(reg.handle, key.inbox(), {1}, sink);
  ingress_result result{};
  {
    fault injection(fault::every_allocation_scope, 1);
    result     = rt.accept_end(reg.handle, {key.execution, 1, 99, 10});
    auto fired = injection.fired();
    (void)injection.stop();
    REQUIRE(fired);
  }
  CHECK(result == ingress_result::failed);
  REQUIRE(wait_until_ready([&] { return reports.load() == 1; }));
  REQUIRE(reported);
  CHECK(rt.failure(key.execution) == reported);
  CHECK(rt.accept_end(reg.handle, key) == ingress_result::failed);
  REQUIRE(wait_until_ready([&] { return reports.load() == 1; }));
  CHECK(sink->count(event_kind::end) == 0);
  REQUIRE(sink->signal().failure());
  CHECK(sink->signal().failure() == reported);
  forget_and_require_empty(rt, key.execution);
}

TEST_CASE("OOM during receiver registration or replay never leaves an active callback",
          "[.][host_allocation_fault][exchange_allocation_fault][local_runtime_oom]")
{
  isolated_gpu_space gpu;
  rmm::cuda_stream reader{rmm::cuda_stream::flags::non_blocking};
  sweep_allocations([&](auto inject, std::size_t ordinal) {
    local_exchange_runtime rt(manual_expiry_options());
    stream_key const key{{1, 2}, 1, 1, 10};
    auto sink = std::make_shared<event_recorder>();
    consumer_binding binding;
    auto batch = gpu.batch();
    gpu.stream.synchronize();
    parked_reader gate{reader, batch};
    auto reg = rt.register_attempt(key.execution);
    REQUIRE(rt.accept_batch(reg.handle, key, 0, {std::move(batch)}) == ingress_result::accepted);
    auto error = inject([&] { binding = rt.attach(reg.handle, key.inbox(), {1, 2, 3, 4}, sink); });
    if (!ordinal) {
      REQUIRE_FALSE(error);
      REQUIRE_FALSE(rt.failure(key.execution));
    }
    CHECK(rt.stats().in_flight_callbacks == 0);
    if (error && !rt.failure(key.execution)) {
      REQUIRE(rt.stats().pending_events == 1);
      CHECK(rt.stats().sender_metadata == 1);
      binding = rt.attach(reg.handle, key.inbox(), {1, 2, 3, 4}, sink);
    }
    if (auto cause = rt.failure(key.execution)) {
      // A failed sender registration or downstream slot reservation leaves the
      // original owner with Exchange until the outstanding read completes.
      REQUIRE(error == cause);
      CHECK_FALSE(binding.bound());
      CHECK(rt.stats().retained_batches == 1);
      CHECK(rt.stats().resident_gpu_bytes == 256);
      CHECK(sink->count(event_kind::batch) == 0);
    } else {
      CHECK(binding.bound());
      CHECK(sink->count(event_kind::batch) == 1);
      CHECK(rt.stats().retained_batches == 0);
    }
    CHECK_FALSE(gate.timed_out.load());
    gate.open();
    sink->clear();
    binding.detach();
    forget_and_require_empty(rt, key.execution);
    CHECK(gpu.bytes() == 0);
  });
}

}  // namespace
