/*
 * Copyright 2025, Sirius Contributors.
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

#include "exec/cancel_token.hpp"
#include "exec/query_admission.hpp"

#include <catch.hpp>

#include <atomic>
#include <future>
#include <latch>
#include <optional>
#include <thread>
#include <vector>
using sirius::exec::query_admission;
using access_kind = query_admission::access;
using namespace std::chrono_literals;
namespace {
template <class Predicate>
bool await(Predicate p)
{
  auto end = std::chrono::steady_clock::now() + 2s;
  while (!p() && std::chrono::steady_clock::now() < end)
    std::this_thread::yield();
  return p();
}
}  // namespace
TEST_CASE("query admission enforces limits and FIFO arrival", "[query_admission]")
{
  for (auto limit : {1, 2, 4}) {
    query_admission monitor;
    monitor.configure(limit);
    std::vector<query_admission::permit> holders;
    for (int i = 0; i < limit; ++i)
      holders.push_back(monitor.acquire(access_kind::query, [] {}));
    REQUIRE(monitor.snapshot().active_queries == limit);
    std::promise<void> release_first;
    auto release = release_first.get_future();
    std::atomic<int> order{0};
    std::atomic<int> first_order{0}, second_order{0};
    auto first        = std::async(std::launch::async, [&] {
      auto p      = monitor.acquire(access_kind::query, [] {});
      first_order = ++order;
      release.wait();
      return p.ticket();
    });
    bool first_queued = await([&] { return monitor.snapshot().queued_queries == 1; });
    auto second       = std::async(std::launch::async, [&] {
      auto p       = monitor.acquire(access_kind::query, [] {});
      second_order = ++order;
      return p.ticket();
    });
    bool both_queued  = await([&] { return monitor.snapshot().queued_queries == 2; });
    holders.back().reset();
    bool entered  = await([&] { return first_order.load() != 0; });
    int premature = second_order.load();
    release_first.set_value();
    auto first_id  = first.get();
    auto second_id = second.get();
    CHECK(first_queued);
    CHECK(both_queued);
    CHECK(entered);
    CHECK(premature == 0);
    CHECK(first_order == 1);
    CHECK(second_order == 2);
    CHECK(first_id < second_id);
  }
}
TEST_CASE("admission cancellation removes waiters without consuming capacity", "[query_admission]")
{
  query_admission monitor;
  auto held = monitor.acquire(access_kind::query, [] {});
  std::atomic<bool> cancel{false};
  auto waiter = std::async(std::launch::async, [&] {
    try {
      auto p = monitor.acquire(access_kind::query, [&] {
        if (cancel) throw std::runtime_error("cancelled");
      });
      return false;
    } catch (std::runtime_error const& e) {
      return std::string(e.what()) == "cancelled";
    }
  });
  bool queued = await([&] { return monitor.snapshot().queued_queries == 1; });
  cancel      = true;
  bool ready  = waiter.wait_for(1s) == std::future_status::ready;
  if (!ready) monitor.close();
  CHECK(waiter.get());
  CHECK(queued);
  CHECK(ready);
  CHECK(monitor.snapshot().queued_queries == 0);
  CHECK(monitor.snapshot().active_queries == 1);
}
TEST_CASE("pending maintenance blocks new queries and planning", "[query_admission]")
{
  query_admission monitor;
  monitor.configure(2);
  auto held     = monitor.acquire(access_kind::query, [] {});
  auto planning = monitor.acquire(access_kind::planning, [] {});
  std::promise<void> release_maintenance;
  auto release = release_maintenance.get_future();
  std::atomic<bool> entered{false};
  auto maintenance = std::async(std::launch::async, [&] {
    auto p  = monitor.acquire(access_kind::maintenance, [] {});
    entered = true;
    release.wait();
  });
  bool waiting     = await([&] { return monitor.snapshot().maintenance_waiters == 1; });
  auto next =
    std::async(std::launch::async, [&] { return monitor.acquire(access_kind::query, [] {}); });
  bool queued = await([&] { return monitor.snapshot().queued_queries == 1; });
  held.reset();
  bool too_early = entered.load();
  planning.reset();
  bool exclusive = await([&] { return entered.load(); });
  bool passed    = next.wait_for(0ms) == std::future_status::ready;
  release_maintenance.set_value();
  maintenance.get();
  auto query = next.get();
  CHECK(waiting);
  CHECK(queued);
  CHECK_FALSE(too_early);
  CHECK(exclusive);
  CHECK_FALSE(passed);
}
TEST_CASE("admission permits transfer threads and shutdown wakes waiters", "[query_admission]")
{
  query_admission monitor;
  auto held = monitor.acquire(access_kind::query, [] {});
  std::thread thread([token = std::move(held)]() mutable { token.reset(); });
  thread.join();
  CHECK(monitor.snapshot().active_queries == 0);
  held        = monitor.acquire(access_kind::query, [] {});
  auto waiter = std::async(std::launch::async, [&] {
    try {
      auto p = monitor.acquire(access_kind::query, [] {});
      return false;
    } catch (std::runtime_error const&) {
      return true;
    }
  });
  bool queued = await([&] { return monitor.snapshot().queued_queries == 1; });
  monitor.close();
  CHECK(waiter.get());
  CHECK(queued);
  held.reset();
  monitor.wait_until_idle();
  CHECK(monitor.snapshot().closing);
}

TEST_CASE("writers finish ahead of pending maintenance without exceeding capacity",
          "[query_admission]")
{
  query_admission monitor;
  auto writer  = monitor.acquire(access_kind::writer, [] {});
  auto busy    = monitor.acquire(access_kind::query, [] {});
  auto acquire = [&](access_kind kind, const query_admission::permit* parent = nullptr) {
    return std::async(std::launch::async, [&, kind, parent] {
      try {
        return monitor.acquire(kind, [] {}, parent);
      } catch (std::runtime_error const&) {
        return query_admission::permit{};  // close() bounds failure cleanup.
      }
    });
  };
  auto maintenance    = acquire(access_kind::maintenance);
  bool waiting        = await([&] { return monitor.snapshot().maintenance_waiters == 1; });
  auto unrelated      = acquire(access_kind::query);
  bool queued         = await([&] { return monitor.snapshot().queued_queries == 1; });
  auto new_writer     = acquire(access_kind::writer);
  auto planning       = acquire(access_kind::planning, &writer);
  bool planning_ready = planning.wait_for(1s) == std::future_status::ready;
  auto continuation   = acquire(access_kind::query, &writer);
  bool both_queued    = await([&] { return monitor.snapshot().queued_queries == 2; });
  bool exceeded_limit = continuation.wait_for(0ms) == std::future_status::ready;
  busy.reset();
  bool progressed        = continuation.wait_for(1s) == std::future_status::ready;
  bool maintenance_early = maintenance.wait_for(0ms) == std::future_status::ready;
  bool unrelated_early   = unrelated.wait_for(0ms) == std::future_status::ready;
  bool writer_early      = new_writer.wait_for(0ms) == std::future_status::ready;
  if (!progressed || !planning_ready) monitor.close();
  continuation.get().reset();
  planning.get().reset();
  writer.reset();
  bool exclusive = maintenance.wait_for(1s) == std::future_status::ready;
  if (!exclusive) monitor.close();
  auto maintenance_permit = maintenance.get();
  bool maintenance_active = monitor.snapshot().maintenance_active;
  maintenance_permit.reset();
  monitor.close();
  unrelated.get().reset();
  new_writer.get().reset();
  monitor.wait_until_idle();

  CHECK(waiting);
  CHECK(queued);
  CHECK(planning_ready);
  CHECK(both_queued);
  CHECK_FALSE(exceeded_limit);
  CHECK(progressed);
  CHECK_FALSE(maintenance_early);
  CHECK_FALSE(unrelated_early);
  CHECK_FALSE(writer_early);
  CHECK(exclusive);
  CHECK(maintenance_active);
}

TEST_CASE("maintenance waiting on a writer is cancellable", "[query_admission]")
{
  query_admission monitor;
  auto writer = monitor.acquire(access_kind::writer, [] {});
  std::atomic<bool> cancel{false};
  auto maintenance = std::async(std::launch::async, [&] {
    try {
      auto p = monitor.acquire(access_kind::maintenance, [&] {
        if (cancel) throw std::runtime_error("cancelled");
      });
      return false;
    } catch (std::runtime_error const& e) {
      return std::string(e.what()) == "cancelled";
    }
  });
  bool waiting     = await([&] { return monitor.snapshot().maintenance_waiters == 1; });
  bool active      = monitor.snapshot().maintenance_active;
  cancel           = true;
  bool ready       = maintenance.wait_for(1s) == std::future_status::ready;
  if (!ready) monitor.close();
  CHECK(maintenance.get());
  CHECK(waiting);
  CHECK_FALSE(active);
  REQUIRE(ready);
  CHECK(monitor.snapshot().maintenance_waiters == 0);
  CHECK(monitor.snapshot().writers == 1);
  auto query = monitor.acquire(access_kind::query, [] {});
  CHECK(monitor.snapshot().active_queries == 1);
}

TEST_CASE("writer permits enforce ownership and participate in shutdown", "[query_admission]")
{
  query_admission monitor, other;
  auto writer = monitor.acquire(access_kind::writer, [] {});
  auto query  = monitor.acquire(access_kind::query, [] {});
  query_admission::permit empty;
  CHECK_THROWS_AS(monitor.acquire(access_kind::planning, [] {}, &empty), std::logic_error);
  CHECK_THROWS_AS(monitor.acquire(access_kind::planning, [] {}, &query), std::logic_error);
  CHECK_THROWS_AS(other.acquire(access_kind::planning, [] {}, &writer), std::logic_error);
  CHECK_THROWS_AS(monitor.acquire(access_kind::maintenance, [] {}, &writer), std::logic_error);
  query.reset();
  CHECK_THROWS_AS(monitor.configure(2), std::logic_error);
  monitor.close();
  auto idle   = std::async(std::launch::async, [&] { monitor.wait_until_idle(); });
  bool waited = idle.wait_for(50ms) == std::future_status::timeout;
  std::thread release([token = std::move(writer)]() mutable { token.reset(); });
  release.join();
  idle.get();
  CHECK(waited);
  CHECK(monitor.snapshot().writers == 0);
}

TEST_CASE("admission cancellation callbacks can inspect the monitor", "[query_admission]")
{
  query_admission monitor;
  auto query =
    monitor.acquire(access_kind::query, [&] { CHECK(monitor.snapshot().active_queries == 0); });
  CHECK(monitor.snapshot().active_queries == 1);
}

TEST_CASE("admission rechecks state after an unlocked cancellation callback", "[query_admission]")
{
  query_admission monitor;
  auto held  = monitor.acquire(access_kind::query, [] {});
  int calls  = 0;
  auto query = monitor.acquire(access_kind::query, [&] {
    if (++calls == 1) return;
    CHECK(monitor.snapshot().queued_queries == 1);
    held.reset();
  });
  CHECK(calls >= 2);
  CHECK(monitor.snapshot().queued_queries == 0);
  CHECK(monitor.snapshot().active_queries == 1);
}

TEST_CASE("a query cancelled before capacity becomes available never acquires a permit",
          "[query_admission]")
{
  query_admission monitor;
  monitor.configure(1);
  auto held = monitor.acquire(access_kind::query, [] {});
  sirius::exec::cancel_token token;
  auto copy         = token;
  auto check_cancel = [&] {
    if (token.cancelled()) throw std::runtime_error("cancelled");
    if (monitor.snapshot().queued_queries == 1) {
      // Cancel after the queued poll reads false, then free the slot before it relocks.
      copy.cancel();
      held.reset();
    }
  };

  CHECK_THROWS_WITH(monitor.acquire(access_kind::query, check_cancel), "cancelled");
  auto const counts = monitor.snapshot();
  CHECK(counts.queued_queries == 0);
  CHECK(counts.active_queries == 0);
  CHECK(counts.completed_queries == 1);
}

TEST_CASE("exclusive maintenance invalidates a query's unlocked cancellation check",
          "[query_admission]")
{
  query_admission monitor;
  monitor.configure(1);
  sirius::exec::cancel_token token;
  auto copy                    = token;
  auto const maintenance_first = GENERATE(false, true);
  bool injected                = false;
  auto check_cancel            = [&] {
    bool const inject = !injected && monitor.snapshot().queued_queries == 1;
    query_admission::permit maintenance;
    if (inject && maintenance_first) maintenance = monitor.acquire(access_kind::maintenance, [] {});
    if (token.cancelled()) throw std::runtime_error("cancelled");
    if (!inject) return;
    injected = true;
    if (!maintenance_first) maintenance = monitor.acquire(access_kind::maintenance, [] {});
    // Cancel during exclusive access, then release it before the query relocks.
    copy.cancel();
  };

  CHECK_THROWS_WITH(monitor.acquire(access_kind::query, check_cancel), "cancelled");
  auto const counts = monitor.snapshot();
  CHECK(counts.queued_queries == 0);
  CHECK(counts.active_queries == 0);
  CHECK(counts.completed_queries == 0);
  CHECK(counts.maintenance_waiters == 0);
  CHECK_FALSE(counts.maintenance_active);
}

TEST_CASE("cancelled maintenance can let a writer pass a query during its cancellation check",
          "[query_admission]")
{
  query_admission monitor;
  monitor.configure(1);
  auto writer = monitor.acquire(access_kind::writer, [] {});
  sirius::exec::cancel_token token;
  auto check_maintenance = [&] {
    if (!monitor.snapshot().maintenance_waiters) return;
    // Only the writer can take the slot while maintenance waits for it.
    auto continuation = monitor.acquire(access_kind::query, [] {}, &writer);
    token.cancel();
    throw std::runtime_error("maintenance cancelled");
  };
  auto check_query = [&] {
    if (token.cancelled()) throw std::runtime_error("query cancelled");
    if (monitor.snapshot().queued_queries == 1) {
      REQUIRE_THROWS_WITH(monitor.acquire(access_kind::maintenance, check_maintenance),
                          "maintenance cancelled");
    }
  };

  CHECK_THROWS_WITH(monitor.acquire(access_kind::query, check_query), "query cancelled");
  auto const counts = monitor.snapshot();
  CHECK(counts.queued_queries == 0);
  CHECK(counts.active_queries == 0);
  CHECK(counts.completed_queries == 1);
  CHECK(counts.maintenance_waiters == 0);
  CHECK_FALSE(counts.maintenance_active);
}

TEST_CASE("leaving the maintenance queue invalidates a writer continuation's cancellation check",
          "[query_admission]")
{
  query_admission monitor;
  monitor.configure(1);
  auto writer = monitor.acquire(access_kind::writer, [] {});
  sirius::exec::cancel_token maintenance_token, continuation_token;
  auto maintenance = std::async(std::launch::async, [&] {
    return monitor.acquire(access_kind::maintenance, [&] {
      if (maintenance_token.cancelled()) throw std::runtime_error("maintenance cancelled");
    });
  });
  if (!await([&] { return monitor.snapshot().maintenance_waiters == 1; })) monitor.close();
  auto earlier = std::async(std::launch::async, [&] {
    auto query = monitor.acquire(access_kind::query, [] {});
    continuation_token.cancel();
  });
  if (!await([&] { return monitor.snapshot().queued_queries == 1; })) monitor.close();

  auto check_continuation = [&] {
    if (continuation_token.cancelled()) throw std::runtime_error("continuation cancelled");
    if (monitor.snapshot().queued_queries != 2) return;
    // Only the last waiter leaving changes priority here. Let the earlier query
    // take the slot, cancel this continuation and release the slot before relocking.
    maintenance_token.cancel();
    if (earlier.wait_for(2s) != std::future_status::ready) monitor.close();
  };
  CHECK_THROWS_WITH(monitor.acquire(access_kind::query, check_continuation, &writer),
                    "continuation cancelled");
  if (maintenance.wait_for(2s) != std::future_status::ready) monitor.close();
  CHECK_THROWS_WITH(maintenance.get(), "maintenance cancelled");
  earlier.get();
  auto const counts = monitor.snapshot();
  CHECK(counts.queued_queries == 0);
  CHECK(counts.active_queries == 0);
  CHECK(counts.completed_queries == 1);
  CHECK(counts.maintenance_waiters == 0);
  CHECK_FALSE(counts.maintenance_active);
  CHECK(counts.writers == 1);
}

TEST_CASE("unlocked admission callbacks clean up queued failures", "[query_admission]")
{
  query_admission monitor;
  auto kind  = GENERATE(access_kind::query, access_kind::maintenance);
  auto held  = monitor.acquire(access_kind::query, [] {});
  bool close = false;
  SECTION("cancellation") {}
  SECTION("closure") { close = true; }
  int calls = 0;
  CHECK_THROWS_WITH(monitor.acquire(kind,
                                    [&] {
                                      if (++calls == 1) return;
                                      CHECK(monitor.snapshot().queued_queries ==
                                            (kind == access_kind::query ? 1 : 0));
                                      CHECK(monitor.snapshot().maintenance_waiters ==
                                            (kind == access_kind::maintenance ? 1 : 0));
                                      if (close)
                                        monitor.close();
                                      else
                                        throw std::runtime_error("cancelled");
                                    }),
                    close ? "Sirius admission is closed" : "cancelled");
  CHECK(monitor.snapshot().queued_queries == 0);
  CHECK(monitor.snapshot().maintenance_waiters == 0);
  CHECK(monitor.snapshot().active_queries == 1);
  held.reset();
  monitor.wait_until_idle();
}

TEST_CASE("Shared windows inherit the original ticket even before the first window opens",
          "[query_admission][shared_admission][window_priority]")
{
  query_admission monitor;
  monitor.configure(3);
  constexpr query_admission::attempt_key id{91, 2, 1};
  auto before = monitor.acquire(access_kind::query, [] {});
  auto owner  = monitor.acquire_shared({id}, [] {});
  auto after  = monitor.acquire(access_kind::query, [] {});
  auto handle = owner.bind(id);
  auto plan   = monitor.continue_shared(handle, access_kind::planning, [] {});
  auto child  = monitor.continue_shared(handle, access_kind::query, [] {});
  CHECK(before.admission_order() == before.ticket());
  CHECK(after.admission_order() == after.ticket());
  CHECK(before.ticket() < child.admission_order());
  CHECK(child.admission_order() < after.ticket());
  CHECK(after.ticket() < plan.ticket());
  CHECK(plan.ticket() < child.ticket());

  auto const order    = child.admission_order();
  auto const first_id = child.ticket();
  child.reset();
  plan.reset();
  auto next = monitor.continue_shared(handle, access_kind::query, [] {});
  CHECK(first_id < next.ticket());
  CHECK(next.admission_order() == order);
  auto const last_id = next.ticket();
  owner.finish();
  CHECK(next.admission_order() == order);
  next.reset();

  auto retry = monitor.acquire_shared({id}, [] {});
  REQUIRE_THROWS_AS(monitor.continue_shared(handle, access_kind::query, [] {}), std::logic_error);
  auto fresh = monitor.continue_shared(retry.bind(id), access_kind::query, [] {});
  CHECK(last_id < fresh.admission_order());
  CHECK(fresh.admission_order() < fresh.ticket());
  retry.finish();
}

TEST_CASE("A shared query owns one slot across gaps and independently retired windows",
          "[query_admission][shared_admission]")
{
  query_admission monitor;
  std::future<query_admission::permit> unrelated;
  constexpr query_admission::attempt_key id{7, 42, 1};
  auto owner = monitor.acquire_shared({id}, [] {});
  std::optional root{owner.bind(id)};
  auto first          = monitor.continue_shared(*root, access_kind::query, [] {});
  auto const first_id = first.ticket();
  first.reset();
  REQUIRE(monitor.snapshot().active_queries == 1);
  REQUIRE(monitor.snapshot().completed_queries == 0);
  unrelated =
    std::async(std::launch::async, [&] { return monitor.acquire(access_kind::query, [] {}); });
  REQUIRE(await([&] { return monitor.snapshot().queued_queries == 1; }));
  auto plan   = monitor.continue_shared(*root, access_kind::planning, [] {});
  auto second = monitor.continue_shared(*root, access_kind::query, [] {});
  auto third  = monitor.continue_shared(*root, access_kind::query, [] {});
  REQUIRE(first_id < second.ticket());
  REQUIRE(second.ticket() < third.ticket());
  REQUIRE(monitor.snapshot().active_queries == 1);
  REQUIRE(monitor.snapshot().planners == 1);
  REQUIRE(monitor.snapshot().queued_queries == 1);
  owner.finish();
  root.reset();
  second.reset();
  third.reset();
  REQUIRE(monitor.snapshot().active_queries == 1);
  REQUIRE(unrelated.wait_for(0s) == std::future_status::timeout);
  std::jthread release([p = std::move(plan)]() mutable { p.reset(); });
  release.join();
  if (unrelated.wait_for(2s) != std::future_status::ready) monitor.close();
  auto next = unrelated.get();
  REQUIRE(monitor.snapshot().completed_queries == 1);
  REQUIRE(monitor.snapshot().planners == 0);
  next.reset();
  REQUIRE(monitor.snapshot().completed_queries == 2);
  REQUIRE(monitor.snapshot().active_queries == 0);
}

TEST_CASE("Shared admission rejects foreign, cancelled and closed continuations",
          "[query_admission][shared_admission]")
{
  query_admission monitor, other;
  constexpr query_admission::attempt_key id{7, 42, 1};
  auto owner = monitor.acquire_shared({id}, [] {});
  auto root  = owner.bind(id);
  REQUIRE_THROWS_AS(other.continue_shared(root, access_kind::query, [] {}), std::logic_error);
  REQUIRE_THROWS_AS(monitor.continue_shared(root, access_kind::maintenance, [] {}),
                    std::logic_error);
  REQUIRE_THROWS_AS(monitor.continue_shared(root, access_kind::writer, [] {}), std::logic_error);
  REQUIRE_THROWS_WITH(monitor.acquire_shared({{7, 42, 2}},
                                             [&] {
                                               if (monitor.snapshot().queued_queries)
                                                 throw std::runtime_error("queued cancel");
                                             }),
                      "queued cancel");
  REQUIRE(monitor.snapshot().queued_queries == 0);
  REQUIRE_THROWS_WITH(monitor.continue_shared(root,
                                              access_kind::planning,
                                              [&] {
                                                if (monitor.snapshot().active_queries)
                                                  throw std::runtime_error("cancel");
                                              }),
                      "cancel");
  REQUIRE(monitor.snapshot().planners == 0);
  REQUIRE_THROWS_WITH(monitor.continue_shared(root, access_kind::query, [&] { monitor.close(); }),
                      "Sirius admission is closed");
  REQUIRE(root.interrupted());
  REQUIRE(monitor.snapshot().active_queries == 0);
  REQUIRE(monitor.snapshot().completed_queries == 1);
}

namespace {
using key = query_admission::attempt_key;
constexpr key first_attempt{13, 42, 1};
constexpr key retry_attempt{13, 42, 2};
constexpr key other_query{13, 43, 1};
using shared_cancelled = query_admission::shared_cancelled;
constexpr auto nothing = [] {};
}  // namespace

TEST_CASE("Shared credentials are scoped to one runtime, attempt and generation",
          "[query_admission][shared_admission][shared_lifecycle]")
{
  query_admission a, b;
  auto first   = a.acquire_shared({first_attempt}, nothing);
  auto sibling = b.acquire_shared({first_attempt}, nothing);
  auto handle  = first.bind(first_attempt);
  REQUIRE_THROWS_AS(first.bind(other_query), std::logic_error);
  REQUIRE_THROWS_AS(first.bind(retry_attempt), std::logic_error);
  REQUIRE_THROWS_AS(b.continue_shared(handle, access_kind::query, nothing), std::logic_error);
  REQUIRE_THROWS_AS(a.acquire_shared({first_attempt}, nothing), std::logic_error);
  auto live = a.continue_shared(handle, access_kind::query, nothing);
  first.finish();
  first.finish();
  REQUIRE_FALSE(handle.interrupted());
  REQUIRE_THROWS_AS(first.bind(first_attempt), std::logic_error);
  REQUIRE_THROWS_AS(a.continue_shared(handle, access_kind::planning, nothing), std::logic_error);
  REQUIRE_THROWS_AS(a.acquire_shared({first_attempt}, nothing), std::logic_error);
  REQUIRE(a.snapshot().active_queries == 1);
  live.reset();
  REQUIRE(a.snapshot().completed_queries == 1);
  auto replacement = a.acquire_shared({first_attempt}, nothing);
  first.cancel();
  REQUIRE_THROWS_AS(a.continue_shared(handle, access_kind::query, nothing), std::logic_error);
  REQUIRE_FALSE(replacement.bind(first_attempt).interrupted());
  REQUIRE(a.snapshot().active_queries == 1);
  replacement.cancel();
  REQUIRE(a.snapshot().completed_queries == 2);
  REQUIRE_FALSE(sibling.bind(first_attempt).interrupted());
}

TEST_CASE("Unwinding or moving an owner cannot leak capacity or interrupt another attempt",
          "[query_admission][shared_admission][shared_lifecycle]")
{
  query_admission m;
  m.configure(2);
  auto original = m.acquire_shared({first_attempt}, nothing);
  auto late     = original.bind(first_attempt);
  auto retry    = m.acquire_shared({retry_attempt}, nothing);
  auto next     = retry.bind(retry_attempt);
  auto plan     = m.continue_shared(late, access_kind::planning, nothing);
  original      = std::move(retry);
  REQUIRE_THROWS_AS(retry.bind(retry_attempt), std::logic_error);
  REQUIRE(late.interrupted());
  REQUIRE_FALSE(next.interrupted());
  REQUIRE(m.snapshot().active_queries == 2);
  plan.reset();
  REQUIRE(m.snapshot().active_queries == 1);
  REQUIRE_THROWS_AS(m.continue_shared(late, access_kind::query, nothing), shared_cancelled);
  REQUIRE_THROWS_WITH(
    [&] {
      auto owner  = m.acquire_shared({other_query}, nothing);
      auto member = owner.bind(other_query);
      auto window = m.continue_shared(member, access_kind::query, nothing);
      throw std::runtime_error("injected submit failure");
    }(),
    "injected submit failure");
  REQUIRE(m.snapshot().active_queries == 1);
  REQUIRE(m.snapshot().completed_queries == 2);
  original.finish();
  REQUIRE(m.snapshot().completed_queries == 3);
}

TEST_CASE("Shared requests honour cancellation and deadlines while queued or missing members",
          "[query_admission][shared_admission][shared_lifecycle]")
{
  using clock = std::chrono::steady_clock;
  query_admission m;
  auto held = m.acquire_shared({first_attempt}, nothing);
  std::stop_source stop;
  auto blocked = std::async(
    std::launch::async, [&] { return m.acquire_shared({other_query, stop.get_token()}, nothing); });
  auto queued    = await([&] { return m.snapshot().queued_queries == 1; });
  bool duplicate = false;
  if (queued) {
    try {
      auto unexpected = m.acquire_shared({other_query, {}, clock::now() + 200ms}, nothing);
    } catch (std::logic_error const&) {
      duplicate = true;
    } catch (shared_cancelled const&) {
    }
  }
  stop.request_stop();
  if (blocked.wait_for(2s) != std::future_status::ready) m.close();
  REQUIRE(queued);
  REQUIRE(duplicate);
  REQUIRE_THROWS_AS(blocked.get(), shared_cancelled);
  REQUIRE_THROWS_AS(m.acquire_shared({other_query, {}, clock::now() + 40ms}, nothing),
                    shared_cancelled);
  REQUIRE(m.snapshot().queued_queries == 0);
  REQUIRE(m.snapshot().completed_queries == 0);
  held.finish();
  // An unstarted fragment may retain a credential and the host may never submit its peer.
  auto timed   = m.acquire_shared({other_query, {}, clock::now() + 100ms}, nothing);
  auto pending = timed.bind(other_query);
  auto maintenance =
    std::async(std::launch::async, [&] { return m.acquire(access_kind::maintenance, nothing); });
  auto ready = maintenance.wait_for(2s) == std::future_status::ready;
  if (!ready) timed.cancel();
  auto exclusive = maintenance.get();
  REQUIRE(ready);
  REQUIRE(pending.interrupted());
  REQUIRE_THROWS_AS(m.continue_shared(pending, access_kind::query, nothing), shared_cancelled);
  REQUIRE(m.snapshot().maintenance_active);
  REQUIRE(m.snapshot().active_queries == 0);
  exclusive.reset();
  REQUIRE(m.snapshot().completed_queries == 2);
  std::stop_source idle;
  auto idle_owner = m.acquire_shared({other_query, idle.get_token()}, nothing);
  auto waiter     = std::async(std::launch::async, [&] { m.wait_until_idle(); });
  idle.request_stop();
  auto released = waiter.wait_for(2s) == std::future_status::ready;
  if (!released) idle_owner.cancel();
  waiter.get();
  REQUIRE(released);
  REQUIRE(m.snapshot().completed_queries == 3);
}

TEST_CASE("Cancellation and runtime close seal admission but wait for live borrowers",
          "[query_admission][shared_admission][shared_lifecycle]")
{
  for (bool shutdown : {false, true}) {
    query_admission m;
    auto owner  = m.acquire_shared({first_attempt}, nothing);
    auto handle = owner.bind(first_attempt);
    auto window = m.continue_shared(handle, access_kind::query, nothing);
    auto plan   = m.continue_shared(handle, access_kind::planning, nothing);
    auto blocked =
      std::async(std::launch::async, [&] { return m.acquire(access_kind::maintenance, nothing); });
    auto queued      = await([&] { return m.snapshot().maintenance_waiters == 1; });
    auto interrupted = [&] {
      if (shutdown)
        m.close();
      else
        owner.cancel();
    };
    bool rejected = false;
    try {
      auto late = m.continue_shared(handle, access_kind::query, interrupted);
    } catch (std::runtime_error const&) {
      rejected = true;
    }
    auto active = m.snapshot();
    window.reset();
    auto planning = m.snapshot();
    plan.reset();
    if (blocked.wait_for(2s) != std::future_status::ready) m.close();
    if (shutdown) {
      REQUIRE_THROWS_WITH(blocked.get(), "Sirius admission is closed");
    } else {
      auto exclusive = blocked.get();
      REQUIRE(m.snapshot().maintenance_active);
    }
    REQUIRE(queued);
    REQUIRE(rejected);
    REQUIRE(handle.interrupted());
    REQUIRE(active.active_queries == 1);
    REQUIRE_FALSE(active.maintenance_active);
    REQUIRE(planning.active_queries == 1);
    REQUIRE(planning.planners == 1);
    REQUIRE(m.snapshot().completed_queries == 1);
    REQUIRE(m.snapshot().active_queries == 0);
    m.wait_until_idle();
  }
}

TEST_CASE("Concurrent shared admissions, cancellation and maintenance return each slot once",
          "[query_admission][shared_admission][shared_lifecycle][shared_contention]")
{
  query_admission m;
  m.configure(2);
  std::atomic<unsigned> inside{}, errors{}, completed{};
  std::atomic<bool> exclusive{};
  std::vector<std::jthread> clients;
  for (unsigned i = 0; i < 6; ++i)
    clients.emplace_back([&, i] {
      for (unsigned j = 1; j <= 100; ++j) {
        key id{19, i, j};
        auto owner  = m.acquire_shared({id}, nothing);
        auto handle = owner.bind(id);
        auto window = m.continue_shared(handle, access_kind::query, nothing);
        if (++inside > 2 || exclusive.load()) ++errors;
        auto plan = m.continue_shared(handle, access_kind::planning, nothing);
        auto peer = m.continue_shared(handle, access_kind::query, nothing);
        if (window.ticket() == peer.ticket() ||
            window.admission_order() != peer.admission_order() ||
            window.admission_order() >= window.ticket())
          ++errors;
        auto c = m.snapshot();
        if (c.maintenance_active || c.active_queries > 2 || !c.active_queries) ++errors;
        if (j % 2)
          owner.finish();
        else
          owner.cancel();
        if (handle.interrupted() != (j % 2 == 0)) ++errors;
        peer.reset();
        plan.reset();
        --inside;
        window.reset();
        ++completed;
      }
    });
  for (unsigned n = 0; n < 40; ++n) {
    auto guard = m.acquire(access_kind::maintenance, nothing);
    exclusive  = true;
    auto c     = m.snapshot();
    if (inside || c.active_queries || c.planners || !c.maintenance_active) ++errors;
    exclusive = false;
  }
  clients.clear();
  REQUIRE(errors == 0);
  REQUIRE(completed == 600);
  REQUIRE(m.snapshot().completed_queries == 600);
  REQUIRE(m.snapshot().queued_queries == 0);
  REQUIRE(m.snapshot().active_queries == 0);
  REQUIRE(m.snapshot().planners == 0);
}

TEST_CASE("Racing bind, finish, cancel and lease release preserve the last live window",
          "[query_admission][shared_admission][shared_lifecycle][shared_races]")
{
  query_admission m;
  for (unsigned round = 0; round < 64; ++round) {
    auto owner  = m.acquire_shared({first_attempt}, nothing);
    auto handle = owner.bind(first_attempt);
    auto lease  = m.continue_shared(handle, access_kind::query, nothing);
    std::latch start(1);
    std::jthread bind([&] {
      start.wait();
      try {
        auto credential = owner.bind(first_attempt);
        auto child      = m.continue_shared(credential, access_kind::query, nothing);
      } catch (std::logic_error const&) {
      } catch (shared_cancelled const&) {
      }
    });
    std::jthread cancel([&] {
      start.wait();
      owner.cancel();
    });
    std::jthread finish([&] {
      start.wait();
      owner.finish();
    });
    start.count_down();
    cancel.join();
    bind.join();
    finish.join();
    REQUIRE(handle.interrupted());
    REQUIRE(m.snapshot().active_queries == 1);
    lease.reset();
    REQUIRE(m.snapshot().active_queries == 0);
    REQUIRE(m.snapshot().completed_queries == round + 1);
  }
}

TEST_CASE("A shared attempt queues behind an older ordinary query",
          "[query_admission][shared_admission]")
{
  query_admission m;
  auto held = m.acquire(access_kind::query, nothing);
  auto older =
    std::async(std::launch::async, [&] { return m.acquire(access_kind::query, nothing); });
  bool first   = await([&] { return m.snapshot().queued_queries == 1; });
  auto younger = std::async(std::launch::async, [&] {
    return m.acquire_shared({first_attempt, {}, std::chrono::steady_clock::now() + 5s}, nothing);
  });
  bool both    = await([&] { return m.snapshot().queued_queries == 2; });
  held.reset();
  if (older.wait_for(2s) != std::future_status::ready) m.close();
  auto ordinary = older.get();
  CHECK(first);
  CHECK(both);
  CHECK(younger.wait_for(0s) == std::future_status::timeout);
  CHECK(m.snapshot().queued_queries == 1);
  ordinary.reset();
  auto owner = younger.get();
  CHECK(m.snapshot().active_queries == 1);
  CHECK(m.snapshot().completed_queries == 2);
  owner.finish();
  CHECK(m.snapshot().completed_queries == 3);
}

TEST_CASE("Shared admission rechecks cancellation before publishing and removes a failed waiter",
          "[query_admission][shared_admission]")
{
  query_admission m;
  std::stop_source stop;
  auto stop_when_ready = [&] {
    if (m.snapshot().queued_queries) stop.request_stop();
  };
  REQUIRE_THROWS_AS(m.acquire_shared({first_attempt, stop.get_token()}, stop_when_ready),
                    shared_cancelled);
  CHECK(m.snapshot().queued_queries == 0);
  CHECK(m.snapshot().active_queries == 0);
  CHECK(m.snapshot().completed_queries == 0);
  auto owner  = m.acquire_shared({first_attempt}, nothing);
  auto handle = owner.bind(first_attempt);
  CHECK_THROWS_AS(m.continue_shared(handle, access_kind::planning, [&] { owner.finish(); }),
                  std::logic_error);
  CHECK(m.snapshot().planners == 0);
  CHECK(m.snapshot().completed_queries == 1);
}

TEST_CASE("A tighter shared deadline withdraws the queued head without a free slot",
          "[query_admission][shared_admission][dynamic_deadline]")
{
  using clock = std::chrono::steady_clock;
  query_admission m;
  auto holder  = m.acquire(access_kind::query, nothing);
  auto bound   = m.make_shared_deadline(clock::now() + 20s);
  auto queued  = std::async(std::launch::async, [&] {
    try {
      auto owner = m.acquire_shared({first_attempt, {}, clock::time_point::max(), bound}, nothing);
      return query_admission::shared_stop::none;
    } catch (const shared_cancelled& e) {
      return e.reason;
    }
  });
  auto waiting = await([&] { return m.snapshot().queued_queries == 1; });
  auto next =
    std::async(std::launch::async, [&] { return m.acquire(access_kind::query, nothing); });
  auto both     = await([&] { return m.snapshot().queued_queries == 2; });
  auto end      = clock::now() + 40ms;
  auto changed  = bound->tighten(end);
  auto extended = bound->tighten(end + 10s);
  auto withdrew = queued.wait_for(1s);
  auto before   = m.snapshot();
  holder.reset();
  CHECK(waiting);
  CHECK(both);
  CHECK(changed);
  CHECK_FALSE(extended);
  CHECK(bound->get() == end);
  CHECK(withdrew == std::future_status::ready);
  CHECK(before.active_queries == 1);
  CHECK(before.queued_queries == 1);
  CHECK(before.completed_queries == 0);
  CHECK(queued.get() == query_admission::shared_stop::deadline);
  next.get().reset();
  CHECK(m.snapshot().completed_queries == 2);
}

TEST_CASE("A shared stop keeps its cause through sealing, draining and identity reuse",
          "[query_admission][shared_admission][dynamic_deadline]")
{
  using clock = std::chrono::steady_clock;
  using stop  = query_admission::shared_stop;
  for (bool expire_first : {false, true}) {
    query_admission m;
    auto bound  = m.make_shared_deadline(clock::time_point::max());
    auto owner  = m.acquire_shared({first_attempt, {}, clock::time_point::max(), bound}, nothing);
    auto handle = owner.bind(first_attempt);
    auto live   = m.continue_shared(handle, access_kind::query, nothing);
    if (!expire_first) owner.cancel();
    bound->tighten(clock::now());
    owner.cancel();
    auto expected = expire_first ? stop::deadline : stop::cancelled;
    REQUIRE(handle.stop_reason() == expected);
    CHECK(m.snapshot().active_queries == 1);
    live.reset();
    REQUIRE(m.snapshot().completed_queries == 1);
    auto replacement = m.acquire_shared({first_attempt}, nothing);
    try {
      (void)m.continue_shared(handle, access_kind::planning, nothing);
      FAIL("stale credential granted");
    } catch (const shared_cancelled& e) {
      REQUIRE(e.reason == expected);
    }
    REQUIRE_FALSE(replacement.bind(first_attempt).interrupted());
    replacement.finish();
    CHECK(m.snapshot().completed_queries == 2);
  }
}

TEST_CASE("A deadline installed during the final FIFO check cannot charge the slot",
          "[query_admission][shared_admission][dynamic_deadline]")
{
  using clock = std::chrono::steady_clock;
  query_admission m;
  auto bound = m.make_shared_deadline(clock::time_point::max());
  int checks = 0;
  try {
    auto owner = m.acquire_shared({first_attempt, {}, clock::time_point::max(), bound}, [&] {
      if (++checks == 2) bound->tighten(clock::now());
    });
    FAIL("expired request was admitted");
  } catch (const shared_cancelled& e) {
    CHECK(e.reason == query_admission::shared_stop::deadline);
  }
  REQUIRE(checks == 2);
  CHECK(m.snapshot().queued_queries == 0);
  CHECK(m.snapshot().active_queries == 0);
  CHECK(m.snapshot().completed_queries == 0);
}

TEST_CASE("FIFO withdrawal and expiration preserve the first stop while the waiter is delayed",
          "[query_admission][shared_admission][dynamic_deadline]")
{
  using clock = std::chrono::steady_clock;
  using stop  = query_admission::shared_stop;
  query_admission monitor;
  for (bool withdraw_first : {true, false}) {
    CAPTURE(withdraw_first);
    std::stop_source source;
    auto bound = monitor.make_shared_deadline(clock::time_point::max());
    int checks = 0;
    try {
      auto owner = monitor.acquire_shared(
        {first_attempt, source.get_token(), clock::time_point::max(), bound}, [&] {
          if (++checks != 2) return;
          REQUIRE(monitor.snapshot().queued_queries == 1);
          if (withdraw_first) source.request_stop();
          REQUIRE(bound->tighten(clock::now()));
          if (!withdraw_first) source.request_stop();
        });
      FAIL("stopped waiter charged a slot");
    } catch (const shared_cancelled& e) {
      CHECK(e.reason == (withdraw_first ? stop::cancelled : stop::deadline));
    }
    CHECK(checks == 2);
    CHECK(monitor.snapshot().queued_queries == 0);
    CHECK(monitor.snapshot().active_queries == 0);
    CHECK(monitor.snapshot().completed_queries == 0);
  }
}

TEST_CASE("Concurrent deadline updates use the earliest bound on this monitor only",
          "[query_admission][shared_admission][dynamic_deadline]")
{
  using clock = std::chrono::steady_clock;
  query_admission other;
  auto detached = [&] {
    query_admission local;
    auto end   = clock::now() + 2h;
    auto bound = local.make_shared_deadline(clock::time_point::max());
    REQUIRE_THROWS_AS(other.acquire_shared({first_attempt, {}, end, bound}, nothing),
                      std::logic_error);
    auto owner  = local.acquire_shared({first_attempt, {}, end, bound}, nothing);
    auto handle = owner.bind(first_attempt);
    auto window = local.continue_shared(handle, access_kind::query, nothing);
    std::latch start(3);
    auto write = [&](int offset) {
      start.arrive_and_wait();
      for (int step = 100; step >= 0; --step)
        bound->tighten(end - 1h + std::chrono::seconds(2 * step + offset));
    };
    auto a = std::async(std::launch::async, write, 0);
    auto b = std::async(std::launch::async, write, 1);
    start.arrive_and_wait();
    for (int step = 0; step != 100; ++step) {
      CHECK_FALSE(handle.interrupted());
      CHECK(local.snapshot().active_queries == 1);
    }
    a.get();
    b.get();
    CHECK(bound->get() == end - 1h);
    owner.finish();
    CHECK(local.snapshot().active_queries == 1);
    window.reset();
    CHECK(local.snapshot().active_queries == 0);
    return bound;
  }();
  CHECK_FALSE(detached->tighten(clock::now()));
  CHECK(other.snapshot().completed_queries == 0);
}

TEST_CASE("Continuation checks member withdrawal again after its unlocked health check",
          "[query_admission][dynamic_deadline][member_stop]")
{
  using admission = query_admission;
  using clock     = admission::clock;
  for (bool delivered : {false, true}) {
    for (int mode : {0, 1, 2}) {
      CAPTURE(delivered, mode);
      admission monitor;
      auto deadline = monitor.make_shared_deadline(clock::time_point::max());
      admission::attempt_key key{1, 2, 3};
      auto owner = monitor.acquire_shared({key, {}, clock::time_point::max(), deadline}, [] {});
      auto peer  = owner.bind(key);
      std::stop_source member;
      auto handle = delivered ? peer.for_member(member.get_token()) : peer;
      auto local  = delivered ? std::stop_token{} : member.get_token();
      std::optional<admission::permit> hold;
      if (mode == 2) hold.emplace(monitor.continue_shared(peer, access_kind::planning, [] {}));
      bool checked = false;
      try {
        // Simulate descheduling just after observing a live member. Tightening
        // can remove the owner entirely or leave it sealed behind a live guard.
        auto guard = monitor.continue_shared(
          handle,
          access_kind::query,
          [&] {
            REQUIRE_FALSE(member.stop_requested());
            checked = true;
            member.request_stop();
            if (mode) REQUIRE(deadline->tighten(clock::now()));
          },
          local);
        FAIL("withdrawn member obtained a continuation");
      } catch (const admission::shared_cancelled& e) {
        CHECK(e.reason == admission::shared_stop::cancelled);
      }
      REQUIRE(checked);
      if (!mode) {
        CHECK_FALSE(peer.interrupted());
        auto guard = monitor.continue_shared(peer, access_kind::query, [] {});
        CHECK(monitor.snapshot().active_queries == 1);
      } else {
        CHECK(peer.stop_reason() == admission::shared_stop::deadline);
        CHECK(monitor.snapshot().active_queries == (mode == 2 ? 1 : 0));
      }
      hold.reset();
      owner.finish();
      CHECK(monitor.snapshot().active_queries == 0);
      CHECK(monitor.snapshot().planners == 0);
      CHECK(monitor.snapshot().completed_queries == 1);
    }
  }
}

TEST_CASE("A planning retry follows the last maintenance owner and survives late subscription",
          "[query_admission][ffi_planning_retry]")
{
  query_admission monitor;
  auto pending = [&]() -> std::stop_token {
    try {
      (void)monitor.try_planning();
    } catch (const query_admission::maintenance_pending& blocked) {
      return blocked.retry;
    }
    throw std::logic_error("planning entered maintenance");
  };
  auto first  = monitor.acquire(access_kind::maintenance, [] {});
  auto retry  = pending();
  auto next   = std::async(std::launch::async,
                         [&] { return monitor.acquire(access_kind::maintenance, [] {}); });
  bool queued = await([&] { return monitor.snapshot().maintenance_waiters == 1; });
  first.reset();
  auto second = next.get();
  REQUIRE(queued);
  CHECK_FALSE(retry.stop_requested());
  CHECK(pending() == retry);
  bool unlocked = false;
  std::stop_callback observer(retry, [&] { unlocked = !monitor.snapshot().maintenance_active; });
  second.reset();
  CHECK(unlocked);
  bool fired = false;
  std::stop_callback late(retry, [&] { fired = true; });
  CHECK(fired);
  auto again    = monitor.acquire(access_kind::maintenance, [] {});
  auto shutdown = pending();
  CHECK_FALSE(shutdown.stop_requested());
  monitor.close();
  CHECK(shutdown.stop_requested());
  CHECK_THROWS_AS(monitor.try_planning(), std::runtime_error);
}
