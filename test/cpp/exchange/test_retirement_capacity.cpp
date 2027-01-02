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

#include "exchange/attempt_directory.hpp"

#include <absl/cleanup/cleanup.h>
#include <catch.hpp>

#include <barrier>
#include <future>
#include <thread>
#include <vector>

namespace {
using namespace sirius::exchange;
using namespace sirius::exchange::detail;

TEST_CASE("Concurrent first reservations share one slot until the last refund",
          "[exchange][local_runtime][capacity]")
{
  REQUIRE_THROWS_AS(retirement_capacity{0}, std::invalid_argument);
  REQUIRE_THROWS_AS(retirement_capacity{65}, std::invalid_argument);
  retirement_capacity pool{8};
  generation_slot first, peer, next;
  {
    std::barrier acquired{9}, release{9};
    std::array<unsigned, 8> slots{};
    std::vector<std::jthread> threads;
    for (auto& index : slots) {
      threads.emplace_back([&] {
        auto permit = pool.try_reserve(first);
        index       = permit ? permit.index() : 64;
        acquired.arrive_and_wait();
        release.arrive_and_wait();
      });
    }
    acquired.arrive_and_wait();
    auto other = pool.try_reserve(peer);
    std::array<generation_slot, 6> more;
    std::vector<retirement_capacity::permit> held;
    for (auto& g : more)
      held.push_back(pool.try_reserve(g));
    auto extra = pool.try_reserve(next);
    release.arrive_and_wait();
    REQUIRE(other);
    CHECK_FALSE(extra);
    for (auto slot : slots) {
      CHECK(slot == slots[0]);
      CHECK(slot < 8);
      CHECK(slot != other.index());
    }
  }
  auto replacement = pool.try_reserve(next);
  REQUIRE(replacement);
  CHECK(pool.try_reserve(peer));
}

using namespace std::chrono_literals;

struct admission_fixture {
  attempt_directory directory;
  std::shared_ptr<retirement_capacity> pool = directory.capacity =
    std::make_shared<retirement_capacity>(1);
  attempt_state holder{{1, 1}, directory}, first{{1, 2}, directory}, peer{{1, 3}, directory};
  capacity_waiter a{first.cancellation()}, b{peer.cancellation()};
  std::optional<retirement_capacity::permit> held{pool->try_reserve(holder.slot)};
  void queue()
  {
    for (unsigned i = 0; i < 16; ++i)
      CHECK_FALSE(pool->try_reserve(first.slot, &a));
    CHECK_FALSE(pool->try_reserve(peer.slot, &b));
  }
  // Rescue either sleep site on failed assertions or partial worker launch.
  // Do not depend on the notification under test to join the futures.
  void rescue_waiters()
  {
    auto& signal = first.gate->capacity_change;
    signal.state.fetch_add(cancellation_word::tick);
    signal.bell.fetch_xor(1);
    signal.bell.notify_all();
    signal.state.notify_all();
  }
};

TEST_CASE_METHOD(admission_fixture,
                 "Only live subscriptions participate in generation FIFO",
                 "[exchange][local_runtime][capacity]")
{
  static_assert(!std::is_copy_constructible_v<capacity_waiter>);
  CHECK_THROWS_AS(pool->try_reserve(first.slot, &b), std::invalid_argument);
  CHECK(pool->try_reserve(holder.slot));
  auto version = a.snapshot();
  queue();
  CHECK_FALSE(pool->try_reserve(holder.slot));
  held.reset();
  CHECK(a.snapshot() != version);
  CHECK_FALSE(pool->try_reserve(first.slot));
  CHECK_FALSE(pool->try_reserve(holder.slot));
  CHECK_FALSE(pool->try_reserve(peer.slot, &b));
  SECTION("move transfers the turn")
  {
    auto next = std::move(a);
    CHECK(pool->try_reserve(first.slot, &next));
  }
  SECTION("scope exit immediately returns a grant") { auto drop = std::move(a); }
  SECTION("a stopped generation cannot claim")
  {
    REQUIRE(first.cancellation().request_cancel());
    CHECK_FALSE(pool->try_reserve(first.slot, &a));
    pool->withdraw(first.slot);
  }
  CHECK(pool->try_reserve(peer.slot, &b));
  CHECK(pool->try_reserve(holder.slot));
}

TEST_CASE_METHOD(admission_fixture,
                 "An unclaimed turn expires once and cannot revoke a later cohort",
                 "[exchange][local_runtime][capacity]")
{
  capacity_waiter sibling{first.cancellation()};
  queue();
  REQUIRE_FALSE(pool->try_reserve(first.slot, &sibling));
  held.reset();
  auto due = pool->poll(retirement_capacity::clock::now());
  REQUIRE(due != retirement_capacity::clock::time_point::max());
  CHECK(pool->poll(due - 1ns) == due);
  CHECK(pool->poll(due) > due);
  REQUIRE_FALSE(pool->try_reserve(first.slot, &sibling));
  CHECK(pool->try_reserve(peer.slot, &b));
  a = capacity_waiter{first.cancellation()};
  CHECK_FALSE(pool->try_reserve(holder.slot));
  auto mine = pool->try_reserve(first.slot, &sibling);
  REQUIRE(mine);
  pool->poll(due + 1h);
  CHECK_FALSE(pool->try_reserve(peer.slot));
}

TEST_CASE_METHOD(admission_fixture,
                 "The last subscriber leaves without dropping a sibling or blocking the queue",
                 "[exchange][local_runtime][capacity]")
{
  auto grant = GENERATE(false, true);
  queue();
  capacity_waiter sibling{first.cancellation()};
  REQUIRE_FALSE(pool->try_reserve(first.slot, &sibling));
  if (grant) held.reset();
  {
    auto drop = std::move(a);
  }
  held.reset();
  CHECK_FALSE(pool->try_reserve(peer.slot, &b));
  CHECK(pool->try_reserve(first.slot, &sibling));
  CHECK(pool->try_reserve(peer.slot, &b));
}

TEST_CASE_METHOD(admission_fixture,
                 "A saturated incumbent must drain before rejoining behind its peer",
                 "[exchange][local_runtime][capacity]")
{
  capacity_waiter again{holder.cancellation()};
  CHECK_FALSE(pool->try_reserve(first.slot, &a));
  for (int n = 0; n < 256; ++n)
    CHECK_FALSE(pool->try_reserve(holder.slot, &again));
  held.reset();
  CHECK_FALSE(pool->try_reserve(holder.slot, &again));
  CHECK(pool->try_reserve(first.slot, &a));
  CHECK(pool->try_reserve(holder.slot, &again));
}

TEST_CASE_METHOD(admission_fixture,
                 "Returning capacity skips a bounded cancelled prefix without barging",
                 "[exchange][local_runtime][capacity]")
{
  std::vector<std::unique_ptr<attempt_state>> stopped;
  std::vector<capacity_waiter> tickets;
  for (unsigned i = 0; i < 65; ++i) {
    auto& s = *stopped.emplace_back(std::make_unique<attempt_state>(execution_id{9, i}, directory));
    auto& ticket = tickets.emplace_back(s.cancellation());
    CHECK_FALSE(pool->try_reserve(s.slot, &ticket));
    REQUIRE(s.cancellation().request_cancel());
  }
  queue();
  held.reset();
  CHECK(stopped[8]->slot.waiting);
  CHECK_FALSE(pool->try_reserve(holder.slot));
  for (int i = 0; i < 9; ++i)
    pool->poll(retirement_capacity::clock::now());
  CHECK(pool->try_reserve(first.slot, &a));
  CHECK(pool->try_reserve(peer.slot, &b));
}

TEST_CASE_METHOD(admission_fixture,
                 "A parked waiter wakes on grant and cancellation before or after wait",
                 "[exchange][local_runtime][capacity]")
{
  bool cancel = GENERATE(false, true);
  bool early  = GENERATE(false, true);
  auto before = a.snapshot();
  REQUIRE_FALSE(pool->try_reserve(first.slot, &a));
  auto signal = [&] {
    if (cancel)
      REQUIRE(first.cancellation().request_cancel());
    else
      held.reset();
  };
  if (early) signal();
  std::promise<void> started;
  auto result          = std::async(std::launch::async, [&] {
    started.set_value();
    a.wait(before);
    return a.snapshot();
  });
  absl::Cleanup rescue = [&] { rescue_waiters(); };
  started.get_future().wait();
  if (!early) {
    CHECK(result.wait_for(20ms) == std::future_status::timeout);
    signal();
  }
  REQUIRE(result.wait_for(1s) == std::future_status::ready);
  std::move(rescue).Cancel();
  CHECK(result.get() != before);
  CHECK(bool(pool->try_reserve(first.slot, &a)) != cancel);
}
TEST_CASE_METHOD(admission_fixture,
                 "Capacity grants and inbox data wake independent subscriptions",
                 "[exchange][local_runtime][capacity]")
{
  auto inbox  = first.observe();
  auto token  = inbox.snapshot();
  auto before = a.snapshot();
  first.gate->notify_ready();
  CHECK(a.snapshot() == before);
  REQUIRE(inbox.snapshot() != token);
  token = inbox.snapshot();
  queue();
  held.reset();
  CHECK(inbox.snapshot() == token);
  REQUIRE(a.snapshot() != before);
  auto grant = a.snapshot();
  {
    auto permit = pool->try_reserve(first.slot, &a);
    REQUIRE(permit);
    CHECK(a.snapshot() == grant);
  }
  CHECK(pool->try_reserve(peer.slot, &b));
  CHECK(first.cancellation().request_cancel());
  CHECK(inbox.stopped());
  CHECK(a.snapshot() != grant);
}

TEST_CASE_METHOD(admission_fixture,
                 "A sibling claiming the grant wakes the remaining subscriber",
                 "[exchange][local_runtime][capacity]")
{
  capacity_waiter sibling{first.cancellation()};
  queue();
  REQUIRE_FALSE(pool->try_reserve(first.slot, &sibling));
  held.reset();
  auto before = sibling.snapshot();
  {
    auto mine = pool->try_reserve(first.slot, &a);
    REQUIRE(mine);
    CHECK(sibling.snapshot() != before);
    CHECK_FALSE(pool->try_reserve(first.slot, &sibling));
  }
  CHECK(pool->try_reserve(peer.slot, &b));
  CHECK(pool->try_reserve(first.slot, &sibling));
}

TEST_CASE_METHOD(admission_fixture,
                 "Capacity broadcast wakes siblings across native counter saturation",
                 "[exchange][local_runtime][capacity]")
{
  auto& signal     = first.gate->capacity_change;
  auto const limit = signal.saturated;
  signal.bell.store(limit - 1);
  auto before = a.snapshot();
  queue();
  auto broadcast = [&](auto action) {
    std::array<std::future<void>, 3> sleepers;
    absl::Cleanup rescue = [&] { rescue_waiters(); };
    for (auto& task : sleepers)
      task = std::async(std::launch::async, [&] { a.wait(before); });
    CHECK(sleepers.front().wait_for(20ms) == std::future_status::timeout);
    action();
    for (auto& task : sleepers)
      REQUIRE(task.wait_for(1s) == std::future_status::ready);
    std::move(rescue).Cancel();
    for (auto& task : sleepers)
      task.get();
    REQUIRE(a.snapshot() != before);
    CHECK(signal.bell.load() == limit);
    before = a.snapshot();
  };
  broadcast([&] { held.reset(); });
  broadcast([&] { signal.notify(); });
  broadcast([&] { CHECK(first.cancellation().request_cancel()); });
  CHECK(before & cancellation_word::cancelled);
  a.wait(before);
}

}  // namespace
