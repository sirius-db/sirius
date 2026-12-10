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

#include "exec/query_admission.hpp"
#include "exec/query_group.hpp"
#include "sirius/exception.hpp"

#include <catch.hpp>

#include <atomic>
#include <chrono>
#include <future>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using Catch::Matchers::ContainsSubstring;
using sirius::exec::query_admission;
using sirius::exec::query_group_options;
using sirius::exec::query_group_registry;
using sirius::exec::query_group_stop;
using namespace std::chrono_literals;

namespace {

template <class Predicate>
bool await(Predicate p)
{
  auto end = std::chrono::steady_clock::now() + 5s;
  while (!p() && std::chrono::steady_clock::now() < end)
    std::this_thread::sleep_for(1ms);
  return p();
}

// A registry over an admission monitor with `limit` query permits.
struct group_fixture {
  explicit group_fixture(std::size_t limit) { monitor.configure(limit); }

  query_admission monitor;
  query_group_registry registry{
    [this](const std::function<void()>& check) {
      return monitor.acquire(query_admission::access::query, check);
    },
    [this](const query_admission::permit& held) { return monitor.member_permit(held); }};
};

std::exception_ptr error_of(const std::string& what)
{
  return std::make_exception_ptr(std::runtime_error(what));
}

}  // namespace

TEST_CASE("the members of a query group run under one permit", "[query_group]")
{
  group_fixture f(1);
  const query_group_options options{2, 0ms};
  auto first               = f.registry.join(7, options);
  auto second              = f.registry.join(7, options);
  auto first_window        = first->await_admission();
  auto second_window       = second->await_admission();
  auto const second_ticket = second_window.ticket();
  REQUIRE(first_window.ticket() != second_ticket);
  REQUIRE(f.monitor.snapshot().active_queries == 1);
  // A member's permit holds no slot: the group's does, until the group ends.
  first_window.reset();
  second_window.reset();
  REQUIRE(f.monitor.snapshot().active_queries == 1);
  REQUIRE(f.monitor.snapshot().completed_queries == 0);

  // Another query waits for the group's one permit.
  auto other = std::async(std::launch::async, [&] {
    return f.monitor.acquire(query_admission::access::query, [] {}).ticket();
  });
  REQUIRE(await([&] { return f.monitor.snapshot().queued_queries == 1; }));

  first->retire(nullptr);
  REQUIRE(f.registry.live_groups() == 1);
  REQUIRE(f.monitor.snapshot().active_queries == 1);
  second->retire(nullptr);
  REQUIRE(f.registry.live_groups() == 0);
  REQUIRE(other.get() > second_ticket);
  REQUIRE(await([&] { return f.monitor.snapshot().active_queries == 0; }));
  REQUIRE(f.monitor.snapshot().completed_queries == 2);
}

TEST_CASE("a member that joins an admitted group runs at once", "[query_group]")
{
  group_fixture f(1);
  const query_group_options options{2, 0ms};
  // The receiver of a query arrives first and runs; with a permit per fragment its sender
  // would never be admitted.
  auto receiver = f.registry.join(3, options);
  (void)receiver->await_admission();
  auto sender = f.registry.join(3, options);
  (void)sender->await_admission();
  REQUIRE(f.monitor.snapshot().active_queries == 1);
  REQUIRE(f.monitor.snapshot().queued_queries == 0);
  sender->retire(nullptr);
  // Sealed, and its last member retires: the group ends.
  receiver->retire(nullptr);
  REQUIRE(f.registry.live_groups() == 0);
  REQUIRE(f.monitor.snapshot().active_queries == 0);
}

TEST_CASE("a query group keeps its permit until every expected member has joined", "[query_group]")
{
  group_fixture f(1);
  const query_group_options options{2, 0ms};
  auto sender = f.registry.join(4, options);
  (void)sender->await_admission();
  sender->retire(nullptr);
  // Not sealed: the receiver is still to come.
  REQUIRE(f.registry.live_groups() == 1);
  REQUIRE(f.monitor.snapshot().active_queries == 1);
  auto receiver = f.registry.join(4, options);
  (void)receiver->await_admission();
  receiver->retire(nullptr);
  REQUIRE(f.registry.live_groups() == 0);
  REQUIRE(f.monitor.snapshot().active_queries == 0);
}

TEST_CASE("a query group refuses a member it does not expect", "[query_group]")
{
  group_fixture f(1);
  const query_group_options options{1, 0ms};
  auto member = f.registry.join(1, options);
  REQUIRE_THROWS_WITH(f.registry.join(1, query_group_options{2, 0ms}),
                      ContainsSubstring("other options"));
  REQUIRE_THROWS_WITH(f.registry.join(1, query_group_options{1, 5ms}),
                      ContainsSubstring("other options"));
  REQUIRE_THROWS_WITH(f.registry.join(1, options), ContainsSubstring("already has its 1 members"));
  (void)member->await_admission();
  member->retire(nullptr);
  REQUIRE_THROWS_WITH(f.registry.join(1, options), ContainsSubstring("has ended"));
}

TEST_CASE("a query group that states no number of members ends when it is sealed", "[query_group]")
{
  group_fixture f(1);
  const query_group_options open{0, 0ms};
  auto first = f.registry.join(2, open);
  (void)first->await_admission();
  first->retire(nullptr);
  // Any number of members may still come, so the group keeps its permit.
  REQUIRE(f.registry.live_groups() == 1);
  REQUIRE(f.monitor.snapshot().active_queries == 1);
  auto second = f.registry.join(2, open);
  auto third  = f.registry.join(2, open);
  (void)second->await_admission();
  second->retire(nullptr);

  f.registry.seal(2);
  REQUIRE_THROWS_WITH(f.registry.join(2, open), ContainsSubstring("already has its 3 members"));
  // Sealed with a member that still runs: the group ends with it.
  REQUIRE(f.registry.live_groups() == 1);
  (void)third->await_admission();
  third->retire(nullptr);
  REQUIRE(f.registry.live_groups() == 0);
  REQUIRE(f.monitor.snapshot().active_queries == 0);
  REQUIRE_THROWS_WITH(f.registry.join(2, open), ContainsSubstring("has ended"));

  // Sealed after its last member retired: the group ends at once. An id without a group stays
  // free.
  auto only = f.registry.join(5, open);
  (void)only->await_admission();
  only->retire(nullptr);
  REQUIRE(f.monitor.snapshot().active_queries == 1);
  f.registry.seal(5);
  f.registry.seal(6);
  REQUIRE(f.registry.live_groups() == 0);
  REQUIRE(f.monitor.snapshot().active_queries == 0);
  auto later = f.registry.join(6, open);
  later->retire(nullptr);
  f.registry.seal(6);
  REQUIRE(f.registry.live_groups() == 0);
}

TEST_CASE("the first failure stops every member of a query group", "[query_group]")
{
  group_fixture f(1);
  const query_group_options options{4, 0ms};
  auto running = f.registry.join(9, options);
  auto failing = f.registry.join(9, options);
  auto late    = f.registry.join(9, options);
  (void)running->await_admission();
  (void)failing->await_admission();

  std::atomic<int> stops{0};
  std::string stop_cause;
  running->on_stop([&](const query_group_stop& stop) {
    try {
      std::rethrow_exception(stop.cause);
    } catch (std::exception const& e) {
      stop_cause = e.what();
    }
    ++stops;
  });
  failing->retire(error_of("scan failed"));
  REQUIRE(stops == 1);
  REQUIRE(stop_cause == "scan failed");
  // A second failure does not replace the first cause.
  late->retire(error_of("a later error"));
  REQUIRE_FALSE(running->stopped()->normal_end);
  REQUIRE_THROWS_WITH(std::rethrow_exception(running->stopped()->cause),
                      ContainsSubstring("scan failed"));
  // The fourth member arrives after the stop: it is refused with the cause.
  REQUIRE_THROWS_WITH(f.registry.join(9, options), ContainsSubstring("scan failed"));
  REQUIRE(f.registry.live_groups() == 1);
  running->retire(nullptr);
  REQUIRE(f.registry.live_groups() == 0);
  REQUIRE(f.monitor.snapshot().active_queries == 0);
  REQUIRE_THROWS_WITH(f.registry.join(9, options), ContainsSubstring("has ended"));
}

TEST_CASE("a stop wakes a member that waits for the group's permit", "[query_group]")
{
  group_fixture f(1);
  auto holder  = f.monitor.acquire(query_admission::access::query, [] {});
  auto member  = f.registry.join(5, query_group_options{2, 0ms});
  auto waiting = std::async(std::launch::async, [&] { (void)member->await_admission(); });
  REQUIRE(await([&] { return f.monitor.snapshot().queued_queries == 1; }));

  f.registry.cancel(5, error_of("the host cancelled"), false);
  REQUIRE_THROWS_WITH(waiting.get(), ContainsSubstring("the host cancelled"));
  REQUIRE(await([&] { return f.monitor.snapshot().queued_queries == 0; }));
  member->retire(nullptr);
  // Stopped, and no member left: the group ends without its second member.
  REQUIRE(f.registry.live_groups() == 0);
  holder.reset();
  REQUIRE(f.monitor.snapshot().active_queries == 0);
}

TEST_CASE("a normal end of the query cancels its members without a failure", "[query_group]")
{
  group_fixture f(1);
  const query_group_options options{2, 0ms};
  auto member = f.registry.join(6, options);
  (void)member->await_admission();
  bool normal = false;
  member->on_stop([&](const query_group_stop& stop) { normal = stop.normal_end; });
  f.registry.cancel(6, error_of("QUERY_FINISHED"), true);
  REQUIRE(normal);
  REQUIRE(member->stopped()->normal_end);
  REQUIRE_THROWS_WITH(f.registry.join(6, options), ContainsSubstring("has ended"));
  member->retire(nullptr);
  REQUIRE(f.registry.live_groups() == 0);
}

TEST_CASE("a cancel before the first member records the id as ended", "[query_group]")
{
  group_fixture f(1);
  f.registry.cancel(11, error_of("cancelled early"), false);
  REQUIRE_THROWS_WITH(f.registry.join(11, query_group_options{1, 0ms}),
                      ContainsSubstring("has ended"));
  REQUIRE(f.registry.live_groups() == 0);
}

TEST_CASE("a query group remembers a normal end of its query", "[query_group]")
{
  group_fixture f(1);
  const query_group_options options{2, 0ms};
  // Before the first member.
  f.registry.cancel(30, error_of("QUERY_FINISHED"), true);
  REQUIRE(f.registry.ended_normally(30));
  f.registry.cancel(31, error_of("cancelled early"), false);
  REQUIRE_FALSE(f.registry.ended_normally(31));
  REQUIRE_FALSE(f.registry.ended_normally(32));

  // While a member runs, and after the group has ended.
  auto member = f.registry.join(32, options);
  REQUIRE_FALSE(f.registry.ended_normally(32));
  f.registry.cancel(32, error_of("QUERY_FINISHED"), true);
  REQUIRE(f.registry.ended_normally(32));
  member->retire(nullptr);
  REQUIRE(f.registry.live_groups() == 0);
  REQUIRE(f.registry.ended_normally(32));

  // A failure that came first stays the cause.
  auto failing = f.registry.join(33, options);
  auto running = f.registry.join(33, options);
  failing->retire(error_of("scan failed"));
  f.registry.cancel(33, error_of("QUERY_FINISHED"), true);
  REQUIRE_FALSE(f.registry.ended_normally(33));
  running->retire(nullptr);
  REQUIRE(f.registry.live_groups() == 0);
  REQUIRE_FALSE(f.registry.ended_normally(33));
}

TEST_CASE("a stop request set after the stop is called at once", "[query_group]")
{
  group_fixture f(1);
  auto member = f.registry.join(12, query_group_options{2, 0ms});
  (void)member->await_admission();
  f.registry.cancel(12, error_of("too late"), false);
  int stops = 0;
  member->on_stop([&](const query_group_stop&) { ++stops; });
  REQUIRE(stops == 1);
  member->retire(nullptr);
  // A request is never called after retire().
  f.registry.cancel(12, error_of("again"), false);
  REQUIRE(stops == 1);
}

TEST_CASE("the deadline stops a query group", "[query_group]")
{
  group_fixture f(1);
  auto member = f.registry.join(13, query_group_options{2, 50ms});
  (void)member->await_admission();
  std::atomic<bool> stopped{false};
  member->on_stop([&](const query_group_stop&) { stopped = true; });
  REQUIRE(await([&] { return stopped.load(); }));
  REQUIRE_THROWS_WITH(std::rethrow_exception(member->stopped()->cause),
                      ContainsSubstring("reached its deadline of 50 ms"));
  member->retire(nullptr);
  REQUIRE(f.registry.live_groups() == 0);
  REQUIRE(f.monitor.snapshot().active_queries == 0);
}

TEST_CASE("query groups are admitted in turn", "[query_group]")
{
  group_fixture f(1);
  auto first = f.registry.join(20, query_group_options{1, 0ms});
  (void)first->await_admission();
  auto second  = f.registry.join(21, query_group_options{1, 0ms});
  auto waiting = std::async(std::launch::async, [&] { (void)second->await_admission(); });
  REQUIRE(await([&] { return f.monitor.snapshot().queued_queries == 1; }));
  REQUIRE(f.monitor.snapshot().active_queries == 1);
  first->retire(nullptr);
  waiting.get();
  REQUIRE(f.monitor.snapshot().active_queries == 1);
  second->retire(nullptr);
  REQUIRE(f.monitor.snapshot().active_queries == 0);
}
