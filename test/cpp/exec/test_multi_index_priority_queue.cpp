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

#include "catch.hpp"
#include "exec/multi_index_priority_queue.hpp"

#include <atomic>
#include <chrono>
#include <limits>
#include <memory>
#include <thread>
#include <vector>

using namespace sirius::exec;
using sirius::op::SiriusPhysicalOperatorType;

namespace {

struct payload {
  int id;
  index_keys keys;
};

// A level == one priority == one pipeline. Same-priority tasks therefore share a
// pipeline (and must also share an operator, which the scheduler guarantees);
// different priorities are different pipelines. Device may vary within a level.
index_keys keys_of(queue_priority priority,
                   SiriusPhysicalOperatorType op = SiriusPhysicalOperatorType::FILTER,
                   query_key query               = 0,
                   device_key device             = no_preferred_device)
{
  return index_keys{priority, op, query, device};
}

std::unique_ptr<payload> task(int id, const index_keys& keys)
{
  return std::make_unique<payload>(payload{id, keys});
}

multi_index_priority_queue<payload>::key_extractor by_keys()
{
  return [](const payload& p) { return p.keys; };
}

template <typename Queue>
std::vector<int> drain_front(Queue& q)
{
  std::vector<int> ids;
  while (auto t = q.try_pop()) {
    ids.push_back((*t)->id);
  }
  return ids;
}

}  // namespace

// =============================================================================
// Global priority ordering
// =============================================================================

TEST_CASE("multi_index pops lowest priority first", "[multi_index_priority_queue]")
{
  multi_index_priority_queue<payload> q(by_keys());
  q.push(task(10, keys_of(1)));
  q.push(task(11, keys_of(5)));
  q.push(task(12, keys_of(3)));
  q.push(task(13, keys_of(5)));  // same priority 5 -> same pipeline -> FIFO after id 11
  q.push(task(14, keys_of(0)));

  REQUIRE(drain_front(q) == std::vector<int>{14, 10, 12, 11, 13});
}

TEST_CASE("multi_index equal priorities preserve FIFO order", "[multi_index_priority_queue]")
{
  multi_index_priority_queue<payload> q(by_keys());
  for (int i = 0; i < 6; ++i) {
    q.push(task(i, keys_of(7)));  // one pipeline, six FIFO tasks
  }
  REQUIRE(drain_front(q) == std::vector<int>{0, 1, 2, 3, 4, 5});
}

TEST_CASE("multi_index pop and pop_back walk from both ends", "[multi_index_priority_queue]")
{
  multi_index_priority_queue<payload> q(by_keys());
  q.push(task(10, keys_of(1)));
  q.push(task(11, keys_of(5)));
  q.push(task(12, keys_of(3)));

  REQUIRE(q.pop()->id == 10);       // priority 1
  REQUIRE(q.pop_back()->id == 11);  // priority 5
  REQUIRE(q.size() == 1);
  REQUIRE(q.pop()->id == 12);
  REQUIRE(q.empty());
}

TEST_CASE("multi_index supports negative priorities", "[multi_index_priority_queue]")
{
  multi_index_priority_queue<payload> q(by_keys());
  q.push(task(10, keys_of(-5)));
  q.push(task(11, keys_of(0)));
  q.push(task(12, keys_of(-1)));
  REQUIRE(drain_front(q) == std::vector<int>{10, 12, 11});
}

// =============================================================================
// try_pop / try_pop_back on empty
// =============================================================================

TEST_CASE("multi_index try_pop variants return nullopt when empty", "[multi_index_priority_queue]")
{
  multi_index_priority_queue<payload> q(by_keys());
  REQUIRE_FALSE(q.try_pop().has_value());
  REQUIRE_FALSE(q.try_pop_back().has_value());
  REQUIRE_FALSE(q.try_pop_from(operator_index{SiriusPhysicalOperatorType::FILTER}).has_value());
  REQUIRE_FALSE(q.try_pop_from(query_index{0}).has_value());
  REQUIRE_FALSE(q.try_pop_from(gpu_index{0}).has_value());
  REQUIRE(q.empty());
  REQUIRE(q.size() == 0);
}

// =============================================================================
// Per-bucket introspection getters
// =============================================================================

TEST_CASE("multi_index reports per-bucket task counts", "[multi_index_priority_queue]")
{
  multi_index_priority_queue<payload> q(by_keys());
  // Three pipelines (priorities 1, 2, 3); operator is constant within each.
  q.push(task(1, keys_of(1, SiriusPhysicalOperatorType::FILTER, /*query=*/100)));
  q.push(task(2, keys_of(2, SiriusPhysicalOperatorType::FILTER, /*query=*/200)));
  q.push(task(3, keys_of(3, SiriusPhysicalOperatorType::PROJECTION, /*query=*/100)));

  REQUIRE(q.operator_bucket_count() == 2);  // FILTER (2 levels), PROJECTION (1)
  REQUIRE(q.query_bucket_count() == 2);     // 100 (2 levels), 200 (1)
  REQUIRE(q.device_bucket_count() == 1);    // all no-preference (-1)

  const auto op_sizes = q.operator_bucket_sizes();
  REQUIRE(op_sizes.at(SiriusPhysicalOperatorType::FILTER) == 2);
  REQUIRE(op_sizes.at(SiriusPhysicalOperatorType::PROJECTION) == 1);

  const auto query_sizes = q.query_bucket_sizes();
  REQUIRE(query_sizes.at(100) == 2);
  REQUIRE(query_sizes.at(200) == 1);

  // Draining the PROJECTION pipeline (priority 3) prunes it from every dimension.
  REQUIRE(q.try_pop_from(operator_index{SiriusPhysicalOperatorType::PROJECTION}).has_value());
  REQUIRE(q.operator_bucket_count() == 1);
  REQUIRE(q.query_bucket_sizes().at(100) == 1);  // only the priority-1 pipeline left in query 100
  REQUIRE(q.operator_bucket_sizes().count(SiriusPhysicalOperatorType::PROJECTION) == 0);
}

// =============================================================================
// Operator index (operator spans multiple pipelines / levels)
// =============================================================================

TEST_CASE("multi_index try_pop_from operator selects lowest-priority match",
          "[multi_index_priority_queue]")
{
  multi_index_priority_queue<payload> q(by_keys());
  // FILTER pipelines at priorities 4, 1, 9; HASH_JOIN pipelines at 0, 2.
  q.push(task(10, keys_of(4, SiriusPhysicalOperatorType::FILTER)));
  q.push(task(20, keys_of(0, SiriusPhysicalOperatorType::HASH_JOIN)));
  q.push(task(11, keys_of(1, SiriusPhysicalOperatorType::FILTER)));
  q.push(task(21, keys_of(2, SiriusPhysicalOperatorType::HASH_JOIN)));
  q.push(task(12, keys_of(9, SiriusPhysicalOperatorType::FILTER)));

  const operator_index filter{SiriusPhysicalOperatorType::FILTER};
  REQUIRE(q.size(filter) == 3);

  REQUIRE(q.try_pop_from(filter).value()->id == 11);       // lowest-priority FILTER (p=1)
  REQUIRE(q.try_pop_back_from(filter).value()->id == 12);  // highest-priority FILTER (p=9)

  REQUIRE(q.size(filter) == 1);  // id 10 (p=4) remains
  REQUIRE(q.size(operator_index{SiriusPhysicalOperatorType::HASH_JOIN}) == 2);
  REQUIRE(q.size() == 3);
}

TEST_CASE("multi_index try_pop_from returns nullopt for an absent operator",
          "[multi_index_priority_queue]")
{
  multi_index_priority_queue<payload> q(by_keys());
  q.push(task(10, keys_of(1, SiriusPhysicalOperatorType::FILTER)));
  REQUIRE_FALSE(q.try_pop_from(operator_index{SiriusPhysicalOperatorType::HASH_JOIN}).has_value());
  REQUIRE(q.size() == 1);
}

// =============================================================================
// Query-index popping (a query spans several priority levels)
// =============================================================================

TEST_CASE("multi_index query index spans its levels", "[multi_index_priority_queue]")
{
  multi_index_priority_queue<payload> q(by_keys());
  // Query 7 spans two levels: priority 5 (ids 1, 4 -- FIFO) and priority 9 (id 3).
  // Query 8 is one level at priority 2 (id 2).
  q.push(task(1, keys_of(5, SiriusPhysicalOperatorType::FILTER, /*query=*/7)));
  q.push(task(4, keys_of(5, SiriusPhysicalOperatorType::FILTER, /*query=*/7)));
  q.push(task(3, keys_of(9, SiriusPhysicalOperatorType::FILTER, /*query=*/7)));
  q.push(task(2, keys_of(2, SiriusPhysicalOperatorType::PROJECTION, /*query=*/8)));

  REQUIRE(q.size(query_index{7}) == 3);
  REQUIRE(q.size(query_index{8}) == 1);

  // Query 7 scans its levels in priority order: priority 5 first (FIFO id 1, then
  // id 4), and the back is the highest level, priority 9 (id 3).
  REQUIRE(q.try_pop_from(query_index{7}).value()->id == 1);
  REQUIRE(q.try_pop_from(query_index{7}).value()->id == 4);
  REQUIRE(q.try_pop_back_from(query_index{7}).value()->id == 3);

  REQUIRE(q.size() == 1);
  REQUIRE(q.pop()->id == 2);
}

// =============================================================================
// Per-query drain
// =============================================================================

TEST_CASE("multi_index drain(query_index) leaves the queue open for later pushes",
          "[multi_index_priority_queue]")
{
  multi_index_priority_queue<payload> q(by_keys());
  q.push(task(1, keys_of(5, SiriusPhysicalOperatorType::FILTER, /*query=*/7)));

  q.drain(query_index{7});

  // Unlike interrupt(), a per-query drain must not close the queue: other queries keep
  // producing through it, and the drained query id may even be reused by a later push.
  REQUIRE(q.is_open());
  q.push(task(2, keys_of(5, SiriusPhysicalOperatorType::FILTER, /*query=*/8)));
  REQUIRE(q.size() == 1);
  REQUIRE(q.pop()->id == 2);
}

// =============================================================================
// Cross-index consistency
// =============================================================================

TEST_CASE("multi_index removal keeps every index consistent", "[multi_index_priority_queue]")
{
  multi_index_priority_queue<payload> q(by_keys());
  // One pipeline (priority 3, query 7, FILTER); two tasks preferring different GPUs.
  q.push(task(1, keys_of(3, SiriusPhysicalOperatorType::FILTER, /*query=*/7, /*device=*/0)));
  q.push(task(2, keys_of(3, SiriusPhysicalOperatorType::FILTER, /*query=*/7, /*device=*/1)));

  // Pop id 1 via the device index; it must vanish from level/operator/query too.
  REQUIRE(q.try_pop_from(gpu_index{0}).value()->id == 1);
  REQUIRE(q.size() == 1);
  REQUIRE(q.size(operator_index{SiriusPhysicalOperatorType::FILTER}) == 1);
  REQUIRE(q.size(query_index{7}) == 1);
  REQUIRE(q.size(gpu_index{0}) == 0);
  REQUIRE(q.size(gpu_index{1}) == 1);

  // Draining the last task empties and prunes every index.
  REQUIRE(q.try_pop_back().value()->id == 2);
  REQUIRE(q.empty());
  REQUIRE(q.operator_bucket_count() == 0);
  REQUIRE(q.query_bucket_count() == 0);
  REQUIRE(q.device_bucket_count() == 0);
}

TEST_CASE("multi_index refills a level after it drains to empty", "[multi_index_priority_queue]")
{
  multi_index_priority_queue<payload> q(by_keys());
  const operator_index filter{SiriusPhysicalOperatorType::FILTER};

  q.push(task(1, keys_of(1, SiriusPhysicalOperatorType::FILTER)));
  REQUIRE(q.try_pop_from(filter).has_value());
  REQUIRE(q.size(filter) == 0);
  REQUIRE(q.operator_bucket_count() == 0);  // the level was pruned

  // Re-pushing the same priority recreates the pruned level cleanly.
  q.push(task(2, keys_of(1, SiriusPhysicalOperatorType::FILTER)));
  REQUIRE(q.size(filter) == 1);
  REQUIRE(q.try_pop_from(filter).value()->id == 2);
}

// =============================================================================
// Device (gpu) index -- preferred-device routing, -1 == no preference
// =============================================================================

TEST_CASE("multi_index gpu_index pops per preferred device across levels",
          "[multi_index_priority_queue]")
{
  multi_index_priority_queue<payload> q(by_keys());
  // Device 0 is preferred by tasks in two pipelines (priorities 1 and 5); device 1
  // by one pipeline (priority 2).
  q.push(task(2, keys_of(1, SiriusPhysicalOperatorType::FILTER, 0, /*device=*/0)));
  q.push(task(1, keys_of(5, SiriusPhysicalOperatorType::FILTER, 0, /*device=*/0)));
  q.push(task(3, keys_of(2, SiriusPhysicalOperatorType::FILTER, 0, /*device=*/1)));

  REQUIRE(q.size(gpu_index{0}) == 2);
  REQUIRE(q.size(gpu_index{1}) == 1);
  REQUIRE(q.device_bucket_count() == 2);

  REQUIRE(q.try_pop_from(gpu_index{0}).value()->id == 2);       // lowest priority (1)
  REQUIRE(q.try_pop_back_from(gpu_index{0}).value()->id == 1);  // highest priority (5)
  REQUIRE(q.size(gpu_index{0}) == 0);

  REQUIRE(q.try_pop_from(gpu_index{1}).value()->id == 3);
  REQUIRE(q.device_bucket_count() == 0);
  REQUIRE_FALSE(q.try_pop_from(gpu_index{0}).has_value());
}

TEST_CASE("multi_index gpu_index{-1} routes tasks with no preferred device",
          "[multi_index_priority_queue]")
{
  multi_index_priority_queue<payload> q(by_keys());
  q.push(task(10, keys_of(4)));  // device defaults to no_preferred_device (-1)
  q.push(task(11, keys_of(2)));  // device -1
  q.push(task(12, keys_of(1, SiriusPhysicalOperatorType::FILTER, 0, /*device=*/3)));

  const gpu_index no_pref{no_preferred_device};
  REQUIRE(q.size(no_pref) == 2);
  REQUIRE(q.size(gpu_index{3}) == 1);

  REQUIRE(q.try_pop_from(no_pref).value()->id == 11);  // p=2 before p=4
  REQUIRE(q.try_pop_from(no_pref).value()->id == 10);
  REQUIRE_FALSE(q.try_pop_from(no_pref).has_value());

  // The device-preferring task never leaked into the no-preference bucket.
  REQUIRE(q.size() == 1);
  REQUIRE(q.try_pop_from(gpu_index{3}).value()->id == 12);
  REQUIRE(q.device_bucket_sizes().empty());
}

TEST_CASE("multi_index try_pop_for_device orders this device and no preference by priority",
          "[multi_index_priority_queue]")
{
  multi_index_priority_queue<payload> q(by_keys());
  q.push(task(20, keys_of(3, SiriusPhysicalOperatorType::FILTER, 0, /*device=*/0)));
  q.push(task(21, keys_of(1)));  // no preferred device
  q.push(task(24, keys_of(5)));  // Arrives first, but the pinned task wins the tie.
  q.push(task(22, keys_of(5, SiriusPhysicalOperatorType::FILTER, 0, /*device=*/0)));
  q.push(task(23, keys_of(0, SiriusPhysicalOperatorType::FILTER, 0, /*device=*/1)));

  REQUIRE(q.try_pop_for_device(0).value()->id == 21);
  REQUIRE(q.try_pop_for_device(0).value()->id == 20);
  REQUIRE(q.try_pop_for_device(0).value()->id == 22);
  REQUIRE(q.try_pop_for_device(0).value()->id == 24);
  // Another device's task is never taken.
  REQUIRE_FALSE(q.try_pop_for_device(0).has_value());
  REQUIRE(q.try_pop_for_device(1).value()->id == 23);
  REQUIRE(q.empty());
}

TEST_CASE("multi_index leaves the pinned GPU free in either ready order",
          "[multi_index_priority_queue]")
{
  for (int first : {0, 1}) {
    CAPTURE(first);
    multi_index_priority_queue<payload> q(by_keys());
    q.push(task(1, keys_of(1)));
    q.push(task(2, keys_of(2, SiriusPhysicalOperatorType::FILTER, 0, /*device=*/0)));

    const int ready[] = {first, 1 - first};
    auto match        = q.try_pop_for_ready_devices(ready);
    REQUIRE(match.task);
    CHECK(match.task->id == 1);
    CHECK(ready[match.ready_index] == 1);
    REQUIRE(q.try_pop_for_device(0).value()->id == 2);
    CHECK(q.empty());
  }
}

TEST_CASE("multi_index can send newly arrived work to a previously skipped ready GPU",
          "[multi_index_priority_queue]")
{
  multi_index_priority_queue<payload> q(by_keys());
  const int ready[] = {0, 1};
  q.push(task(2, keys_of(2, SiriusPhysicalOperatorType::FILTER, 0, /*device=*/1)));
  REQUIRE_FALSE(q.try_pop_for_ready_devices(ready, 0).task);

  // GPU 0 is still ready when unbound work arrives before GPU 1's turn.
  q.push(task(1, keys_of(1)));
  auto match = q.try_pop_for_ready_devices(ready, 1);
  REQUIRE(match.task);
  CHECK(match.task->id == 1);
  CHECK(match.ready_index == 0);
  REQUIRE(q.try_pop_for_device(1).value()->id == 2);
}

TEST_CASE("multi_index keeps ready order when all ready GPUs have pinned work",
          "[multi_index_priority_queue]")
{
  multi_index_priority_queue<payload> q(by_keys());
  q.push(task(1, keys_of(1)));
  q.push(task(2, keys_of(2, SiriusPhysicalOperatorType::FILTER, 0, /*device=*/0)));
  q.push(task(3, keys_of(3, SiriusPhysicalOperatorType::FILTER, 0, /*device=*/1)));

  const int ready[] = {1, 0};
  auto match        = q.try_pop_for_ready_devices(ready);
  REQUIRE(match.task);
  CHECK(match.task->id == 1);
  CHECK(ready[match.ready_index] == 1);
  REQUIRE(q.try_pop_for_device(0).value()->id == 2);
  REQUIRE(q.try_pop_for_device(1).value()->id == 3);
}

TEST_CASE("multi_index device index stays consistent across other-index pops",
          "[multi_index_priority_queue]")
{
  multi_index_priority_queue<payload> q(by_keys());
  q.push(task(1, keys_of(1, SiriusPhysicalOperatorType::HASH_JOIN, /*query=*/9, /*device=*/2)));

  // Popping via the query index must also remove the node from the device index.
  REQUIRE(q.try_pop_from(query_index{9}).value()->id == 1);
  REQUIRE(q.size(gpu_index{2}) == 0);
  REQUIRE(q.device_bucket_count() == 0);
}

// =============================================================================
// try_pop_if -- predicate-filtered pops in pop order
// =============================================================================

TEST_CASE("multi_index try_pop_if pops the lowest-priority match globally",
          "[multi_index_priority_queue]")
{
  multi_index_priority_queue<payload> q(by_keys());
  q.push(task(1, keys_of(1)));  // odd id, priority 1
  q.push(task(2, keys_of(2)));  // even id, priority 2
  q.push(task(4, keys_of(3)));  // even id, priority 3

  // Scans in pop order (priority 1, 2, 3); first even id is 2 (at priority 2),
  // even though id 1 sits ahead globally.
  auto match = q.try_pop_if([](const payload& p) { return p.id % 2 == 0; });
  REQUIRE(match.has_value());
  REQUIRE((*match)->id == 2);
  REQUIRE(q.size() == 2);

  REQUIRE_FALSE(q.try_pop_if([](const payload&) { return false; }).has_value());
  REQUIRE(q.size() == 2);
}

TEST_CASE("multi_index try_pop_if honors FIFO within a level", "[multi_index_priority_queue]")
{
  multi_index_priority_queue<payload> q(by_keys());
  q.push(task(1, keys_of(5)));  // one pipeline (priority 5), three FIFO tasks
  q.push(task(2, keys_of(5)));
  q.push(task(3, keys_of(5)));

  auto match = q.try_pop_if([](const payload& p) { return p.id >= 2; });
  REQUIRE(match.has_value());
  REQUIRE((*match)->id == 2);  // FIFO: id 2 before id 3
  REQUIRE(q.size() == 2);
}

TEST_CASE("multi_index try_pop_if scoped to an operator bucket", "[multi_index_priority_queue]")
{
  multi_index_priority_queue<payload> q(by_keys());
  q.push(task(10, keys_of(1, SiriusPhysicalOperatorType::FILTER)));
  q.push(task(20, keys_of(2, SiriusPhysicalOperatorType::HASH_JOIN)));
  q.push(task(12, keys_of(3, SiriusPhysicalOperatorType::FILTER)));

  // Only FILTER levels are scanned (ascending priority); the HASH_JOIN task is
  // never considered even though it matches the predicate.
  auto match = q.try_pop_if(operator_index{SiriusPhysicalOperatorType::FILTER},
                            [](const payload& p) { return p.id != 10; });
  REQUIRE(match.has_value());
  REQUIRE((*match)->id == 12);
  REQUIRE(q.size(operator_index{SiriusPhysicalOperatorType::HASH_JOIN}) == 1);

  // No FILTER task matches -> nullopt, nothing removed.
  REQUIRE_FALSE(q.try_pop_if(operator_index{SiriusPhysicalOperatorType::FILTER},
                             [](const payload& p) { return p.id == 999; })
                  .has_value());
  REQUIRE(q.size() == 2);
}

TEST_CASE("multi_index try_pop_if scoped to a device bucket", "[multi_index_priority_queue]")
{
  multi_index_priority_queue<payload> q(by_keys());
  // Device 0 preferred at priorities 1 (id 2) and 5 (id 1); device 1 at priority 2.
  q.push(task(2, keys_of(1, SiriusPhysicalOperatorType::FILTER, 0, /*device=*/0)));
  q.push(task(1, keys_of(5, SiriusPhysicalOperatorType::FILTER, 0, /*device=*/0)));
  q.push(task(9, keys_of(2, SiriusPhysicalOperatorType::FILTER, 0, /*device=*/1)));

  // Scans device-0 buckets ascending (priority 1 then 5); id 2 fails, id 1 matches.
  auto match = q.try_pop_if(gpu_index{0}, [](const payload& p) { return p.id == 1; });
  REQUIRE(match.has_value());
  REQUIRE((*match)->id == 1);
  REQUIRE(q.size(gpu_index{0}) == 1);  // id 2 remains
  REQUIRE(q.size(gpu_index{1}) == 1);  // device 1 untouched

  REQUIRE_FALSE(q.try_pop_if(gpu_index{7}, [](const payload&) { return true; }).has_value());
}

// =============================================================================
// mutable_pop_if -- mutable predicate, directional scan (used by the downgrade path)
// =============================================================================

TEST_CASE("multi_index mutable_pop_if scans in the requested direction",
          "[multi_index_priority_queue]")
{
  multi_index_priority_queue<payload> q(by_keys());
  q.push(task(1, keys_of(1)));
  q.push(task(2, keys_of(2)));
  q.push(task(3, keys_of(3)));

  // front_to_back: lowest priority first -> first id >= 2 is id 2 (priority 2).
  auto front = q.mutable_pop_if([](payload& p) { return p.id >= 2; }, /*front_to_back=*/true);
  REQUIRE(front.has_value());
  REQUIRE((*front)->id == 2);

  // back_to_front over {1, 3}: highest priority first -> first match is id 3 (priority 3).
  auto back = q.mutable_pop_if([](payload& p) { return p.id >= 1; }, /*front_to_back=*/false);
  REQUIRE(back.has_value());
  REQUIRE((*back)->id == 3);

  REQUIRE(q.size() == 1);
  REQUIRE_FALSE(q.mutable_pop_if([](payload&) { return false; }, true).has_value());
}

TEST_CASE("multi_index mutable_pop_if honors direction within a level",
          "[multi_index_priority_queue]")
{
  multi_index_priority_queue<payload> q(by_keys());
  for (int i = 1; i <= 3; ++i) {
    q.push(task(i, keys_of(5)));  // one level (priority 5), FIFO: 1, 2, 3
  }
  REQUIRE(q.mutable_pop_if([](payload&) { return true; }, /*front_to_back=*/true).value()->id == 1);
  REQUIRE(q.mutable_pop_if([](payload&) { return true; }, /*front_to_back=*/false).value()->id ==
          3);
  REQUIRE(q.pop()->id == 2);
}

// =============================================================================
// Thread-safety: blocking pop, interrupt, drain
// =============================================================================

TEST_CASE("multi_index blocking pop wakes when a task is pushed", "[multi_index_priority_queue]")
{
  multi_index_priority_queue<payload> q(by_keys());

  int popped_id = -1;
  std::thread consumer([&] {
    auto t = q.pop();  // blocks until the producer pushes
    if (t) { popped_id = t->id; }
  });

  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  q.push(task(42, keys_of(1)));
  consumer.join();

  REQUIRE(popped_id == 42);
  REQUIRE(q.empty());
}

TEST_CASE("multi_index interrupt wakes a blocked pop with nullptr", "[multi_index_priority_queue]")
{
  multi_index_priority_queue<payload> q(by_keys());

  bool got_null = false;
  std::thread consumer([&] {
    auto t   = q.pop();  // blocks on the empty queue
    got_null = (t == nullptr);
  });

  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  REQUIRE(q.is_open());
  q.interrupt();
  consumer.join();

  REQUIRE(got_null);
  REQUIRE_FALSE(q.is_open());

  // While interrupted, push drops the task instead of enqueuing it (the shutdown
  // contract the downgrade/RAII return path relies on).
  q.push(task(99, keys_of(1)));
  REQUIRE(q.empty());
  REQUIRE(q.pop() == nullptr);  // still interrupted and empty

  // reactivate() restores normal push/pop.
  q.reactivate();
  REQUIRE(q.is_open());
  q.push(task(7, keys_of(1)));
  REQUIRE(q.pop()->id == 7);
}

TEST_CASE("multi_index drain drops all tasks and clears every index",
          "[multi_index_priority_queue]")
{
  multi_index_priority_queue<payload> q(by_keys());
  q.push(task(1, keys_of(1, SiriusPhysicalOperatorType::FILTER, 100, 0)));
  q.push(task(2, keys_of(2, SiriusPhysicalOperatorType::PROJECTION, 200, 1)));
  REQUIRE(q.size() == 2);

  q.drain();

  REQUIRE(q.empty());
  REQUIRE(q.size() == 0);
  REQUIRE(q.operator_bucket_count() == 0);
  REQUIRE(q.query_bucket_count() == 0);
  REQUIRE(q.device_bucket_count() == 0);
  REQUIRE_FALSE(q.try_pop().has_value());

  // Still usable after a drain.
  q.push(task(3, keys_of(1)));
  REQUIRE(q.pop()->id == 3);
}

TEST_CASE("multi_index drain(query_index) drops only that query's tasks",
          "[multi_index_priority_queue]")
{
  multi_index_priority_queue<payload> q(by_keys());
  // Query 7: pipelines at priorities 5 (id 1) and 9 (id 3). Query 8: priority 2 (id 2).
  q.push(task(1, keys_of(5, SiriusPhysicalOperatorType::FILTER, /*query=*/7, /*device=*/2)));
  q.push(task(2, keys_of(2, SiriusPhysicalOperatorType::PROJECTION, /*query=*/8)));
  q.push(task(3, keys_of(9, SiriusPhysicalOperatorType::FILTER, /*query=*/7)));

  q.drain(query_index{7});

  // Only query 8 (id 2) survives -- in every index.
  REQUIRE(q.size() == 1);
  REQUIRE(q.query_bucket_count() == 1);
  REQUIRE(q.size(query_index{7}) == 0);
  REQUIRE(q.size(query_index{8}) == 1);
  REQUIRE(q.size(operator_index{SiriusPhysicalOperatorType::FILTER}) == 0);
  REQUIRE(q.size(operator_index{SiriusPhysicalOperatorType::PROJECTION}) == 1);
  REQUIRE(q.size(gpu_index{2}) == 0);  // id 1's device bucket cleared
  REQUIRE(q.size(gpu_index{no_preferred_device}) == 1);
  REQUIRE(q.pop()->id == 2);

  // Draining an absent query is a no-op.
  q.drain(query_index{999});
  REQUIRE(q.empty());
}

TEST_CASE("multi_index survives concurrent producers and consumers", "[multi_index_priority_queue]")
{
  multi_index_priority_queue<payload> q(by_keys());
  constexpr int kProducers   = 4;
  constexpr int kPerProducer = 250;
  constexpr int kTotal       = kProducers * kPerProducer;

  std::atomic<int> consumed{0};
  std::atomic<bool> stop{false};

  std::vector<std::thread> consumers;
  for (int c = 0; c < 3; ++c) {
    consumers.emplace_back([&] {
      while (!stop.load() || !q.empty()) {
        if (auto t = q.try_pop()) { consumed.fetch_add(1); }
      }
    });
  }

  std::vector<std::thread> producers;
  for (int p = 0; p < kProducers; ++p) {
    producers.emplace_back([&, p] {
      for (int i = 0; i < kPerProducer; ++i) {
        q.push(task(p * kPerProducer + i, keys_of(i % 7)));  // 7 pipelines, shared FIFO levels
      }
    });
  }

  for (auto& t : producers) {
    t.join();
  }
  stop.store(true);
  for (auto& t : consumers) {
    t.join();
  }

  REQUIRE(consumed.load() == kTotal);
  REQUIRE(q.empty());
}

TEST_CASE("multi_index drain runs destructors outside its lock", "[multi_index_priority_queue]")
{
  struct callback_task {
    index_keys keys;
    std::function<void()> on_destroy;
    ~callback_task()
    {
      if (on_destroy) { on_destroy(); }
    }
  };
  multi_index_priority_queue<callback_task> queue([](auto const& task) { return task.keys; });
  bool destroyed   = false;
  auto item        = std::make_unique<callback_task>();
  item->keys       = keys_of(1, SiriusPhysicalOperatorType::FILTER, 7);
  item->on_destroy = [&] {
    // Reenter the queue: this deadlocks if disposal still holds its mutex.
    CHECK(queue.size() == 0);
    destroyed = true;
  };
  queue.push(std::move(item));
  SECTION("all queries") { queue.drain(); }
  SECTION("one query") { queue.drain(query_index{7}); }
  CHECK(destroyed);
}

TEST_CASE("window ordering preserves pipeline order and per-window drains",
          "[multi_index_priority_queue][window_priority]")
{
  multi_index_priority_queue<payload> q(by_keys());
  auto push = [&](int id, unsigned window, window_order order, unsigned rank, int device = 0) {
    auto priority = queue_priority::for_window(sirius::make_query_id(window), order, rank);
    REQUIRE(
      q.push(task(id, keys_of(priority, SiriusPhysicalOperatorType::FILTER, window, device))));
  };

  SECTION("one logical query retains window FIFO before pipeline rank and task FIFO")
  {
    auto order = GENERATE(window_order{}, window_order{92, 12});
    push(4, 8, order, 0);
    push(2, 7, order, 3);
    push(3, 7, order, 3);
    push(1, 7, order, 0);
    CHECK(drain_front(q) == std::vector<int>{1, 2, 3, 4});
  }
  SECTION("a late producer can inherit admission order without a distinct execution rank")
  {
    // A1, B, A2 open in that order. All three have eligible tasks at selection.
    auto select = [&](window_order a1, window_order b, window_order a2) {
      push(1, 7, a1, 0);
      push(2, 8, b, 0);
      push(3, 9, a2, 1);
      return drain_front(q);
    };
    CHECK(select({}, {}, {}) == std::vector<int>{1, 2, 3});
    CHECK(select({1, 0}, {2, 0}, {1, 0}) == std::vector<int>{1, 3, 2});
    CHECK(select({1, 1}, {2, 0}, {1, 0}) == std::vector<int>{3, 1, 2});
  }
  SECTION("admission then execution rank select eligible work including unbound tasks")
  {
    push(1, 7, {4, 0}, 0);
    push(2, 8, {3, 2}, 0);
    push(3, 9, {3, 1}, 7, no_preferred_device);
    push(4, 10, {3, 0}, 0, 1);
    REQUIRE(q.try_pop_for_device(0).value()->id == 3);
    REQUIRE(q.pop_back()->id == 1);
    CHECK(drain_front(q) == std::vector<int>{4, 2});
  }
  SECTION("same admission, execution rank and local pipeline rank remain distinct levels")
  {
    push(1, 10, {3, 2}, 1);
    push(2, 11, {3, 2}, 1);
    push(3, 10, {3, 2}, 1);
    REQUIRE(q.try_pop_from(query_index{11}).value()->id == 2);
    CHECK(drain_front(q) == std::vector<int>{1, 3});
  }
}

TEST_CASE("window priority keeps the full pipeline rank and signed pool ordering",
          "[window_priority]")
{
  constexpr auto max_rank = std::numeric_limits<std::uint32_t>::max();
  constexpr auto q        = sirius::make_query_id(sirius::max_query_id);
  constexpr auto a        = queue_priority::for_window(q, {3, max_rank}, max_rank);
  constexpr auto b        = queue_priority::for_window(sirius::make_query_id(1), {4, 0});
  CHECK(a < b);
  CHECK(a.window_pipeline == std::numeric_limits<std::int64_t>::max());
  CHECK(b < queue_priority::last());
  CHECK_THROWS_AS(queue_priority::for_window(q, {max_rank, max_rank}, max_rank),
                  std::overflow_error);
  CHECK(queue_priority{-1} < queue_priority{0});
  CHECK_THROWS_AS(queue_priority::for_window(sirius::make_query_id(0x80000000U)),
                  std::overflow_error);
  CHECK_THROWS_AS(queue_priority::for_window(q, {}, std::uint64_t{1} << 32), std::overflow_error);
}
