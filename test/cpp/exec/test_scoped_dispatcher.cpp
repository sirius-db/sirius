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

#include "exec/scoped_dispatcher.hpp"
#include "query_id.hpp"

#include <catch.hpp>

#include <atomic>
#include <chrono>
#include <future>
#include <memory>
#include <thread>
#include <vector>

TEST_CASE("dispatcher settles a refused pool submission", "[scoped_dispatcher]")
{
  sirius::exec::static_thread_pool pool(1);
  sirius::exec::scoped_dispatcher dispatcher(pool);
  unsigned notifications = 0;
  dispatcher.set_stop_drain_callback([&] {
    dispatcher.wait_for_all();  // Notification runs outside the dispatcher mutex.
    ++notifications;
  });
  pool.stop();
  SECTION("empty") { dispatcher.request_stop(); }
  SECTION("enqueue")
  {
    CHECK_THROWS_WITH(dispatcher.enqueue([] {}), "thread pool is stopped");
  }
  SECTION("schedule")
  {
    CHECK_THROWS_WITH(dispatcher.schedule([] {}), "thread pool is stopped");
  }
  dispatcher.wait_for_all();
  CHECK_FALSE(dispatcher.schedule([] {}));
  bool executed = false;
  CHECK_NOTHROW(dispatcher.enqueue([&] { executed = true; }));
  dispatcher.wait_for_all();
  CHECK_FALSE(executed);
  dispatcher.request_stop();
  CHECK(notifications == 1);
}

TEST_CASE("failed dispatcher submission discards pending work without executing it inline",
          "[scoped_dispatcher]")
{
  sirius::exec::static_thread_pool pool(1);
  sirius::exec::scoped_dispatcher dispatcher(pool);
  unsigned executed    = 0;
  unsigned destroyed   = 0;
  auto pending_capture = std::shared_ptr<int>(new int{}, [&](int* value) {
    delete value;
    // Capture destruction must happen outside the dispatcher mutex. This reentrant enqueue
    // must be refused because the failed submission has stopped this dispatcher.
    dispatcher.enqueue([&] { ++executed; });
    ++destroyed;
  });
  auto failed_capture  = std::shared_ptr<int>(
    new int{}, [&, pending_capture = std::move(pending_capture)](int* value) mutable {
      delete value;
      // Destruction of the refused callable during unwinding runs here outside the pool
      // mutex, with the last dispatcher slot still reserved,
      // just before submit() enters its catch handler. Queue the competing producer's work
      // at that exact boundary, without timing assumptions or production failure hooks.
      pool.stop();  // Reentering the pool must also be safe during capture destruction.
      dispatcher.enqueue([&, pending_capture = std::move(pending_capture)] { ++executed; });
    });

  pool.stop();
  auto task = [failed_capture = std::move(failed_capture)] {};
  SECTION("enqueue")
  {
    CHECK_THROWS_WITH(dispatcher.enqueue(std::move(task)), "thread pool is stopped");
  }
  SECTION("schedule")
  {
    CHECK_THROWS_WITH(dispatcher.schedule(std::move(task)), "thread pool is stopped");
  }
  dispatcher.wait_for_all();
  CHECK(executed == 0);
  CHECK(destroyed == 1);
  CHECK_FALSE(dispatcher.schedule([] {}));
}

TEST_CASE("dispatcher stop callbacks can reenter enqueue", "[scoped_dispatcher]")
{
  sirius::exec::static_thread_pool pool(1);
  sirius::exec::scoped_dispatcher dispatcher(pool);
  std::promise<void> entered, release;
  auto released     = release.get_future();
  bool callback_ran = false;
  bool task_ran     = false;
  dispatcher.enqueue([&](std::stop_token token) {
    std::stop_callback callback(token, [&] {
      dispatcher.enqueue([&] { task_ran = true; });
      callback_ran = true;
    });
    entered.set_value();
    released.wait();
  });
  entered.get_future().wait();
  dispatcher.request_stop();
  release.set_value();
  dispatcher.wait_for_all();
  CHECK(callback_ran);
  CHECK_FALSE(task_ran);
}

TEST_CASE("dispatcher drains long pending chains across handoffs", "[scoped_dispatcher]")
{
  sirius::exec::static_thread_pool pool(1);
  sirius::exec::scoped_dispatcher dispatcher(pool);
  std::promise<void> entered, release;
  auto released = release.get_future();
  dispatcher.enqueue([&] {
    entered.set_value();
    released.wait();
  });
  entered.get_future().wait();
  std::atomic<unsigned> completed{0};
  for (int i = 0; i < 10000; ++i)
    dispatcher.enqueue([&] { ++completed; });
  release.set_value();
  dispatcher.wait_for_all();
  CHECK(completed == 10000);
}

TEST_CASE("dispatcher handoffs honor query priority and FIFO ties", "[scoped_dispatcher]")
{
  sirius::exec::static_thread_pool pool(1);
  sirius::exec::queue_priority first_priority =
    sirius::query_priority_bits(sirius::make_query_id(2));
  auto second_priority = first_priority;
  std::vector<int> expected;
  SECTION("older query overtakes a newer query's pending chain")
  {
    second_priority = sirius::query_priority_bits(sirius::make_query_id(1));
    expected        = {1, 4, 5, 2, 3};
  }
  SECTION("older query's continuations precede a newer query already queued")
  {
    second_priority = sirius::query_priority_bits(sirius::make_query_id(3));
    expected        = {1, 2, 3, 4, 5};
  }
  SECTION("equal priorities yield to already queued work") { expected = {1, 4, 2, 5, 3}; }

  SECTION("a later window can outrank the first dispatcher within one admission")
  {
    first_priority  = sirius::exec::queue_priority::for_window(sirius::make_query_id(2), {1, 2});
    second_priority = sirius::exec::queue_priority::for_window(sirius::make_query_id(3), {1, 1});
    expected        = {1, 4, 5, 2, 3};
  }

  sirius::exec::scoped_dispatcher first(pool, 1, first_priority);
  sirius::exec::scoped_dispatcher second(pool, 1, second_priority);
  std::vector<int> order;
  std::promise<void> entered, release;
  auto released = release.get_future();
  first.enqueue([&] {
    order.push_back(1);
    entered.set_value();
    released.wait();
  });
  entered.get_future().wait();
  first.enqueue([&] { order.push_back(2); });
  first.enqueue([&] { order.push_back(3); });
  // Exercise the blocking submission API as well; its continuation must retain priority.
  bool const accepted = second.schedule([&] { order.push_back(4); });
  second.enqueue([&] { order.push_back(5); });
  release.set_value();
  first.wait_for_all();
  second.wait_for_all();
  CHECK(accepted);
  CHECK(order == expected);
}

TEST_CASE("cancellation keeps a queued continuation outstanding", "[scoped_dispatcher]")
{
  sirius::exec::static_thread_pool pool(1);
  sirius::exec::scoped_dispatcher dispatcher(pool);
  std::promise<void> entered, release, blocker_entered, release_blocker;
  auto released        = release.get_future();
  auto blocker_release = release_blocker.get_future();
  unsigned executed = 0, destroyed = 0;
  std::promise<void> notification;
  auto notified                      = notification.get_future();
  unsigned destroyed_at_notification = 0;
  dispatcher.set_stop_drain_callback([&] {
    dispatcher.wait_for_all();
    destroyed_at_notification = destroyed;
    notification.set_value();
  });
  dispatcher.enqueue([&] {
    entered.set_value();
    released.wait();
  });
  entered.get_future().wait();
  auto capture = std::shared_ptr<int>(new int{}, [&](int* value) {
    delete value;
    // Cancellation must discard captures outside the dispatcher mutex.
    dispatcher.enqueue([&] { ++executed; });
    ++destroyed;
  });
  dispatcher.enqueue([&, capture = std::move(capture)] { ++executed; });
  // This is already queued when the dispatcher hands off its reserved slot.
  pool.schedule([&] {
    blocker_entered.set_value();
    blocker_release.wait();
  });
  release.set_value();
  blocker_entered.get_future().wait();
  dispatcher.request_stop();
  auto drained      = std::async(std::launch::async, [&] { dispatcher.wait_for_all(); });
  auto const status = drained.wait_for(std::chrono::milliseconds(50));
  auto const notification_status = notified.wait_for(std::chrono::milliseconds(0));
  release_blocker.set_value();
  drained.get();
  CHECK(status == std::future_status::timeout);
  CHECK(notification_status == std::future_status::timeout);
  REQUIRE(notified.wait_for(std::chrono::seconds(1)) == std::future_status::ready);
  CHECK(destroyed_at_notification == 1);
  CHECK(executed == 0);
  CHECK(destroyed == 1);
}

TEST_CASE("refused dispatcher handoff drains pending work on the current worker",
          "[scoped_dispatcher]")
{
  sirius::exec::static_thread_pool pool(1);
  sirius::exec::scoped_dispatcher dispatcher(pool);
  std::promise<void> entered, release;
  auto released = release.get_future();
  std::thread::id worker;
  bool same_worker   = true;
  unsigned completed = 0, destroyed = 0;
  dispatcher.enqueue([&] {
    worker = std::this_thread::get_id();
    entered.set_value();
    released.wait();
    // Refuse the next handoff without adding a failure injection API to production code.
    pool.stop();
  });
  entered.get_future().wait();
  for (int i = 0; i < 3; ++i) {
    auto capture = std::shared_ptr<int>(new int{}, [&](int* value) {
      delete value;
      ++destroyed;
    });
    dispatcher.enqueue([&, capture = std::move(capture)] {
      same_worker = same_worker && std::this_thread::get_id() == worker;
      ++completed;
    });
  }
  release.set_value();
  dispatcher.wait_for_all();
  CHECK(completed == 3);
  CHECK(destroyed == 3);
  CHECK(same_worker);
  CHECK(worker != std::this_thread::get_id());
}

TEST_CASE("dispatcher bounded stop retains cleanup ownership until the last capture",
          "[scoped_dispatcher]")
{
  sirius::exec::static_thread_pool pool(1);
  sirius::exec::scoped_dispatcher dispatcher(pool);
  std::promise<void> entered, release, drained;
  auto done     = drained.get_future();
  auto released = release.get_future();
  std::atomic<unsigned> disposed{0}, executed{0}, notified{0}, disposed_at_notification{0};
  dispatcher.set_stop_drain_callback([&] {
    disposed_at_notification = disposed.load();
    ++notified;
    drained.set_value();
  });
  dispatcher.enqueue([&] {
    entered.set_value();
    released.wait();
  });
  entered.get_future().wait();
  bool released_running = false;
  auto cleanup          = std::shared_ptr<void>(nullptr, [&](void*) {
    if (!released_running) release.set_value();
    dispatcher.request_stop();
    dispatcher.wait_for_all();
  });
  for (unsigned i = 0; i < 5; ++i) {
    auto capture = std::shared_ptr<int>(new int{}, [&](int* value) {
      delete value;
      ++disposed;
      dispatcher.enqueue([&] { ++executed; });  // Destruction remains outside the mutex.
    });
    dispatcher.enqueue([capture] {});
  }
  CHECK_FALSE(dispatcher.request_stop(2));
  CHECK(disposed == 2);
  release.set_value();
  released_running = true;
  std::promise<void> worker_idle;
  auto idle = worker_idle.get_future();
  pool.schedule([&] { worker_idle.set_value(); });
  idle.wait();  // The running slot is gone; queued captures alone must prevent drain.
  CHECK(notified == 0);
  CHECK_FALSE(dispatcher.request_stop(2));
  CHECK(disposed == 4);
  CHECK(notified == 0);
  CHECK(dispatcher.request_stop(2));
  CHECK(disposed == 5);
  CHECK(notified == 1);
  cleanup.reset();
  REQUIRE(done.wait_for(std::chrono::seconds{2}) == std::future_status::ready);
  CHECK(notified == 1);
  CHECK(disposed_at_notification == 5);
  CHECK(executed == 0);
}

TEST_CASE("dispatcher routes continuations to permanent worker domains",
          "[scoped_dispatcher][metadata_placement]")
{
  using namespace sirius::exec;
  auto allowed = thread_util::get_current_thread_affinity();
  REQUIRE_FALSE(allowed.empty());
  auto second = allowed.size() > 1 ? allowed[1] : allowed[0];
  static_thread_pool pool(2, "domain_test", {}, nullptr, {{allowed[0]}, {second}});
  scoped_dispatcher dispatcher(pool, 1);  // Force every subsequent job through pending/handoff.
  std::atomic<unsigned> wrong{0}, completed{0};
  for (int i = 0; i < 100; ++i) {
    auto domain = i % 2;
    dispatcher.enqueue(
      [&, domain] {
        auto actual = thread_util::get_current_thread_affinity();
        if (actual != std::vector<int>{domain ? second : allowed[0]}) ++wrong;
        ++completed;
      },
      domain,
      i % 3 == 0);
  }
  dispatcher.wait_for_all();
  CHECK(completed == 100);
  CHECK(wrong == 0);
}

TEST_CASE("coalescing bypasses metadata backlog without starving metadata", "[scoped_dispatcher]")
{
  using namespace sirius::exec;
  static_thread_pool pool(1);
  scoped_dispatcher dispatcher(pool);
  std::promise<void> entered, release;
  auto released = release.get_future();
  dispatcher.enqueue([&] {
    entered.set_value();
    released.wait();
  });
  entered.get_future().wait();
  std::vector<char> order;
  for (int i = 0; i < 20; ++i)
    dispatcher.enqueue([&] { order.push_back('m'); });
  for (int i = 0; i < 20; ++i)
    dispatcher.enqueue([&] { order.push_back('c'); }, -1, true);
  release.set_value();
  dispatcher.wait_for_all();
  REQUIRE(order.size() == 40);
  for (size_t i = 0; i < order.size(); ++i)
    CHECK(order[i] == (i % 2 ? 'm' : 'c'));
}

TEST_CASE("routed handoff reports its original failure before disposal and final drain",
          "[scoped_dispatcher][review_regression]")
{
  using namespace sirius::exec;
  bool coalescing = GENERATE(false, true);
  auto allowed    = thread_util::get_current_thread_affinity();
  REQUIRE_FALSE(allowed.empty());
  static_thread_pool pool(1, "handoff_failure", {}, nullptr, {{allowed.front()}});
  scoped_dispatcher dispatcher(pool, 1);
  std::promise<void> entered, release, reporting, release_report, notification;
  auto released      = release.get_future();
  auto reported      = reporting.get_future();
  auto finish_report = release_report.get_future();
  auto notified      = notification.get_future();
  std::exception_ptr original;
  unsigned disposed = 0, executed = 0, reports = 0;
  bool pending_saw_original = false, reentered = false;
  dispatcher.set_submission_error_callback([&](auto error) {
    original = error;
    ++reports;
    // Error delivery may stop the dispatcher and dispose other accepted work.
    // Reentering here must be safe, and the original error must already be saved.
    dispatcher.request_stop();
    reentered = true;
    reporting.set_value();
    finish_report.wait();
  });
  dispatcher.set_stop_drain_callback([&] {
    dispatcher.wait_for_all();
    notification.set_value();
  });
  dispatcher.enqueue(
    [&] {
      entered.set_value();
      released.wait();
      pool.stop();
    },
    0);
  entered.get_future().wait();
  for (int i = 0; i < 2; ++i) {
    auto capture = std::shared_ptr<int>(new int(i), [&](int* value) {
      if (*value == 1) pending_saw_original = bool(original);
      delete value;
      ++disposed;
      // Capture destruction can reenter both the pool and dispatcher.
      pool.stop();
      dispatcher.enqueue([] {});
    });
    dispatcher.enqueue([&, capture = std::move(capture)] { ++executed; }, 0, coalescing);
  }
  release.set_value();
  auto const report_status = reported.wait_for(std::chrono::seconds(2));
  // Always release a held callback before an assertion can leave this scope.
  auto drain               = std::async(std::launch::async, [&] { dispatcher.wait_for_all(); });
  auto drain_status        = drain.wait_for(std::chrono::milliseconds(20));
  auto notification_status = notified.wait_for(std::chrono::milliseconds(0));
  release_report.set_value();
  drain.get();
  REQUIRE(report_status == std::future_status::ready);
  CHECK(drain_status == std::future_status::timeout);
  CHECK(notification_status == std::future_status::timeout);
  REQUIRE(notified.wait_for(std::chrono::seconds(1)) == std::future_status::ready);
  REQUIRE(original);
  CHECK_THROWS_WITH(std::rethrow_exception(original), "thread pool is stopped");
  CHECK(reports == 1);
  CHECK(pending_saw_original);
  CHECK(reentered);
  CHECK(disposed == 2);
  CHECK(executed == 0);
}
