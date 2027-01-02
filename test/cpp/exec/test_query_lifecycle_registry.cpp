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
#include "duckdb/common/exception.hpp"
#include "exec/multi_index_priority_queue.hpp"
#include "exec/query_admission.hpp"
#include "exec/query_lifecycle_registry.hpp"
#include "memory/host_reservation.hpp"
#include "query_id.hpp"
#include "scan_manager/query_running_check.hpp"

#include <cucascade/memory/fixed_size_host_memory_resource.hpp>

#include <atomic>
#include <chrono>
#include <functional>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

using sirius::make_query_id;
using sirius::exec::query_lifecycle_registry;
using sirius::exec::query_lifecycle_state;

TEST_CASE("an unknown query refuses work", "[query_lifecycle_gate][concurrency]")
{
  query_lifecycle_registry registry;
  REQUIRE_FALSE(registry.accepts_work(make_query_id(7)));
  REQUIRE_FALSE(registry.state(make_query_id(7)).has_value());
  REQUIRE(registry.size() == 0);
}

TEST_CASE("open -> quiescing -> closed", "[query_lifecycle_gate][concurrency]")
{
  query_lifecycle_registry registry;
  const auto q = make_query_id(1);

  registry.open_query(q);
  REQUIRE(registry.accepts_work(q));
  REQUIRE(registry.state(q) == query_lifecycle_state::open);
  REQUIRE(registry.size() == 1);

  registry.quiesce(q);
  REQUIRE_FALSE(registry.accepts_work(q));
  REQUIRE(registry.state(q) == query_lifecycle_state::quiescing);

  registry.close(q);
  REQUIRE_FALSE(registry.accepts_work(q));
  REQUIRE_FALSE(registry.state(q).has_value());
  REQUIRE(registry.size() == 0);
}

TEST_CASE("quiescing one query leaves every other query accepting work",
          "[query_lifecycle_gate][concurrency]")
{
  // The whole point of the gate: teardown of one query must not refuse another query's work, the
  // way interrupting a shared queue does.
  query_lifecycle_registry registry;
  const auto a = make_query_id(1);
  const auto b = make_query_id(2);
  const auto c = make_query_id(3);

  registry.open_query(a);
  registry.open_query(b);
  registry.open_query(c);

  registry.quiesce(b);

  REQUIRE(registry.accepts_work(a));
  REQUIRE_FALSE(registry.accepts_work(b));
  REQUIRE(registry.accepts_work(c));

  registry.close(b);
  REQUIRE(registry.accepts_work(a));
  REQUIRE(registry.accepts_work(c));
  REQUIRE(registry.size() == 2);
}

TEST_CASE("quiesce and close are idempotent and safe on unknown queries",
          "[query_lifecycle_gate][concurrency]")
{
  query_lifecycle_registry registry;
  const auto q       = make_query_id(1);
  const auto unknown = make_query_id(99);

  // Cleanup can run twice on a failed query (finish() then the destructor backstop), and the
  // best-effort teardown path quiesces a query that may never have opened.
  REQUIRE_NOTHROW(registry.quiesce(unknown));
  REQUIRE_NOTHROW(registry.close(unknown));
  REQUIRE_FALSE(registry.accepts_work(unknown));

  registry.open_query(q);
  registry.quiesce(q);
  registry.quiesce(q);
  REQUIRE(registry.state(q) == query_lifecycle_state::quiescing);
  registry.close(q);
  REQUIRE_NOTHROW(registry.close(q));
  REQUIRE(registry.size() == 0);
}

TEST_CASE("a quiesce is visible to every reader once it returns",
          "[query_lifecycle_gate][concurrency]")
{
  // Producers call accepts_work() from pool workers while the cleanup thread quiesces. Readers
  // may legitimately observe either state before the quiesce lands, but once it has returned no
  // reader may still see the query as accepting work.
  query_lifecycle_registry registry;
  const auto gated  = make_query_id(1);
  const auto other  = make_query_id(2);
  constexpr int kNr = 4;

  registry.open_query(gated);
  registry.open_query(other);

  std::atomic<bool> stop{false};
  std::atomic<bool> quiesced{false};
  std::atomic<int> accepted_after_quiesce{0};
  std::atomic<int> other_refused{0};

  std::vector<std::thread> readers;
  readers.reserve(kNr);
  for (int i = 0; i < kNr; ++i) {
    readers.emplace_back([&] {
      while (!stop.load(std::memory_order_acquire)) {
        const bool seen_quiesced = quiesced.load(std::memory_order_acquire);
        if (registry.accepts_work(gated) && seen_quiesced) {
          accepted_after_quiesce.fetch_add(1, std::memory_order_relaxed);
        }
        // The unrelated query must never be refused, no matter what the gated one is doing.
        if (!registry.accepts_work(other)) {
          other_refused.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }

  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  registry.quiesce(gated);
  quiesced.store(true, std::memory_order_release);
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  stop.store(true, std::memory_order_release);
  for (auto& t : readers) {
    t.join();
  }

  REQUIRE(accepted_after_quiesce.load() == 0);
  REQUIRE(other_refused.load() == 0);
}

namespace {
using namespace std::chrono_literals;
using sirius::exec::query_submission_status;
using work_lease       = query_lifecycle_registry::work_lease;
using submission_guard = query_lifecycle_registry::submission_guard;

struct leased_request {
  work_lease lease;
  sirius::query_id_t query;
};

using request_queue = sirius::exec::multi_index_priority_queue<leased_request>;

sirius::exec::index_keys request_keys(const leased_request& request)
{
  return {sirius::query_priority_bits(request.query),
          sirius::op::SiriusPhysicalOperatorType::INVALID,
          sirius::value_of(request.query)};
}

static_assert(!std::is_copy_constructible_v<work_lease>);
static_assert(!std::is_copy_assignable_v<work_lease>);
static_assert(std::is_nothrow_move_constructible_v<work_lease>);
static_assert(std::is_nothrow_move_assignable_v<work_lease>);
static_assert(!std::is_copy_constructible_v<submission_guard>);
static_assert(!std::is_copy_assignable_v<submission_guard>);
static_assert(std::is_nothrow_move_constructible_v<submission_guard>);
static_assert(std::is_nothrow_move_assignable_v<submission_guard>);
}  // namespace

TEST_CASE("submission refusals preserve the acquisition reason",
          "[query_lifecycle_gate][concurrency]")
{
  query_lifecycle_registry registry;
  const auto q = make_query_id(1);
  auto missing = registry.try_begin_submission(q);
  REQUIRE_FALSE(missing);
  REQUIRE(missing.status() == query_submission_status::unknown);
  REQUIRE_FALSE(registry.try_acquire_work(q));

  registry.open_query(q);
  registry.quiesce(q);
  auto refused = registry.try_begin_submission(q);
  REQUIRE_FALSE(refused);
  REQUIRE(refused.status() == query_submission_status::quiescing);
  REQUIRE_FALSE(registry.try_acquire_work(q));
  registry.close(q);
  // Diagnosing a refusal must not re-read the now-erased registry and call it an unknown query.
  REQUIRE(refused.status() == query_submission_status::quiescing);
  REQUIRE(registry.try_begin_submission(q).status() == query_submission_status::unknown);
}

TEST_CASE("duplicate registration cannot reopen a query or replace its accounting",
          "[query_lifecycle_gate][concurrency]")
{
  query_lifecycle_registry registry;
  const auto q = make_query_id(1);
  registry.open_query(q);
  auto submission = registry.try_begin_submission(q);
  REQUIRE_THROWS_AS(registry.open_query(q), std::logic_error);
  REQUIRE(registry.activity(q).submissions == 1);
  registry.quiesce(q);
  REQUIRE_THROWS_AS(registry.open_query(q), std::logic_error);
  REQUIRE_FALSE(registry.accepts_work(q));
  REQUIRE(registry.activity(q).work == 1);
  REQUIRE_THROWS_AS(registry.close(q), std::logic_error);
  REQUIRE(registry.size() == 1);
  submission.finish();
  REQUIRE_NOTHROW(registry.close(q));
}

TEST_CASE("submission and work moves preserve continuous accounting",
          "[query_lifecycle_gate][concurrency]")
{
  query_lifecycle_registry registry;
  const auto q = make_query_id(1);
  registry.open_query(q);
  auto first  = registry.try_begin_submission(q);
  auto second = registry.try_begin_submission(q);
  REQUIRE(registry.activity(q).submissions == 2);
  REQUIRE(registry.activity(q).work == 2);

  second = std::move(first);  // Releases second's old registration, transfers first's.
  REQUIRE_FALSE(first);
  REQUIRE(second);
  REQUIRE(registry.activity(q).submissions == 1);
  REQUIRE(registry.activity(q).work == 1);
  auto moved = std::move(second);
  REQUIRE_FALSE(second);
  auto lease = moved.take_work_lease();
  REQUIRE_THROWS_AS(moved.take_work_lease(), std::logic_error);
  moved.finish();
  moved.finish();
  REQUIRE(registry.activity(q).submissions == 0);
  REQUIRE(registry.activity(q).work == 1);

  auto independent = registry.try_acquire_work(q);
  REQUIRE(registry.activity(q).work == 2);
  independent = std::move(lease);
  REQUIRE_FALSE(lease);
  REQUIRE(registry.activity(q).work == 1);
  auto final_lease = std::move(independent);
  registry.quiesce_and_wait_for_submissions(q);
  REQUIRE_THROWS_AS(registry.close(q), std::logic_error);
  final_lease.reset();
  final_lease.reset();
  REQUIRE(registry.activity(q).work == 0);
  REQUIRE_NOTHROW(registry.wait_for_work(q));
  registry.close(q);
}

TEST_CASE("quiesce settles a paused publisher before draining its queue",
          "[query_lifecycle_gate][concurrency]")
{
  query_lifecycle_registry registry;
  const auto a = make_query_id(1);
  const auto b = make_query_id(2);
  registry.open_query(a);
  registry.open_query(b);
  request_queue queue(request_keys);
  auto paused_publisher = registry.try_begin_submission(a);
  auto other_publisher  = registry.try_begin_submission(b);
  REQUIRE(paused_publisher);
  REQUIRE(other_publisher);

  // Force the exact check-to-push window: A is already admitted but has not inserted anything.
  registry.quiesce(a);
  std::promise<void> cleanup_started;
  auto started = cleanup_started.get_future();
  auto cleanup = std::async(std::launch::async, [&] {
    cleanup_started.set_value();
    registry.quiesce_and_wait_for_submissions(a);
    queue.drain(sirius::exec::query_index{sirius::value_of(a)});
  });
  started.wait();
  CHECK(cleanup.wait_for(20ms) == std::future_status::timeout);
  CHECK_FALSE(registry.try_begin_submission(a));
  CHECK(registry.accepts_work(b));

  // Previously admitted publication is allowed to finish after quiesce, before the drain.
  auto request =
    std::make_unique<leased_request>(leased_request{paused_publisher.take_work_lease(), a});
  CHECK(queue.push(std::move(request)));
  paused_publisher.finish();
  CHECK(cleanup.wait_for(5s) == std::future_status::ready);
  cleanup.get();
  CHECK(queue.empty());
  CHECK(registry.activity(a).work == 0);
  CHECK(registry.activity(b).submissions == 1);  // Cleanup never waited for B.
  registry.close(a);
}

TEST_CASE("a lease covers the gap after queue pop and before worker attribution",
          "[query_lifecycle_gate][concurrency]")
{
  query_lifecycle_registry registry;
  const auto q = make_query_id(1);
  registry.open_query(q);
  request_queue queue(request_keys);
  auto submission = registry.try_begin_submission(q);
  auto request = std::make_unique<leased_request>(leased_request{submission.take_work_lease(), q});
  REQUIRE(queue.push(std::move(request)));
  submission.finish();

  auto in_hand = queue.pop();
  REQUIRE(queue.empty());
  REQUIRE(registry.activity(q).work == 1);
  registry.quiesce_and_wait_for_submissions(q);
  queue.drain();
  std::promise<void> waiter_started;
  auto started = waiter_started.get_future();
  auto retired = std::async(std::launch::async, [&] {
    waiter_started.set_value();
    registry.wait_for_work(q);
  });
  started.wait();
  CHECK(retired.wait_for(20ms) == std::future_status::timeout);
  // Move to another thread without a release/reacquire interval, then dispose there.
  std::thread worker([work = std::move(in_hand)]() mutable { work.reset(); });
  worker.join();
  CHECK(retired.wait_for(5s) == std::future_status::ready);
  retired.get();
  CHECK(registry.activity(q).work == 0);
  registry.close(q);
}

TEST_CASE("exceptions and rejected pushes release submission and work guards",
          "[query_lifecycle_gate][concurrency]")
{
  query_lifecycle_registry registry;
  const auto q = make_query_id(1);
  registry.open_query(q);
  request_queue queue(request_keys);
  SECTION("construction exception")
  {
    auto throws = [&] {
      auto submission = registry.try_begin_submission(q);
      auto lease      = submission.take_work_lease();
      throw std::runtime_error("construction failed");
    };
    REQUIRE_THROWS_AS(throws(), std::runtime_error);
  }
  SECTION("queue rejects insertion")
  {
    queue.interrupt();
    auto submission = registry.try_begin_submission(q);
    auto request =
      std::make_unique<leased_request>(leased_request{submission.take_work_lease(), q});
    REQUIRE_FALSE(queue.push(std::move(request)));
    REQUIRE(registry.activity(q).work == 0);
    REQUIRE(registry.activity(q).submissions == 1);
  }
  SECTION("queue key extraction throws")
  {
    request_queue throwing_queue([](const leased_request&) -> sirius::exec::index_keys {
      throw std::runtime_error("key extraction failed");
    });
    auto throws = [&] {
      auto submission = registry.try_begin_submission(q);
      auto request =
        std::make_unique<leased_request>(leased_request{submission.take_work_lease(), q});
      throwing_queue.push(std::move(request));
    };
    REQUIRE_THROWS_AS(throws(), std::runtime_error);
  }
  REQUIRE(registry.activity(q).submissions == 0);
  REQUIRE(registry.activity(q).work == 0);
  registry.quiesce_and_wait_for_submissions(q);
  registry.close(q);
}

TEST_CASE("lifecycle waits require a closed gate and clear preserves live accounting",
          "[query_lifecycle_gate][concurrency]")
{
  query_lifecycle_registry registry;
  const auto idle = make_query_id(0);
  const auto q    = make_query_id(1);
  // The first entry passes the idle check; a later busy entry must prevent retirement of both.
  registry.open_query(idle);
  registry.open_query(q);
  auto idle_owner                  = std::make_shared<int>(1);
  auto busy_owner                  = std::make_shared<int>(2);
  std::weak_ptr<int> idle_resource = idle_owner;
  std::weak_ptr<int> busy_resource = busy_owner;
  registry.retain_resources(idle, idle_owner);
  registry.retain_resources(q, busy_owner);
  idle_owner.reset();
  busy_owner.reset();
  REQUIRE_THROWS_AS(registry.wait_for_submissions(q), std::logic_error);
  REQUIRE_THROWS_AS(registry.wait_for_work(q), std::logic_error);
  auto lease = registry.try_acquire_work(q);
  REQUIRE_THROWS_AS(registry.clear(), std::logic_error);
  REQUIRE(registry.size() == 2);
  REQUIRE_FALSE(registry.accepts_work(idle));
  REQUIRE_FALSE(registry.accepts_work(q));
  CHECK_FALSE(idle_resource.expired());
  CHECK_FALSE(busy_resource.expired());
  CHECK(registry.activity(q).work == 1);
  CHECK_FALSE(registry.try_begin_submission(idle));
  CHECK_FALSE(registry.try_begin_submission(q));
  lease.reset();
  REQUIRE_NOTHROW(registry.clear());
  REQUIRE(registry.size() == 0);
  CHECK(idle_resource.expired());
  CHECK(busy_resource.expired());
  REQUIRE_NOTHROW(registry.wait_for_submissions(q));
  REQUIRE_NOTHROW(registry.wait_for_work(q));
}

TEST_CASE("lifecycle handles can be released after the registry is destroyed",
          "[query_lifecycle_gate][concurrency]")
{
  work_lease lease;
  submission_guard submission;
  {
    query_lifecycle_registry registry;
    const auto q = make_query_id(1);
    registry.open_query(q);
    submission = registry.try_begin_submission(q);
    lease      = submission.take_work_lease();
  }
  // This protects accounting storage only; production resource owners must still drain users.
  REQUIRE_NOTHROW(submission.finish());
  REQUIRE_NOTHROW(lease.reset());
}

TEST_CASE("lifecycle waiters wake for each order of publisher and work retirement",
          "[query_lifecycle_gate][concurrency]")
{
  query_lifecycle_registry registry;
  const auto q = make_query_id(1);
  registry.open_query(q);
  auto submission = registry.try_begin_submission(q);
  work_lease lease;
  const auto order = GENERATE(0, 1, 2);
  // 0: both claims stay in the guard; 1: publisher retires first; 2: transferred work retires
  // first.
  if (order != 0) { lease = submission.take_work_lease(); }
  registry.quiesce(q);

  std::promise<void> publisher_wait_started;
  std::promise<void> work_wait_started;
  auto publisher_started = publisher_wait_started.get_future();
  auto work_started      = work_wait_started.get_future();
  auto publishers_done   = std::async(std::launch::async, [&] {
    publisher_wait_started.set_value();
    registry.wait_for_submissions(q);
  });
  auto work_done         = std::async(std::launch::async, [&] {
    work_wait_started.set_value();
    registry.wait_for_work(q);
  });
  publisher_started.wait();
  work_started.wait();
  CHECK(publishers_done.wait_for(20ms) == std::future_status::timeout);
  CHECK(work_done.wait_for(20ms) == std::future_status::timeout);

  if (order == 1) {
    submission.finish();
    CHECK(publishers_done.wait_for(5s) == std::future_status::ready);
    CHECK(work_done.wait_for(20ms) == std::future_status::timeout);
    lease.reset();
  } else {
    if (order == 2) {
      lease.reset();
      CHECK(work_done.wait_for(20ms) == std::future_status::timeout);
    }
    submission.finish();
  }

  CHECK(publishers_done.wait_for(5s) == std::future_status::ready);
  CHECK(work_done.wait_for(5s) == std::future_status::ready);
  publishers_done.get();
  work_done.get();
  CHECK(registry.activity(q).submissions == 0);
  CHECK(registry.activity(q).work == 0);
  registry.close(q);
}

TEST_CASE("query resources survive their engine and cannot retire while borrowed",
          "[query_lifecycle_gate][concurrency]")
{
  query_lifecycle_registry registry;
  auto q = make_query_id(31);
  registry.open_query(q);
  bool destroyed = false;
  auto owner     = std::shared_ptr<int>(new int(42), [&](int* value) {
    // Destruction can call back into the registry: neither mutex may be held here.
    CHECK(registry.size() <= 1);
    destroyed = true;
    delete value;
  });
  registry.retain_resources(q, owner);
  owner.reset();
  auto borrow = registry.try_acquire_work(q);
  registry.quiesce_and_wait_for_submissions(q);
  CHECK_FALSE(destroyed);
  REQUIRE_THROWS(registry.release_resources(q));
  borrow.reset();
  SECTION("explicit resource retirement")
  {
    registry.release_resources(q);
    registry.close(q);
  }
  SECTION("close") { registry.close(q); }
  SECTION("shutdown") { registry.clear(); }
  CHECK(destroyed);
}

TEST_CASE("query diagnostics survive retirement without retaining work",
          "[query_lifecycle_gate][concurrency]")
{
  query_lifecycle_registry registry;
  auto id = make_query_id(42);
  registry.open_query(id);
  auto wait     = registry.begin_memory_wait(id);
  auto snapshot = registry.diagnostics();
  REQUIRE(snapshot.size() == 1);
  CHECK(snapshot[0].memory_waiters == 1);
  CHECK(snapshot[0].first_memory_wait >= snapshot[0].admitted);
  registry.record_error(id, std::make_exception_ptr(std::runtime_error("first failure")));
  registry.record_error(id, std::make_exception_ptr(std::runtime_error("second failure")));
  wait.reset();
  registry.quiesce(id);
  registry.close(id);
  snapshot = registry.diagnostics();
  REQUIRE(snapshot.size() == 1);
  CHECK(snapshot[0].error == "first failure");
  CHECK(snapshot[0].memory_waiters == 0);
  CHECK(snapshot[0].completed >= snapshot[0].retiring);
  CHECK(registry.completed_count() == 1);
  CHECK(registry.size() == 0);
  for (unsigned i = 100; i < 300; ++i) {
    registry.open_query(make_query_id(i));
    registry.close(make_query_id(i));
  }
  CHECK(registry.diagnostics().size() == 128);
  CHECK(registry.completed_count() == 201);
}

TEST_CASE("failed runtime closes existing publishers and refuses late initialization",
          "[query_lifecycle_gate][device_health]")
{
  query_lifecycle_registry registry;
  registry.open_query(make_query_id(1));
  auto already_publishing = registry.try_begin_submission(make_query_id(1));
  registry.open_query(make_query_id(2));
  CHECK_FALSE(registry.report_failure(
    std::make_exception_ptr(std::runtime_error("SQL literal cudaErrorUnknown")), make_query_id(1)));
  CHECK_FALSE(registry.runtime_failed());
  CHECK(registry.accepts_work(make_query_id(1)));
  CHECK(registry.accepts_work(make_query_id(2)));
  auto fatal = std::make_exception_ptr(cudf::cuda_error("device failed", cudaErrorIllegalAddress));
  CHECK(registry.report_failure(fatal, make_query_id(1)));
  CHECK(registry.report_failure(fatal));  // Idempotent; also works without a query owner.
  CHECK_FALSE(registry.accepts_work(make_query_id(2)));
  CHECK_FALSE(registry.try_begin_submission(make_query_id(1)));
  CHECK_THROWS_AS(registry.open_query(make_query_id(3)),
                  query_lifecycle_registry::runtime_unavailable_error);
  already_publishing.finish();
  registry.wait_for_work(make_query_id(1));
  registry.close(make_query_id(1));
  CHECK(registry.runtime_failed());
}

TEST_CASE("retaining query resources requires registration", "[query_lifecycle_gate]")
{
  sirius::exec::query_lifecycle_registry registry;
  auto owner = std::make_shared<int>(42);
  REQUIRE_THROWS_AS(registry.retain_resources(sirius::make_query_id(42), owner), std::logic_error);
  REQUIRE(registry.size() == 0);
  REQUIRE(owner.use_count() == 1);
}

TEST_CASE("retaining null resources fails without consuming registration", "[query_lifecycle_gate]")
{
  query_lifecycle_registry registry;
  const auto q = make_query_id(42);
  registry.open_query(q);
  REQUIRE_THROWS_AS(registry.retain_resources(q, {}), std::invalid_argument);
  REQUIRE(registry.size() == 1);
  REQUIRE(registry.accepts_work(q));

  auto owner = std::make_shared<int>(42);
  REQUIRE_NOTHROW(registry.retain_resources(q, owner));
  REQUIRE(owner.use_count() == 2);
  registry.quiesce(q);
  registry.release_resources(q);
  REQUIRE(owner.use_count() == 1);
  registry.close(q);
}

TEST_CASE("a health poll cannot replace the originating query error",
          "[query_lifecycle_gate][device_health]")
{
  query_lifecycle_registry registry;
  auto id = make_query_id(1);
  registry.open_query(id);
  auto poll = std::async(std::launch::async, [&] {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!registry.runtime_failed() && std::chrono::steady_clock::now() < deadline)
      std::this_thread::yield();
    auto cause = registry.runtime_failure_message();
    // The completion observer has not run yet. Model the health poll reporting first.
    registry.report_failure(
      std::make_exception_ptr(std::runtime_error("runtime unavailable: " + cause)), id);
    return cause;
  });
  auto original =
    std::make_exception_ptr(cudf::cuda_error("original task failure", cudaErrorIllegalAddress));
  CHECK(registry.report_failure(original, id));
  auto cause = poll.get();
  CHECK(cause.find("cudaErrorIllegalAddress") != std::string::npos);
  CHECK(cause.find("original task failure") != std::string::npos);
  registry.record_error(id, original);  // delayed completion observer
  auto diagnostic = registry.diagnostics();
  REQUIRE(diagnostic.size() == 1);
  CHECK(diagnostic.front().error == "original task failure");
}

TEST_CASE("first fatal runtime cause survives query retirement without retaining resources",
          "[query_lifecycle_gate][device_health]")
{
  query_lifecycle_registry registry;
  auto id = make_query_id(1);
  registry.open_query(id);
  auto ordinary = std::make_exception_ptr(std::runtime_error("earlier query-local failure"));
  CHECK_FALSE(registry.report_failure(ordinary, id));
  CHECK(registry.runtime_failure_message().empty());

  struct fatal_with_resource : cudf::cuda_error {
    std::shared_ptr<int> resource;
    explicit fatal_with_resource(std::shared_ptr<int> resource)
      : cudf::cuda_error("background worker failure", cudaErrorIllegalAddress),
        resource(std::move(resource))
    {
    }
  };
  auto resource           = std::make_shared<int>(1);
  std::weak_ptr<int> weak = resource;
  // No query ID, as with a prefetch worker. No status name in the exception's text.
  CHECK(registry.report_failure(std::make_exception_ptr(fatal_with_resource(std::move(resource)))));
  CHECK(weak.expired());
  auto cause = registry.runtime_failure_message();
  CHECK(cause == "cudaErrorIllegalAddress: background worker failure");
  CHECK(registry.report_failure(
    std::make_exception_ptr(cudf::cuda_error("later fatal failure", cudaErrorUnknown)), id));
  CHECK(registry.runtime_failure_message() == cause);
  registry.close(id);
  CHECK(registry.diagnostics().front().error == "earlier query-local failure");
  CHECK(registry.runtime_failure_message() == cause);
}

TEST_CASE("unjoined GPU work closes admission without releasing query resources",
          "[query_lifecycle_gate][device_health][unsafe_completion]")
{
  query_lifecycle_registry registry;
  auto first  = make_query_id(1);
  auto second = make_query_id(2);
  registry.open_query(first);
  registry.open_query(second);
  auto work               = registry.try_begin_submission(first);
  auto resource           = std::make_shared<int>(42);
  std::weak_ptr<int> weak = resource;
  registry.retain_resources(first, std::move(resource));
  auto other_resource           = std::make_shared<int>(7);
  std::weak_ptr<int> other_weak = other_resource;
  registry.retain_resources(second, std::move(other_resource));
  auto error = std::make_exception_ptr(sirius::unjoined_gpu_work{});
  REQUIRE(registry.report_failure(error, first));
  REQUIRE(registry.runtime_failed());
  REQUIRE(registry.unsafe_completion());
  REQUIRE_FALSE(registry.runtime_failure_message().empty());
  REQUIRE_FALSE(registry.accepts_work(first));
  REQUIRE_FALSE(registry.accepts_work(second));
  REQUIRE_THROWS_AS(registry.open_query(make_query_id(3)),
                    query_lifecycle_registry::runtime_unavailable_error);
  work.finish();
  registry.wait_for_work(first);
  // Host workers draining does not prove that their submitted GPU work completed.
  REQUIRE_THROWS_AS(registry.release_resources(first), sirius::unjoined_gpu_work);
  REQUIRE_THROWS_AS(registry.close(first), sirius::unjoined_gpu_work);
  REQUIRE_FALSE(weak.expired());
  // The other query confirmed its own work, so it retires and can replay.
  REQUIRE_FALSE(registry.unconfirmed_completion(second).has_value());
  REQUIRE_NOTHROW(registry.release_resources(second));
  REQUIRE(other_weak.expired());
  REQUIRE_NOTHROW(registry.close(second));
  REQUIRE(registry.size() == 1);
  // Final shutdown still releases in the established order after workers stop.
  REQUIRE_NOTHROW(registry.clear());
  REQUIRE(weak.expired());
  REQUIRE(registry.unsafe_completion());
}

TEST_CASE("a retained HOST reservation cannot strand another query after a fatal completion",
          "[unsafe_completion][query_lifecycle_gate]")
{
  using namespace std::chrono_literals;
  namespace ccm = cucascade::memory;
  ccm::host_memory_space_config config;
  config.memory_capacity            = config.block_size;
  config.reservation_limit_fraction = 1.0;
  config.initial_number_pools       = 0;
  ccm::memory_reservation_manager manager({config});
  auto* host = manager.get_memory_space(ccm::Tier::HOST, config.numa_id);
  REQUIRE(host);
  auto held = host->make_reservation_or_null(host->get_max_memory());
  REQUIRE(held);
  sirius::exec::query_lifecycle_registry lifecycle;
  using admission_type = sirius::exec::query_admission;
  admission_type admission;
  admission.configure(2);
  auto owner_permit = admission.acquire(admission_type::access::query, [] {});
  auto const owner  = sirius::make_query_id(1);
  auto const waiter = sirius::make_query_id(2);
  lifecycle.open_query(owner);
  lifecycle.open_query(waiter);
  std::promise<void> retrying;
  auto waiting = retrying.get_future();
  auto task    = std::async(std::launch::async, [&] {
    auto permit       = admission.acquire(admission_type::access::query, [] {});
    auto lease        = lifecycle.try_acquire_work(waiter);
    unsigned attempts = 0;
    return sirius::memory::reserve_host_memory(
      manager, ccm::any_memory_space_in_tier_with_preference(ccm::Tier::HOST), 4096, [&] {
        if (++attempts == 2) retrying.set_value();  // first attempt found no capacity
        if (!lifecycle.accepts_work(waiter)) throw duckdb::InterruptException();
      });
  });
  CHECK(waiting.wait_for(5s) == std::future_status::ready);
  CHECK(lifecycle.report_failure(std::make_exception_ptr(sirius::unjoined_gpu_work{}), owner));
  admission.close();
  owner_permit.reset();
  auto const status = task.wait_for(5s);
  if (status != std::future_status::ready) held.reset();  // unblock a regressed worker
  CHECK(status == std::future_status::ready);
  CHECK_THROWS_AS(task.get(), duckdb::InterruptException);
  admission.wait_until_idle();
  CHECK(lifecycle.activity(waiter).work == 0);
  REQUIRE(held);
  CHECK(host->get_total_reserved_memory() == held->size());
}

TEST_CASE("HOST staging makes progress when allocations outlive their reservations",
          "[query_lifecycle_gate]")
{
  namespace ccm = cucascade::memory;
  ccm::host_memory_space_config config;
  config.memory_capacity            = 2 * config.block_size;
  config.reservation_limit_fraction = 0.5;
  config.pool_size                  = 2;
  config.initial_number_pools       = 0;
  ccm::memory_reservation_manager manager({config});
  auto* space = manager.get_memory_space(ccm::Tier::HOST, config.numa_id);
  REQUIRE(space);
  auto* resource = space->get_memory_resource_as<ccm::fixed_size_host_memory_resource>();
  REQUIRE(resource);
  auto first = resource->allocate_multiple_blocks(config.block_size);
  REQUIRE(space->get_active_reservation_count() == 0);
  unsigned attempts = 0;
  auto reservation  = sirius::memory::reserve_host_memory(
    manager,
    ccm::any_memory_space_in_tier_with_preference(ccm::Tier::HOST),
    config.block_size,
    [&] {
      if (++attempts > 1) throw std::runtime_error("idle HOST reservation stalled");
    });
  REQUIRE(reservation);
  CHECK(reservation->size() == 0);
  REQUIRE_NOTHROW(resource->allocate_multiple_blocks(config.block_size, reservation.get()));
}

TEST_CASE("unconfirmed completion preserves CUDA status and earlier diagnostics",
          "[query_lifecycle_gate][unsafe_completion]")
{
  bool const earlier_error = GENERATE(false, true);
  query_lifecycle_registry registry;
  auto id = make_query_id(1);
  registry.open_query(id);
  auto point =
    earlier_error ? sirius::gpu_completion_point::failure : sirius::gpu_completion_point::execute;
  auto result = sirius::observe_gpu_completion(cudaErrorIllegalAddress, point);
  REQUIRE_FALSE(result);
  if (earlier_error)
    result.error.remember_prior_error(
      std::make_exception_ptr(std::runtime_error("operator failed")));
  REQUIRE(registry.report_failure(std::make_exception_ptr(result.error), id));
  auto message = registry.runtime_failure_message();
  CHECK(message.find("cudaErrorIllegalAddress") != std::string::npos);
  CHECK(message.find(sirius::completion_point_name(point)) != std::string::npos);
  if (earlier_error) CHECK(message.find("operator failed") != std::string::npos);
  registry.report_failure(std::make_exception_ptr(sirius::unjoined_gpu_work{}), id);
  CHECK(registry.runtime_failure_message() == message);
  // The cleanup guard rethrows the recorded status and stage, not a generic error.
  auto failure = registry.unconfirmed_completion(id);
  REQUIRE(failure.has_value());
  CHECK(failure->error_code() == cudaErrorIllegalAddress);
  CHECK(failure->point() == point);
  CHECK(message.ends_with(query_lifecycle_registry::describe(*failure)));
  try {
    registry.close(id);
    FAIL("expected the query to stay registered");
  } catch (sirius::unjoined_gpu_work const& thrown) {
    CHECK(thrown.error_code() == cudaErrorIllegalAddress);
    CHECK(thrown.point() == point);
  }
}

TEST_CASE("an unconfirmed completion without a registered query retains every query",
          "[query_lifecycle_gate][unsafe_completion]")
{
  // No query id at all, or one the registry does not know.
  bool const unknown_query = GENERATE(false, true);
  query_lifecycle_registry registry;
  auto id = make_query_id(1);
  registry.open_query(id);
  auto resource           = std::make_shared<int>(42);
  std::weak_ptr<int> weak = resource;
  registry.retain_resources(id, std::move(resource));
  auto error = std::make_exception_ptr(
    sirius::unjoined_gpu_work{cudaErrorIllegalAddress, sirius::gpu_completion_point::shutdown});
  REQUIRE(registry.report_failure(
    error, unknown_query ? std::optional{make_query_id(99)} : std::optional<sirius::query_id_t>{}));
  REQUIRE(registry.unsafe_completion());
  auto failure = registry.unconfirmed_completion(id);
  REQUIRE(failure.has_value());
  CHECK(failure->error_code() == cudaErrorIllegalAddress);
  CHECK(failure->point() == sirius::gpu_completion_point::shutdown);
  REQUIRE_THROWS_AS(registry.release_resources(id), sirius::unjoined_gpu_work);
  REQUIRE_THROWS_AS(registry.close(id), sirius::unjoined_gpu_work);
  REQUIRE_FALSE(weak.expired());
  REQUIRE_NOTHROW(registry.clear());
  REQUIRE(weak.expired());
}

TEST_CASE("a HOST reservation waits on its preferred NUMA node",
          "[query_lifecycle_gate][host_reservation]")
{
  namespace ccm = cucascade::memory;
  auto node     = [](int numa) {
    ccm::host_memory_space_config config;
    config.numa_id                    = numa;
    config.memory_capacity            = config.block_size;
    config.reservation_limit_fraction = 1.0;
    config.initial_number_pools       = 0;
    return config;
  };
  ccm::memory_reservation_manager manager({node(0), node(1)});
  auto* preferred = manager.get_memory_space(ccm::Tier::HOST, 0);
  auto* other     = manager.get_memory_space(ccm::Tier::HOST, 1);
  REQUIRE(preferred);
  REQUIRE(other);
  auto held = preferred->make_reservation_or_null(preferred->get_max_memory());
  REQUIRE(held);
  ccm::any_memory_space_in_tier_with_preference request(ccm::Tier::HOST, 0);
  // The preferred node is busy and the other has room. The request is within the limit, so it
  // keeps waiting; the callback ends the wait so a regression cannot hang.
  unsigned attempts = 0;
  CHECK_THROWS_AS(sirius::memory::reserve_host_memory(manager,
                                                      request,
                                                      4096,
                                                      [&] {
                                                        if (++attempts > 3)
                                                          throw duckdb::InterruptException();
                                                      }),
                  duckdb::InterruptException);
  CHECK(other->get_total_reserved_memory() == 0);
  // Once the preferred node has room, the request is served there.
  held.reset();
  auto reservation = sirius::memory::reserve_host_memory(manager, request, 4096, {});
  REQUIRE(reservation);
  CHECK(&reservation->get_memory_space() == preferred);
  CHECK(other->get_total_reserved_memory() == 0);
}

TEST_CASE("a HOST reservation over the preferred node's limit fails with the allocator's error",
          "[query_lifecycle_gate][host_reservation]")
{
  namespace ccm = cucascade::memory;
  auto node     = [](int numa, std::size_t blocks) {
    ccm::host_memory_space_config config;
    config.numa_id                    = numa;
    config.memory_capacity            = blocks * config.block_size;
    config.reservation_limit_fraction = 1.0;
    config.initial_number_pools       = 0;
    return config;
  };
  auto const block = ccm::host_memory_space_config{}.block_size;
  ccm::memory_reservation_manager manager({node(0, 1), node(1, 4)});
  auto* other = manager.get_memory_space(ccm::Tier::HOST, 1);
  REQUIRE(other);
  ccm::any_memory_space_in_tier_with_preference request(ccm::Tier::HOST, 0);
  // Two blocks never fit the preferred node. The other node could hold them, but the request
  // fails on the first attempt instead of moving there or waiting.
  unsigned attempts = 0;
  CHECK_THROWS_WITH(
    sirius::memory::reserve_host_memory(manager, request, 2 * block, [&] { ++attempts; }),
    Catch::Matchers::ContainsSubstring("exceeds memory limit"));
  CHECK(attempts == 1);
  CHECK(other->get_total_reserved_memory() == 0);
}

TEST_CASE("a sibling quiesced by a runtime failure reports it instead of an interrupt",
          "[query_lifecycle_gate][unsafe_completion]")
{
  using sirius::scan_manager::check_query_running;
  query_lifecycle_registry registry;
  auto failed  = make_query_id(1);
  auto sibling = make_query_id(2);
  registry.open_query(failed);
  registry.open_query(sibling);
  // As the production callback does, check runtime health before the user's interrupt flag. The
  // first call reads good health; the failure is published, and the sibling quiesced, only then.
  bool publish_failure              = true;
  std::function<bool()> interrupted = [&] {
    if (registry.runtime_failed()) throw query_lifecycle_registry::runtime_unavailable_error();
    if (std::exchange(publish_failure, false)) {
      registry.report_failure(std::make_exception_ptr(sirius::unjoined_gpu_work{
                                cudaErrorIllegalAddress, sirius::gpu_completion_point::execute}),
                              failed);
    }
    return false;
  };
  // The gate was open when this check read it, so it does not turn the failure published during
  // the health check into an interrupt.
  CHECK_NOTHROW(check_query_running(registry, sibling, nullptr, interrupted));
  REQUIRE(registry.state(sibling) == query_lifecycle_state::quiescing);
  REQUIRE(registry.runtime_failed());
  // The next check sees failed health before it acts on the quiescing gate.
  CHECK_THROWS_AS(check_query_running(registry, sibling, nullptr, interrupted),
                  query_lifecycle_registry::runtime_unavailable_error);
}

TEST_CASE("terminal errors, user interrupts and ordinary quiescing keep their classification",
          "[query_lifecycle_gate]")
{
  using sirius::scan_manager::check_query_running;
  query_lifecycle_registry registry;
  auto id = make_query_id(1);
  registry.open_query(id);
  sirius::pipeline::completion_handler completion;
  SECTION("an open query with a healthy runtime keeps running")
  {
    CHECK_NOTHROW(check_query_running(registry, id, &completion, [] { return false; }));
    CHECK_NOTHROW(check_query_running(registry, id, nullptr, {}));
  }
  SECTION("the query's terminal error wins and the interrupt check is not consulted")
  {
    completion.report_error("original query failure");
    bool consulted = false;
    CHECK_THROWS_WITH(check_query_running(registry,
                                          id,
                                          &completion,
                                          [&] {
                                            consulted = true;
                                            return true;
                                          }),
                      "original query failure");
    CHECK_FALSE(consulted);
  }
  SECTION("a user interrupt is reported as an interrupt and recorded on the query")
  {
    CHECK_THROWS_AS(check_query_running(registry, id, &completion, [] { return true; }),
                    duckdb::InterruptException);
    CHECK(completion.has_error());
  }
  SECTION("quiescing with a healthy runtime is an interrupt")
  {
    registry.quiesce(id);
    CHECK_FALSE(registry.runtime_failed());
    CHECK_THROWS_AS(check_query_running(registry, id, &completion, [] { return false; }),
                    duckdb::InterruptException);
  }
}

TEST_CASE("unconfirmed completion keeps a nested cause in its record and diagnostics",
          "[query_lifecycle_gate][unsafe_completion]")
{
  query_lifecycle_registry registry;
  auto id = make_query_id(1);
  registry.open_query(id);
  std::exception_ptr error;
  try {
    try {
      throw std::runtime_error("accumulation failed");
    } catch (...) {
      std::throw_with_nested(
        sirius::unjoined_gpu_work{cudaErrorIllegalAddress, sirius::gpu_completion_point::failure});
    }
  } catch (...) {
    error = std::current_exception();
  }
  REQUIRE(registry.report_failure(error, id));
  // The retained record, the runtime cause and the query's diagnostic all carry the cause.
  auto failure = registry.unconfirmed_completion(id);
  REQUIRE(failure.has_value());
  CHECK(std::string(failure->prior_error()) == "accumulation failed");
  CHECK(failure->point() == sirius::gpu_completion_point::failure);
  CHECK(query_lifecycle_registry::describe(*failure).find("accumulation failed") !=
        std::string::npos);
  CHECK(registry.runtime_failure_message().find("accumulation failed") != std::string::npos);
  bool diagnosed = false;
  for (auto const& entry : registry.diagnostics())
    diagnosed |= entry.error.find("accumulation failed") != std::string::npos;
  CHECK(diagnosed);
  // A diagnostic the failure already carries is not replaced by a nested one.
  sirius::unjoined_gpu_work explicit_prior{cudaErrorIllegalAddress,
                                           sirius::gpu_completion_point::failure};
  explicit_prior.remember_prior_error(std::make_exception_ptr(std::runtime_error("operator")));
  CHECK(std::string(query_lifecycle_registry::with_nested_cause(explicit_prior).prior_error()) ==
        "operator");
}

TEST_CASE("A rejected final window check never publishes or retires a query",
          "[query_lifecycle_gate][dynamic_deadline]")
{
  query_lifecycle_registry registry;
  auto id     = make_query_id(815);
  auto before = registry.completed_count();
  REQUIRE_FALSE(registry.open_query_if(id, []() noexcept { return false; }));
  REQUIRE_FALSE(registry.state(id));
  REQUIRE_FALSE(registry.try_begin_submission(id));
  CHECK(registry.size() == 0);
  CHECK(registry.completed_count() == before);
  registry.open_query(id);
  CHECK(registry.accepts_work(id));
  registry.close(id);
}
