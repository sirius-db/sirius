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

#include <catch.hpp>

#include <chrono>
#include <future>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using namespace sirius::exchange;
using namespace sirius::exchange::detail;
using namespace std::chrono_literals;
using kind = attempt_directory::acquire_kind;
constexpr execution_id id{7, 42};

auto register_and_pin(std::shared_ptr<attempt_directory> const& dir, kind k = kind::op)
{
  return dir->acquire(dir->register_attempt(id).handle, id, k);
}

TEST_CASE("Every pin keeps its own generation alive through replacement",
          "[exchange][attempt_directory]")
{
  for (auto k : {kind::op, kind::delivery, kind::callback}) {
    auto directory    = std::make_shared<attempt_directory>();
    auto registration = directory->register_attempt(id);
    auto old          = directory->acquire(registration.handle, id, k);
    auto cause        = std::make_exception_ptr(std::runtime_error("first"));
    {
      std::lock_guard lock{old.attempt()->mutex};
      REQUIRE(old.attempt()->commit_failure_locked(cause));
      CHECK_FALSE(old.attempt()->commit_failure_locked(std::make_exception_ptr(std::bad_alloc{})));
    }
    CHECK(directory->failure(id) == cause);
    std::weak_ptr<attempt_state> generation = old.attempt();
    auto retiring                           = directory->begin_draining(id, &generation);
    REQUIRE(retiring.attempt() == old.attempt());
    CHECK(retiring.attempt()->forgotten());
    retiring   = {};
    auto fresh = register_and_pin(directory);
    REQUIRE(fresh.attempt() != old.attempt());
    CHECK_FALSE(directory->begin_draining(id, &generation).attempt());
    CHECK_FALSE(directory->acquire(registration.handle, id, k).attempt());
    CHECK_FALSE(directory->wait_drained(0ms));
    auto stats = directory->stats();
    CHECK(stats.in_flight_deliveries == (k == kind::delivery ? 1u : 0u));
    CHECK(stats.in_flight_callbacks == (k == kind::callback ? 1u : 0u));
    old = {};
    CHECK(directory->wait_drained(0ms));
    CHECK(generation.expired());
    fresh = {};
    (void)directory->begin_draining(id);
    CHECK(directory->stats().active_attempts == 0);
  }
}

TEST_CASE("A retirement pin outlives the last delivery and an execution ID replacement",
          "[exchange][attempt_directory]")
{
  auto directory  = std::make_shared<attempt_directory>();
  auto registered = directory->register_attempt(id);
  auto delivery   = directory->acquire(registered.handle, id, kind::delivery);
  auto retained   = directory->acquire(registered.handle, id).attempt();
  CHECK(retained == delivery.attempt());
  auto retired = directory->pin_attempt(delivery.attempt());
  auto old     = directory->begin_draining(id);
  delivery     = {};
  old          = {};
  auto fresh   = register_and_pin(directory);
  REQUIRE(fresh.attempt() != retired.attempt());
  CHECK(directory->stats().in_flight_deliveries == 0);
  CHECK_FALSE(directory->wait_drained(0ms));
  retired = {};
  CHECK(directory->wait_drained(0ms));
  CHECK_FALSE(fresh.attempt()->stopped());
}

TEST_CASE("Moving a delivery keeps both owners and transfers exactly one pin",
          "[exchange][attempt_directory]")
{
  auto directory                         = std::make_shared<attempt_directory>();
  std::weak_ptr<attempt_directory> owner = directory;
  auto registered                        = directory->register_attempt(id);
  auto guard = directory->acquire(registered.handle, id, kind::delivery);
  auto other = directory->acquire(registered.handle, id, kind::callback);
  other      = std::move(guard);
  CHECK(directory->stats().in_flight_callbacks == 0);
  CHECK(directory->stats().in_flight_deliveries == 1);
  (void)directory->begin_draining(id);
  directory.reset();
  REQUIRE_FALSE(owner.expired());
  CHECK_FALSE(other.owner().wait_drained(0ms));
  other = {};
  CHECK(owner.expired());
}

TEST_CASE("Deadline observations survive contention and never extend an earlier cutoff",
          "[exchange][attempt_directory]")
{
  auto directory = std::make_shared<attempt_directory>();
  auto pin       = register_and_pin(directory);
  auto& attempt  = *pin.attempt();
  auto start     = host_callbacks::time_point{};
  CHECK(attempt.deadline() == host_callbacks::time_point::max());
  std::future<void> observer;
  {
    std::lock_guard lock{attempt.mutex};
    observer = std::async(std::launch::async, [&] { attempt.tighten_deadline(start + 1s); });
    REQUIRE(observer.wait_for(2s) == std::future_status::ready);
  }
  observer.get();
  attempt.tighten_deadline(start + 20s);
  attempt.tighten_deadline(std::nullopt);
  CHECK(attempt.deadline() == start + 1s);
  attempt.tighten_deadline(start - 1s);
  CHECK(attempt.deadline() == start - 1s);
}

TEST_CASE("An unknown forget invalidates a lookup before its first publication",
          "[exchange][attempt_directory]")
{
  int calls = 0;
  std::shared_ptr<attempt_directory> directory;
  host_callbacks host;
  host.is_attempt_ended = [&](execution_id key) {
    if (++calls == 1) {
      (void)directory->begin_draining(key);
      return false;
    }
    return true;
  };
  directory = std::make_shared<attempt_directory>(std::move(host));
  CHECK_THROWS(directory->register_attempt(id));
  CHECK(calls == 2);
  CHECK(directory->stats().active_attempts == 0);
}
TEST_CASE("Prepared cancellation has no host, directory or generation lock dependency",
          "[exchange][attempt_directory]")
{
  int lookups = 0;
  host_callbacks host;
  host.is_attempt_ended = [&](execution_id) {
    ++lookups;
    return false;
  };
  auto directory = std::make_shared<attempt_directory>(std::move(host));
  auto cancel    = directory->register_attempt(id).cancel;
  static_assert(noexcept(cancel.request_cancel()));
  static_assert(!std::is_invocable_v<decltype(&attempt_cancel_handle::request_cancel),
                                     attempt_cancel_handle&,
                                     std::exception_ptr>);
  REQUIRE(directory->stats().active_attempts == 1);
  auto guard   = register_and_pin(directory);
  auto signal  = guard.attempt()->observe();
  auto version = signal.snapshot();
  guard.attempt()->gate->notify_ready();
  signal.wait(version);
  REQUIRE_FALSE(signal.stopped());
  auto const before = lookups;
  std::future<bool> request;
  {
    std::scoped_lock held{directory->mutex, guard.attempt()->mutex, directory->accounting_mutex};
    request = std::async(std::launch::async, [cancel] { return cancel.request_cancel(); });
    CHECK(request.wait_for(2s) == std::future_status::ready);
  }
  REQUIRE(request.get());
  REQUIRE(signal.stopped());
  CHECK_FALSE(cancel.request_cancel());
  CHECK(lookups == before);
  CHECK(signal.failure() == cancel.cancellation_error());
  (void)directory->begin_draining(id);
  guard = {};
  CHECK(directory->wait_drained(0ms));
  auto fresh = directory->register_attempt(id).cancel;
  (void)directory->begin_draining(id);
  CHECK_FALSE(fresh.request_cancel());
  directory.reset();
  CHECK_FALSE(cancel.request_cancel());
  CHECK(signal.failure() == cancel.cancellation_error());
}

TEST_CASE("Data wakeups, cancellation and internal failure agree on one immutable cause",
          "[exchange][attempt_directory]")
{
  auto directory = std::make_shared<attempt_directory>();
  auto error     = std::make_exception_ptr(std::runtime_error("first"));
  for (int i = 0; i < 100; ++i) {
    auto guard  = register_and_pin(directory);
    auto& state = *guard.attempt();
    auto cancel = state.cancellation();
    auto signal = state.observe();
    bool won    = false;
    std::thread other([&] { won = cancel.request_cancel(); });
    state.gate->notify_ready();
    bool failed;
    {
      std::lock_guard lock{state.mutex};
      failed = state.commit_failure_locked(error);
    }
    other.join();
    REQUIRE(failed != won);
    auto first = failed ? error : cancel.cancellation_error();
    CHECK(signal.failure() == first);
    (void)directory->begin_draining(id);
    CHECK(signal.failure() == first);
  }
}

TEST_CASE("Concurrent cancellations publish only the winning generations",
          "[exchange][attempt_directory]")
{
  auto dir = std::make_shared<attempt_directory>();
  std::vector<attempt_cancel_handle> handles;
  for (unsigned i = 0; i < 1024; ++i)
    handles.push_back(dir->register_attempt({12, i}).cancel);
  std::vector<std::thread> producers;
  for (unsigned i = 0; i < 8; ++i)
    producers.emplace_back([&, i] {
      for (unsigned j = i; j < handles.size(); j += 8) {
        handles[j].request_cancel();
        handles[j].request_cancel();
      }
    });
  for (auto& t : producers)
    t.join();
  (void)dir->begin_draining(execution_id{12, 0});
  auto replacement = dir->register_attempt({12, 0}).cancel;
  std::set<execution_id> seen;
  unsigned expired = 0;
  auto* next       = dir->cancellations->take();
  while (next) {
    std::unique_ptr<cancellation_ticket> ticket(next);
    next       = ticket->next;
    auto guard = dir->pin_attempt(ticket->generation.lock());
    if (guard.attempt())
      CHECK(seen.insert(guard.attempt()->id).second);
    else
      ++expired;
  }
  CHECK(expired == 1);
  CHECK_FALSE(seen.contains({12, 0}));
  CHECK(seen.size() == handles.size() - 1);
  CHECK_FALSE(dir->cancellations->take());
  dir->cancellations->close();
  CHECK(replacement.request_cancel());
  CHECK_FALSE(replacement.request_cancel());
}

TEST_CASE("Data notifications are striped and terminal notifications reach every stripe",
          "[exchange][attempt_directory]")
{
  auto dir     = std::make_shared<attempt_directory>();
  auto guard   = register_and_pin(dir);
  auto& state  = *guard.attempt();
  auto signal  = state.observe();
  auto version = signal.snapshot();
  state.gate->notify_ready(1);
  CHECK(signal.snapshot() == version);
  REQUIRE(state.cancellation().request_cancel());
  for (auto& stripe : state.gate->changes)
    CHECK((stripe.load() & cancellation_word::cancelled) != 0);
  signal.wait(version);
  CHECK(signal.stopped());
}

TEST_CASE("Diagnostic disposal keeps drain pending until the host releases its preallocated job",
          "[exchange][attempt_directory]")
{
  std::list<terminal_job> deferred;
  auto directory           = std::make_shared<attempt_directory>();
  directory->dispose_error = [&](auto& jobs) { deferred.splice(deferred.end(), jobs); };
  {
    auto guard = register_and_pin(directory);
    REQUIRE(guard.attempt()->commit_failure_locked(std::make_exception_ptr(std::bad_alloc{})));
    (void)directory->begin_draining(id);
  }
  REQUIRE(deferred.size() == 1);
  CHECK_FALSE(directory->wait_drained(0ms));
  auto job = std::move(deferred.front());
  deferred.clear();
  job.finalizer->reclaim(job.reclaim);
  CHECK(directory->wait_drained(0ms));
}

TEST_CASE("Same-ID generations drain out of order through the last diagnostic",
          "[exchange][attempt_directory]")
{
  auto dir = std::make_shared<attempt_directory>();
  std::list<terminal_job> jobs;
  dir->dispose_error = [&](auto& pending) { jobs.splice(jobs.end(), pending); };
  std::vector<attempt_directory::attempt_guard> pins;
  for (unsigned i = 0; i < 256; ++i) {
    auto pin = register_and_pin(dir);
    if (i % 2 == 0)
      REQUIRE(pin.attempt()->commit_failure_locked(std::make_exception_ptr(std::bad_alloc{})));
    pins.push_back(dir->begin_draining(id));
  }
  auto fresh = register_and_pin(dir);
  REQUIRE(dir->stats().draining_attempts == pins.size());
  while (!pins.empty())
    pins.pop_back();
  CHECK(dir->stats().draining_attempts == 128);
  CHECK_FALSE(fresh.attempt()->stopped());
  REQUIRE(jobs.size() == 128);
  for (auto& job : jobs) {
    CHECK_FALSE(dir->wait_drained(0ms));
    job.finalizer->reclaim(job.reclaim);
  }
  CHECK(dir->wait_drained(0ms));
  CHECK(dir->stats().active_attempts == 1);
}

TEST_CASE("Registered handles neither pin drains nor authorize a foreign or closed generation",
          "[exchange][attempt_directory]")
{
  bool ended = false;
  host_callbacks host;
  host.is_attempt_ended = [&](auto) { return ended; };
  auto dir              = std::make_shared<attempt_directory>(std::move(host));
  auto other            = std::make_shared<attempt_directory>();
  auto [handle, cancel] = dir->register_attempt(id);
  auto copy             = handle;
  CHECK(handle.execution() == id);
  CHECK(handle.stream(7, 3, 8) == stream_key{id, 7, 3, 8});
  CHECK(copy.inbox(7, 8) == handle.stream(7, 3, 8).inbox());
  CHECK_THROWS(other->acquire(handle, id));
  CHECK_THROWS(dir->acquire(copy, {7, 43}));
  ended = true;
  CHECK_FALSE(dir->acquire(copy, id).attempt());
  ended            = false;
  auto outstanding = dir->acquire(handle, id);
  (void)dir->begin_draining(id);
  auto replacement = dir->register_attempt(id);
  CHECK_FALSE(dir->acquire(copy, id).attempt());
  CHECK_FALSE(cancel.request_cancel());
  CHECK_FALSE(dir->wait_drained(0ms));
  outstanding = {};
  REQUIRE(dir->wait_drained(0ms));
  CHECK_FALSE(dir->acquire(handle, id).attempt());
  CHECK(copy.stream(7, 3, 8).execution == id);
  CHECK(dir->acquire(replacement.handle, id).attempt());
}

TEST_CASE("Registration, host lookup and last active unpin have separate synchronization",
          "[exchange][attempt_directory]")
{
  auto dir = std::make_shared<attempt_directory>();
  auto reg = dir->register_attempt(id);
  std::future<bool> result;
  {
    std::scoped_lock held{dir->mutex, dir->accounting_mutex};
    result = std::async(std::launch::async, [&] {
      return bool(dir->acquire(reg.handle, id, kind::delivery).attempt());
    });
    CHECK(result.wait_for(1s) == std::future_status::ready);
  }
  CHECK(result.get());
  CHECK(dir->stats().in_flight_deliveries == 0);
  std::vector<std::future<attempt_registration>> peers;
  for (int i = 0; i < 8; ++i)
    peers.emplace_back(
      std::async(std::launch::async, [&] { return dir->register_attempt({8, 9}); }));
  auto first = peers.front().get();
  REQUIRE(first.cancel.request_cancel());
  for (std::size_t i = 1; i < peers.size(); ++i)
    CHECK_FALSE(peers[i].get().cancel.request_cancel());
  CHECK(dir->stats().active_attempts == 2);
}

}  // namespace
