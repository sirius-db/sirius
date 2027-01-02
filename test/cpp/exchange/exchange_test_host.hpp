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

#pragma once

#include "exchange/local_exchange_runtime.hpp"
#include "sirius/exception.hpp"

#include <catch.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace sirius::exchange::testing {
using namespace std::chrono_literals;

// Cleanup and the receiver can both unblock a waiting thread on failure.
class test_signal {
 public:
  void signal()
  {
    if (!sent.exchange(true)) { ready.set_value(); }
  }
  bool wait(std::chrono::milliseconds timeout = 10s)
  {
    return completed.wait_for(timeout) == std::future_status::ready;
  }

 private:
  std::atomic<bool> sent{false};
  std::promise<void> ready;
  std::shared_future<void> completed = ready.get_future().share();
};

class test_gate {
 public:
  void arrive_and_wait()
  {
    entered.signal();
    if (!resume.wait()) throw std::runtime_error("test gate timed out");
  }
  // Destructors, deleters and retirement hooks cannot propagate exceptions.
  // The test thread checks this flag after joining the corresponding work.
  void block_release() noexcept
  {
    try {
      entered.signal();
      if (!resume.wait()) timed_out = true;
    } catch (...) {
      timed_out = true;
    }
  }
  std::atomic<bool> timed_out{};
  bool wait_until_entered() { return entered.wait(5s); }
  void release() { resume.signal(); }

 private:
  test_signal entered, resume;
};

// A second cancellation cannot wake a sleeper after a lost terminal broadcast.
// Rescue only the original generation and keep the failed readiness assertion.
template <typename T>
void require_observer_ready(std::future<T>& task,
                            local_exchange_runtime& rt,
                            attempt_handle const& handle)
{
  bool const ready = task.wait_for(2s) == std::future_status::ready;
  if (!ready) (void)rt.forget_if_current(handle);
  REQUIRE(ready);
}

inline std::exception_ptr await_failure(attempt_observer signal, test_signal& observing)
{
  for (;;) {
    auto version = signal.snapshot();
    if (signal.stopped()) return signal.failure();
    // A publisher arriving after this signal must change the sampled stripe.
    observing.signal();
    signal.wait(version);
  }
}

template <typename... Tasks>
void run_together(Tasks... tasks)
{
  // On partial launch, destruction breaks the promise before joining any workers.
  // get() then cancels their operations instead of waiting forever for the start.
  std::array<std::future<void>, sizeof...(Tasks)> workers;
  std::promise<void> start;
  auto ready    = start.get_future().share();
  std::size_t i = 0;
  auto launch   = [&](auto task) {
    workers[i++] = std::async(std::launch::async, [ready, task = std::move(task)]() mutable {
      ready.get();
      task();
    });
  };
  (launch(std::move(tasks)), ...);
  start.set_value();
  for (auto& worker : workers) {
    worker.get();
  }
}

inline local_exchange_runtime::options manual_expiry_options()
{
  local_exchange_runtime::options opts;
  opts.expiry_poll_interval = 0ms;
  return opts;
}

using steady_tp = std::chrono::steady_clock::time_point;

inline std::exception_ptr make_error(std::string const& msg)
{
  return std::make_exception_ptr(sirius::internal_exception(msg));
}

inline std::string error_text(std::exception_ptr err)
{
  if (!err) { return {}; }
  try {
    std::rethrow_exception(err);
  } catch (std::exception const& ex) {
    return ex.what();
  } catch (...) {
    return "unknown exception";
  }
}

/// Deterministic controllable monotonic clock for expiry tests.
class fake_clock {
 public:
  explicit fake_clock(steady_tp start = steady_tp{std::chrono::seconds{1000}})
    : _now_ns(start.time_since_epoch().count())
  {
  }

  [[nodiscard]] steady_tp now() const noexcept
  {
    return steady_tp{std::chrono::nanoseconds{_now_ns.load(std::memory_order_acquire)}};
  }

  void advance(std::chrono::nanoseconds delta) noexcept
  {
    _now_ns.fetch_add(delta.count(), std::memory_order_acq_rel);
  }

  [[nodiscard]] local_exchange_runtime::clock_fn fn() const
  {
    return [this] { return now(); };
  }

 private:
  std::atomic<std::int64_t> _now_ns;
};

/// Minimal test host owning authoritative attempt terminal decisions, deadlines, and error reports.
class test_attempt_host {
 public:
  void mark_ended(execution_id id)
  {
    std::lock_guard<std::mutex> lock(_mutex);
    _ended.insert(id);
  }

  void set_deadline(execution_id id, steady_tp deadline)
  {
    std::lock_guard<std::mutex> lock(_mutex);
    _deadlines[id] = deadline;
  }

  [[nodiscard]] bool is_ended(execution_id id) const
  {
    std::lock_guard<std::mutex> lock(_mutex);
    return _ended.contains(id);
  }

  [[nodiscard]] std::vector<exchange_error_report> reports() const
  {
    std::lock_guard<std::mutex> lock(_mutex);
    return _reports;
  }

  [[nodiscard]] bool wait_for_reports(std::size_t count, std::chrono::milliseconds timeout = 5s)
  {
    std::unique_lock<std::mutex> lock(_mutex);
    return _cv.wait_for(lock, timeout, [&] { return _reports.size() >= count; });
  }

  exchange_error_report require_single_report()
  {
    REQUIRE(wait_for_reports(1));
    auto snapshot = reports();
    REQUIRE(snapshot.size() == 1);
    return snapshot.front();
  }

  void set_on_report(std::function<void(exchange_error_report const&)> cb)
  {
    std::lock_guard<std::mutex> lock(_mutex);
    _on_report = std::move(cb);
  }

  [[nodiscard]] host_callbacks callbacks()
  {
    host_callbacks cb;
    cb.is_attempt_ended = [this](execution_id id) { return is_ended(id); };
    cb.attempt_deadline = [this](execution_id id) -> std::optional<steady_tp> {
      std::lock_guard<std::mutex> lock(_mutex);
      auto const it = _deadlines.find(id);
      if (it == _deadlines.end()) { return std::nullopt; }
      return it->second;
    };
    cb.on_attempt_error = [this](exchange_error_report const& report) {
      std::function<void(exchange_error_report const&)> extra;
      {
        std::lock_guard<std::mutex> lock(_mutex);
        extra = _on_report;
      }
      if (extra) extra(report);
      {
        std::lock_guard lock{_mutex};
        _reports.push_back(report);
      }
      _cv.notify_all();
    };
    return cb;
  }

 private:
  mutable std::mutex _mutex;
  std::condition_variable _cv;
  std::set<execution_id> _ended;
  std::map<execution_id, steady_tp> _deadlines;
  std::vector<exchange_error_report> _reports;
  std::function<void(exchange_error_report const&)> _on_report;
};

inline local_exchange_runtime::options manual_expiry_options(test_attempt_host& host)
{
  auto opts = manual_expiry_options();
  opts.host = host.callbacks();
  return opts;
}

inline local_exchange_runtime::options expiry_options(test_attempt_host& host,
                                                      fake_clock& clock,
                                                      std::chrono::nanoseconds timeout)
{
  auto opts                  = manual_expiry_options(host);
  opts.now                   = clock.fn();
  opts.limits.attach_timeout = timeout;
  return opts;
}

template <typename Predicate>
bool wait_until_ready(Predicate ready, std::chrono::milliseconds timeout = 5s)
{
  auto const deadline = std::chrono::steady_clock::now() + timeout;
  while (!ready()) {
    if (std::chrono::steady_clock::now() >= deadline) { return false; }
    std::this_thread::sleep_for(1ms);
  }
  return true;
}

inline bool wait_atomic(std::atomic<bool> const& flag, std::chrono::milliseconds timeout = 5s)
{
  return wait_until_ready([&] { return flag.load(std::memory_order_acquire); }, timeout);
}

}  // namespace sirius::exchange::testing
