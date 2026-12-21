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

#include "exchange/exchange_service.hpp"
#include "exchange/exchange_test_utils.hpp"
#include "exchange/loopback_fabric.hpp"

#include <cudf/table/table.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <set>
#include <string>
#include <thread>
#include <vector>

/// Exchange services over the loopback fabric, and a receiver that records what it is handed.
namespace sirius::test::exchange_utils {

using sirius::exchange::exchange_service;

/// Workers in one process, each with an exchange service over the loopback fabric.
struct services {
  struct one {
    std::unique_ptr<frame_ring> send;
    std::unique_ptr<frame_ring> recv;
    std::unique_ptr<fabric> fab;
    std::shared_ptr<exchange_service> service;
  };
  loopback_hub hub;
  std::vector<one> all;

  services(worker_t world,
           loopback_hub::options hub_opts,
           cucascade::memory::memory_space* host               = env().host,
           sirius::exchange::transport::options transport_opts = {})
    : hub(world, hub_opts), all(world)
  {
    for (worker_t r = 0; r < world; ++r) {
      auto& o   = all[r];
      o.send    = std::make_unique<frame_ring>(4, 64 * KiB);
      o.recv    = std::make_unique<frame_ring>(8, 64 * KiB);
      o.fab     = hub.attach(r, *o.send, *o.recv);
      o.service = std::make_shared<exchange_service>(
        *o.fab, *o.send, *o.recv, *env().gpu, host, transport_opts);
    }
  }
  explicit services(worker_t world, sirius::exchange::transport::options transport_opts = {})
    : services(world, loopback_hub::options{}, env().host, std::move(transport_opts))
  {
  }
  ~services()
  {
    for (auto& o : all) {
      o.service.reset();
    }
  }
  exchange_service& operator[](worker_t r) { return *all[r].service; }
};

/// @p rows INT64 keys from @p first.
inline std::shared_ptr<cucascade::data_batch> key_batch(std::int64_t first, std::size_t rows = 100)
{
  std::vector<std::int64_t> keys(rows);
  std::iota(keys.begin(), keys.end(), first);
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(numeric_column(cudf::data_type{cudf::type_id::INT64}, keys));
  return gpu_batch(std::make_unique<cudf::table>(std::move(columns)));
}

inline std::string what_of(std::exception_ptr const& error)
{
  try {
    std::rethrow_exception(error);
  } catch (std::exception const& e) {
    return e.what();
  } catch (...) {
    return "unknown error";
  }
}

/// Records what a service hands it, and on which thread.
struct recorder : sirius::exchange::inbound {
  enum class kind { batch, end, error };
  struct event {
    kind what;
    worker_t from{0};
    std::uint64_t number{0};
    std::shared_ptr<cucascade::data_batch> data;
    std::string message;
    std::thread::id thread;
  };

  void on_batch(worker_t from,
                std::uint64_t number,
                std::shared_ptr<cucascade::data_batch> data) override
  {
    add({kind::batch, from, number, std::move(data), {}, std::this_thread::get_id()});
  }
  void on_end(worker_t from) override
  {
    add({kind::end, from, 0, nullptr, {}, std::this_thread::get_id()});
  }
  void on_error(std::exception_ptr error) override
  {
    add({kind::error, 0, 0, nullptr, what_of(error), std::this_thread::get_id()});
  }
  void on_tick(std::chrono::steady_clock::time_point) override { ++ticks; }

  std::vector<event> snapshot()
  {
    std::lock_guard lock{mutex};
    return events;
  }
  /// Waits up to 30 s for @p done to hold over the events so far.
  std::vector<event> wait_until(std::function<bool(std::vector<event> const&)> const& done)
  {
    std::unique_lock lock{mutex};
    REQUIRE(changed.wait_for(lock, std::chrono::seconds{30}, [&] { return done(events); }));
    return events;
  }
  std::vector<event> wait_for(std::size_t count)
  {
    return wait_until([count](auto const& e) { return e.size() >= count; });
  }

  std::atomic<int> ticks{0};

 private:
  void add(event e)
  {
    std::lock_guard lock{mutex};
    events.push_back(std::move(e));
    changed.notify_all();
  }
  std::mutex mutex;
  std::condition_variable changed;
  std::vector<event> events;
};

using kind = recorder::kind;

inline std::size_t count_of(std::vector<recorder::event> const& events, kind what)
{
  return static_cast<std::size_t>(
    std::count_if(events.begin(), events.end(), [what](auto const& e) { return e.what == what; }));
}

/// The numbers of the batches from @p from.
inline std::multiset<std::uint64_t> numbers_from(std::vector<recorder::event> const& events,
                                                 worker_t from)
{
  std::multiset<std::uint64_t> out;
  for (auto const& e : events) {
    if (e.what == kind::batch && e.from == from) { out.insert(e.number); }
  }
  return out;
}

/// How long to wait for something that must not arrive.
inline constexpr auto quiet = std::chrono::milliseconds{300};

}  // namespace sirius::test::exchange_utils
