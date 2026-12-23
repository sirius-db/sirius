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

#include "exchange_test_host.hpp"

#include <catch.hpp>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace sirius::exchange::testing {
// The test owns the bounded downstream storage, independently of this adapter.
struct offer_receiver final : local_inbound {
  std::function<void(batch_offer&)> receive;
  void on_batch(worker_t, std::uint64_t, batch_offer& offer) override { receive(offer); }
  void on_end(worker_t, end_offer& offer) override { (void)offer.commit(); }
};

enum class event_kind { batch, end };

struct recorded_event {
  event_kind kind;
  worker_t from{0};
  std::uint64_t sequence{0};
  std::shared_ptr<cucascade::data_batch> data;
  std::thread::id thread;
};

class event_recorder : public local_inbound {
 public:
  std::function<void(worker_t, std::uint64_t, cucascade::data_batch const&)> on_batch_hook;
  std::function<void(worker_t)> on_end_hook;
  std::atomic<unsigned> selected_batches{0};

  void on_batch(worker_t from, std::uint64_t sequence, batch_offer& offer) override
  {
    ++selected_batches;
    if (on_batch_hook) on_batch_hook(from, sequence, offer.borrow());
    std::lock_guard lock{_mutex};
    _events.push_back({event_kind::batch, from, sequence, {}, std::this_thread::get_id()});
    if (!offer.commit_to(_events.back().data)) _events.pop_back();
  }

  void on_end(worker_t from, end_offer& offer) override
  {
    if (on_end_hook) on_end_hook(from);
    std::lock_guard lock{_mutex};
    _events.push_back({event_kind::end, from, 0, {}, std::this_thread::get_id()});
    if (!offer.commit()) _events.pop_back();
  }

  [[nodiscard]] std::vector<recorded_event> snapshot() const
  {
    std::lock_guard lock{_mutex};
    return _events;
  }

  [[nodiscard]] std::size_t count(event_kind k) const
  {
    std::lock_guard lock{_mutex};
    return std::count_if(_events.begin(), _events.end(), [k](auto& e) { return e.kind == k; });
  }

  std::vector<worker_t> senders() const
  {
    std::lock_guard lock{_mutex};
    std::vector<worker_t> result;
    for (auto const& e : _events)
      result.push_back(e.from);
    return result;
  }

  recorded_event pop_expected(event_kind kind)
  {
    std::lock_guard lock{_mutex};
    return take_front(kind);
  }

  // Only a streaming consumer may wait. Synchronous replay assertions
  // fail immediately, including a missing EOS.
  recorded_event wait_expected(event_kind kind)
  {
    auto status = signal();
    for (;;) {
      auto version = status.snapshot();
      {
        std::lock_guard lock{_mutex};
        if (!_events.empty()) return take_front(kind);
      }
      if (status.stopped()) throw std::runtime_error("exchange stopped before expected event");
      status.wait(version);
    }
  }

  void clear()
  {
    std::vector<recorded_event> dropped;
    {
      std::lock_guard<std::mutex> lock(_mutex);
      dropped.swap(_events);
    }
  }

 private:
  recorded_event take_front(event_kind kind)
  {
    if (_events.empty() || _events.front().kind != kind)
      throw std::runtime_error("missing or unexpected exchange event");
    auto event = std::move(_events.front());
    _events.erase(_events.begin());
    return event;
  }
  mutable std::mutex _mutex;
  std::vector<recorded_event> _events;
};

struct noalloc_consumer final : public sirius::exchange::local_inbound {
  std::atomic<int> ends{0};
  void on_batch(worker_t, std::uint64_t, batch_offer&) override {}
  void on_end(worker_t, end_offer& offer) override
  {
    if (offer.commit()) ++ends;
  }
};

struct slow_receiver final : event_recorder {
  test_gate& gate;
  explicit slow_receiver(test_gate& g) : gate(g) {}
  ~slow_receiver() override { gate.block_release(); }
};

// One consumer endpoint. Keep registration and the timing of attach/forget
// explicit so tests can exercise early ingress and same-ID replacement.
struct recording_endpoint {
  std::shared_ptr<event_recorder> sink = std::make_shared<event_recorder>();
  consumer_binding binding;
  void attach(local_exchange_runtime& rt, attempt_handle const& handle, stream_key key)
  {
    binding = rt.attach(handle, key.inbox(), {key.sender}, sink);
    REQUIRE(binding.bound());
  }
};

inline auto attach_stopped(local_exchange_runtime& rt,
                           attempt_handle const& handle,
                           inbox_key key,
                           std::set<worker_t> senders = {1})
{
  auto rec     = std::make_shared<event_recorder>();
  auto binding = rt.attach(handle, key, std::move(senders), rec);
  CHECK_FALSE(binding.bound());
  CHECK(binding.key() == key);
  CHECK(rec->selected_batches == 0);
  CHECK(rec->snapshot().empty());
  REQUIRE(rec->signal().failure());
  return rec;
}

inline auto check_terminal_binding(local_exchange_runtime& rt,
                                   attempt_handle const& handle,
                                   inbox_key key,
                                   std::exception_ptr cause,
                                   std::set<worker_t> senders = {1})
{
  auto rec = attach_stopped(rt, handle, key, std::move(senders));
  CHECK(rec->signal().failure() == cause);
  return rec;
}

// Notification is not a GPU fence. Verify physical retirement without relying on forget().
inline void require_retired(local_exchange_runtime const& rt)
{
  REQUIRE(wait_until_ready([&] { return rt.stats().retained_batches == 0; }));
  CHECK(rt.stats().resident_gpu_bytes == 0);
  CHECK(rt.stats().logical_bytes == 0);
}

inline void check_no_queued_data(runtime_stats const& s)
{
  CHECK(s.pending_events == 0);
  CHECK(s.logical_bytes == 0);
  CHECK(s.resident_gpu_bytes == 0);
}

inline void check_all_counters_zero(runtime_stats const& s)
{
  CHECK(s.active_attempts == 0);
  CHECK(s.draining_attempts == 0);
  CHECK(s.inboxes == 0);
  check_no_queued_data(s);
  CHECK(s.retained_batches == 0);
  CHECK(s.sender_metadata == 0);
  CHECK(s.opened_local_channels == 0);
  CHECK(s.explicit_positions == 0);
  CHECK(s.in_flight_deliveries == 0);
  CHECK(s.in_flight_callbacks == 0);
}

// Publication failures roll back the operation, not the registration.
inline void check_empty_registration(local_exchange_runtime const& rt)
{
  auto usage = rt.stats();
  REQUIRE(usage.active_attempts == 1);
  --usage.active_attempts;
  check_all_counters_zero(usage);
}

inline void forget_and_require_empty(local_exchange_runtime& rt, execution_id id)
{
  rt.forget(id);
  REQUIRE(rt.wait_drained(5s));
  check_all_counters_zero(rt.stats());
}

}  // namespace sirius::exchange::testing
