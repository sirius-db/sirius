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
#include "exchange/bounded_inbox.hpp"

#include <array>
#include <future>
#include <thread>

namespace sirius::exchange::detail {
// A round polls a snapshot of pending readers once. Alternate retries and new
// arrivals even under continuous ingress. Expose the clock to deterministic tests.
struct retirement_queue {
  using events = std::list<queued_event>;
  using clock  = std::chrono::steady_clock;
  events ready, retry;
  clock::time_point retry_at{};
  void defer(events& item, clock::time_point now) noexcept;
  bool take(events& item, clock::time_point now) noexcept;

 private:
  std::size_t remaining{};
  bool prefer_retry{};
};

// Pure selection. A first GPU turn is backed by the generation's admission.
// At the default capacity, six remaining seats are shared by all queues.
// Above four configured slots, surplus work must first secure an idle permit.
struct retirement_policy {
  static constexpr unsigned limit = 10, terminal = 3, parallelism = 4;
  static constexpr unsigned none = limit, protected_slots = 4;
  explicit retirement_policy(unsigned slots) : lanes(terminal + slots), spare(limit - slots)
  {
    if (!slots || slots > limit - terminal)
      throw std::invalid_argument("retirement generations must be in [1, 7]");
  }
  unsigned next(unsigned ready, bool lend = true) const noexcept;
  void start(unsigned lane) noexcept;
  void finish(unsigned lane) noexcept;
  // Minimum number of idle admission permits needed after a proposed turn.
  unsigned loans(unsigned lane = none) const noexcept;
  unsigned const lanes;
  unsigned busy{};

 private:
  unsigned const spare;
  std::array<unsigned, limit> active{};
  unsigned cursor{}, shared{}, extra_gpu{};
};

class retirement_executor {
 public:
  using clock       = retirement_queue::clock;
  using events      = retirement_queue::events;
  using reports     = std::list<report_task>;
  using diagnostics = std::list<terminal_job>;
  explicit retirement_executor(unsigned generations,
                               cancellation_queue& wake,
                               retirement_capacity& pool);
  ~retirement_executor();
  void submit(events& items) noexcept;
  void submit(receiver_list& items) noexcept;
  void submit(diagnostics& items) noexcept { enqueue(errors, items); }
  void submit(reports& items) noexcept { enqueue(notices, items); }
  // Only the host maintenance thread grows the pool or reaps finished workers.
  clock::time_point scale() noexcept;
  unsigned size() const noexcept
  {
    std::lock_guard lock{mutex};
    return live;
  }

 private:
  using policy                   = retirement_policy;
  static constexpr unsigned warm = 2, limit = policy::limit, terminal = policy::terminal;
  struct worker {
    std::thread thread;
    std::future<void> exited;
  };
  struct task {
    events batches;
    receiver_list adapters;
    diagnostics errors;
    reports notices;
    bool execute() noexcept;
  };
  template <class List>
  void enqueue(List& queue, List& items) noexcept
  {
    std::lock_guard lock{mutex};
    queue.splice(queue.end(), items);
    signal();
  }
  void run(worker* elastic) noexcept;
  void stop() noexcept;
  void signal() noexcept;
  void promote(attempt_state& generation) noexcept;
  unsigned runnable(clock::time_point now, clock::time_point& deadline) const noexcept;
  void claim(unsigned lane, task& work, clock::time_point now) noexcept;
  policy schedule;
  retirement_capacity& capacity;
  struct loan {
    generation_slot slot;
    std::optional<retirement_capacity::permit> permit;
  };
  std::array<loan, limit - terminal - policy::protected_slots> loans;
  cancellation_queue& wake;
  std::array<worker, limit> workers;
  std::array<retirement_queue, limit - terminal> gpu;
  receiver_list receivers;
  diagnostics errors;
  reports notices;
  mutable std::mutex mutex;
  std::condition_variable cv;
  unsigned live{};
  bool stopping{}, retrying_loan{};
};
}  // namespace sirius::exchange::detail
