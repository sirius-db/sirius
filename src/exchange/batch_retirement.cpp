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

#include "exchange/exchange_background.hpp"
#include "log/logging.hpp"

#include <cucascade/data/data_batch.hpp>

namespace sirius::exchange::detail {
using namespace std::chrono_literals;
void retirement_queue::defer(events& item, clock::time_point now) noexcept
{
  if (retry.empty()) retry_at = now + 200us;
  retry.splice(retry.end(), item);
}

bool retirement_queue::take(events& item, clock::time_point now) noexcept
{
  if (!remaining && !retry.empty() && now >= retry_at) remaining = retry.size();
  if (remaining && (prefer_retry || ready.empty())) {
    item.splice(item.end(), retry, retry.begin());
    if (!--remaining) retry_at = now + 200us;
    prefer_retry = false;
  } else if (!ready.empty()) {
    item.splice(item.end(), ready, ready.begin());
    prefer_retry = true;
  } else {
    return false;
  }
  return true;
}

retirement_executor::retirement_executor(unsigned generations,
                                         cancellation_queue& signal,
                                         retirement_capacity& pool)
  : schedule(generations), capacity(pool), wake(signal)
{
  try {
    live = warm;
    for (unsigned i = 0; i < warm; ++i)
      workers[i].thread = std::thread([this] { run(nullptr); });
  } catch (...) {
    stop();
    throw;
  }
}
retirement_executor::~retirement_executor() { stop(); }
void retirement_executor::stop() noexcept
{
  {
    std::lock_guard lock{mutex};
    stopping = true;
  }
  cv.notify_all();
  for (auto& w : workers)
    if (w.thread.joinable()) w.thread.join();
}

void retirement_executor::submit(events& items) noexcept
{
  enqueue(gpu[items.front().capacity.index()].ready, items);
}

void retirement_executor::signal() noexcept
{
  if (schedule.busy == live)
    wake.wake();
  else
    cv.notify_one();
}

// One runnable adapter per generation, with one turn left for a peer even
// if every destructor from this generation blocks. No queue scan or allocation.
void retirement_executor::promote(attempt_state& generation) noexcept
{
  auto& more = generation.pending_adapters;
  if (more.empty() || generation.adapter_queued ||
      generation.active_adapters >= policy::parallelism - 1)
    return;
  generation.adapter_queued = true;
  receivers.splice(receivers.end(), more, more.begin());
}

void retirement_executor::submit(receiver_list& items) noexcept
{
  std::lock_guard lock{mutex};
  auto& generation = *items.front().pin.attempt();
  auto& more       = generation.pending_adapters;
  more.splice(more.end(), items);
  promote(generation);
  signal();
}

bool retirement_executor::task::execute() noexcept
{
  if (!batches.empty()) {
    auto& event = batches.front();
    try {
      if (event.data.use_count() == 1 && !event.data->try_to_mutable()) return false;
    } catch (...) {
      // A failed event query still falls back to the destructor's reader fence.
    }
    if (auto runtime = event.retirement.owner().maintenance.lock()) {
      if (auto& hook = runtime->opts.hooks.on_before_batch_release; hook) hook();
    }
    batches.clear();  // Data, byte charge, capacity grant, generation pin.
  } else if (!adapters.empty()) {
    adapters.front().consumer.reset();  // Keep the pin until the turn is returned.
  } else if (!errors.empty()) {
    auto& job = errors.front();
    job.finalizer->reclaim(job.reclaim);
    errors.clear();
  } else {
    auto& task = notices.front();
    if (auto dir = task.owner.lock()) {
      auto attempt = task.report.generation.lock();
      auto guard   = attempt ? dir->pin_attempt(attempt, attempt_directory::acquire_kind::callback)
                             : attempt_directory::attempt_guard{};
      if (guard.attempt() && !attempt->forgotten()) {
        if (auto callback = dir->try_enter_host_callback()) {
          task.report.error = attempt->failure();
          try {
            dir->host.on_attempt_error(task.report);
          } catch (...) {
            log::log_noexcept([] { SIRIUS_LOG_WARN("local exchange: host error callback threw"); });
          }
          task.report.error = {};
        }
      }
    }
    notices.clear();
  }
  return true;
}

unsigned retirement_policy::loans(unsigned lane) const noexcept
{
  // A GPU generation already owns its first turn. Extra GPU releases must
  // leave two terminal turns (one at seven slots), even when no adapter is
  // waiting yet. A single loan can cover both constraints.
  bool extra    = lane != none && lane >= terminal && active[lane];
  auto demand   = shared + (lane < terminal || extra);
  auto reserved = std::min(2u, spare - 2);
  return std::max({spare, demand, extra_gpu + extra + reserved}) - spare;
}

unsigned retirement_policy::next(unsigned ready, bool lend) const noexcept
{
  if (!ready || busy == limit) return none;
  auto budget   = lend ? std::max(spare, limit - protected_slots) - spare : loans();
  unsigned best = none, fewest = parallelism;
  for (unsigned i = 0; i < lanes; ++i) {
    auto lane = (cursor + i) % lanes;
    if (!(ready & (1u << lane)) || active[lane] >= fewest || loans(lane) > budget) continue;
    best   = lane;
    fewest = active[lane];
    if (!fewest) break;
  }
  return best;
}

void retirement_policy::start(unsigned lane) noexcept
{
  cursor = (lane + 1) % lanes;
  ++busy;
  if (active[lane]++ || lane < terminal) {
    ++shared;
    if (lane >= terminal) ++extra_gpu;
  }
}

void retirement_policy::finish(unsigned lane) noexcept
{
  --busy;
  if (--active[lane] || lane < terminal) {
    --shared;
    if (lane >= terminal) --extra_gpu;
  }
}

unsigned retirement_executor::runnable(clock::time_point now,
                                       clock::time_point& deadline) const noexcept
{
  unsigned ready = unsigned(!receivers.empty()) | (!errors.empty() << 1) | (!notices.empty() << 2);
  for (unsigned n = terminal; n < schedule.lanes; ++n) {
    auto& q = gpu[n - terminal];
    if (!q.ready.empty() || (!q.retry.empty() && now >= q.retry_at))
      ready |= 1u << n;
    else if (!q.retry.empty())
      deadline = std::min(deadline, q.retry_at);
  }
  return ready;
}

void retirement_executor::claim(unsigned lane, task& work, clock::time_point now) noexcept
{
  schedule.start(lane);
  if (lane == 0) {
    work.adapters.splice(work.adapters.end(), receivers, receivers.begin());
    auto& generation          = *work.adapters.front().pin.attempt();
    generation.adapter_queued = false;
    ++generation.active_adapters;
    promote(generation);
  } else if (lane == 1)
    work.errors.splice(work.errors.end(), errors, errors.begin());
  else if (lane == 2)
    work.notices.splice(work.notices.end(), notices, notices.begin());
  else
    gpu[lane - terminal].take(work.batches, now);
  signal();
}

void retirement_executor::run(worker* elastic) noexcept
{
  task work;
  auto idle = clock::now();
  std::unique_lock lock{mutex};
  while (!stopping) {
    auto deadline = elastic ? idle + 1s : clock::time_point::max();
    auto now      = clock::now();
    auto ready    = runnable(now, deadline);
    auto n        = schedule.next(ready, !retrying_loan);
    if (schedule.loans(n) > schedule.loans()) {
      // A non-subscribing probe cannot overtake FIFO waiters or a grant.
      auto& spare = loans[schedule.loans()];
      if (auto permit = capacity.try_reserve(spare.slot))
        spare.permit.emplace(std::move(permit));
      else {
        n = schedule.next(ready, false);
        // A release without a FIFO head does not signal the pool. Keep
        // one worker polling until progress, even across idle shrink.
        if (n == policy::none) {
          retrying_loan = true;
          cv.wait_until(lock, std::min(deadline, now + 1ms));
          retrying_loan = false;
          idle          = clock::now();
          continue;
        }
      }
    }
    if (n == policy::none) {
      if (elastic && now >= idle + 1s) {
        // Register before exposing a future. Otherwise unwinding a failed
        // registration can allocate a broken_promise while already out of memory.
        lock.unlock();
        std::future<void> ready;
        try {
          std::promise<void> signal;
          signal.set_value_at_thread_exit();
          ready = signal.get_future();
        } catch (...) {
          // Stay counted and available for work until the next idle timeout.
          lock.lock();
          idle = clock::now();
          continue;
        }
        lock.lock();
        elastic->exited = std::move(ready);
        --live;
        wake.wake();  // Work may have arrived while the lock was released.
        return;
      }
      if (deadline == clock::time_point::max())
        cv.wait(lock);
      else
        cv.wait_until(lock, deadline);
      continue;
    }
    claim(n, work, now);
    lock.unlock();
    bool done = work.execute();
    lock.lock();
    if (!done) gpu[n - terminal].defer(work.batches, clock::now());
    auto held = schedule.loans();
    schedule.finish(n);
    if (held > schedule.loans()) loans[held - 1].permit.reset();
    if (!n) {
      auto& generation = *work.adapters.front().pin.attempt();
      --generation.active_adapters;
      promote(generation);
      lock.unlock();
      work.adapters.clear();  // Unpinning can submit diagnostics.
      lock.lock();
    }
    idle = clock::now();
  }
}

retirement_executor::clock::time_point retirement_executor::scale() noexcept
{
  auto deadline = clock::time_point::max();
  worker* slot  = nullptr;
  {
    std::lock_guard lock{mutex};
    if (schedule.busy < live || live == limit ||
        schedule.next(runnable(clock::now(), deadline)) == policy::none)
      return deadline;
    // A thread-local deleter may block after run() returns. Keep its handle
    // against the hard cap until the at-exit future is ready.
    for (unsigned i = warm; i < limit; ++i) {
      auto& w = workers[i];
      if (!w.thread.joinable() ||
          (w.exited.valid() && w.exited.wait_for(0s) == std::future_status::ready)) {
        slot = &w;
        break;
      }
    }
    if (!slot) return clock::now() + 1ms;
    ++live;
  }
  // Only maintenance reuses slots. Keep joins and allocations outside the lock.
  try {
    if (slot->thread.joinable()) slot->thread.join();
    slot->exited = {};
    slot->thread = std::thread([this, slot] { run(slot); });
    return deadline;
  } catch (...) {
    // Partial expansion never discards a queued job. Retry off the sender.
    std::lock_guard lock{mutex};
    --live;
    return clock::now() + 1ms;
  }
}
}  // namespace sirius::exchange::detail
