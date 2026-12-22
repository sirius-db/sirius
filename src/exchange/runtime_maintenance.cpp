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
#include "sirius/exception.hpp"

namespace sirius::exchange::detail {
using namespace std::chrono_literals;
namespace {
bool acquire(std::unique_lock<std::mutex>& lock, bool background)
{
  if (background) return lock.try_lock();
  lock.lock();
  return true;
}
}  // namespace
runtime_maintenance::runtime_maintenance(options config, exchange_background& background)
  : directory(
      std::make_shared<attempt_directory>(std::move(config.host), background.cancellations)),
    capacity(background.capacity),
    opts(std::move(config)),
    service(background)
{
  directory->capacity      = capacity;
  directory->dispose_error = [&background](auto& jobs) { background.executor.submit(jobs); };
  if (!opts.now) opts.now = [] { return std::chrono::steady_clock::now(); };
}

std::exception_ptr runtime_maintenance::propagate_failure(
  std::shared_ptr<attempt_state> const& attempt,
  std::optional<edge_id> edge,
  std::optional<worker_t> sender,
  std::optional<worker_t> receiver,
  bool deferred)
{
  auto error = attempt->failure();
  if (deferred)
    directory->cancellations->submit(attempt->gate->ticket);
  else {
    capacity->withdraw(attempt->slot);
    stop_inboxes(attempt);
  }
  if (directory->host.on_attempt_error && !attempt->forgotten()) {
    attempt->notice.front() = {directory, {attempt->id, edge, sender, receiver, {}, attempt}};
    service.executor.submit(attempt->notice);
  }
  return error;
}

void runtime_maintenance::release_receiver(std::shared_ptr<attempt_state> const& attempt,
                                           receiver_list& receivers) noexcept
{
  if (receivers.empty()) return;
  receivers.front().pin = directory->retain(attempt);
  service.executor.submit(receivers);
}

void runtime_maintenance::retire(std::shared_ptr<attempt_state> const& attempt,
                                 std::list<queued_event>& dropped) noexcept
{
  for (auto it = dropped.begin(); it != dropped.end();) {
    auto event = it++;
    if (!event->data) {
      dropped.erase(event);
      continue;
    }
    event->charge.retire_event();
    event->retirement = directory->retain(attempt);
  }
  if (!dropped.empty()) service.executor.submit(dropped);
}

runtime_maintenance::progress runtime_maintenance::release_inbox(
  std::shared_ptr<attempt_state> const& attempt, bounded_inbox& inbox, removal mode) noexcept
{
  receiver_list receivers;
  std::list<queued_event> dropped;
  auto result = progress::done;
  {
    std::unique_lock lock{inbox.mutex, std::defer_lock};
    if (!acquire(lock, mode == removal::deferred)) return progress::busy;
    if (mode == removal::detach) inbox.state = bounded_inbox::phase::detached;
    disarm(inbox);
    receivers.swap(inbox.receiver);
    constexpr unsigned slice = 64;
    if (mode == removal::deferred && inbox.queue.size() > slice) {
      dropped.splice(
        dropped.end(), inbox.queue, inbox.queue.begin(), std::next(inbox.queue.begin(), slice));
      result = progress::more;
    } else
      dropped.swap(inbox.queue);
  }
  retire(attempt, dropped);
  release_receiver(attempt, receivers);
  return result;
}

void runtime_maintenance::stop_inboxes(std::shared_ptr<attempt_state> const& attempt) noexcept
{
  // Synchronize with the last structural publication. No map mutation is
  // possible after stop while this generation is pinned.
  {
    std::lock_guard lock{attempt->mutex};
  }
  for (auto const& [key, inbox] : attempt->inboxes)
    release_inbox(attempt, *inbox, removal::stop);
}

runtime_maintenance::progress runtime_maintenance::cleanup(cancellation_ticket& job) noexcept
{
  auto guard = directory->pin_attempt(job.generation.lock());
  if (!guard.attempt()) return progress::done;
  auto& attempt = *guard.attempt();
  // Stop closes admission before the ticket is published. Once synchronized
  // with the last creator, only this worker touches the retry links. Forget
  // can empty inboxes concurrently, but the pin keeps their addresses stable.
  if (!job.scanned && !job.cursor) {
    capacity->withdraw(attempt.slot);
    std::unique_lock lock{attempt.mutex, std::try_to_lock};
    if (!lock) return progress::busy;
  }
  auto* last    = job.last_retry;
  bool advanced = false;
  // The map is stable while pinned. Seek once per slice, not once per inbox.
  auto it = job.scanned
              ? attempt.inboxes.end()
              : (job.cursor ? attempt.inboxes.upper_bound(*job.cursor) : attempt.inboxes.begin());
  for (unsigned i = 0; i < 16; ++i) {
    bounded_inbox* inbox = nullptr;
    if (it != attempt.inboxes.end()) {
      job.cursor = it->first;
      inbox      = (it++)->second.get();
      advanced   = true;
    } else {
      job.scanned = true;
      if (!job.first_retry) return progress::done;
      if (!last) break;  // at most one visit per retry per turn
      inbox           = job.first_retry;
      job.first_retry = std::exchange(inbox->next_retry, nullptr);
      if (!job.first_retry) job.last_retry = nullptr;
      if (inbox == last) last = nullptr;
    }
    auto state = release_inbox(guard.attempt(), *inbox, removal::deferred);
    if (state != progress::busy) advanced = true;
    if (state != progress::done) {
      if (job.last_retry)
        job.last_retry->next_retry = inbox;
      else
        job.first_retry = inbox;
      job.last_retry = inbox;
    }
  }
  return advanced ? progress::more : progress::busy;
}

std::optional<runtime_maintenance::time_point> runtime_maintenance::try_current_time(
  attempt_state* attempt)
{
  auto guard = directory->try_enter_host_callback();
  if (!guard) return std::nullopt;
  if (attempt && directory->host.attempt_deadline && !attempt->stopped())
    attempt->tighten_deadline(directory->host.attempt_deadline(attempt->id));
  return opts.now();
}

// The timer node is allocated with the inbox, before its structural admission.
// Arming during publication (including error unwind) must not allocate.
void runtime_maintenance::arm(std::shared_ptr<attempt_state> const& attempt,
                              std::shared_ptr<bounded_inbox> const& inbox,
                              time_point now)
{
  if (inbox->state != bounded_inbox::phase::waiting || inbox->expires_at) return;
  inbox->start_timer(now, opts.limits.attach_timeout);
  auto& node    = inbox->timer;
  node.key()    = inbox->timer_key();
  node.mapped() = {attempt, inbox};
  std::lock_guard lock{timer_mutex};
  timers.insert(std::move(node));
}

void runtime_maintenance::disarm(bounded_inbox& inbox) noexcept
{
  if (!inbox.expires_at) return;
  std::lock_guard lock{timer_mutex};
  inbox.timer = timers.extract(inbox.timer_key());
  inbox.expires_at.reset();
}

bool runtime_maintenance::expire_locked(attempt_state& attempt,
                                        bounded_inbox const& inbox,
                                        time_point now)
{
  if (!inbox.expired(now, attempt.deadline())) return false;
  try {
    throw sirius::internal_exception(
      "local exchange: unattached inbox attach timeout expired for edge {} receiver {}",
      inbox.key.edge,
      inbox.key.receiver);
  } catch (...) {
    return attempt.commit_failure_locked(std::current_exception());
  }
}

bool runtime_maintenance::expire_next(time_point now,
                                      std::optional<deadline_key>& cursor,
                                      bool background)
{
  deadline_target target;
  {
    std::lock_guard lock{timer_mutex};
    auto it = cursor ? timers.upper_bound(*cursor) : timers.begin();
    // A host deadline can tighten even without a new arrival.
    if (it == timers.end() || (!directory->host.attempt_deadline && it->first.first > now))
      return false;
    cursor = it->first;
    target = it->second;
  }
  auto attempt = target.generation.lock();
  if (!attempt || attempt->stopped()) return true;
  auto guard = directory->pin_attempt(attempt);
  if (!guard.attempt()) return true;
  auto inbox = target.inbox.lock();
  if (!inbox) return true;
  try {
    if (directory->host.attempt_deadline)
      attempt->tighten_deadline(directory->host.attempt_deadline(attempt->id));
  } catch (...) {
    // Still enforce an earlier, successfully observed deadline.
  }
  {
    std::unique_lock alock{attempt->mutex, std::defer_lock};
    std::unique_lock ilock{inbox->mutex, std::defer_lock};
    if (!acquire(alock, background) || attempt->stopped() || !acquire(ilock, background) ||
        !expire_locked(*attempt, *inbox, now))
      return true;
  }
  propagate_failure(attempt, inbox->key.edge, std::nullopt, inbox->key.receiver, background);
  return true;
}

void runtime_maintenance::expire(time_point now)
{
  auto guard = directory->try_enter_host_callback();
  if (!guard) return;
  std::optional<deadline_key> cursor;
  while (expire_next(now, cursor, false)) {}
}

bool runtime_maintenance::poll_expiry()
{
  auto guard = directory->try_enter_host_callback();
  if (!guard) return false;
  if (!poll_remaining) {
    // Bound the whole round as well as each slice. New timers past the cursor
    // must not indefinitely postpone revisiting an earlier, now overdue inbox.
    std::lock_guard lock{timer_mutex};
    poll_cursor.reset();
    poll_remaining = timers.size();
    if (!poll_remaining) return false;
  }
  auto now = opts.now();
  for (unsigned i = 0; i < 32 && poll_remaining; ++i) {
    if (!expire_next(now, poll_cursor, true)) {
      poll_remaining = 0;
      break;
    }
    --poll_remaining;
  }
  return poll_remaining != 0;
}

void runtime_maintenance::shutdown()
{
  {
    std::lock_guard lock{directory->mutex};
    directory->host_calls.close();
  }
  service.unsubscribe(this);
  while (true) {
    auto guard = directory->begin_draining(std::nullopt);
    if (!guard.attempt()) break;
    auto const& attempt = guard.attempt();
    {
      std::lock_guard lock{attempt->mutex};
      attempt->commit_failure_locked(directory->shutdown_error);
      attempt->mark_forgotten();
    }
    // An already pinned sender could subscribe after begin_draining withdrew
    // its old turn. Only the terminal signal closes capacity admission.
    capacity->withdraw(attempt->slot);
    stop_inboxes(attempt);
  }
  directory->wait_for_shutdown();
  // Host admission is closed and all users have left. Captures may reenter.
  directory->host = {};
  opts.now        = {};
  opts.hooks      = {};
}
}  // namespace sirius::exchange::detail
