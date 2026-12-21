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

#include "sirius/exception.hpp"

#include <utility>

namespace sirius::exchange::detail {

void cancellation_queue::wake() noexcept
{
  if (!signalled.exchange(true, std::memory_order_acq_rel)) ready.release();
}

void cancellation_queue::wait_until(std::chrono::steady_clock::time_point deadline) noexcept
{
  if (deadline == std::chrono::steady_clock::time_point::max()) {
    ready.acquire();
  } else if (!ready.try_acquire_until(deadline)) {
    return;
  }
  signalled.exchange(false, std::memory_order_acq_rel);
}

void cancellation_queue::submit(std::unique_ptr<cancellation_ticket>& ticket) noexcept
{
  auto* node     = ticket.release();
  auto* previous = head.load(std::memory_order_relaxed);
  do {
    if (previous == &closed) {
      ticket.reset(node);
      return;
    }
    node->next = previous;
  } while (!head.compare_exchange_weak(
    previous, node, std::memory_order_release, std::memory_order_relaxed));
  if (!previous) wake();
}

cancellation_ticket* cancellation_queue::take() noexcept
{
  // Only the consumer calls take. close runs after the consumer has joined.
  auto* stack               = head.exchange(nullptr, std::memory_order_acquire);
  cancellation_ticket* fifo = nullptr;
  while (stack) {
    auto* node = stack;
    stack      = node->next;
    node->next = fifo;
    fifo       = node;
  }
  return fifo;
}

void cancellation_queue::close() noexcept
{
  auto* list = head.exchange(&closed, std::memory_order_acq_rel);
  while (list && list != &closed) {
    auto* node = list;
    list       = node->next;
    delete node;
  }
}

cancellation_queue::~cancellation_queue() { close(); }

attempt_directory::attempt_directory(host_callbacks callbacks,
                                     std::shared_ptr<cancellation_queue> queue)
  : host(std::move(callbacks)),
    shutdown_error(
      std::make_exception_ptr(sirius::internal_exception("local exchange runtime shut down"))),
    cancellation_error(std::make_exception_ptr(
      sirius::internal_exception("local exchange: host cancelled attempt"))),
    cancellations(std::move(queue))
{
}

attempt_directory::attempt_guard::~attempt_guard()
{
  if (_attempt) _owner->unpin_attempt(_attempt, kind);
}

attempt_directory::attempt_guard& attempt_directory::attempt_guard::operator=(
  attempt_guard&& other) noexcept
{
  if (this != &other) {
    attempt_guard old{std::move(*this)};
    _owner       = std::move(other._owner);
    _attempt     = std::move(other._attempt);
    kind         = other.kind;
    shutdown_err = std::move(other.shutdown_err);
  }
  return *this;
}

void attempt_directory::unpin_attempt(std::shared_ptr<attempt_state> const& attempt,
                                      acquire_kind kind) noexcept
{
  if (kind == acquire_kind::delivery) --runtime_in_flight_deliveries;
  if (kind == acquire_kind::callback) --runtime_in_flight_callbacks;
  if (!attempt->pins.leave()) return;

  // No pin can promote an inbox now. Release structural resources before
  // scheduling a potentially blocking user exception destructor. Drain still
  // covers that destructor, even after the execution ID has been reused.
  attempt->inboxes.clear();
  auto const channels = attempt->opened_local_channels.size();
  attempt->opened_local_channels.clear();
  {
    std::lock_guard lock{accounting_mutex};
    runtime_usage.sub(attempt->usage);
    opened_local_channels -= channels;
    attempt->usage = {};
  }
  if (dispose_error && attempt->terminal->cause && attempt->terminal->cause != shutdown_error) {
    auto& job     = attempt->job.front();
    job.reclaim   = attempt;
    job.finalizer = shared_from_this();
    dispose_error(attempt->job);
  } else {
    reclaim(attempt);
  }
}

void attempt_directory::reclaim(std::shared_ptr<attempt_state> const& attempt) noexcept
{
  attempt->terminal.reset();
  std::lock_guard lock{mutex};
  assert(draining_attempts);
  if (--draining_attempts == 0) drain_cv.notify_all();
}

// Only successful pins construct a guard. Moves transfer the existing count.
attempt_directory::attempt_guard::attempt_guard(std::shared_ptr<attempt_directory> o,
                                                std::shared_ptr<attempt_state> a,
                                                acquire_kind k) noexcept
  : _owner(std::move(o)), _attempt(std::move(a)), kind(k)
{
  if (kind == acquire_kind::callback) ++_owner->runtime_in_flight_callbacks;
  if (kind == acquire_kind::delivery) ++_owner->runtime_in_flight_deliveries;
}

attempt_directory::attempt_guard attempt_directory::pin_attempt(
  std::shared_ptr<attempt_state> const& slot, acquire_kind kind) noexcept
{
  if (!slot || !slot->pins.enter()) return {};
  return {shared_from_this(), slot, kind};
}

attempt_directory::attempt_guard attempt_directory::retain(
  std::shared_ptr<attempt_state> const& slot, acquire_kind kind) noexcept
{
  slot->pins.retain();
  return {shared_from_this(), slot, kind};
}

attempt_registration attempt_directory::register_attempt(execution_id id)
{
  if (id == execution_id{})
    throw sirius::invalid_input_exception("local exchange: reserved execution ID");
  auto registration = [](auto const& state) -> attempt_registration {
    return {attempt_handle{state->id, state, state->gate}, state->cancellation()};
  };
  // Only registration may publish a generation. Revalidate a first registration
  // racing a host forget, even when that ID had no published generation.
  auto const stripe = forget_epoch_stripe(id);
  std::shared_ptr<attempt_state> candidate;
  std::unique_lock lock{mutex};
  for (;;) {
    if (host_calls.closed()) std::rethrow_exception(shutdown_error);
    auto it = active_attempts.find(id);
    if (it != active_attempts.end()) return registration(it->second);
    auto epoch    = forget_epochs[stripe];
    auto callback = try_enter_host_callback();
    lock.unlock();
    if (host.is_attempt_ended && host.is_attempt_ended(id))
      throw sirius::invalid_input_exception("local exchange: attempt has already ended");
    if (!candidate) {
      candidate                           = std::make_shared<attempt_state>(id, *this);
      candidate->gate->ticket->generation = candidate;
    }
    lock.lock();
    if (host_calls.closed()) std::rethrow_exception(shutdown_error);
    if (epoch == forget_epochs[stripe])
      return registration(active_attempts.try_emplace(id, std::move(candidate)).first->second);
  }
}

attempt_directory::attempt_guard attempt_directory::acquire(attempt_handle const& handle,
                                                            execution_id id,
                                                            acquire_kind kind,
                                                            bool failing)
{
  auto callback = try_enter_host_callback();
  if (!callback) return attempt_guard{shutdown_error};
  auto slot = handle.generation.lock();
  if (!slot || slot->pins.closed()) return {};
  auto owner = slot->home.lock();
  if (slot->id != id || owner.get() != this)
    throw sirius::invalid_input_exception(
      "local exchange: attempt handle does not match runtime or execution ID");
  if (!failing && host.is_attempt_ended && host.is_attempt_ended(id)) return {};
  if (host_calls.closed()) return attempt_guard{shutdown_error};
  // Promotion above already owns both objects. Admission still linearizes
  // after the host lookup so a suspended lookup cannot hold up forget.
  if (!slot->pins.enter()) return {};
  return {std::move(owner), std::move(slot), kind};
}

attempt_directory::attempt_guard attempt_directory::begin_draining(
  std::optional<execution_id> id, std::weak_ptr<attempt_state> const* expected)
{
  std::lock_guard lock{mutex};
  auto it = id ? active_attempts.find(*id) : active_attempts.begin();
  if (expected && (it == active_attempts.end() || it->second != expected->lock())) return {};
  if (id) ++forget_epochs[forget_epoch_stripe(*id)];
  if (it == active_attempts.end()) return {};
  auto guard = pin_attempt(it->second);
  guard.attempt()->pins.close();
  if (id) guard.attempt()->mark_forgotten();
  if (capacity) capacity->withdraw(guard.attempt()->slot);
  ++draining_attempts;
  active_attempts.erase(it);
  return guard;
}
[[nodiscard]] bool attempt_directory::wait_drained(std::chrono::milliseconds timeout)
{
  std::unique_lock lock{mutex};
  return drain_cv.wait_for(lock, timeout, [this] { return draining_attempts == 0; });
}
std::exception_ptr attempt_directory::failure(execution_id execution) const
{
  std::lock_guard lock{mutex};
  if (host_calls.closed()) return shutdown_error;
  auto it = active_attempts.find(execution);
  return it == active_attempts.end() ? nullptr : it->second->failure();
}

runtime_stats attempt_directory::stats() const
{
  runtime_stats s;
  std::lock_guard lock{mutex};
  std::lock_guard acc_lock{accounting_mutex};
  s.active_attempts       = active_attempts.size();
  s.draining_attempts     = draining_attempts;
  s.inboxes               = runtime_usage.inboxes;
  s.pending_events        = runtime_usage.pending_events;
  s.retained_batches      = runtime_usage.retained_batches;
  s.logical_bytes         = runtime_usage.logical_bytes;
  s.resident_gpu_bytes    = runtime_usage.resident_gpu_bytes;
  s.sender_metadata       = runtime_usage.sender_metadata;
  s.opened_local_channels = opened_local_channels;
  s.explicit_positions    = runtime_usage.explicit_positions;
  s.in_flight_deliveries  = runtime_in_flight_deliveries;
  s.in_flight_callbacks   = runtime_in_flight_callbacks;
  return s;
}

}  // namespace sirius::exchange::detail
