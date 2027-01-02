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

#include "ffi_shared_admission.hpp"

#include "exec/shared_interrupt.hpp"
#include "sirius_context.hpp"

namespace sirius::ffi {
namespace detail {

using stop_reason = admission::shared_stop;
using exec::shared_interrupt;
using stage = shared_interrupt::stage;

WaitOrigin shared_wait_origin(const std::exception_ptr& error) noexcept
{
  if (!error) return WaitOrigin::kOther;
  try {
    std::rethrow_exception(error);
  } catch (const shared_interrupt& stop) {
    bool activation = stop.site == stage::activation;
    if (stop.reason == stop_reason::deadline)
      return activation ? WaitOrigin::kActivationDeadline : WaitOrigin::kExecutionDeadline;
    return activation ? WaitOrigin::kActivationCancelled : WaitOrigin::kExecutionCancelled;
  } catch (...) {
    return WaitOrigin::kOther;
  }
}

bool is_shared_deadline(const std::exception_ptr& error) noexcept
{
  auto origin = shared_wait_origin(error);
  return origin == WaitOrigin::kActivationDeadline || origin == WaitOrigin::kExecutionDeadline;
}

void attempt_state::notify() noexcept
{
  ++version;
  changed.notify_all();
}

admission::shared_stop attempt_state::stop_reason() const noexcept
{
  if (closed != admission::shared_stop::none) return closed;
  if (credential) return credential->stop_reason();
  return clock::now() >= deadline->get() ? admission::shared_stop::deadline
                                         : admission::shared_stop::none;
}

bool attempt_state::stopped() const noexcept
{
  return failure || stop_reason() != admission::shared_stop::none;
}

void attempt_state::check() const
{
  if (failure) std::rethrow_exception(failure);
  auto why = stop_reason();
  if (why != admission::shared_stop::none) throw shared_interrupt(why, stage::activation);
}

void attempt_state::admit(duckdb::SiriusContext& runtime)
{
  {
    std::lock_guard lock(mutex);
    check();
    if (started) throw std::logic_error("shared admission already requested");
    started = true;
  }

  try {
    admission::attempt_key id{key.query_hi, key.query_lo, key.attempt};
    auto grant =
      runtime.acquire_shared_admission({id, stop.get_token(), clock::time_point::max(), deadline});
    std::lock_guard lock(mutex);
    check();  // Cancellation may have won after the FIFO charge.
    try {
      auto handle = grant.bind(id);
      check();  // Binding may have waited for the monitor.
      credential.emplace(std::move(handle));
    } catch (const admission::shared_cancelled& e) {
      throw shared_interrupt(e.reason, stage::activation);
    }
    owner.emplace(std::move(grant));
    notify();
  } catch (...) {
    std::lock_guard lock(mutex);
    auto error = std::current_exception();
    if (closed == admission::shared_stop::none) failure = error;
    notify();
    // close() publishes its decision before sending the FIFO stop outside
    // the mutex. The queue may time out in between. Keep an earlier withdrawal
    // without replacing a runtime failure or consulting the clock at catch time.
    if (closed == admission::shared_stop::cancelled &&
        shared_wait_origin(error) == WaitOrigin::kActivationDeadline)
      throw shared_interrupt(closed, stage::activation);
    throw;
  }
}

void attempt_state::close(bool cancel)
{
  {
    std::lock_guard lock(mutex);
    if (!cancel && outstanding)
      throw std::logic_error("shared attempt still has unretired fragments");
    if (closed != admission::shared_stop::none) return;
    if (owner) {
      if (cancel)
        owner->cancel();
      else
        owner->finish();
    }
    closed = stop_reason();
    if (closed == admission::shared_stop::none) closed = admission::shared_stop::cancelled;
    notify();
  }
  // Also withdraw an empty attempt that is still in the FIFO.
  stop.request_stop();
}

void execution_state::withdraw() noexcept { withdrawal.request_stop(); }

bool execution_state::stopped() const noexcept
{
  return withdrawal.stop_requested() || route_error || attempt->stopped();
}

void execution_state::check() const
{
  if (route_error) std::rethrow_exception(route_error);
  if (withdrawal.stop_requested())
    throw shared_interrupt(stop_reason::cancelled, stage::activation);
  attempt->check();
}

void execution_state::planning_wake::operator()() const noexcept
{
  std::lock_guard lock(target.mutex);
  target.notify();
}

void execution_state::reserve()
{
  planning_watch.reset();
  std::lock_guard lock(attempt->mutex);
  check();
  if (reserved) throw std::logic_error("shared preparation already in progress");
  reserved = true;
  ++attempt->outstanding;
}

void execution_state::release(bool drop) noexcept
{
  if (drop) planning_watch.reset();
  std::exception_ptr diagnostic;
  std::shared_ptr<const probe> retired;
  std::lock_guard lock(attempt->mutex);
  if (reserved) {
    reserved = false;
    --attempt->outstanding;
  }
  if (drop || submitted) {
    if (!submitted) withdraw();
    retired    = std::move(route);
    diagnostic = std::move(route_error);
    attempt->notify();
  }
}

std::optional<admission::shared_handle> execution_state::planning_handle() const
{
  std::lock_guard lock(attempt->mutex);
  check();
  return attempt->credential;
}

admission::shared_handle execution_state::await_activation(std::stop_token stop)
{
  std::unique_lock lock(attempt->mutex);
  while (!activated && !stopped() && !stop.stop_requested()) {
    auto end = attempt->deadline->get();
    attempt->changed.wait_until(
      lock, stop, end, [&] { return activated || stopped() || end != attempt->deadline->get(); });
  }
  check();
  if (stop.stop_requested() || !activated || !attempt->credential)
    throw shared_interrupt(stop_reason::cancelled, stage::activation);
  return attempt->credential->for_member(withdrawal.get_token());
}

void execution_state::complete() noexcept
{
  std::lock_guard lock(attempt->mutex);
  completed = true;
  attempt->notify();
}

}  // namespace detail

std::unique_ptr<FragmentFactory> Context::fragment_factory() const
{
  return std::unique_ptr<FragmentFactory>(new FragmentFactory(*impl_));
}

SharedAttempt::SharedAttempt(Context::Impl& context, std::shared_ptr<detail::attempt_state> state)
  : context_(context), state_(std::move(state))
{
}

SharedAttempt::~SharedAttempt() { cancel(); }
void SharedAttempt::cancel() const noexcept { state_->close(true); }
void SharedAttempt::finish() const { state_->close(false); }

void SharedAttempt::tighten_deadline(std::chrono::steady_clock::time_point end) const noexcept
{
  // Lock order matches credential binding and close. The monitor never calls
  // back into the attempt, a route probe or the host while holding its mutex.
  std::lock_guard lock(state_->mutex);
  if (!state_->stopped() && state_->deadline->tighten(end)) state_->notify();
}

ExecutionControl::ExecutionControl(std::shared_ptr<detail::execution_state> state)
  : state_(std::move(state))
{
}

void ExecutionControl::cancel() const noexcept
{
  auto& a = *state_->attempt;
  std::lock_guard lock(a.mutex);
  if (state_->stopped() || state_->completed) return;
  // The active worker reads this exact signal, even after credential delivery.
  state_->withdraw();
  a.notify();
}

ActivateState ExecutionControl::try_activate() const
{
  using enum ActivateState;
  auto& a = *state_->attempt;
  // Losing a race can discard either object. Destructors may reenter the host.
  std::exception_ptr error;
  std::shared_ptr<const detail::execution_state::probe> route;
  std::unique_lock lock(a.mutex);
  auto check = [&]() -> std::optional<ActivateState> {
    if (state_->completed) return kCompleted;
    if (state_->stopped()) return kStopped;
    if (!state_->submitted) throw std::logic_error("activate requires a parked submission");
    if (state_->activated) return kAlreadyActivated;
    return {};
  };
  if (auto state = check()) return *state;
  // A terminal route error must reach wait() even when another query owns
  // the only slot. A ready answer alone can never release the worker.
  bool ready = true;
  route      = state_->route;
  if (route) {
    lock.unlock();
    try {
      ready = (*route)();
    } catch (...) {
      error = std::current_exception();
    }
    lock.lock();
    if (auto state = check()) return *state;
    if (error) {
      state_->route_error = std::move(error);
      a.notify();
      return kStopped;
    }
  }
  if (!a.credential) return kPendingAdmission;
  if (!ready) return kPendingRoute;
  state_->activated = true;
  a.notify();
  return kActivated;
}

std::uint64_t ExecutionControl::version() const noexcept
{
  auto& a = *state_->attempt;
  std::lock_guard lock(a.mutex);
  return a.version;
}

void ExecutionControl::wait_for_change(std::uint64_t seen) const
{
  auto& a = *state_->attempt;
  std::unique_lock lock(a.mutex);
  a.changed.wait_until(lock, a.deadline->get(), [&] {
    return seen != a.version || state_->completed || state_->stopped();
  });
}

void ExecutionControl::routes_changed() const noexcept
{
  auto& a = *state_->attempt;
  std::lock_guard lock(a.mutex);
  if (!state_->completed && !state_->stopped() && !state_->activated) a.notify();
}

}  // namespace sirius::ffi
