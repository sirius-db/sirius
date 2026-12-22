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

#include "exchange/local_exchange_runtime.hpp"

#include "exchange/exchange_background.hpp"
#include "exchange/local_channel_state.hpp"
#include "exchange/local_exchange_budget.hpp"
#include "sirius/exception.hpp"

#include <absl/cleanup/cleanup.h>
#include <cucascade/data/data_batch.hpp>

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <utility>

namespace sirius::exchange {
namespace {

using detail::budget_accounts;
using detail::budget_lease;
using detail::budget_usage;

using detail::queued_event;
using detail::receiver_list;
using phase = detail::bounded_inbox::phase;
using detail::attempt_state;
using detail::bounded_inbox;

using detail::ingress_outcome;
}  // namespace
struct local_exchange_runtime::core {
  using acquire_kind = detail::attempt_directory::acquire_kind;
  using permit       = detail::retirement_capacity::permit;
  detail::runtime_maintenance maintenance;
  detail::attempt_directory& directory;
  options& opts;
  core(options config, exchange_background& background)
    : maintenance(std::move(config), background),
      directory(*maintenance.directory),
      opts(maintenance.opts)
  {
  }

  [[nodiscard]] bool is_shutdown_err(std::exception_ptr const& err) const noexcept
  {
    return err && err == directory.shutdown_error;
  }

  // Setup APIs report invalid or expired routes as exceptions. Ingress
  // instead returns an explicit status for frames racing retirement.
  [[nodiscard]] auto acquire_or_throw(attempt_handle const& handle, execution_id id)
  {
    auto guard = directory.acquire(handle, id);
    if (guard.shutdown_err) std::rethrow_exception(guard.shutdown_err);
    if (!guard.attempt())
      throw sirius::invalid_input_exception("local exchange: attempt has already ended");
    return guard;
  }

  budget_accounts accounts(bounded_inbox& inbox, attempt_state& attempt) noexcept
  {
    return {directory.accounting_mutex, inbox.usage, attempt.usage, directory.runtime_usage};
  }

  struct failure_commit {
    std::exception_ptr error;
    bool committed{false};
  };

  struct inbox_lookup {
    std::shared_ptr<bounded_inbox> inbox;
    std::optional<failure_commit> failure;
  };

  inbox_lookup get_or_create_inbox(std::shared_ptr<attempt_state> const& attempt,
                                   inbox_key const& key,
                                   std::optional<worker_t> sender_for_report)
  {
    std::unique_lock lock{attempt->mutex};
    if (attempt->stopped()) { return {}; }
    if (auto found = attempt->inboxes.find(key); found != attempt->inboxes.end())
      return {found->second, std::nullopt};
    auto inbox = std::make_shared<bounded_inbox>(key);
    budget_lease charge{accounts(*inbox, *attempt)};
    auto limit = charge.reserve(opts.limits, {.inboxes = 1});
    if (!limit) {
      attempt->inboxes.emplace(key, inbox);
      charge.commit_inbox();
      return {std::move(inbox), std::nullopt};
    }
    lock.unlock();
    return {nullptr,
            fail_attempt(attempt, limit->exception(), key.edge, sender_for_report, key.receiver)};
  }

  failure_commit fail_attempt(std::shared_ptr<attempt_state> const& attempt,
                              std::exception_ptr const& cause,
                              edge_id edge,
                              std::optional<worker_t> sender,
                              worker_t receiver)
  {
    if (!cause) throw sirius::invalid_input_exception("local exchange: null error");
    {
      std::lock_guard lock{attempt->mutex};
      if (!attempt->commit_failure_locked(cause)) return {attempt->failure(), false};
    }
    return {maintenance.propagate_failure(attempt, edge, sender, receiver), true};
  }

  // ---- Serialized consumer drain loop (runs strictly outside locks) ----

  void drain_inbox_claimed(std::shared_ptr<attempt_state> const& attempt,
                           std::shared_ptr<bounded_inbox> const& inbox,
                           bool rethrow_callback_exception)
  {
    receiver_list receiver;
    absl::Cleanup release = [&] { maintenance.release_receiver(attempt, receiver); };
    while (true) {
      std::list<queued_event> selected;
      {
        std::lock_guard lock{inbox->mutex};
        if (inbox->state != phase::attached || inbox->queue.empty() || attempt->stopped()) {
          if (!receiver.empty() && inbox->state == phase::attached && !attempt->stopped())
            receiver.swap(inbox->receiver);
          inbox->draining = false;
          return;
        }
        selected.splice(selected.end(), inbox->queue, inbox->queue.begin());
        if (receiver.empty()) receiver.swap(inbox->receiver);
      }
      auto callback     = directory.retain(attempt, acquire_kind::callback);
      auto& event       = selected.front();
      auto const sender = event.sender;
      std::exception_ptr error;
      bool delivered = false;
      try {
        if (event.data) {
          batch_offer offer{event.data, *attempt, *inbox};
          receiver.front().consumer->on_batch(sender, event.sequence, offer);
          delivered = !event.data;
        } else {
          end_offer offer{*attempt, *inbox};
          receiver.front().consumer->on_end(sender, offer);
          delivered = offer._committed;
          if (!delivered && !attempt->stopped() && inbox->state == phase::attached)
            throw sirius::internal_exception("local exchange: consumer did not commit EOS");
        }
      } catch (...) {
        error = std::current_exception();
      }
      // Recycle committed slots and EOS before observers can submit more work.
      // A discarded offer remains charged until retirement and has no data to announce.
      if (!event.data)
        selected.clear();
      else
        maintenance.retire(attempt, selected);
      if (!error && delivered) {
        try {
          if (opts.hooks.on_before_ready) opts.hooks.on_before_ready();
          attempt->gate->notify_ready(receiver.front().consumer->stripe);
        } catch (...) {
          error = std::current_exception();
        }
      }
      if (error) {
        // Keep the drain claim until failure closes the gate. A racing sender cannot deliver
        // another event to a consumer whose callback has already thrown.

        auto const first =
          fail_attempt(attempt, error, inbox->key.edge, sender, inbox->key.receiver);
        if (rethrow_callback_exception) std::rethrow_exception(first.error ? first.error : error);
        return;
      }
    }
  }

  // ---- Inbox commit and delivery ----

  // No frame denotes EOS. A batch borrows the producer's owner through all
  // fallible checks. Only the final list insertion may take that owner.
  struct batch_frame {
    using numbering = bounded_inbox::numbering;
    std::shared_ptr<cucascade::data_batch>& owner;
    gpu_handoff::batch_footprint footprint;
    std::uint64_t sequence;
    numbering mode;
    detail::delivery_admission& admission;
  };

  ingress_outcome publish_event(std::shared_ptr<attempt_state> const& attempt,
                                std::shared_ptr<bounded_inbox> const& inbox,
                                worker_t sender,
                                time_point now,
                                batch_frame* frame)
  {
    bool const is_end            = !frame;
    auto const sequence          = frame ? frame->sequence : 0;
    bool const explicit_sequence = frame && frame->mode != bounded_inbox::numbering::implicit_local;
    std::unique_lock lock{inbox->mutex};
    if (inbox->state == phase::detached) { return {ingress_result::dropped_detached}; }
    if (attempt->stopped()) {
      lock.unlock();
      return terminal_outcome(*attempt);
    }
    auto reject = [&](std::exception_ptr err) -> ingress_outcome {
      lock.unlock();
      auto const committed =
        fail_attempt(attempt, err, inbox->key.edge, sender, inbox->key.receiver);
      return outcome_from_failure(committed);
    };
    auto const checked =
      inbox->check_sender(sender, frame ? frame->mode : bounded_inbox::numbering::end, sequence);
    if (checked.error) return reject(checked.error);
    bool const is_new = checked.entry == inbox->senders.end();
    maintenance.arm(attempt, inbox, now);
    if (is_end && !is_new && checked.entry->second.eos_seen) return {};
    budget_usage delta;
    delta.explicit_positions = explicit_sequence ? 1 : 0;
    delta.sender_metadata    = is_new ? 1 : 0;
    delta.pending_events     = 1;
    delta.retained_batches   = is_end ? 0 : 1;
    delta.logical_bytes      = frame ? frame->footprint.logical_bytes : 0;
    delta.resident_gpu_bytes = frame ? frame->footprint.resident_gpu_bytes : 0;
    budget_lease charge{accounts(*inbox, *attempt)};
    if (auto err = charge.reserve(opts.limits, delta)) { return reject(err->exception()); }
    try {
      if (opts.hooks.on_before_enqueue) {
        opts.hooks.on_before_enqueue(inbox->key, sender, is_end);
      }

      if (attempt->stopped()) return terminal_outcome(*attempt);
      permit empty;
      std::shared_ptr<cucascade::data_batch> end;
      inbox->enqueue(checked,
                     sender,
                     sequence,
                     explicit_sequence,
                     charge,
                     frame ? frame->admission.permit : empty,
                     frame ? frame->owner : end);
    } catch (...) {
      return reject(std::current_exception());
    }
    // A concurrent attach or drain may see the batch as soon as we unlock.
    bool const wake  = frame && frame->admission.release_producer_slot();
    bool const drain = inbox->claim_drain();
    lock.unlock();
    if (frame && opts.hooks.on_after_batch_enqueue)
      opts.hooks.on_after_batch_enqueue(inbox->key, sequence);
    if (wake) attempt->gate->capacity_change.notify();
    if (drain) drain_inbox_claimed(attempt, inbox, /*rethrow_callback_exception=*/false);
    return {};
  }

  // ---- Common ingress ----

  [[nodiscard]] ingress_outcome outcome_from_failure(failure_commit const& f) const noexcept
  {
    if (!f.error) { return {ingress_result::dropped_ended, nullptr, false, false}; }
    return {ingress_result::failed, f.error, f.committed, is_shutdown_err(f.error)};
  }

  ingress_outcome terminal_outcome(attempt_state& attempt) const
  {
    return outcome_from_failure({attempt.failure(), false});
  }

  ingress_outcome accept_event(detail::attempt_directory::attempt_guard& acq,
                               stream_key const& key,
                               batch_frame* frame = nullptr)
  {
    if (acq.shutdown_err) { return {ingress_result::failed, acq.shutdown_err, false, true}; }
    if (!acq.attempt()) { return {ingress_result::dropped_ended, nullptr, false, false}; }
    auto& attempt = *acq.attempt();
    if (attempt.stopped()) { return terminal_outcome(attempt); }

    // A throwing clock/deadline must not create an empty, unexpiring inbox.
    auto const now = maintenance.try_current_time(&attempt);
    if (!now) { return {ingress_result::failed, directory.shutdown_error, false, true}; }
    auto lookup = get_or_create_inbox(acq.attempt(), key.inbox(), key.sender);
    if (lookup.failure) { return outcome_from_failure(*lookup.failure); }
    if (!lookup.inbox) { return terminal_outcome(attempt); }
    auto& inbox = lookup.inbox;
    try {
      if (opts.hooks.on_before_inbox_publish && inbox->state != phase::detached) {
        opts.hooks.on_before_inbox_publish(inbox->key, key.sender, !frame);
      }
      return publish_event(acq.attempt(), inbox, key.sender, *now, frame);
    } catch (...) {
      std::lock_guard lock{inbox->mutex};
      if (!attempt.stopped()) { maintenance.arm(acq.attempt(), inbox, *now); }
      throw;
    }
  }

  detail::delivery_admission admit(attempt_handle const& handle,
                                   stream_key const& key,
                                   capacity_waiter* waiter)
  {
    auto guard    = directory.acquire(handle, key.execution, acquire_kind::delivery);
    auto capacity = guard.attempt() && !guard.attempt()->stopped()
                      ? maintenance.capacity->try_reserve(guard.attempt()->slot, waiter)
                      : permit{};
    return {std::move(guard), std::move(capacity)};
  }

  ingress_outcome commit(detail::delivery_admission& admission,
                         stream_key const& key,
                         std::shared_ptr<cucascade::data_batch>& owner,
                         gpu_handoff::batch_footprint footprint,
                         std::uint64_t sequence,
                         batch_frame::numbering mode)
  {
    batch_frame frame{owner, footprint, sequence, mode, admission};
    return accept_event(admission.guard, key, &frame);
  }

  ingress_outcome end(attempt_handle const& handle, stream_key const& key)
  {
    auto guard = directory.acquire(handle, key.execution, acquire_kind::delivery);
    return accept_event(guard, key);
  }

  template <typename Prepare>
  ingress_result direct(attempt_handle const& handle,
                        stream_key key,
                        std::uint64_t sequence,
                        capacity_waiter* waiter,
                        Prepare prepare)
  {
    auto slot = admit(handle, key, waiter);
    if (slot.blocked()) return ingress_result::would_block;
    decltype(auto) payload = prepare();
    return commit(slot,
                  key,
                  payload.batch,
                  payload.footprint(),
                  sequence,
                  batch_frame::numbering::landed)
      .result;
  }

  bool forget(execution_id execution, std::weak_ptr<attempt_state> const* expected = nullptr)
  {
    auto guard = directory.begin_draining(execution, expected);
    if (!guard.attempt()) return false;
    maintenance.stop_inboxes(guard.attempt());
    return true;
  }
};
// ---- consumer_binding ----

consumer_binding::~consumer_binding() { detach(); }

consumer_binding& consumer_binding::operator=(consumer_binding&& other) noexcept
{
  if (this != &other) {
    detach();
    _key     = other._key;
    _owner   = std::move(other._owner);
    _attempt = std::move(other._attempt);
    _inbox   = std::move(other._inbox);
  }
  return *this;
}

void consumer_binding::detach() noexcept
{
  auto owner   = _owner.lock();
  auto attempt = _attempt.lock();
  _owner.reset();
  _attempt.reset();
  if (!owner || !attempt) { return; }

  auto guard = owner->directory.pin_attempt(attempt);
  if (!guard.attempt()) { return; }
  auto inbox = _inbox.lock();
  _inbox.reset();
  if (!inbox) return;

  // Keep the detached inbox indexed so late senders cannot recreate it.
  owner->maintenance.release_inbox(attempt, *inbox, detail::runtime_maintenance::removal::detach);
}

bool consumer_binding::bound() const noexcept
{
  auto attempt = _attempt.lock();
  return attempt && !attempt->stopped();
}

// ---- local_exchange_runtime ----

local_exchange_runtime::local_exchange_runtime() : local_exchange_runtime(options{}) {}

local_exchange_runtime::local_exchange_runtime(options opts)
  : _background(opts.background ? std::move(opts.background) : make_exchange_background()),
    _core(std::make_shared<core>(std::move(opts), *_background))
{
  try {
    if (!_core->opts.max_pending_producers_per_attempt)
      throw sirius::invalid_input_exception("local exchange: producer limit must be positive");
    _background->subscribe({_core, &_core->maintenance});
  } catch (...) {
    _core->maintenance.shutdown();
    throw;
  }
}

local_exchange_runtime::~local_exchange_runtime() { shutdown(); }

std::unique_ptr<local_channel> local_exchange_runtime::open_local(attempt_handle const& handle,
                                                                  stream_key key)
{
  if (key.execution == execution_id{}) {
    throw sirius::invalid_input_exception("local exchange: reserved execution_id {0, 0}");
  }
  auto acq     = _core->acquire_or_throw(handle, key.execution);
  auto state   = std::make_unique<local_channel::state>(key, _core, handle);
  auto channel = std::unique_ptr<local_channel>(new local_channel(std::move(state)));
  std::set<stream_key> node{key};
  auto const& limits = _core->opts.limits;
  auto& attempt      = *acq.attempt();
  std::lock_guard lock{attempt.mutex};
  if (attempt.stopped()) {
    if (auto e = attempt.failure()) std::rethrow_exception(e);
    throw sirius::invalid_input_exception("local exchange: attempt has already ended");
  }
  auto& opened = attempt.opened_local_channels;
  if (opened.contains(key))
    throw sirius::invalid_input_exception(
      "local exchange: local channel already opened for edge {} sender {} receiver {}",
      key.edge,
      key.sender,
      key.receiver);
  auto& dir = _core->directory;
  std::lock_guard accounting{dir.accounting_mutex};
  if (opened.size() >= limits.per_attempt.max_sender_metadata ||
      dir.opened_local_channels >= limits.per_runtime.max_sender_metadata)
    throw sirius::internal_exception("local exchange: open channel sender_metadata limit exceeded");
  opened.merge(node);
  ++dir.opened_local_channels;
  return channel;
}

local_channel::state::admission local_channel::state::reserve(capacity_waiter* waiter) const
{
  return runtime->admit(handle, key, waiter);
}

ingress_result local_channel::state::preflight(admission& slot,
                                               std::optional<std::uint64_t> position) const
{
  auto const& attempt = slot.guard.attempt();
  if (slot.guard.shutdown_err) return ingress_result::failed;
  if (!attempt) return ingress_result::dropped_ended;
  std::exception_ptr error;
  {
    std::unique_lock lock{attempt->mutex};
    if (attempt->stopped()) {
      lock.unlock();
      return runtime->terminal_outcome(*attempt).result;
    }
    auto found = attempt->inboxes.find(key.inbox());
    if (found != attempt->inboxes.end()) {
      auto& inbox = *found->second;
      std::lock_guard guard{inbox.mutex};
      if (inbox.state == phase::detached) return ingress_result::dropped_detached;
      using mode = bounded_inbox::numbering;
      error      = inbox
                .check_sender(key.sender,
                              position ? mode::explicit_local : mode::implicit_local,
                              position.value_or(0))
                .error;
    }
    if (!error) {
      if (attempt->active_producers.load() >= runtime->opts.max_pending_producers_per_attempt)
        return ingress_result::would_block;
      attempt->active_producers.fetch_add(1);
      slot.producer_limit = runtime->opts.max_pending_producers_per_attempt;
      return ingress_result::accepted;
    }
  }
  return runtime
    ->outcome_from_failure(
      runtime->fail_attempt(attempt, error, key.edge, key.sender, key.receiver))
    .result;
}

bool detail::delivery_admission::release_producer_slot() noexcept
{
  auto const limit = std::exchange(producer_limit, 0);
  return limit && guard.attempt()->active_producers.fetch_sub(1) == limit;
}

void detail::delivery_admission::finish_production() noexcept
{
  if (release_producer_slot()) guard.attempt()->gate->capacity_change.notify();
}

// The producer may outlive the host execution window. Never resolve a reused
// execution ID to replace the generation held by the original permit.
ingress_result local_channel::state::recheck(admission const& slot) const
{
  auto const& attempt = slot.guard.attempt();
  if (attempt->stopped()) return runtime->terminal_outcome(*attempt).result;
  auto& directory = runtime->directory;
  auto callback   = directory.try_enter_host_callback();
  if (!callback) return ingress_result::failed;
  if (attempt->pins.closed() ||
      (directory.host.is_attempt_ended && directory.host.is_attempt_ended(key.execution)))
    return ingress_result::dropped_ended;
  return ingress_result::accepted;
}

ingress_outcome local_channel::state::submit(admission& slot,
                                             std::shared_ptr<cucascade::data_batch>& owner,
                                             gpu_handoff::batch_footprint footprint,
                                             std::uint64_t position,
                                             bool explicit_sequence)
{
  using mode = local_exchange_runtime::core::batch_frame::numbering;
  return runtime->commit(slot,
                         key,
                         owner,
                         footprint,
                         position,
                         explicit_sequence ? mode::explicit_local : mode::implicit_local);
}

void local_channel::finish()
{
  auto const outcome = _state->runtime->end(_state->handle, key());
  if (outcome.result == ingress_result::failed &&
      (outcome.caused_by_this_call || outcome.is_shutdown)) {
    std::rethrow_exception(outcome.error);
  }
}

void local_channel::fail(std::exception_ptr error)
{
  if (!error) { throw sirius::invalid_input_exception("local exchange: null error"); }
  auto& owner = *_state->runtime;
  auto acq    = owner.directory.acquire(
    _state->handle, key().execution, local_exchange_runtime::core::acquire_kind::op, true);
  if (acq.attempt()) {
    owner.fail_attempt(acq.attempt(), error, key().edge, key().sender, key().receiver);
  }
}

consumer_binding local_exchange_runtime::attach(attempt_handle const& handle,
                                                inbox_key key,
                                                std::set<worker_t> expected_senders,
                                                std::shared_ptr<local_inbound> consumer)
{
  if (key.execution == execution_id{0, 0}) {
    throw sirius::invalid_input_exception("local exchange: reserved execution_id {0, 0}");
  }
  if (!consumer) { throw sirius::invalid_input_exception("local exchange: null consumer"); }
  auto acq = _core->acquire_or_throw(handle, key.execution);

  if (consumer->registering.test_and_set())
    throw sirius::invalid_input_exception("local exchange: concurrent adapter registration");
  absl::Cleanup reset = [&] { consumer->registering.clear(); };
  if (auto prior = consumer->terminal.load(); prior && prior != acq.attempt()->terminal)
    throw sirius::invalid_input_exception("local exchange: adapter belongs to another generation");
  // Publish only a committed registration. Host callbacks, allocation and
  // sender validation may still fail before replay.
  auto publish = [&] {
    consumer->terminal.store(acq.attempt()->terminal);
    std::move(reset).Invoke();
  };
  consumer_binding binding;
  binding._key          = key;
  auto terminal_binding = [&](std::exception_ptr error) -> consumer_binding {
    if (!error) {
      if (_core->directory.host_calls.closed())
        std::rethrow_exception(_core->directory.shutdown_error);
      throw sirius::invalid_input_exception("local exchange: attempt has already ended");
    }
    publish();
    return std::move(binding);
  };

  // A terminal attachment needs neither a receiver node nor a deadline lookup.
  if (acq.attempt()->stopped()) return terminal_binding(acq.attempt()->failure());
  receiver_list receiver;
  receiver.emplace_back();

  // Sample after the host lookup, but before publishing an inbox: both callbacks may throw.
  auto const now = _core->maintenance.try_current_time(acq.attempt().get());
  if (!now) { std::rethrow_exception(_core->directory.shutdown_error); }

  auto lookup = _core->get_or_create_inbox(acq.attempt(), key, std::nullopt);
  if (lookup.failure) {
    if (!lookup.failure->committed) { return terminal_binding(lookup.failure->error); }
    std::rethrow_exception(lookup.failure->error);
  }
  if (!lookup.inbox) return terminal_binding(acq.attempt()->failure());

  auto& inbox       = lookup.inbox;
  bool should_drain = false;
  {
    // Internal failures serialize with registration. Cancellation closes the
    // delivery gate independently, even while these locks are held.
    std::unique_lock<std::mutex> alock{acq.attempt()->mutex};
    std::unique_lock<std::mutex> ilock{inbox->mutex};
    if (!acq.attempt()->stopped() &&
        detail::runtime_maintenance::expire_locked(*acq.attempt(), *inbox, *now)) {
      ilock.unlock();
      alock.unlock();
      return terminal_binding(
        _core->maintenance.propagate_failure(acq.attempt(), key.edge, std::nullopt, key.receiver));
    }
    // Cancellation may also have beaten the timeout CAS.
    if (acq.attempt()->stopped()) {
      ilock.unlock();
      alock.unlock();
      return terminal_binding(acq.attempt()->failure());
    }
    if (inbox->state == phase::attached) {
      throw sirius::invalid_input_exception(
        "local exchange: inbox for edge {} receiver {} already has an attached consumer",
        key.edge,
        key.receiver);
    }
    if (inbox->state == phase::detached) {
      throw sirius::invalid_input_exception(
        "local exchange: inbox for edge {} receiver {} was already detached",
        key.edge,
        key.receiver);
    }
    if (auto reg_err = inbox->register_senders(
          _core->accounts(*inbox, *acq.attempt()), _core->opts.limits, expected_senders)) {
      ilock.unlock();
      alock.unlock();
      auto const committed = _core->fail_attempt(
        acq.attempt(), reg_err->error, key.edge, reg_err->offending_sender, key.receiver);
      if (!committed.committed) { return terminal_binding(committed.error); }
      std::rethrow_exception(committed.error);
    }

    publish();
    receiver.front().consumer = std::move(consumer);
    inbox->receiver.swap(receiver);
    inbox->state = phase::attached;
    _core->maintenance.disarm(*inbox);

    should_drain = inbox->claim_drain();
  }

  binding._owner   = _core;
  binding._attempt = acq.attempt();
  binding._inbox   = inbox;

  if (should_drain) {
    _core->drain_inbox_claimed(acq.attempt(), inbox, /*rethrow_callback_exception=*/true);
  }
  return binding;
}

ingress_result local_exchange_runtime::try_accept_batch(attempt_handle const& handle,
                                                        stream_key key,
                                                        std::uint64_t sequence,
                                                        prepared_local_batch& prepared,
                                                        capacity_waiter* waiter)
{
  if (!prepared.batch) throw sirius::invalid_input_exception("GPU handoff: null batch");
  return _core->direct(handle, key, sequence, waiter, [&]() -> prepared_local_batch& {
    gpu_handoff::inspect_owned_batch(prepared);
    return prepared;
  });
}

ingress_result local_exchange_runtime::accept_batch(attempt_handle const& handle,
                                                    stream_key key,
                                                    std::uint64_t sequence,
                                                    prepared_local_batch&& prepared)
{
  gpu_handoff::source_handoff_guard guard{prepared.batch};
  auto result = _core->direct(handle, key, sequence, nullptr, [&] {
    return gpu_handoff::validated_local_batch::validate(std::move(prepared)).take();
  });
  guard.release();
  if (result == ingress_result::would_block) gpu_handoff::fence_refused_handoff(prepared.batch);
  return result;
}

ingress_result local_exchange_runtime::accept_batch(attempt_handle const& handle,
                                                    stream_key key,
                                                    std::uint64_t sequence,
                                                    gpu_handoff::validated_local_batch&& prepared)
{
  return _core->direct(handle, key, sequence, nullptr, [&] { return std::move(prepared).take(); });
}

ingress_result local_exchange_runtime::accept_end(attempt_handle const& handle, stream_key key)
{
  return _core->end(handle, key).result;
}

attempt_registration local_exchange_runtime::register_attempt(execution_id execution)
{
  return _core->directory.register_attempt(execution);
}

void local_exchange_runtime::forget(execution_id execution) { _core->forget(execution); }

bool local_exchange_runtime::forget_if_current(attempt_handle const& handle)
{
  return _core->forget(handle.execution(), &handle.generation);
}

bool local_exchange_runtime::forget_if_current(exchange_error_report const& report)
{
  return _core->forget(report.execution, &report.generation);
}

void local_exchange_runtime::expire(time_point now) { _core->maintenance.expire(now); }

void local_exchange_runtime::expire()
{
  auto const now = _core->maintenance.try_current_time();
  if (!now.has_value()) { return; }
  _core->maintenance.expire(*now);
}

bool local_exchange_runtime::wait_drained(std::chrono::milliseconds timeout)
{
  return _core->directory.wait_drained(timeout);
}

void local_exchange_runtime::shutdown()
{
  std::call_once(_shutdown, [&] {
    _core->maintenance.shutdown();
    _background.reset();
  });
}

std::exception_ptr local_exchange_runtime::failure(execution_id execution) const
{
  return _core->directory.failure(execution);
}
runtime_stats local_exchange_runtime::stats() const { return _core->directory.stats(); }
}  // namespace sirius::exchange
