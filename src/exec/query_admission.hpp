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

#pragma once
#include "query_id.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <compare>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <stop_token>
#include <utility>

namespace sirius::exec {

/// One monitor coordinates bounded execution, planning, writers and exclusive maintenance.
/// Tokens are transferable: no mutex remains locked across user work or across threads.
class query_admission {
  struct state;

 public:
  enum class access { query, planning, writer, maintenance };
  struct counts {
    std::size_t queued_queries{}, active_queries{}, planners{}, writers{}, maintenance_waiters{};
    bool maintenance_active{}, closing{};
    std::uint64_t completed_queries{};
    std::chrono::steady_clock::time_point last_queued{}, last_admitted{}, last_completed{};
  };

  /// Opaque host identity. The runtime never infers membership from a connection or a thread.
  struct attempt_key {
    std::uint64_t query_hi{}, query_lo{}, attempt{};
    auto operator<=>(attempt_key const&) const = default;
  };
  using clock = std::chrono::steady_clock;
  enum class shared_stop { none, cancelled, deadline };

  /// Optional live upper bound, created before entering the FIFO. A weak monitor
  /// reference lets a control outlive its runtime without retaining any permit.
  class shared_deadline {
   public:
    [[nodiscard]] clock::time_point get() const noexcept { return end_.load(); }
    bool tighten(clock::time_point end) noexcept;

   private:
    friend class query_admission;
    shared_deadline(std::shared_ptr<state> const& monitor, clock::time_point end)
      : monitor_(monitor), end_(end)
    {
    }
    std::weak_ptr<state> monitor_;
    std::atomic<clock::time_point> end_;
  };

  [[nodiscard]] std::shared_ptr<shared_deadline> make_shared_deadline(clock::time_point end) const
  {
    return std::shared_ptr<shared_deadline>(new shared_deadline(_state, end));
  }

  /// The host supplies the stop token and optional steady-clock deadline.
  /// The runtime enforces these signals without deciding membership or timeout policy.
  struct shared_request {
    attempt_key key;
    std::stop_token stop{};
    clock::time_point deadline = clock::time_point::max();
    std::shared_ptr<const shared_deadline> bound{};
    [[nodiscard]] clock::time_point until() const noexcept
    {
      return bound ? std::min(deadline, bound->get()) : deadline;
    }
  };
  struct shared_cancelled : std::runtime_error {
    explicit shared_cancelled(shared_stop why)
      : std::runtime_error("shared query cancelled or timed out"), reason(why)
    {
    }
    shared_stop const reason;
  };

 private:
  // One charged slot and its outstanding users. The host owns the fragment roster.
  struct shared_admission_state {
    explicit shared_admission_state(shared_request options) : request(std::move(options)) {}
    shared_request const request;
    // Set once under the admission mutex before publication. Child permits keep
    // this ticket for scheduling even when no other window is still open.
    std::uint64_t admission_ticket{};
    mutable std::atomic<shared_stop> stopped{shared_stop::none};
    // All remaining fields are protected by the admission mutex.
    enum class phase { open, sealed, released } status{phase::open};
    std::size_t users{};

    // Sealing must not turn a deadline rejection into a cancellation, or
    // relabel an earlier withdrawal when a worker finally observes it.
    shared_stop reason(bool cancel = false) const noexcept
    {
      auto prior = stopped.load();
      if (prior != shared_stop::none) return prior;
      auto end = request.until();
      auto why = shared_stop::cancelled;
      if (end != clock::time_point::max() && clock::now() >= end)
        why = shared_stop::deadline;
      else if (!cancel && !request.stop.stop_requested())
        return shared_stop::none;
      return stopped.compare_exchange_strong(prior, why) ? why : prior;
    }

    bool interrupted() const noexcept { return reason() != shared_stop::none; }

    // The FIFO thread may not run between withdrawal and expiry. Stamp the
    // decision on the withdrawing thread too. Never enter the monitor here.
    // Destroy the callback before the request and its atomic stop reason.
    struct record_stop {
      shared_admission_state& attempt;
      void operator()() const noexcept { attempt.reason(true); }
    };
    std::stop_callback<record_stop> withdrawal{request.stop, record_stop{*this}};
  };
  struct waiter {
    access kind;
    std::uint64_t ticket;
    bool writer_continuation;
    // The acquiring thread owns this immutable key until it removes its waiter.
    const attempt_key* shared_key;
  };
  struct state {
    std::mutex mutex;
    std::condition_variable changed;
    std::list<waiter> waiting;
    counts current;
    std::size_t limit{1};
    std::uint64_t next_ticket{1};
    std::uint64_t maintenance_epoch{};
    // Only admitted attempts need a deadline scan. Queued requests poll their own stop.
    std::map<attempt_key, std::shared_ptr<shared_admission_state>> active_attempts;
    // Allocated only when a planner actually needs a wake. Keep the same signal
    // across consecutive maintenance owners until planning becomes eligible.
    std::stop_source planning_resumed{std::nostopstate};

    // Take under mutex, signal after unlocking. A listener may reenter admission.
    std::stop_source take_planning_wake() noexcept
    {
      if (!current.closing && (current.maintenance_active || current.maintenance_waiters))
        return std::stop_source(std::nostopstate);
      return std::move(planning_resumed);
    }

    void return_query() noexcept
    {
      --current.active_queries;
      ++current.completed_queries;
      current.last_completed = std::chrono::steady_clock::now();
    }

    // Only called with mutex held. Window and planning permits protect resources
    // through retirement. A copied credential cannot hold up maintenance.
    void seal(shared_admission_state& attempt, bool cancel) noexcept
    {
      if (attempt.status == shared_admission_state::phase::released) return;
      if (cancel) attempt.reason(true);
      attempt.status = shared_admission_state::phase::sealed;
      if (attempt.users) return;
      return_query();
      attempt.status = shared_admission_state::phase::released;
      active_attempts.erase(attempt.request.key);
      changed.notify_all();
    }

    // Reuse the admission poll for deadlines and external stop requests, including
    // gaps with no running windows. No timer or caller callback under the mutex.
    void expire_attempts() noexcept
    {
      for (auto it = active_attempts.begin(); it != active_attempts.end();) {
        auto& attempt = *(it++)->second;
        if (current.closing || attempt.interrupted()) seal(attempt, true);
      }
    }
  };

 public:
  class permit {
   public:
    permit() = default;
    permit(permit&& other) noexcept
      : _state(std::move(other._state)),
        _kind(other._kind),
        _ticket(other._ticket),
        _attempt(std::move(other._attempt))
    {
    }
    permit& operator=(permit&& other) noexcept
    {
      if (this != &other) {
        reset();
        _state   = std::move(other._state);
        _kind    = other._kind;
        _ticket  = other._ticket;
        _attempt = std::move(other._attempt);
      }
      return *this;
    }
    permit(const permit&)            = delete;
    permit& operator=(const permit&) = delete;
    ~permit() { reset(); }
    explicit operator bool() const noexcept { return bool(_state); }
    std::uint64_t ticket() const noexcept { return _ticket; }

    /// Logical FIFO position. Both ticket allocation paths enforce max_query_id.
    [[nodiscard]] std::uint32_t admission_order() const noexcept
    {
      return static_cast<std::uint32_t>(_attempt ? _attempt->admission_ticket : _ticket);
    }

    void reset() noexcept
    {
      auto attempt = std::move(_attempt);
      auto s       = std::move(_state);
      if (!s) return;
      std::stop_source wake(std::nostopstate);
      {
        std::lock_guard lock(s->mutex);
        if (_kind == access::planning) --s->current.planners;
        if (attempt) {
          --attempt->users;
          bool const cancel = attempt->interrupted();
          if (attempt->status == shared_admission_state::phase::sealed || cancel)
            s->seal(*attempt, cancel);
        } else if (_kind == access::query)
          s->return_query();
        else if (_kind == access::maintenance) {
          s->current.maintenance_active = false;
          wake                          = s->take_planning_wake();
        } else if (_kind == access::writer)
          --s->current.writers;
      }
      s->changed.notify_all();
      wake.request_stop();
    }

   private:
    friend class query_admission;
    permit(std::shared_ptr<state> s, access kind, std::uint64_t ticket) noexcept
      : _state(std::move(s)), _kind(kind), _ticket(ticket)
    {
    }
    std::shared_ptr<state> _state;
    access _kind{access::query};
    std::uint64_t _ticket{};
    std::shared_ptr<shared_admission_state> _attempt;
  };

  class shared_owner;
  /// A credential for one attempt. Copies may outlive the attempt, but cannot
  /// reopen it or keep a slot occupied. An active window polls interrupted().
  class shared_handle {
   public:
    // Attach a poll-only withdrawal signal to one copy of the credential.
    // The attempt and other copies keep their own lifetime and stop reason.
    [[nodiscard]] shared_handle for_member(std::stop_token stop) const
    {
      if (_member.stop_possible()) throw std::logic_error("shared member already bound");
      auto copy    = *this;
      copy._member = std::move(stop);
      return copy;
    }

    [[nodiscard]] shared_stop stop_reason() const noexcept
    {
      auto reason = _attempt ? _attempt->reason() : shared_stop::cancelled;
      return _member.stop_requested() ? shared_stop::cancelled : reason;
    }
    [[nodiscard]] bool interrupted() const noexcept { return stop_reason() != shared_stop::none; }

   private:
    friend class query_admission;
    friend class shared_owner;
    explicit shared_handle(std::shared_ptr<shared_admission_state> attempt)
      : _attempt(std::move(attempt))
    {
    }
    std::shared_ptr<shared_admission_state> _attempt;
    std::stop_token _member;
  };

  /// One move-only owner per logical attempt. finish() seals it for new entries.
  /// cancel() and abandoning an unsealed owner also interrupt running windows.
  /// bind(), finish() and cancel() may race each other, but not move or destruction.
  class shared_owner {
   public:
    shared_owner(shared_owner const&)            = delete;
    shared_owner& operator=(shared_owner const&) = delete;
    shared_owner(shared_owner&&) noexcept        = default;
    shared_owner& operator=(shared_owner&& other) noexcept
    {
      if (this != &other) {
        abandon();
        _state   = std::move(other._state);
        _attempt = std::move(other._attempt);
      }
      return *this;
    }
    ~shared_owner() { abandon(); }

    [[nodiscard]] shared_handle bind(attempt_key expected) const
    {
      if (!_attempt || _attempt->request.key != expected)
        throw std::logic_error("shared query attempt mismatch");
      std::lock_guard lock(_state->mutex);
      if (_attempt->interrupted()) {
        _state->seal(*_attempt, true);
        throw shared_cancelled(_attempt->reason());
      }
      if (_attempt->status != shared_admission_state::phase::open)
        throw std::logic_error("shared query is sealed");
      return shared_handle(_attempt);
    }

    void finish() const noexcept { close(false); }
    void cancel() const noexcept { close(true); }

   private:
    friend class query_admission;
    shared_owner(std::shared_ptr<state> s, std::shared_ptr<shared_admission_state> attempt) noexcept
      : _state(std::move(s)), _attempt(std::move(attempt))
    {
    }

    void close(bool cancel) const noexcept
    {
      if (!_attempt) return;
      std::lock_guard lock(_state->mutex);
      _state->seal(*_attempt, cancel);
    }
    void abandon() noexcept
    {
      if (!_attempt) return;
      std::lock_guard lock(_state->mutex);
      if (_attempt->status == shared_admission_state::phase::open) _state->seal(*_attempt, true);
    }
    std::shared_ptr<state> _state;
    std::shared_ptr<shared_admission_state> _attempt;
  };

  template <class CheckCancel>
  [[nodiscard]] shared_owner acquire_shared(shared_request options, CheckCancel check_cancel)
  {
    auto s = _state;
    if (options.bound && options.bound->monitor_.lock() != s)
      throw std::logic_error("foreign shared deadline");
    auto attempt = std::make_shared<shared_admission_state>(std::move(options));
    auto check   = [&] {
      check_cancel();
      if (attempt->interrupted()) throw shared_cancelled(attempt->reason());
    };
    acquire_ticket(s, access::query, check, nullptr, attempt);
    return shared_owner(std::move(s), std::move(attempt));
  }

  /// Only continuations of a live owner may pass pending maintenance. A key
  /// alone never authorizes entry, even if the host recycles an old identity.
  template <class CheckCancel>
  [[nodiscard]] permit continue_shared(shared_handle handle,
                                       access kind,
                                       CheckCancel check_cancel,
                                       std::stop_token member = {})
  {
    auto s = _state;
    if (!handle._attempt || (kind != access::query && kind != access::planning))
      throw std::logic_error("invalid shared query continuation");
    check_cancel();
    std::lock_guard lock(s->mutex);
    if (s->current.closing) throw std::runtime_error("Sirius admission is closed");
    auto& attempt = *handle._attempt;
    auto it       = s->active_attempts.find(attempt.request.key);
    // The outside check may have run before withdrawal. Recheck only native
    // signals under the monitor, including when expiry removed the idle owner.
    // A member stop cannot seal an otherwise live attempt.
    auto reason = handle.stop_reason();
    if (member.stop_requested()) reason = shared_stop::cancelled;
    if (it == s->active_attempts.end() || it->second != handle._attempt) {
      if (reason != shared_stop::none) throw shared_cancelled(reason);
      throw std::logic_error("foreign or stale shared query admission");
    }
    if (reason != shared_stop::none) {
      if (attempt.interrupted()) s->seal(attempt, true);
      throw shared_cancelled(reason);
    }
    if (attempt.status != shared_admission_state::phase::open)
      throw std::logic_error("shared query is sealed");
    if (s->next_ticket > max_query_id)
      throw std::overflow_error("Sirius admission ID exhausted; restart the runtime");
    permit child(s, kind, s->next_ticket++);
    child._attempt = std::move(handle._attempt);
    ++attempt.users;
    if (kind == access::planning) ++s->current.planners;
    return child;
  }

  struct maintenance_pending {
    // Fired on eligibility or shutdown. A retry must still acquire a fresh permit.
    std::stop_token retry;
  };

  /// A pre-admission planner has no continuation rights. Never enqueue it behind
  /// maintenance that may itself be draining the concurrently granted owner.
  [[nodiscard]] permit try_planning()
  {
    auto s = _state;
    std::lock_guard lock(s->mutex);
    if (s->current.closing) throw std::runtime_error("Sirius admission is closed");
    if (s->current.maintenance_active || s->current.maintenance_waiters) {
      if (!s->planning_resumed.stop_possible()) s->planning_resumed = std::stop_source{};
      throw maintenance_pending{s->planning_resumed.get_token()};
    }
    if (s->next_ticket > max_query_id)
      throw std::overflow_error("Sirius admission ID exhausted; restart the runtime");
    ++s->current.planners;
    return permit(s, access::planning, s->next_ticket++);
  }

  void configure(std::size_t limit)
  {
    if (limit == 0) throw std::invalid_argument("query admission limit must be positive");
    std::lock_guard lock(_state->mutex);
    _state->expire_attempts();
    auto const& c = _state->current;
    if (c.active_queries || c.planners || c.writers || c.maintenance_active ||
        !_state->waiting.empty())
      throw std::logic_error("cannot reconfigure active query admission");
    _state->limit = limit;
  }

  /// check_cancel runs without the monitor mutex and throws the caller's cancellation/health
  /// error. Polling is bounded because
  /// DuckDB interruption does not currently offer a condition-variable notification hook.
  /// A held writer permit may authorize query/planning continuations ahead of pending
  /// maintenance: otherwise maintenance and the writer could each wait for the other.
  /// The caller must retain that permit throughout acquire(), without concurrently resetting it.
  template <class CheckCancel>
  permit acquire(access kind, CheckCancel check_cancel, const permit* writer = nullptr)
  {
    auto s            = _state;
    auto const ticket = acquire_ticket(s, kind, check_cancel, writer, {});
    return permit(std::move(s), kind, ticket);
  }

 private:
  template <class CheckCancel>
  static std::uint64_t acquire_ticket(const std::shared_ptr<state>& s,
                                      access kind,
                                      CheckCancel& check_cancel,
                                      const permit* writer,
                                      const std::shared_ptr<shared_admission_state>& shared)
  {
    check_cancel();
    std::unique_lock lock(s->mutex);
    if (writer && (writer->_state != s || writer->_kind != access::writer ||
                   (kind != access::query && kind != access::planning)))
      throw std::logic_error("invalid writer continuation permit");
    if (s->current.closing) throw std::runtime_error("Sirius admission is closed");
    if (s->next_ticket > max_query_id)
      throw std::overflow_error("Sirius admission ID exhausted; restart the runtime");
    // Reserve a queued identity in the same critical section as its FIFO position.
    // Otherwise a duplicate can wait behind the very attempt it is meant to join.
    auto const* key = shared ? &shared->request.key : nullptr;
    if (key) {
      s->expire_attempts();
      if (s->active_attempts.contains(*key) ||
          std::any_of(s->waiting.begin(), s->waiting.end(), [&](const waiter& w) {
            return w.shared_key && *w.shared_key == *key;
          }))
        throw std::logic_error("duplicate shared query attempt");
    }
    auto it =
      s->waiting.insert(s->waiting.end(), waiter{kind, s->next_ticket++, writer != nullptr, key});
    if (kind == access::query) {
      ++s->current.queued_queries;
      s->current.last_queued = std::chrono::steady_clock::now();
    }
    // Only transitions between zero and nonzero waiters change admission priority.
    if (kind == access::maintenance && ++s->current.maintenance_waiters == 1)
      ++s->maintenance_epoch;
    auto remove = [&] {
      if (kind == access::query) --s->current.queued_queries;
      if (kind == access::maintenance && --s->current.maintenance_waiters == 0)
        ++s->maintenance_epoch;
      s->waiting.erase(it);
    };
    try {
      bool checked_when_ready = false;
      for (;;) {
        if (s->current.closing) throw std::runtime_error("Sirius admission is closed");
        s->expire_attempts();
        auto const& c = s->current;
        bool ready    = !c.maintenance_active;
        if (kind == access::maintenance) {
          ready = ready && !c.active_queries && !c.planners && !c.writers &&
                  std::none_of(s->waiting.begin(), it, [](auto const& w) {
                    return w.kind == access::maintenance;
                  });
        } else {
          ready = ready && (!c.maintenance_waiters || it->writer_continuation);
          if (kind == access::query) {
            ready = ready && c.active_queries < s->limit &&
                    std::none_of(
                      s->waiting.begin(),
                      it,
                      [&](auto const& w) {
                        // Ordinary queries blocked by maintenance cannot prevent an existing
                        // writer from finishing. FIFO still applies among eligible queries.
                        return w.kind == access::query &&
                               (!c.maintenance_waiters || w.writer_continuation);
                      });
          }
        }
        // Maintenance can revoke and restore eligibility while unlocked, even if it
        // only lets a writer continuation pass and then cancels without running.
        if (ready && checked_when_ready) break;
        if (!ready) {
          auto wake = clock::now() + std::chrono::milliseconds(20);
          if (shared) wake = std::min(wake, shared->request.until());
          s->changed.wait_until(lock, wake);
        }
        auto const epoch = s->maintenance_epoch;
        lock.unlock();
        check_cancel();
        lock.lock();
        checked_when_ready = ready && epoch == s->maintenance_epoch;
      }
      const auto ticket = it->ticket;
      // Allocate under the monitor, then make the last clock check before
      // charging. No other caller can see the provisional entry.
      if (shared) {
        shared->admission_ticket = ticket;
        auto [entry, inserted]   = s->active_attempts.emplace(*key, shared);
        if (!inserted) throw std::logic_error("duplicate shared query attempt");
        if (shared->interrupted()) {
          s->active_attempts.erase(entry);
          throw shared_cancelled(shared->reason());
        }
      }
      remove();
      if (kind == access::query) {
        ++s->current.active_queries;
        s->current.last_admitted = std::chrono::steady_clock::now();
      } else if (kind == access::planning)
        ++s->current.planners;
      else if (kind == access::writer)
        ++s->current.writers;
      else
        s->current.maintenance_active = true;
      lock.unlock();
      s->changed.notify_all();
      return ticket;
    } catch (...) {
      if (!lock.owns_lock()) lock.lock();
      remove();
      auto wake = s->take_planning_wake();
      lock.unlock();
      s->changed.notify_all();
      wake.request_stop();
      throw;
    }
  }

 public:
  counts snapshot() const
  {
    std::lock_guard lock(_state->mutex);
    _state->expire_attempts();
    return _state->current;
  }
  void close() noexcept
  {
    std::stop_source wake(std::nostopstate);
    {
      std::lock_guard lock(_state->mutex);
      _state->current.closing = true;
      _state->expire_attempts();
      wake = _state->take_planning_wake();
    }
    _state->changed.notify_all();
    wake.request_stop();
  }
  void wait_until_idle()
  {
    std::unique_lock lock(_state->mutex);
    for (;;) {
      _state->expire_attempts();
      auto const& c = _state->current;
      if (!c.active_queries && !c.planners && !c.writers && !c.maintenance_active &&
          _state->waiting.empty())
        return;
      if (_state->active_attempts.empty())
        _state->changed.wait(lock);
      else
        _state->changed.wait_for(lock, std::chrono::milliseconds(20));
    }
  }

 private:
  std::shared_ptr<state> _state = std::make_shared<state>();
};

inline bool query_admission::shared_deadline::tighten(clock::time_point end) noexcept
{
  auto monitor = monitor_.lock();
  if (!monitor) return false;
  std::lock_guard lock(monitor->mutex);
  auto current = get();
  if (end >= current || clock::now() >= current) return false;
  end_.store(end);
  // Serialize with the FIFO charge and continuations. Release an expired
  // idle owner now, but keep every live guard charged through retirement.
  if (clock::now() >= end) monitor->expire_attempts();
  monitor->changed.notify_all();
  return true;
}
}  // namespace sirius::exec
