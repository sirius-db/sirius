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

#include "exchange/attempt_signal.hpp"
#include "exchange/local_exchange_types.hpp"
#include "exchange/retirement_capacity.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <list>
#include <map>
#include <mutex>
#include <set>

namespace sirius::exchange {
class local_inbound;
}
namespace sirius::exchange::detail {
struct bounded_inbox;
struct runtime_maintenance;
struct terminal_job;
// The low bit seals admission. All other bits count active guards. Closing
// and entering race on one word, so a weak reference can never reopen a drain.
class admission_gate {
 public:
  bool enter() noexcept
  {
    auto v = state.load();
    while (!(v & closed_bit)) {
      if (state.compare_exchange_weak(v, v + unit)) return true;
    }
    return false;
  }
  // Only work derived from a live guard (e.g. a GPU retirement) may extend it.
  void retain() noexcept
  {
    [[maybe_unused]] auto before = state.fetch_add(unit);
    assert(before >= unit);
  }
  bool leave() noexcept { return state.fetch_sub(unit) == closed_bit + unit; }
  bool closed() const noexcept { return state.load() & closed_bit; }
  void close() noexcept { state.fetch_or(closed_bit); }
  void wait() const noexcept
  {
    for (auto v = state.load(); v != closed_bit; v = state.load())
      state.wait(v);
  }
  void notify() noexcept { state.notify_all(); }

 private:
  static constexpr std::size_t closed_bit = 1, unit = 2;
  std::atomic<std::size_t> state{};
};

// Lock order is directory -> attempt -> inbox -> accounting. No host or consumer
// callback runs under these locks. A generation can drain while its ID is reused.
struct attempt_directory : std::enable_shared_from_this<attempt_directory> {
  explicit attempt_directory(
    host_callbacks callbacks                          = {},
    std::shared_ptr<cancellation_queue> cancellations = std::make_shared<cancellation_queue>());
  // The directory is also usable without a scheduler. The weak link routes
  // cancellation without making a ticket or stale handle own the runtime.
  std::weak_ptr<runtime_maintenance> maintenance;
  std::shared_ptr<retirement_capacity> capacity;
  std::function<void(std::list<terminal_job>&)> dispose_error;
  void reclaim(std::shared_ptr<attempt_state> const& attempt) noexcept;

  enum class acquire_kind { delivery, op, callback };

  struct attempt_guard {
   private:
    friend struct attempt_directory;
    std::shared_ptr<attempt_directory> _owner;
    std::shared_ptr<attempt_state> _attempt;
    acquire_kind kind{acquire_kind::op};
    attempt_guard(std::shared_ptr<attempt_directory> o,
                  std::shared_ptr<attempt_state> a,
                  acquire_kind k) noexcept;

   public:
    std::exception_ptr shutdown_err;
    attempt_guard() noexcept = default;
    explicit attempt_guard(std::exception_ptr e) noexcept : shutdown_err(std::move(e)) {}
    // The guard must keep both owners until unpin, even when accessed as a temporary.
    auto const& attempt() const& noexcept { return _attempt; }
    auto attempt() && noexcept { return _attempt; }
    attempt_directory& owner() const noexcept { return *_owner; }
    attempt_guard(attempt_guard&&) noexcept = default;
    attempt_guard& operator=(attempt_guard&& other) noexcept;
    ~attempt_guard();
  };

  struct host_callback_guard {
    attempt_directory* owner{nullptr};

    host_callback_guard() noexcept = default;
    explicit host_callback_guard(attempt_directory* o) noexcept : owner(o) {}
    host_callback_guard(host_callback_guard const&)            = delete;
    host_callback_guard& operator=(host_callback_guard const&) = delete;
    explicit operator bool() const noexcept { return owner != nullptr; }

    ~host_callback_guard()
    {
      if (owner && owner->host_calls.leave()) owner->host_calls.notify();
    }
  };

  [[nodiscard]] attempt_registration register_attempt(execution_id id);
  [[nodiscard]] host_callback_guard try_enter_host_callback() noexcept
  {
    return host_callback_guard{host_calls.enter() ? this : nullptr};
  }
  [[nodiscard]] attempt_guard acquire(attempt_handle const& handle,
                                      execution_id id,
                                      acquire_kind kind = acquire_kind::op,
                                      bool failing      = false);
  [[nodiscard]] attempt_guard pin_attempt(std::shared_ptr<attempt_state> const& slot,
                                          acquire_kind kind = acquire_kind::op) noexcept;
  [[nodiscard]] attempt_guard retain(std::shared_ptr<attempt_state> const& slot,
                                     acquire_kind kind = acquire_kind::op) noexcept;
  // No ID selects the next active generation during shutdown.
  [[nodiscard]] attempt_guard begin_draining(
    std::optional<execution_id> id, std::weak_ptr<attempt_state> const* expected = nullptr);
  void wait_for_shutdown()
  {
    std::unique_lock lock{mutex};
    drain_cv.wait(lock, [this] { return !draining_attempts; });
    lock.unlock();
    host_calls.wait();
  }

  bool wait_drained(std::chrono::milliseconds timeout);
  runtime_stats stats() const;
  std::exception_ptr failure(execution_id execution) const;

  host_callbacks host;
  mutable std::mutex mutex;
  std::condition_variable drain_cv;
  admission_gate host_calls;
  std::exception_ptr shutdown_error;
  std::exception_ptr const cancellation_error;
  std::shared_ptr<cancellation_queue> const cancellations;
  std::map<execution_id, std::shared_ptr<attempt_state>> active_attempts;
  mutable std::mutex accounting_mutex;
  budget_usage runtime_usage;
  std::size_t opened_local_channels{0};

 private:
  void unpin_attempt(std::shared_ptr<attempt_state> const& attempt, acquire_kind kind) noexcept;
  static constexpr std::size_t kForgetEpochStripes = 64;

  [[nodiscard]] static std::size_t forget_epoch_stripe(execution_id const& id) noexcept
  {
    return static_cast<std::size_t>((id.hi ^ id.lo) & (kForgetEpochStripes - 1));
  }
  // Operation pins and the deferred diagnostic own the generation through drain.
  // No lookup by ID is needed once routing is closed.
  std::size_t draining_attempts{};
  std::array<std::uint64_t, kForgetEpochStripes> forget_epochs{};
  std::atomic<std::size_t> runtime_in_flight_deliveries{0};
  std::atomic<std::size_t> runtime_in_flight_callbacks{0};
};

// A drain borrows the preallocated registration by transferring its list node.
// Its final owner always submits it to the disposal lane outside the inbox lock.
struct receiver_entry {
  attempt_directory::attempt_guard pin;
  std::shared_ptr<local_inbound> consumer;
};
using receiver_list = std::list<receiver_entry>;

struct terminal_job {
  std::shared_ptr<attempt_directory> finalizer;
  std::shared_ptr<attempt_state> reclaim;
};

// A queued report is revocable. Only the worker that wins a live callback
// pin may promote the cause, so a stalled report cannot pin unrelated inboxes.
struct report_task {
  std::weak_ptr<attempt_directory> owner;
  exchange_error_report report;
};

struct attempt_state {
  attempt_state(execution_id id, attempt_directory& directory)
    : id(id),
      home(directory.weak_from_this()),
      terminal(std::make_shared<terminal_record>()),
      gate(std::make_shared<cancellation_word>())
  {
    terminal->word      = gate;
    gate->capacity      = directory.capacity;
    gate->queue         = directory.cancellations;
    gate->ticket        = std::make_unique<cancellation_ticket>();
    gate->ticket->owner = directory.weak_from_this();
    gate->cancellation  = directory.cancellation_error;
  }

  execution_id const id;
  std::weak_ptr<attempt_directory> const home;
  admission_gate pins;
  std::shared_ptr<terminal_record> terminal;
  // Generation checks on stale channels can outlive the last operation pin.
  std::shared_ptr<cancellation_word> const gate;
  generation_slot& slot{gate->slot};
  // Reserve the diagnostic node before publication. Cleanup must not allocate.
  std::list<terminal_job> job{1};

  std::list<report_task> notice{1};
  // Owned by the executor mutex. At most one node per generation on the
  // runnable ring. The remaining preallocated adapter nodes wait here.
  receiver_list pending_adapters;
  unsigned active_adapters{};
  bool adapter_queued{};

  attempt_observer observe() const noexcept { return attempt_observer{terminal}; }
  attempt_cancel_handle cancellation() const noexcept { return attempt_cancel_handle{gate}; }
  bool stopped() const noexcept
  {
    return gate->value.load(std::memory_order_acquire) & cancellation_word::terminal;
  }
  bool forgotten() const noexcept
  {
    return gate->value.load(std::memory_order_acquire) & cancellation_word::forgotten;
  }
  std::exception_ptr failure() const noexcept { return terminal->failure(); }

  // Internal failures serialize under mutex. Cancellation may win without taking it.
  bool commit_failure_locked(std::exception_ptr const& cause) noexcept
  {
    if (stopped()) return false;
    terminal->cause = cause;
    if (gate->publish(cancellation_word::failed)) return true;
    terminal->cause = {};  // caller retains cause through the commit
    return false;
  }
  void mark_forgotten() noexcept
  {
    auto& v = gate->value;
    v.fetch_or(cancellation_word::forgotten, std::memory_order_release);
    gate->wake_all(cancellation_word::forgotten);
  }
  std::mutex mutex;
  std::map<inbox_key, std::shared_ptr<bounded_inbox>> inboxes;
  std::set<stream_key> opened_local_channels;
  // Admissions serialize under mutex. Enqueue returns a slot under the
  // inbox lock without taking mutex in the opposite order.
  std::atomic<std::size_t> active_producers{};
  // Publish a successful lookup even if the expiry worker must skip a busy
  // attempt. Later host lookups, including concurrent ones, can only tighten it.
  using time_point = host_callbacks::time_point;
  void tighten_deadline(std::optional<time_point> deadline) noexcept
  {
    if (!deadline) return;
    auto prior = host_deadline.load(std::memory_order_relaxed);
    while (*deadline < prior &&
           !host_deadline.compare_exchange_weak(prior, *deadline, std::memory_order_relaxed)) {}
  }
  [[nodiscard]] time_point deadline() const noexcept
  {
    return host_deadline.load(std::memory_order_relaxed);
  }

  // Protected exclusively by attempt_directory::accounting_mutex (Level 4 leaf lock).
  budget_usage usage;

 private:
  static_assert(std::atomic<time_point>::is_always_lock_free);
  std::atomic<time_point> host_deadline{time_point::max()};
};

}  // namespace sirius::exchange::detail
