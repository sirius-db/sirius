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

#include "exchange/stream_key.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <semaphore>
#include <utility>

namespace sirius::exchange {
namespace detail {
struct attempt_state;
struct bounded_inbox;

struct attempt_directory;
struct cancellation_word;

// Preallocated before publication. A queued ticket owns no runtime, batch,
// adapter or user exception. An old ticket cannot address a replacement.
struct cancellation_ticket {
  std::weak_ptr<attempt_directory> owner;
  std::weak_ptr<attempt_state> generation;
  cancellation_ticket* next{};
  std::optional<inbox_key> cursor;
  // Only the maintenance worker follows these links, after pinning this
  // generation. Stopped attempts retain their inboxes until the last pin exits.
  bounded_inbox* first_retry{};
  bounded_inbox* last_retry{};
  bool scanned{false};
};

// Multiple producers, one maintenance worker. Only the winning publisher
// transfers its node. The queue can outlive the worker through stale handles.
class cancellation_queue {
 public:
  ~cancellation_queue();
  void submit(std::unique_ptr<cancellation_ticket>& ticket) noexcept;
  cancellation_ticket* take() noexcept;
  void close() noexcept;
  void wake() noexcept;
  void wait_until(std::chrono::steady_clock::time_point deadline) noexcept;

 private:
  static_assert(std::atomic<cancellation_ticket*>::is_always_lock_free);
  cancellation_ticket closed;
  std::atomic<cancellation_ticket*> head{};
  std::atomic<bool> signalled{false};
  std::binary_semaphore ready{0};
};

class retirement_capacity;
// One intrusive FIFO node per generation. A waiter keeps only this signal
// and the capacity ledger alive, never the directory, service or diagnostics.
struct generation_slot {
  cancellation_word* gate{};
  generation_slot *prev{}, *next{};
  std::uint64_t epoch{1};
  std::size_t users{}, subscribers{};
  unsigned index{};
  bool waiting{}, granted{};
  std::chrono::steady_clock::time_point claim_by{};
};

struct cancellation_word {
  std::shared_ptr<retirement_capacity> capacity;
  generation_slot slot{this};
  void notify_ready(unsigned stripe = 0) noexcept
  {
    changes[stripe].fetch_add(tick, std::memory_order_release);
    changes[stripe].notify_all();
  }

  using version = std::uint64_t;
  static_assert(std::atomic<version>::is_always_lock_free);
  static constexpr version cancelled = 1, failed = 2, forgotten = 4, tick = 8;
  static constexpr version terminal = cancelled | failed | forgotten;
  std::atomic<version> value{0};
  // Bound terminal fan-out independently of the number of inboxes. Ordinary
  // delivery only touches the adapter's stripe. Waiters use a single address
  // for both events, so a cancellation between snapshot and wait cannot be lost.
  static constexpr unsigned stripes = 8;
  std::array<std::atomic<version>, stripes> changes{};

  // Linux libstdc++ parks 64-bit atomics on shared proxy words. Give each
  // generation its own native wait address while retaining the full version
  // for the snapshot/try/wait protocol and terminal reasons.
  struct capacity_signal {
    static_assert(std::atomic<std::uint32_t>::is_always_lock_free);
    static constexpr std::uint32_t saturated = UINT32_MAX;
    std::atomic<version> state{};
    std::atomic<std::uint32_t> bell{};

    version snapshot() const noexcept { return state.load(std::memory_order_acquire); }

    void wait(version seen) const noexcept
    {
      if (seen & terminal) return;
      for (;;) {
        auto const expected = bell.load(std::memory_order_acquire);
        // Sample the bell first so a grant between the check and park wakes us.
        if (snapshot() != seen) return;
        if (expected == saturated) return state.wait(seen, std::memory_order_acquire);
        bell.wait(expected, std::memory_order_acquire);
      }
    }

    void notify() noexcept
    {
      state.fetch_add(tick, std::memory_order_release);
      // Never wrap the bell or overwrite a concurrent stop. The transition
      // wakes all native sleepers. Subsequent grants use the full version.
      auto old = bell.load(std::memory_order_relaxed);
      while (old != saturated &&
             !bell.compare_exchange_weak(
               old, old + 1, std::memory_order_release, std::memory_order_relaxed)) {}
      if (old == saturated)
        state.notify_all();
      else
        bell.notify_all();
    }

    void stop(version reason) noexcept
    {
      state.fetch_or(reason, std::memory_order_release);
      bell.store(saturated, std::memory_order_release);
      bell.notify_all();
      state.notify_all();
    }
  };
  capacity_signal capacity_change;
  std::shared_ptr<cancellation_queue> queue;
  std::unique_ptr<cancellation_ticket> ticket;
  std::exception_ptr cancellation;

  void wake_all(version reason) noexcept
  {
    capacity_change.stop(reason);
    for (auto& v : changes) {
      v.fetch_or(reason, std::memory_order_release);
      v.notify_all();
    }
  }

  bool publish(version reason) noexcept
  {
    version expected = 0;
    if (!value.compare_exchange_strong(expected, reason, std::memory_order_release)) return false;
    wake_all(reason);
    return true;
  }
};

struct terminal_record {
  std::shared_ptr<cancellation_word> word;
  // Only the failure committer writes this slot, before publishing failed.
  // Readers of a concurrent cancellation never inspect the slot.
  std::exception_ptr cause;
  std::exception_ptr failure() const noexcept
  {
    auto v = word->value.load(std::memory_order_acquire);
    if (v & cancellation_word::failed) return cause;
    if (v & cancellation_word::cancelled) return word->cancellation;
    return {};
  }
};
}  // namespace detail

/// Copy before scheduling downstream work. Take a snapshot BEFORE checking
/// the queue and terminal state, then wait on that snapshot if both were empty.
/// A change can concern a sibling inbox. Always recheck the predicate in a loop.
class attempt_observer {
 public:
  using version = detail::cancellation_word::version;
  [[nodiscard]] version snapshot() const noexcept
  {
    return record->word->changes[stripe].load(std::memory_order_acquire) |
           record->word->value.load(std::memory_order_acquire);
  }
  [[nodiscard]] bool stopped() const noexcept
  {
    return snapshot() & detail::cancellation_word::terminal;
  }
  [[nodiscard]] std::exception_ptr failure() const noexcept { return record->failure(); }
  void wait(version observed) const noexcept
  {
    if (!(observed & detail::cancellation_word::terminal))
      record->word->changes[stripe].wait(observed, std::memory_order_acquire);
  }

 private:
  friend struct detail::attempt_state;
  friend class local_inbound;
  explicit attempt_observer(std::shared_ptr<detail::terminal_record> r, unsigned index = 0)
    : record(std::move(r)), stripe(index)
  {
  }
  std::shared_ptr<detail::terminal_record> record;
  unsigned stripe;
};

/// Generation-bound cancellation authority. Preparation may allocate and consult
/// the host. Cancellation itself only publishes the fixed reason and wakes waiters.
class attempt_cancel_handle {
 public:
  bool request_cancel() const noexcept
  {
    if (!word->publish(detail::cancellation_word::cancelled)) return false;
    word->queue->submit(word->ticket);
    return true;
  }
  [[nodiscard]] std::exception_ptr cancellation_error() const noexcept
  {
    return word->cancellation;
  }

 private:
  friend struct detail::attempt_state;
  friend class capacity_waiter;
  explicit attempt_cancel_handle(std::shared_ptr<detail::cancellation_word> w) : word(std::move(w))
  {
  }
  std::shared_ptr<detail::cancellation_word> word;
};
/// Copyable data-plane authority for exactly one registered generation.
/// A stale handle keeps no operation, payload, diagnostic or worker alive.
class attempt_handle {
 public:
  // Build routes once at binding time, without looking up the generation.
  [[nodiscard]] execution_id execution() const noexcept { return _execution; }
  [[nodiscard]] stream_key stream(edge_id edge, worker_t sender, worker_t receiver) const noexcept
  {
    return {_execution, edge, sender, receiver};
  }
  [[nodiscard]] inbox_key inbox(edge_id edge, worker_t receiver) const noexcept
  {
    return {_execution, edge, receiver};
  }

 private:
  friend struct detail::attempt_directory;
  friend class local_exchange_runtime;
  friend class capacity_waiter;
  attempt_handle(execution_id id,
                 std::weak_ptr<detail::attempt_state> state,
                 std::shared_ptr<detail::cancellation_word> signal) noexcept
    : _execution(id), generation(std::move(state)), word(std::move(signal))
  {
  }
  execution_id _execution;
  std::weak_ptr<detail::attempt_state> generation;
  std::shared_ptr<detail::cancellation_word> word;
};

/// The host distributes the handle to senders and keeps cancellation authority.
struct attempt_registration {
  attempt_handle handle;
  attempt_cancel_handle cancel;
};
}  // namespace sirius::exchange
