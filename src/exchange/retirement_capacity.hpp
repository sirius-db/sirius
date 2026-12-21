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

#include <bit>
#include <cassert>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace sirius::exchange {
/// A task owns one subscription for its retry loop. Snapshot before try,
/// then wait only on would_block. Dropping the last subscription yields an
/// unclaimed turn. Sibling tasks use separate waiters for the same attempt.
class capacity_waiter {
 public:
  explicit capacity_waiter(attempt_handle const& handle) noexcept : word(handle.word) {}
  explicit capacity_waiter(attempt_cancel_handle const& token) noexcept : word(token.word) {}
  capacity_waiter(capacity_waiter&&) noexcept = default;
  capacity_waiter& operator=(capacity_waiter&& other) noexcept
  {
    if (this == &other) return *this;
    word.swap(other.word);
    std::swap(epoch, other.epoch);
    capacity_waiter old{std::move(other)};
    return *this;
  }
  ~capacity_waiter();
  [[nodiscard]] std::uint64_t snapshot() const noexcept { return word->capacity_change.snapshot(); }
  void wait(std::uint64_t version) const noexcept { word->capacity_change.wait(version); }

 private:
  friend class detail::retirement_capacity;
  std::shared_ptr<detail::cancellation_word> word;
  std::uint64_t epoch{};
};

namespace detail {
class retirement_capacity {
 public:
  using clock = std::chrono::steady_clock;
  explicit retirement_capacity(unsigned slots,
                               std::chrono::milliseconds ttl = std::chrono::seconds{1})
    : lifetime(ttl)
  {
    if (!slots || slots > 64 || ttl.count() <= 0 || ttl > std::chrono::hours{24})
      throw std::invalid_argument("expected 1-64 retirement slots and a claim time in (0, 24h]");
    free = ~std::uint64_t{0} >> (64 - slots);
  }

  class permit {
   public:
    permit()                         = default;
    permit(permit const&)            = delete;
    permit& operator=(permit const&) = delete;
    permit(permit&& other) noexcept : pool(std::exchange(other.pool, nullptr)), slot(other.slot) {}
    ~permit()
    {
      if (pool) pool->release(*slot);
    }
    explicit operator bool() const noexcept { return pool != nullptr; }
    unsigned index() const noexcept
    {
      assert(pool);
      return slot->index;
    }

   private:
    friend class retirement_capacity;
    permit(retirement_capacity* p, generation_slot* s) noexcept : pool(p), slot(s) {}
    retirement_capacity* pool{};
    generation_slot* slot{};
  };

  // A probe never reserves a future turn. Once another generation queues,
  // incumbents must drain before rejoining. Attach, EOS and drain need no slot.
  [[nodiscard]] permit try_reserve(generation_slot& s, capacity_waiter* waiter = nullptr)
  {
    if (waiter &&
        (!waiter->word || waiter->word->capacity.get() != this || &waiter->word->slot != &s))
      throw std::invalid_argument("capacity waiter belongs to a different generation");
    std::lock_guard lock{mutex};
    if (stopped(s)) return {};
    if (s.granted && waiter && waiter->epoch == s.epoch) {
      grants[s.index] = nullptr;
      s.granted       = false;
      // The claimant is running. Only its siblings need to retry.
      --s.subscribers;
      finish_turn(s);
    } else if (!s.subscribers && !head && (s.users || free)) {
      if (!s.users) s.index = take_free();
    } else {
      if (waiter && waiter->epoch != s.epoch) {
        waiter->epoch = s.epoch;
        if (!s.subscribers++ && !s.users) enqueue(s);
        if (s.granted) s.gate->capacity_change.notify();
      }
      return {};
    }
    ++s.users;
    return {this, &s};
  }

  void withdraw(generation_slot& s) noexcept
  {
    std::lock_guard lock{mutex};
    if (s.subscribers) withdraw_locked(s);
  }

  // Called by maintenance even when inbox expiry is disabled. Never revoke
  // a live permit. Only the bounded grant table is inspected for deadlines.
  clock::time_point poll(clock::time_point now) noexcept
  {
    std::lock_guard lock{mutex};
    for (auto* s : grants) {
      if (s && (stopped(*s) || s->claim_by <= now)) {
        return_grant(*s);
        finish_turn(*s);
      }
    }
    dispatch(now);
    // Remember the alarm already promised by maintenance. A consumed
    // grant can leave an early alarm, which is safe and avoids a wake per turn.
    next_poll = head && free ? now : clock::time_point::max();
    for (auto* s : grants)
      if (s) next_poll = std::min(next_poll, s->claim_by);
    return next_poll;
  }

 private:
  friend class sirius::exchange::capacity_waiter;
  void unsubscribe(generation_slot& s, std::uint64_t epoch) noexcept
  {
    std::lock_guard lock{mutex};
    if (epoch == s.epoch && !--s.subscribers) withdraw_locked(s);
  }
  static bool stopped(generation_slot const& s) noexcept
  {
    return s.gate && (s.gate->value.load() & cancellation_word::terminal);
  }
  void enqueue(generation_slot& s) noexcept
  {
    s.prev                     = tail;
    (tail ? tail->next : head) = &s;
    tail                       = &s;
    s.waiting                  = true;
  }
  void unlink(generation_slot& s) noexcept
  {
    (s.prev ? s.prev->next : head) = s.next;
    (s.next ? s.next->prev : tail) = s.prev;
    s.prev = s.next = nullptr;
    s.waiting       = false;
  }
  static void finish_turn(generation_slot& s) noexcept
  {
    ++s.epoch;
    if (std::exchange(s.subscribers, 0)) s.gate->capacity_change.notify();
  }
  unsigned take_free() noexcept
  {
    auto index = std::countr_zero(free);
    free &= free - 1;
    return index;
  }
  void return_grant(generation_slot& s) noexcept
  {
    grants[s.index] = nullptr;
    s.granted       = false;
    free |= std::uint64_t{1} << s.index;
  }
  void withdraw_locked(generation_slot& s) noexcept
  {
    if (s.waiting) unlink(s);
    if (s.granted) return_grant(s);
    finish_turn(s);
    if (free && head) dispatch(clock::now());
  }
  void dispatch(clock::time_point now) noexcept
  {
    // Keep the releasing path bounded even behind a long cancelled prefix.
    for (unsigned i = 0; i < 8 && head && free; ++i) {
      auto& s = *head;
      unlink(s);
      if (stopped(s)) {
        finish_turn(s);
        continue;
      }
      s.index         = take_free();
      s.granted       = true;
      grants[s.index] = &s;
      s.claim_by      = now + lifetime;
      s.gate->capacity_change.notify();
      if (s.claim_by < next_poll) {
        next_poll = s.claim_by;
        s.gate->queue->wake();
      }
    }
    if (head && free) head->gate->queue->wake();
  }
  void release(generation_slot& s) noexcept
  {
    std::lock_guard lock{mutex};
    if (--s.users) return;
    free |= std::uint64_t{1} << s.index;
    if (s.subscribers) enqueue(s);
    if (head) dispatch(clock::now());
  }
  std::mutex mutex;
  generation_slot *head{}, *tail{};
  std::array<generation_slot*, 64> grants{};
  std::uint64_t free;
  std::chrono::milliseconds lifetime;
  clock::time_point next_poll{clock::time_point::max()};
};
}  // namespace detail

inline capacity_waiter::~capacity_waiter()
{
  if (word && epoch) word->capacity->unsubscribe(word->slot, epoch);
}
}  // namespace sirius::exchange
