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
#include "exchange/stream_key.hpp"

#include <cstdint>
#include <exception>
#include <memory>
#include <stdexcept>

namespace cucascade {
class data_batch;
}

namespace sirius::exchange {
namespace detail {
struct bounded_inbox;
struct attempt_state;
}  // namespace detail

/// A synchronous borrow from the charged inbox node, valid only during on_batch().
/// Schedule reads before committing. Neither the offer nor a borrowed owner may escape.
class batch_offer {
 public:
  batch_offer(batch_offer const&)            = delete;
  batch_offer& operator=(batch_offer const&) = delete;

  /// Valid until the first successful commit.
  [[nodiscard]] cucascade::data_batch const& borrow() const noexcept { return *_data; }

  /// Move the original owner into a reserved, empty downstream slot at most once.
  /// A closed gate or occupied destination leaves both sides unchanged. Serialize
  /// publication with downstream close. No throwing work should follow this call.
  [[nodiscard]] bool commit_to(std::shared_ptr<cucascade::data_batch>& destination) noexcept;

 private:
  friend class local_exchange_runtime;
  batch_offer(std::shared_ptr<cucascade::data_batch>& data,
              detail::attempt_state const& attempt,
              detail::bounded_inbox const& inbox) noexcept
    : _data(data), _attempt(attempt), _inbox(inbox)
  {
  }

  std::shared_ptr<cucascade::data_batch>& _data;
  detail::attempt_state const& _attempt;
  detail::bounded_inbox const& _inbox;
};

/// Selecting an EOS callback does not publish a successful end. Commit once
/// under the downstream queue lock, after preparing its entry, just as for a
/// batch. Discard the entry if cancellation or detach won. Never retain the offer.
class end_offer {
 public:
  end_offer(end_offer const&)            = delete;
  end_offer& operator=(end_offer const&) = delete;
  [[nodiscard]] bool commit() noexcept;

 private:
  friend class local_exchange_runtime;
  end_offer(detail::attempt_state const& attempt, detail::bounded_inbox const& inbox) noexcept
    : _attempt(attempt), _inbox(inbox)
  {
  }
  detail::attempt_state const& _attempt;
  detail::bounded_inbox const& _inbox;
  bool _committed{};
};

/// Dynamic delivery adapter. The downstream queue owns its own capacity, accepted
/// payloads, streams and allocator lifetime independently of the binding. Only its
/// processing or cleanup thread releases those payloads, even after wait_drained().
class local_inbound {
 public:
  virtual ~local_inbound()                                                         = default;
  virtual void on_batch(worker_t from, std::uint64_t sequence, batch_offer& offer) = 0;
  virtual void on_end(worker_t from, end_offer& offer)                             = 0;
  /// Bound before replay, including a late attachment to a failed attempt.
  /// Copy this read-only signal to downstream workers. No error callback runs
  /// on the publishing thread. One adapter belongs to one attempt generation.
  [[nodiscard]] attempt_observer signal() const
  {
    auto record = terminal.load();
    if (!record) throw std::logic_error("local exchange: adapter not attached");
    return attempt_observer{std::move(record), stripe};
  }

 private:
  friend class local_exchange_runtime;
  inline static std::atomic<unsigned> next_stripe{};
  unsigned const stripe =
    next_stripe.fetch_add(1, std::memory_order_relaxed) % detail::cancellation_word::stripes;
  std::atomic_flag registering{};
  std::atomic<std::shared_ptr<detail::terminal_record>> terminal;
};
}  // namespace sirius::exchange
