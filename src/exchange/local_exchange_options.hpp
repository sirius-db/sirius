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

#include "exchange/local_exchange_budget.hpp"

#include <cstdint>
#include <stdexcept>

namespace sirius::exchange {
class exchange_background;

/// Shared host service. Two flexible workers plus one maintenance thread
/// start eagerly. At most eight additional workers run during contention.
/// Reserve one independent GPU release per admitted generation (1 to 7).
/// With more than four slots, surplus disposal turns may temporarily borrow
/// unassigned slots above four. Pending grants and FIFO subscribers take precedence.
/// Idle adapters have no GPU charge. The host should share this across runtimes.
[[nodiscard]] std::shared_ptr<exchange_background> make_exchange_background(
  unsigned slots = 4, std::chrono::milliseconds claim_timeout = std::chrono::seconds{1});

/// send() and send_prepared() throw this only when their own reservation is refused.
/// Retry with the original owner and position when host capacity becomes available.
/// These calls wrap the same exception from a callback or a stored failure.
struct exchange_would_block : std::exception {
  char const* what() const noexcept override { return "local exchange: retirement capacity busy"; }
};

struct local_runtime_options {
  using time_point = std::chrono::steady_clock::time_point;
  using clock_fn   = std::function<time_point()>;

  /// Optional test-only hooks for deterministic race injection without sleeps.
  struct test_hooks {
    /// On the retirement worker after polling, immediately before final release.
    /// Must not throw. Enables deterministic races with the last external owner.
    std::function<void()> on_before_batch_release;
    /// Outside locks after refund and before waking the downstream observer.
    std::function<void()> on_before_ready;
    /// Invoked outside locks after selecting the inbox and before checking its terminal gate.
    std::function<void(inbox_key const&, worker_t, bool /*is_end*/)> on_before_inbox_publish;
    /// Invoked inside the inbox right before pushing a queued event, to test exception rollback.
    std::function<void(inbox_key const&, worker_t, bool /*is_end*/)> on_before_enqueue;
    /// After unlocking a committed batch, before this sender continues. Must not throw.
    std::function<void(inbox_key const&, std::uint64_t)> on_after_batch_enqueue;
  };

  local_exchange_limits limits;
  host_callbacks host;
  clock_fn now;
  /// Zero leaves expiry to the host. Only waiting inboxes are polled.
  std::chrono::milliseconds expiry_poll_interval{std::chrono::milliseconds{50}};
  test_hooks hooks;
  /// Supply the same service to all runtimes of a host. Standalone runtimes
  /// get a private service. The clock and deadline lookups must be non-blocking.
  std::shared_ptr<exchange_background> background;
  /// Bound unadopted outputs and production across all streams of one generation.
  /// Each callback produces at most one output under its pipeline reservation.
  std::size_t max_pending_producers_per_attempt{4};
};

}  // namespace sirius::exchange
