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

#include "exchange/local_exchange_types.hpp"
#include "sirius/exception.hpp"

#include <cassert>
#include <cstddef>
#include <exception>
#include <format>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace sirius::exchange {
/// Hard limits applied identically at inbox, attempt, and runtime tiers.
///
/// Admission accounts for inboxes, payloads, EOS and sender metadata before queueing.
/// Defaults are unlimited until configured by the host.
struct budget_limits {
  std::size_t max_logical_bytes{std::numeric_limits<std::size_t>::max()};
  std::size_t max_resident_gpu_bytes{std::numeric_limits<std::size_t>::max()};
  std::size_t max_pending_events{std::numeric_limits<std::size_t>::max()};
  /// Covers queued, in-callback and retiring payloads, including zero-byte tables.
  /// Defaults to max_pending_events. A sender reserves a slot before publication.
  std::optional<std::size_t> max_retained_batches{};
  std::size_t max_inboxes{std::numeric_limits<std::size_t>::max()};
  /// Attempt and runtime limits independently bound the open-channel directory as well as
  /// admitted inbox senders. Per-inbox limits apply on first delivery or binding, not open.
  std::size_t max_sender_metadata{std::numeric_limits<std::size_t>::max()};
  std::size_t max_explicit_positions{std::numeric_limits<std::size_t>::max()};
};

/// Three-tier budget limits plus the unattached attach-wait timeout.
struct local_exchange_limits {
  budget_limits per_inbox;
  budget_limits per_attempt;
  budget_limits per_runtime;
  /// Bound from the first arrival (batch or EOS) on an unattached inbox until a consumer attaches.
  /// Subsequent arrivals never extend this deadline.
  std::chrono::nanoseconds attach_timeout{std::chrono::seconds{30}};
};

}  // namespace sirius::exchange
namespace sirius::exchange::detail {

[[nodiscard]] inline bool exceeds_limit(std::size_t current,
                                        std::size_t delta,
                                        std::size_t limit) noexcept
{
  if (delta == 0) { return false; }
  return delta > limit || current > limit - delta;
}

struct budget_error {
  char const* tier;
  char const* resource;
  std::size_t current, delta, limit;

  // Even formatting the diagnostic can fail. A published inbox must still reach fail_attempt.
  [[nodiscard]] std::exception_ptr exception() const noexcept
  {
    try {
      return std::make_exception_ptr(sirius::internal_exception(message()));
    } catch (...) {
      return std::current_exception();
    }
  }

  std::string message() const
  {
    return std::format("local exchange budget exceeded ({} {}: {} + {} > {})",
                       tier,
                       resource,
                       current,
                       delta,
                       limit);
  }
};

[[nodiscard]] inline std::optional<budget_error> check_tier_limits(
  char const* tier,
  budget_usage const& current,
  budget_usage const& delta,
  budget_limits const& lim) noexcept
{
  struct resource {
    char const* name;
    std::size_t budget_usage::* field;
    std::size_t limit;
  };
  // Keep the diagnostic priority stable when several limits fail together.
  resource const resources[] = {
    {"inboxes", &budget_usage::inboxes, lim.max_inboxes},
    {"sender_metadata", &budget_usage::sender_metadata, lim.max_sender_metadata},
    {"explicit_positions", &budget_usage::explicit_positions, lim.max_explicit_positions},
    {"pending_events", &budget_usage::pending_events, lim.max_pending_events},
    {"retained_batches",
     &budget_usage::retained_batches,
     lim.max_retained_batches.value_or(lim.max_pending_events)},
    {"logical_bytes", &budget_usage::logical_bytes, lim.max_logical_bytes},
    {"resident_gpu_bytes", &budget_usage::resident_gpu_bytes, lim.max_resident_gpu_bytes},
  };
  for (auto const& [name, field, limit] : resources) {
    if (exceeds_limit(current.*field, delta.*field, limit))
      return budget_error{tier, name, current.*field, delta.*field, limit};
  }
  return std::nullopt;
}

/// Borrowed accounts. The attempt owns queued work; a delivery or retirement guard keeps
/// the accounts alive after dequeue. No shared ownership points back from a queue to its owner.
struct budget_accounts {
  std::mutex& mutex;
  budget_usage& inbox;
  budget_usage& attempt;
  budget_usage& runtime;

  [[nodiscard]] std::optional<budget_error> reserve(local_exchange_limits const& limits,
                                                    budget_usage const& delta) const noexcept
  {
    std::lock_guard lock{mutex};
    if (auto e = check_tier_limits("inbox", inbox, delta, limits.per_inbox)) return e;
    if (auto e = check_tier_limits("attempt", attempt, delta, limits.per_attempt)) return e;
    if (auto e = check_tier_limits("runtime", runtime, delta, limits.per_runtime)) return e;
    inbox.add(delta);
    attempt.add(delta);
    runtime.add(delta);
    return std::nullopt;
  }

  void release(budget_usage const& delta) const noexcept
  {
    std::lock_guard lock{mutex};
    inbox.sub(delta);
    attempt.sub(delta);
    runtime.sub(delta);
  }
};

/// Follows a payload through admission, buffering, delivery and retirement.
class budget_lease {
 public:
  explicit budget_lease(budget_accounts accounts) noexcept : _accounts(accounts) {}
  budget_lease(budget_lease const&)            = delete;
  budget_lease& operator=(budget_lease const&) = delete;
  budget_lease(budget_lease&& other) noexcept
    : _accounts(other._accounts), _charge(std::exchange(other._charge, std::nullopt))
  {
  }
  ~budget_lease()
  {
    if (_charge) _accounts.release(*_charge);
  }

  // Exactly one successful reservation per live lease. Moving the charge
  // transfers the refund obligation to the queued event.
  [[nodiscard]] std::optional<budget_error> reserve(local_exchange_limits const& limits,
                                                    budget_usage const& delta)
  {
    if (_charge) throw std::logic_error("exchange budget lease already reserved");
    if (auto error = _accounts.reserve(limits, delta)) return error;
    _charge = delta;
    return std::nullopt;
  }

  void commit_inbox() noexcept { _charge->inboxes = 0; }

  // Sender identities and positions survive consumption. On an enqueue exception the
  // uncommitted lease instead rolls back the entire admission, including this metadata.
  void commit_metadata() noexcept
  {
    _charge->sender_metadata    = 0;
    _charge->explicit_positions = 0;
  }

  void retire_event() noexcept
  {
    assert(_charge->pending_events == 1);
    _accounts.release({.pending_events = 1});
    _charge->pending_events = 0;
  }

 private:
  budget_accounts _accounts;
  std::optional<budget_usage> _charge;
};

}  // namespace sirius::exchange::detail
