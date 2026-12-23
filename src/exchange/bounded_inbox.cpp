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

#include "exchange/bounded_inbox.hpp"

#include <algorithm>

namespace sirius::exchange::detail {
namespace {
// Once a protocol violation is known, even a failed diagnostic must reach fail_attempt().
template <typename... Args>
std::exception_ptr protocol_error(std::format_string<Args...> fmt, Args&&... args) noexcept
{
  try {
    return std::make_exception_ptr(
      sirius::invalid_input_exception(fmt, std::forward<Args>(args)...));
  } catch (...) {
    return std::current_exception();
  }
}

[[nodiscard]] host_callbacks::time_point saturating_add_deadline(
  host_callbacks::time_point base, std::chrono::nanoseconds timeout) noexcept
{
  auto const add_ns = timeout.count();
  if (add_ns <= 0) { return base; }
  using rep = std::chrono::nanoseconds::rep;
  auto const base_ns =
    std::chrono::duration_cast<std::chrono::nanoseconds>(base.time_since_epoch()).count();
  constexpr auto kMax = std::numeric_limits<rep>::max();
  if (base_ns > 0 && add_ns > kMax - base_ns) {
    return host_callbacks::time_point{std::chrono::nanoseconds{kMax}};
  }
  return host_callbacks::time_point{std::chrono::nanoseconds{base_ns + add_ns}};
}

}  // namespace

bounded_inbox::sender_check bounded_inbox::check_sender(worker_t sender,
                                                        numbering mode,
                                                        std::uint64_t sequence)
{
  sender_check result{senders.find(sender)};
  if (result.entry == senders.end()) {
    if (state == phase::attached)
      result.error =
        protocol_error("local exchange: undeclared sender {} delivered {} to edge {} receiver {}",
                       sender,
                       mode == numbering::end ? "EOS" : "batch",
                       key.edge,
                       key.receiver);
    return result;
  }
  if (mode == numbering::end) return result;
  auto const& prior = result.entry->second;
  if (prior.eos_seen) {
    result.error =
      protocol_error("local exchange: sender {} delivered batch after EOS on edge {} receiver {}",
                     sender,
                     key.edge,
                     key.receiver);
    return result;
  }
  bool const explicit_position = mode != numbering::implicit_local;
  if (explicit_position ? prior.auto_numbered : !prior.positions.empty()) {
    result.error =
      protocol_error("local exchange: cannot mix explicit and implicit sequence numbers");
  } else if (explicit_position) {
    result.hint = prior.positions.lower_bound(sequence);
    if (result.hint != prior.positions.end() && *result.hint == sequence)
      result.error =
        protocol_error("local exchange: duplicate explicit sequence number {}", sequence);
  }
  // Local position errors are correctable. A malformed landed frame is terminal.
  if (result.error && mode != numbering::landed) std::rethrow_exception(result.error);
  return result;
}

bool bounded_inbox::expired(time_point now, time_point deadline) const noexcept
{
  return state == phase::waiting && expires_at && std::min(*expires_at, deadline) <= now;
}

void bounded_inbox::start_timer(time_point now, std::chrono::nanoseconds timeout) noexcept
{
  expires_at = saturating_add_deadline(now, timeout);
}

bool bounded_inbox::claim_drain() noexcept
{
  if (state != phase::attached || draining || queue.empty()) return false;
  draining = true;
  return true;
}

void bounded_inbox::enqueue(sender_check const& checked,
                            worker_t sender,
                            std::uint64_t sequence,
                            bool explicit_sequence,
                            budget_lease& charge,
                            retirement_capacity::permit& capacity,
                            std::shared_ptr<cucascade::data_batch>& data)
{
  bool const is_end   = !data;
  auto it             = checked.entry;
  bool const inserted = it == senders.end();
  if (inserted) it = senders.try_emplace(sender).first;
  try {
    if (explicit_sequence) {
      auto& positions = it->second.positions;
      positions.insert(inserted ? positions.cend() : checked.hint, sequence);
    }
    // Pass references, not a temporary event: list allocation must succeed before either
    // the charge or the GPU reference leaves this scope.
    queue.emplace_back(attempt_directory::attempt_guard{},
                       sender,
                       sequence,
                       std::move(capacity),
                       std::move(charge),
                       std::move(data));
  } catch (...) {
    if (explicit_sequence) { it->second.positions.erase(sequence); }
    if (inserted) { senders.erase(it); }
    throw;
  }
  queue.back().charge.commit_metadata();
  if (!is_end) { it->second.auto_numbered = !explicit_sequence; }
  it->second.eos_seen = is_end;
}

std::optional<bounded_inbox::sender_registration_error> bounded_inbox::register_senders(
  budget_accounts accounts,
  local_exchange_limits const& limits,
  std::set<worker_t>& expected_senders)
{
  for (auto const& [seen_sender, st] : senders) {
    if (!expected_senders.erase(seen_sender)) {
      return sender_registration_error{
        protocol_error(
          "local exchange: undeclared sender {} arrived before attach on edge {} receiver {}",
          seen_sender,
          key.edge,
          key.receiver),
        seen_sender};
    }
  }
  auto const new_senders = expected_senders.size();
  if (new_senders == 0) { return std::nullopt; }

  budget_lease charge{accounts};
  if (auto err_msg = charge.reserve(limits, {.sender_metadata = new_senders})) {
    return sender_registration_error{err_msg->exception(), std::nullopt};
  }
  auto next = expected_senders.begin();
  try {
    for (; next != expected_senders.end(); ++next)
      senders.try_emplace(*next);
  } catch (...) {
    for (auto it = expected_senders.begin(); it != next; ++it)
      senders.erase(*it);
    return sender_registration_error{std::current_exception(), std::nullopt};
  }
  charge.commit_metadata();
  return std::nullopt;
}

}  // namespace sirius::exchange::detail

namespace sirius::exchange {
namespace {
bool can_publish(detail::attempt_state const& attempt, detail::bounded_inbox const& inbox) noexcept
{
  return !attempt.stopped() && inbox.state == detail::bounded_inbox::phase::attached;
}
}  // namespace

bool end_offer::commit() noexcept
{
  if (_committed || !can_publish(_attempt, _inbox)) return false;
  _committed = true;
  return true;
}

bool batch_offer::commit_to(std::shared_ptr<cucascade::data_batch>& destination) noexcept
{
  // Even a null alias may own a deleter. Never release an old owner on the delivery thread.
  if (!_data || destination || destination.use_count() != 0 || !can_publish(_attempt, _inbox)) {
    return false;
  }
  destination.swap(_data);
  return true;
}
}  // namespace sirius::exchange
