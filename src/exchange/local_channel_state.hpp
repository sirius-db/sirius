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

#include "exchange/attempt_directory.hpp"
#include "exchange/local_channel.hpp"
#include "exchange/local_exchange_runtime.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>

namespace sirius::exchange::detail {

struct bounded_inbox;

// One guard covers validation, commit and unwind.
// Members release in reverse order. The permit must never outlive its generation.
struct delivery_admission {
  attempt_directory::attempt_guard guard;
  retirement_capacity::permit permit;
  // Only try_send_from holds a production slot. Commit and unwind share
  // the same idempotent release, with the generation pinned by guard.
  std::size_t producer_limit{};
  [[nodiscard]] bool release_producer_slot() noexcept;
  void finish_production() noexcept;
  bool blocked() const noexcept
  {
    return !permit && guard.attempt() && !guard.attempt()->stopped();
  }
};

struct ingress_outcome {
  ingress_result result{ingress_result::accepted};
  std::exception_ptr error;
  bool caused_by_this_call{false};
  bool is_shutdown{false};
};

}  // namespace sirius::exchange::detail

namespace sirius::exchange {

struct local_channel::state {
  enum class sequence_mode { unset, auto_seq, explicit_seq };

  stream_key key;
  std::shared_ptr<local_exchange_runtime::core> runtime;
  attempt_handle handle;
  state(stream_key k, std::shared_ptr<local_exchange_runtime::core> owner, attempt_handle h)
    : key(k), runtime(std::move(owner)), handle(std::move(h))
  {
  }

  using admission = detail::delivery_admission;
  [[nodiscard]] admission reserve(capacity_waiter* waiter = nullptr) const;
  [[nodiscard]] std::optional<admission> reserve_for_send(
    std::shared_ptr<cucascade::data_batch>* raw = nullptr) const
  {
    // Host lookup can throw before preparation has installed a reader fence.
    std::optional<gpu_handoff::source_handoff_guard> guard;
    if (raw) guard.emplace(*raw);
    auto result = reserve();
    if (raw) guard->release();
    if (result.blocked()) {
      if (raw) gpu_handoff::fence_refused_handoff(*raw);
      return std::nullopt;
    }
    return result;
  }

  [[nodiscard]] ingress_result preflight(admission& slot,
                                         std::optional<std::uint64_t> position) const;
  [[nodiscard]] ingress_result recheck(admission const& slot) const;
  detail::ingress_outcome submit(admission& slot,
                                 std::shared_ptr<cucascade::data_batch>& owner,
                                 gpu_handoff::batch_footprint footprint,
                                 std::uint64_t position,
                                 bool explicit_sequence);

  std::mutex mutex;
  sequence_mode mode{sequence_mode::unset};
  std::uint64_t next_auto_seq{0};
  std::size_t in_flight_sends{0};
  bool had_committed_send{false};
};

}  // namespace sirius::exchange
