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

#include "data/gpu_batch_handoff.hpp"
#include "exchange/channel.hpp"
#include "exchange/local_exchange_options.hpp"
#include "exchange/retirement_capacity.hpp"
#include "exchange/stream_key.hpp"

#include <absl/functional/function_ref.h>

#include <cstdint>
#include <exception>
#include <memory>
#include <optional>

namespace sirius::exchange {

using gpu_handoff::estimate_resident_gpu_bytes;
using gpu_handoff::prepare_local_handoff;
using gpu_handoff::prepared_local_batch;

/**
 * @brief Sending end of one in-process exchange stream (stream_key.hpp).
 *
 * Delivers directly to an attempt-owned inbox without touching the static exchange_service.
 * Each local_channel is bound to its attempt generation token so an old
 * channel cannot resurrect a forgotten attempt or touch a new generation. Producer retirement does
 * not clear the receiver's inbox, and destroying a channel neither emits EOS nor forgets the
 * attempt.
 *
 * Concurrent sends reserve implicit positions before publication. Callbacks follow inbox
 * arrival order, not necessarily position order. Serialize sends if the consumer requires
 * ordered callbacks, and finish only after all sends on this stream have completed.
 */
class local_channel final : public channel {
 public:
  struct state;

  ~local_channel() override;

  local_channel(local_channel const&)            = delete;
  local_channel& operator=(local_channel const&) = delete;

  [[nodiscard]] stream_key const& key() const noexcept;

  /// Transfers mutation rights along with the batch. No alias may modify or convert it
  /// during handoff (including while queued). View-backed batches are rejected
  /// synchronously on the caller's thread.
  using channel::send;
  void send(std::shared_ptr<cucascade::data_batch>&& batch,
            std::optional<std::uint64_t> sequence = std::nullopt) override;

  /// Only accepted transfers ownership. A refused, detached or terminal
  /// input stays with the producer, including its writer on validation error.
  /// Pass a task-owned waiter for FIFO retries. Without it this is a probe.
  [[nodiscard]] ingress_result try_send(std::shared_ptr<cucascade::data_batch>& batch,
                                        std::optional<std::uint64_t> sequence = std::nullopt,
                                        capacity_waiter* waiter               = nullptr);

  /// Reserve FIFO capacity and a per-attempt production slot for one owned output.
  /// The producer runs inline, outside locks, and is never retained or called
  /// on refusal. It must keep a retryable input until the call succeeds.
  /// A producer exception releases the slot without consuming a position.
  /// The slot ends at inbox ownership transfer, before synchronous callbacks,
  /// or after destruction of a rejected output. Delivery retains its own budget.
  /// The caller supplies a task-owned waiter and retries only on would_block.
  [[nodiscard]] ingress_result try_send_from(
    absl::FunctionRef<gpu_handoff::validated_local_batch()> produce,
    std::optional<std::uint64_t> sequence = std::nullopt,
    capacity_waiter* waiter               = nullptr);

  /// Sends a batch previously validated by prepare_local_handoff().
  void send_prepared(gpu_handoff::validated_local_batch&& prepared,
                     std::optional<std::uint64_t> sequence = std::nullopt);

  /// Independently supplied data and byte counts are untrusted and must be verified.
  void send_prepared(prepared_local_batch const& prepared,
                     std::optional<std::uint64_t> sequence = std::nullopt)
  {
    send_prepared(prepared_local_batch{prepared}, sequence);
  }
  void send_prepared(prepared_local_batch&& prepared,
                     std::optional<std::uint64_t> sequence = std::nullopt);

  /// Emits EOS for this sender only (idempotent on repeated calls). Delivers on_end() without
  /// an input estimate. Does not forget the attempt or affect sibling inboxes.
  void finish() override;

  /// Records @p error as the first exchange failure for this attempt, stops affected streams, and
  /// wakes observers. Host reporting is asynchronous. Use a prepared cancellation
  /// handle for host cancellation: fail() may lock and release a losing user exception.
  void fail(std::exception_ptr error) override;

 private:
  friend class local_exchange_runtime;
  explicit local_channel(std::unique_ptr<state> st);

  std::unique_ptr<state> _state;
};

}  // namespace sirius::exchange
