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
#include "exchange/local_channel.hpp"
#include "exchange/local_exchange_options.hpp"
#include "exchange/local_inbound.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <set>

namespace sirius::exchange {

using gpu_handoff::prepared_local_batch;
class consumer_binding;
/**
 * @brief Bounded in-process exchange runtime. Each attempt owns its inboxes independently
 * of the sending and receiving execution windows.
 *
 * Runtime owns each inbox from the first batch or EOS arrival without requiring a receiver
 * execution window, query_id_t, or admission permit. Local channels and future remote landing
 * converge through the same ingress into the same logical inbox (execution, edge, receiver).
 *
 * Lifecycle and late-traffic isolation:
 * - Failures stop routing and wake consumers without waiting for GPU readers. Exchange reports
 *   the first internal failure asynchronously. Host cancellation is never echoed back.
 *   Cleanup removes pending events asynchronously. The retirement worker keeps byte charges
 *   until it releases Exchange's payload references, including any last-owner reader wait.
 *   A rejected input with no budget cannot be queued for retirement. Its sender may wait
 *   for final release outside locks, after propagating any failure.
 * - Failed attempts keep inbox and sender metadata until the host retires them.
 *   Use forget_if_current() after recording a report. Forget removes the generation
 *   from routing and revokes unclaimed capacity and queued reports. An executing
 *   callback, adapter release or GPU retirement remains pinned. The last pin refunds
 *   structural quotas before dispatching final diagnostic destruction. wait_drained()
 *   also waits for that destruction, except for diagnostics retained by observers.
 * - Register before publishing routes. Distribute only the handle to senders and receivers.
 *   Resolve external frames at the transport boundary. Bind them to that generation, or
 *   use fresh execution IDs while old frames can still arrive. A stale handle cannot
 *   create or address a replacement. Host retirement is checked on every admission.
 *
 * Consumer callback & B3/D4 integration contract:
 * - on_batch() and on_end() are serialized per inbox and always invoked outside all exchange
 *   locks (both live and on attach() replay). Only a successful batch_offer::commit_to()
 *   transfers ownership. Its charge is refunded at callback exit, including exceptional exit.
 *   Otherwise the retirement worker keeps the payload charged until release. B3/D4 must reserve
 *   downstream capacity before committing and drain its queue independently of Exchange.
 * - An adapter is bound to one generation. Copy local_inbound::signal() for downstream
 *   waiters. Check its version before inspecting the queue, then wait on that version.
 *   Cancellation closes the offer gate immediately, even during a selected callback.
 *   Commit EOS with end_offer::commit() under the same downstream queue lock. A selected
 *   callback may finish after stop, but must discard an uncommitted entry. Omitting commit
 *   on a live, attached inbox fails the attempt instead of losing the end marker.
 * - The shared executor reserves separate turns for GPU and adapter releases.
 *   Downstream processing can outlive wait_drained().
 * - wait_drained() covers forgotten attempts, not host lookups before attempt acquisition.
 *   Only shutdown() waits for all host callbacks. Keep their captures valid until it returns.
 */
class local_exchange_runtime {
 public:
  using options    = local_runtime_options;
  using time_point = options::time_point;
  using clock_fn   = options::clock_fn;
  using test_hooks = options::test_hooks;

  local_exchange_runtime();
  explicit local_exchange_runtime(options opts);
  ~local_exchange_runtime();

  local_exchange_runtime(local_exchange_runtime const&)            = delete;
  local_exchange_runtime& operator=(local_exchange_runtime const&) = delete;

  /// Open once per stream. The handle cannot address a subsequent generation of this ID.
  [[nodiscard]] std::unique_ptr<local_channel> open_local(attempt_handle const& handle,
                                                          stream_key key);

  /// Binds @p consumer to inbox @p key with its expected logical sender set. Replays buffered
  /// events in arrival order outside all exchange locks. If a replay callback throws,
  /// attach rethrows the first committed failure, including a concurrent host cancellation. For a
  /// waiting inbox, check expiry against the time sampled after refreshing the host deadline and
  /// before inbox lookup. Registration charges metadata independently of GPU capacity.
  /// Idle adapters never hold a GPU permit. Replay of an existing inbox needs no permit.
  [[nodiscard]] consumer_binding attach(attempt_handle const& handle,
                                        inbox_key key,
                                        std::set<worker_t> expected_senders,
                                        std::shared_ptr<local_inbound> consumer);

  /// Only accepted consumes the input. A clear would_block leaves the GPU
  /// untouched. Pass a task-owned waiter for FIFO, otherwise this is a probe.
  /// Snapshot the waiter before each try. Always drain existing deliveries
  /// independently of future sends, including when this generation must yield.
  [[nodiscard]] ingress_result try_accept_batch(attempt_handle const& handle,
                                                stream_key key,
                                                std::uint64_t sequence,
                                                prepared_local_batch& prepared,
                                                capacity_waiter* waiter = nullptr);

  /// Direct ingress takes explicit positions, unique per stream and charged until reclamation.
  /// The caller transfers mutation rights as specified by gpu_handoff; no aliases may replace
  /// or convert the batch while queued. On would_block the named input remains
  /// owned by the caller even when passed with std::move. Retry the same position.
  /// accept_end() delivers a plain end marker and does not require a worker.
  [[nodiscard]] ingress_result accept_batch(attempt_handle const& handle,
                                            stream_key key,
                                            std::uint64_t sequence,
                                            prepared_local_batch&& prepared);
  [[nodiscard]] ingress_result accept_batch(attempt_handle const& handle,
                                            stream_key key,
                                            std::uint64_t sequence,
                                            prepared_local_batch const& prepared)
  {
    return accept_batch(handle, key, sequence, prepared_local_batch{prepared});
  }
  [[nodiscard]] ingress_result accept_batch(attempt_handle const& handle,
                                            stream_key key,
                                            std::uint64_t sequence,
                                            gpu_handoff::validated_local_batch&& prepared);
  [[nodiscard]] ingress_result accept_end(attempt_handle const& handle, stream_key key);

  /// Host setup, idempotent while the registration remains active. May precede
  /// the receiver execution window. Keep the cancellation authority at the host.
  /// An empty registration remains active until forget or shutdown.
  /// request_cancel() takes no Exchange locks, invokes no callbacks, and neither
  /// allocates nor releases payloads. The handle cannot cancel a replacement.
  [[nodiscard]] attempt_registration register_attempt(execution_id execution);

  /// Removes @p execution from active routing, drops unconsumed state, and moves it into draining
  /// until any in-flight deliveries and callbacks exit without prematurely reclaiming their
  /// dependencies. Returning from forget() does not prove draining is complete; use wait_drained().
  void forget(execution_id execution);

  /// Conditional retirement for a host that retained its original handle.
  [[nodiscard]] bool forget_if_current(attempt_handle const& handle);
  /// Atomically retire only the generation named by this failure report.
  [[nodiscard]] bool forget_if_current(exchange_error_report const& report);

  /// Expires unattached inboxes whose deadline <= @p now. Fails affected attempts, retires their
  /// buffered payloads asynchronously and reports to the host via on_attempt_error() without
  /// touching unrelated attempts. Structural inbox metadata/quotas (inboxes, sender_metadata,
  /// explicit_positions) remain charged until forget() and release of the last generation pin.
  void expire(time_point now);
  void expire();

  /// Waits up to @p timeout until all forgotten/draining attempts have zero in-flight deliveries
  /// and callbacks and have been fully reclaimed.
  [[nodiscard]] bool wait_drained(std::chrono::milliseconds timeout);

  /// Stops all new deliveries, wakes waiters with a shutdown failure, unsubscribes from
  /// maintenance, and waits until all in-flight work exits and all buffered batches are released.
  void shutdown();

  /// Returns the first recorded exchange failure for an active attempt, or nullptr.
  [[nodiscard]] std::exception_ptr failure(execution_id execution) const;

  /// Snapshot of live accounting and lifecycle counters.
  [[nodiscard]] runtime_stats stats() const;

 private:
  friend class consumer_binding;
  friend class local_channel;
  struct core;
  std::once_flag _shutdown;
  std::shared_ptr<exchange_background> _background;
  std::shared_ptr<core> _core;
};

/// Move-only registration. Detach affects just this inbox, never a sibling or
/// a replacement generation. The independently copied signal remains usable.
class consumer_binding {
 public:
  consumer_binding() = default;
  ~consumer_binding();
  consumer_binding(consumer_binding&&) noexcept = default;
  consumer_binding& operator=(consumer_binding&&) noexcept;
  void detach() noexcept;
  [[nodiscard]] bool bound() const noexcept;
  [[nodiscard]] inbox_key key() const noexcept { return _key; }

 private:
  friend class local_exchange_runtime;
  inbox_key _key{};
  std::weak_ptr<local_exchange_runtime::core> _owner;
  std::weak_ptr<detail::attempt_state> _attempt;
  std::weak_ptr<detail::bounded_inbox> _inbox;
};

}  // namespace sirius::exchange
