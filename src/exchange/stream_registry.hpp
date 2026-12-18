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

#include "exchange/fabric.hpp"
#include "exchange/messages.hpp"
#include "exchange/stream_key.hpp"

#include <absl/functional/function_ref.h>

#include <chrono>
#include <cstdint>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <utility>
#include <vector>

namespace cucascade {
class data_batch;
}

namespace sirius::exchange {

/// Where an exchange stream's batches arrive: its EXCHANGE_SOURCE. Called from any thread, possibly
/// under the stream registry's lock (on attach() replay), so a callback must not call into the
/// registry or the exchange_service that owns it.
class inbound {
 public:
  virtual ~inbound() = default;
  /// Batch @p batch of the stream from worker @p from: numbered per sender, from 0 in send order
  /// unless the sender numbered its batches itself.
  virtual void on_batch(worker_t from,
                        std::uint64_t batch,
                        std::shared_ptr<cucascade::data_batch> data) = 0;
  /// Worker @p from will send no more.
  virtual void on_end(worker_t from) = 0;
  /// Collectives can attach input estimates to the end marker.
  virtual void on_end_with_estimate(worker_t from, input_estimate) { on_end(from); }
  /// The exchange failed. A batch callback already selected for delivery may still run
  /// concurrently or afterward. A throw is logged and goes no further, so the other receivers and
  /// the peers are still told; on attach() replay it goes to the caller instead.
  virtual void on_error(std::exception_ptr error) = 0;
  /// The time, from the transport's engine thread, about every transport::options::tick_interval
  /// while attached: for a receiver that gives up at a deadline. A throw fails the stream's query
  /// on every worker, as one from on_batch() or on_end() does.
  virtual void on_tick(std::chrono::steady_clock::time_point /*now*/) {}
};

/**
 * @brief One process's receiving ends of every stream: an inbox per (execution, edge, receiver).
 *
 * A receiver attaches to its inbox; channels deliver each stream's batches and end into it. What
 * arrives for an inbox nobody attached is held and replayed on attach, since a sender may start
 * before its receiver. A failed execution drops what its inboxes hold, and a failed registry
 * accepts no new arrivals; in either case a receiver attached later is told on attach.
 *
 * An execution that ended is forgotten (forget() / forget_range()): its inboxes are dropped and
 * every later arrival for it is dropped, whether or not a receiver is attached. For distributed
 * Sirius's legacy retirement semantics (retire_range()), already-attached receivers stay routed and
 * only unattached arrivals are dropped.
 *
 * Failing does not call receivers: fail() and fail_all() return the ones attached, for the caller
 * to tell (tell()) outside its own locks, after whatever must happen with the failure at once.
 *
 * Thread-safe. Receivers are called outside the registry's lock, except on attach() replay.
 */
class stream_registry {
 public:
  using receiver = std::pair<inbox_key, std::shared_ptr<inbound>>;

  /// Routes @p key to @p receiver, replaying under the lock what arrived for it before, then the
  /// registry's failure and the execution's, if any. If a replayed callback throws, the inbox is
  /// left as detach() leaves it and the exception goes on.
  /// @return false, attaching nothing, when the inbox already has a receiver.
  /// @throws sirius::invalid_input_exception when @p receiver is null or @p key.execution was
  ///         already forgotten.
  [[nodiscard]] bool attach(inbox_key const& key, std::shared_ptr<inbound> receiver);
  /// Stops routing @p key; what arrives for it from now on is dropped.
  void detach(inbox_key const& key);

  /// Batch @p sequence of stream @p key: to its inbox's receiver, else held until one attaches.
  /// Dropped once the execution was forgotten, failed, or the registry failed or shut down, and,
  /// with no receiver, once the execution was retired or the inbox detached.
  /// @throws sirius::invalid_input_exception when @p batch is null.
  void deliver(stream_key const& key,
               std::uint64_t sequence,
               std::shared_ptr<cucascade::data_batch> batch);
  /// The sender of @p key sends no more; delivered, held or dropped as a batch is.
  void end(stream_key const& key, input_estimate input = {});

  // Lifecycle operations below belong to the registry's owner (such as exchange_service, or a
  // local execution coordinator).

  /// Fails @p execution with @p error: drops what its inboxes hold, and a receiver attached later
  /// is told on attach. Calls @p cancel_senders under the lock on the first failure, before
  /// allocating the receiver snapshot. It must not re-enter the registry or call receivers.
  /// @return the receivers attached now, to tell(); none when it had already failed, was
  /// forgotten, or was retired.
  /// @throws sirius::invalid_input_exception when @p error is null.
  [[nodiscard]] std::optional<std::vector<receiver>> fail(
    execution_id execution,
    std::exception_ptr error,
    absl::FunctionRef<void()> cancel_senders = [] {});
  /// Fails every execution: accepts no new arrivals, and a receiver attached later is told the
  /// first failure on attach (after any events already held before the failure).
  /// @return every receiver attached now, to tell().
  /// @throws sirius::invalid_input_exception when @p error is null.
  [[nodiscard]] std::vector<receiver> fail_all(std::exception_ptr error);
  /// Tells each of @p receivers of @p error. One that throws does not keep it from the others.
  static void tell(std::vector<receiver> const& receivers,
                   std::exception_ptr const& error) noexcept;
  /// The registry's failure, if it failed or shut down; else null.
  [[nodiscard]] std::exception_ptr failure() const;
  /// The registry's failure, else @p execution's; else null.
  [[nodiscard]] std::exception_ptr failure(execution_id execution) const;

  /// Drops every receiver and everything held; what arrives from now on is dropped. A receiver
  /// may still attach, and is told the registry's failure: @p error, unless it had failed before.
  /// @throws sirius::invalid_input_exception when @p error is null.
  void shut_down(std::exception_ptr error);

  /// @p execution ended: drops its inboxes (attached or held) and its failure, and every later
  /// arrival for it is dropped. Execution {0, 0} belongs to no query and is never forgotten.
  void forget(execution_id execution);
  /// Forgets every execution from @p first to @p last, in (hi, lo) order, as forget() does each.
  /// Cost does not grow with the range's length.
  void forget_range(execution_id first, execution_id last);
  [[nodiscard]] bool forgotten(execution_id execution) const;

  /// Distributed Sirius legacy retirement for [@p first, @p last]: drops held/detached/failed
  /// entries and unattached late arrivals, while leaving already-attached receivers intact.
  /// Execution {0, 0} never retires.
  void retire_range(execution_id first, execution_id last);
  [[nodiscard]] bool retired(execution_id execution) const;

  /// The first attached receiver after @p after in key order, or the first of all; none past the
  /// last. Allocates nothing.
  [[nodiscard]] std::optional<receiver> next_receiver(std::optional<inbox_key> after) const;

 private:
  struct held {
    worker_t from;
    std::uint64_t sequence;
    std::shared_ptr<cucascade::data_batch> data;  // null: the end of `from`
    input_estimate input{};
  };

  /// Disjoint closed ranges of execution_ids above {0, 0}, merged on insert.
  class execution_ranges {
   public:
    void add(execution_id first, execution_id last);
    [[nodiscard]] bool contains(execution_id execution) const;

   private:
    /// Every execution from {0, 1} to this one is in the set, and so is each range in _above.
    execution_id _watermark{};
    /// Disjoint, non-adjacent ranges above _watermark's successor: first to last, both included.
    std::map<execution_id, execution_id> _above;
  };

  /// The receiver to call with @p event, or none: then it was held or dropped.
  [[nodiscard]] std::shared_ptr<inbound> receiver_of(inbox_key const& key, held event);
  [[nodiscard]] bool ended_locked(execution_id execution) const;

  mutable std::mutex _mutex;
  std::map<inbox_key, std::shared_ptr<inbound>> _receivers;
  /// TODO(#2376): held batches sit outside any repository, so they cannot spill.
  std::map<inbox_key, std::vector<held>> _held;
  std::set<inbox_key> _detached;
  std::map<execution_id, std::exception_ptr> _failed;
  execution_ranges _forgotten;
  execution_ranges _retired;
  /// The registry's failure: every execution's.
  std::exception_ptr _error;
  /// shut_down() has begun: nothing that arrives from here on is kept.
  bool _shut_down{false};
};

}  // namespace sirius::exchange
