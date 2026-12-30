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

#include "exchange/inbound.hpp"
#include "exchange/stream_key.hpp"

#include <absl/functional/function_ref.h>

#include <cstdint>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <utility>
#include <vector>

namespace sirius::exchange {

/**
 * @brief Receiver routing and early arrivals for the static distributed exchange service.
 *
 * A receiver attaches to its inbox; channels deliver each stream's batches and end into it. What
 * arrives for an inbox nobody attached is held and replayed on attach, since a sender may start
 * before its receiver. A failed execution drops what its inboxes hold, and a failed registry
 * accepts no new arrivals; in either case a receiver attached later is told on attach.
 *
 * On retirement, already-attached receivers stay routed and only unattached arrivals are dropped.
 *
 * Failing does not call receivers: fail() and fail_all() return the ones attached, for the caller
 * to tell (tell()) outside its own locks, after whatever must happen with the failure at once.
 *
 * Thread-safe. Receivers are called outside the registry's lock, except on attach() replay.
 * Replay callbacks must not re-enter this registry or its owning exchange_service.
 */
class static_stream_registry {
 public:
  using receiver = std::pair<inbox_key, std::shared_ptr<inbound>>;

  /// Routes @p key to @p receiver, replaying under the lock what arrived for it before, then the
  /// registry's failure and the execution's, if any. If a replayed callback throws, the inbox is
  /// left as detach() leaves it and the exception goes on.
  /// @return false, attaching nothing, when the inbox already has a receiver.
  /// @throws sirius::invalid_input_exception when @p receiver is null.
  [[nodiscard]] bool attach(inbox_key const& key, std::shared_ptr<inbound> receiver);
  /// Stops routing @p key; what arrives for it from now on is dropped.
  void detach(inbox_key const& key);

  /// Batch @p sequence of stream @p key: to its inbox's receiver, else held until one attaches.
  /// Dropped once the execution failed or the registry failed or shut down, and,
  /// with no receiver, once the execution was retired or the inbox detached.
  /// @throws sirius::invalid_input_exception when @p batch is null.
  void deliver(stream_key const& key,
               std::uint64_t sequence,
               std::shared_ptr<cucascade::data_batch> batch);
  /// The sender of @p key sends no more; delivered, held or dropped as a batch is.
  void end(stream_key const& key, input_estimate input = {});

  /// Fails @p execution with @p error: drops what its inboxes hold, and a receiver attached later
  /// is told on attach. Calls @p cancel_senders under the lock on the first failure, before
  /// allocating the receiver snapshot. It must not re-enter the registry or call receivers.
  /// @return the receivers attached now, to tell(); none if already failed or retired.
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

  /// Distributed Sirius legacy retirement for [@p first, @p last]: drops held/detached/failed
  /// entries and unattached late arrivals, while leaving already-attached receivers intact.
  /// Execution {0, 0} never retires.
  void retire_range(execution_id first, execution_id last);
  [[nodiscard]] bool retired(execution_id execution) const;
  [[nodiscard]] bool discard(inbox_key const& key) const;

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

  mutable std::mutex _mutex;
  std::map<inbox_key, std::shared_ptr<inbound>> _receivers;
  /// TODO(#2376): held batches sit outside any repository, so they cannot spill.
  std::map<inbox_key, std::vector<held>> _held;
  std::set<inbox_key> _detached;
  std::map<execution_id, std::exception_ptr> _failed;
  execution_ranges _retired;
  /// The registry's failure: every execution's.
  std::exception_ptr _error;
  /// shut_down() has begun: nothing that arrives from here on is kept.
  bool _shut_down{false};
};

}  // namespace sirius::exchange
