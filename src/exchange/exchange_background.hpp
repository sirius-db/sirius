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

#include "exchange/batch_retirement.hpp"
#include "exchange/local_exchange_options.hpp"

#include <vector>

namespace sirius::exchange {
namespace detail {
struct runtime_maintenance {
  using options    = local_runtime_options;
  using time_point = options::time_point;
  runtime_maintenance(options config, exchange_background& service);
  void shutdown();
  std::optional<time_point> try_current_time(attempt_state* attempt = nullptr);
  std::exception_ptr propagate_failure(std::shared_ptr<attempt_state> const& attempt,
                                       std::optional<edge_id> edge,
                                       std::optional<worker_t> sender,
                                       std::optional<worker_t> receiver,
                                       bool deferred = false);
  void stop_inboxes(std::shared_ptr<attempt_state> const& attempt) noexcept;
  enum class removal { stop, detach, deferred };
  enum class progress { done, more, busy };
  void release_receiver(std::shared_ptr<attempt_state> const& attempt,
                        receiver_list& receivers) noexcept;
  void retire(std::shared_ptr<attempt_state> const& attempt,
              std::list<queued_event>& events) noexcept;
  progress release_inbox(std::shared_ptr<attempt_state> const& attempt,
                         bounded_inbox& inbox,
                         removal mode) noexcept;
  progress cleanup(cancellation_ticket& ticket) noexcept;
  void arm(std::shared_ptr<attempt_state> const& attempt,
           std::shared_ptr<bounded_inbox> const& inbox,
           time_point now);
  void disarm(bounded_inbox& inbox) noexcept;
  static bool expire_locked(attempt_state& attempt, bounded_inbox const& inbox, time_point now);
  void expire(time_point now);
  bool poll_expiry();
  bool subscribed{false};  // Protected by the background service mutex.

  std::shared_ptr<attempt_directory> const directory;
  // A stale channel can inspect admission after shutdown, but cannot reach workers.
  std::shared_ptr<retirement_capacity> const capacity;
  options opts;
  exchange_background& service;

 private:
  bool expire_next(time_point now, std::optional<deadline_key>& cursor, bool background);
  std::mutex timer_mutex;
  deadline_index timers;
  // Only the maintenance thread advances a background round.
  std::optional<deadline_key> poll_cursor;
  std::size_t poll_remaining{};
};
}  // namespace detail

// Owned by the host and runtime wrappers, never by a worker or a stale channel.
class exchange_background {
 public:
  exchange_background(unsigned slots, std::chrono::milliseconds claim_timeout);
  ~exchange_background();
  void subscribe(std::shared_ptr<detail::runtime_maintenance> const& owner);
  void unsubscribe(detail::runtime_maintenance* owner);
  std::shared_ptr<detail::cancellation_queue> const cancellations =
    std::make_shared<detail::cancellation_queue>();
  std::shared_ptr<detail::retirement_capacity> const capacity;
  detail::retirement_executor executor;

 private:
  using clock = std::chrono::steady_clock;
  void maintain() noexcept;
  clock::time_point poll_one();
  std::mutex mutex;
  std::multimap<clock::time_point, std::weak_ptr<detail::runtime_maintenance>> subscriptions;
  std::atomic<bool> stopping{false};
  std::thread maintenance;
};
}  // namespace sirius::exchange
