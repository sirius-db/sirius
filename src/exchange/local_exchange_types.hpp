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

#include "exchange/stream_key.hpp"

#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <set>

namespace sirius::exchange {

namespace detail {
struct attempt_state;
struct budget_usage {
  std::size_t inboxes{0};
  std::size_t pending_events{0};
  std::size_t retained_batches{0};
  std::size_t logical_bytes{0};
  std::size_t resident_gpu_bytes{0};
  std::size_t sender_metadata{0};
  std::size_t explicit_positions{0};

  void add(budget_usage const& d) noexcept
  {
    inboxes += d.inboxes;
    pending_events += d.pending_events;
    retained_batches += d.retained_batches;
    logical_bytes += d.logical_bytes;
    resident_gpu_bytes += d.resident_gpu_bytes;
    sender_metadata += d.sender_metadata;
    explicit_positions += d.explicit_positions;
  }

  void sub(budget_usage const& d) noexcept
  {
    assert(retained_batches >= d.retained_batches && inboxes >= d.inboxes &&
           pending_events >= d.pending_events && logical_bytes >= d.logical_bytes &&
           resident_gpu_bytes >= d.resident_gpu_bytes && sender_metadata >= d.sender_metadata &&
           explicit_positions >= d.explicit_positions);
    inboxes -= d.inboxes;
    pending_events -= d.pending_events;
    retained_batches -= d.retained_batches;
    logical_bytes -= d.logical_bytes;
    resident_gpu_bytes -= d.resident_gpu_bytes;
    sender_metadata -= d.sender_metadata;
    explicit_positions -= d.explicit_positions;
  }
};

}  // namespace detail

/// Error report delivered outside all exchange locks to the host adapter.
struct exchange_error_report {
  execution_id execution;
  std::optional<edge_id> edge;
  std::optional<worker_t> sender;
  std::optional<worker_t> receiver;
  std::exception_ptr error;
  /// Opaque identity. Keeping a report does not keep its attempt alive.
  std::weak_ptr<detail::attempt_state> generation;
};

/// Host-side coordination hooks; Exchange never maintains an independent expiring attempt history.
struct host_callbacks {
  using time_point = std::chrono::steady_clock::time_point;

  /// Returns true when the host/adapter has logically ended @p execution (failed, cancelled,
  /// timed out, or normally completed). Must be lightweight, non-blocking, and non-reentrant.
  std::function<bool(execution_id)> is_attempt_ended;

  /// Optional attempt-wide monotonic deadline known to the host; combined with attach_timeout as
  /// min(attempt_deadline, first_arrival + attach_timeout). A later observation may tighten
  /// but never extend the deadline. Must be non-blocking and non-reentrant.
  std::function<std::optional<time_point>(execution_id)> attempt_deadline;

  /// Runs on the shared executor. Reports for different generations may overlap.
  /// Forget revokes notices that have not started. The reported generation is stopped. Use
  /// forget_if_current(report) when processing a report, never forget by ID: a replacement may
  /// already be active. Do not call shutdown synchronously from any callback; shutdown waits for
  /// the callback to return.
  std::function<void(exchange_error_report const&)> on_attempt_error;
};

/// Observable resource and lifecycle counters for verification and diagnostics.
struct runtime_stats {
  std::size_t active_attempts{0};
  std::size_t draining_attempts{0};
  std::size_t inboxes{0};
  std::size_t pending_events{0};
  std::size_t retained_batches{0};
  std::size_t logical_bytes{0};
  std::size_t resident_gpu_bytes{0};
  std::size_t sender_metadata{0};
  std::size_t opened_local_channels{0};
  std::size_t explicit_positions{0};
  std::size_t in_flight_deliveries{0};
  std::size_t in_flight_callbacks{0};
};

/// Result of submitting an event through the shared inbox ingress.
enum class ingress_result {
  accepted,
  /// No protected retirement capacity. The caller still owns the input and position.
  would_block,
  dropped_detached,
  dropped_ended,
  failed,
};

}  // namespace sirius::exchange
